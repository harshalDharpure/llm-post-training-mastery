# Course 2 — Fast & Efficient LLM Inference with vLLM (Red Hat)
## Interview-focused independent master notes

The public course teaches optimization, compression, vLLM serving, PagedAttention/prefix caching and realistic performance and quality evaluation with GuideLLM and lm-eval. This document expands the underlying systems concepts.

## 1. Inference lifecycle

```mermaid
flowchart TD
 A["HTTP request"] --> B["Chat template and tokenizer"]
 B --> C["Admission and scheduler"]
 C --> D["Prefill and allocate KV blocks"]
 D --> E["Decode one or more verified tokens"]
 E --> F{"EOS or limit?"}
 F -->|"No"| E
 F -->|"Yes"| G["Release/cache blocks, return"]
```
Prefill processes all known prompt tokens in parallel and creates KV states. Decode usually generates one token/sequence/step. Prefill often compute-intensive; low-batch decoding often bandwidth-bound. Long context decode can become KV-bandwidth dominated; large batches may change bottleneck.

## 2. KV math and worked numericals
For full-attention layers with a common cache shape, total KV memory in bytes is

$$
M_{\mathrm{KV}}=2LH_{\mathrm{KV}}d_h\,s\sum_b T_b.
$$

Here $L$ is layer count, $H_{\mathrm{KV}}$ is the number of KV heads, $d_h$ is head dimension, $s$ is bytes per cached scalar, and $T_b$ is the number of cached tokens for sequence $b$. The factor of two accounts for keys and values.

For 32 layers, 8 KV heads, head dimension128, BF16:
$2\times32\times8\times128\times2=131{,}072\,\mathrm{bytes/token}=128\,\mathrm{KiB/token}$.
- 1 × 8192-token sequence = 1 GiB.
- 8 × 8192 = 8 GiB.
- 32 × 4096 = 16 GiB.
- FP8 hypothetical same shapes = half raw cache (metadata/implementation overhead separate).
- MHA with 32 KV heads = 4× GQA cache.
- MQA with 1 KV head = 1/8 GQA cache.

A 7B BF16 model uses 14 GB decimal raw weights (13.04 GiB). On a nominal 24 GiB device, leaving 2 GiB workspace and runtime reserve yields ~8.96 GiB for cache before further overhead, approximately 73K cached tokens at 128 KiB/token. Real capacity differs because memory allocator, graph buffers, padding, sharding, page rounding and engine settings matter.

## 3. PagedAttention and continuous batching
KV cache allocation is divided into blocks. Logical token positions map to physical blocks via a block table. Requests do not require contiguous maximum-length allocations; blocks can be allocated, recycled and shared when safe. Last block can be partially used (internal waste). Copy-on-write or equivalent ownership management is necessary when shared prefixes diverge.

```text
Request A logical blocks: 0  1  2  -> physical 4  0  7
Request B logical blocks: 0  1     -> physical 3  5
Physical pool:            [A1][free][free][B0][A0][B1][free][A2]
```

Continuous batching schedules individual requests at iteration boundaries; finished requests release resources, new requests enter without waiting for the longest sequence. Example:
```text
Static:  A A A A A A A
         B B B - - - -
         C C C C - - -
Dynamic: A A A A A A A
         B B B D D D D
         C C C C E E E
```
Trade-off: throughput improves, but queueing and competing prefill/decode can worsen tails. Scheduler must budget tokens, memory and fairness.

**Prefix caching:** reuse exact prefix blocks. Repeated system instructions or documents improve TTFT; no benefit when prefixes differ. Version model/adapter, tokenizer/positions and relevant cache settings; enforce appropriate tenant isolation.

**Chunked prefill:** split long input into chunks and interleave decode; may reduce interference/ITL but change TTFT and throughput. Tune under realistic mixed traffic.

## 4. FlashAttention vs paging vs speculative decoding

| Technique | Main objective | Mechanism |
|---|---|---|
| FlashAttention | Attention kernel IO | Tiling, online softmax; exact dense math |
| PagedAttention | KV allocation/serving | Logical-to-physical pages |
| Prefix caching | Repeated prefill | Reuse compatible KV blocks |
| Speculative decoding | Sequential decoding cost | Draft candidates verified by target |
| CUDA graphs / analogous graph capture | Launch overhead | Reuse captured execution on supported shapes/hardware |
| Fused kernels | Memory traffic and launches | Combine operations |

In speculative decoding the draft samples a proposed token $x$ from $q$. The target distribution $p$ accepts it with probability $\min(1,p(x)/q(x))$ for $q(x)>0$. On rejection, sample from the normalized residual proportional to $\max(0,p-q)$. Correct implementation preserves the target sampling distribution. Speed depends on acceptance, draft cost and workload. Greedy verification uses a separate rule.

## 5. Quantization and compression
Raw storage N×bits/8. For 7B: FP32 28 GB, BF16/FP16 14 GB, INT8/FP8 7 GB, 4-bit 3.5 GB theoretical. Extra scales, zero points, packing and runtime overhead excluded.

Uniform affine quantization:
$q=\operatorname{clip}(round(x/s)+z,q_{min},q_{max})$; reconstruction $\hat x=s(q-z)$.
For symmetric INT8 codes from $-127$ to $127$, an absolute maximum of $2.54$ gives $s=2.54/127=0.02$. The value $x=0.31$ gives ideal scaled code $15.5$. With ties-to-even rounding, $q=16$ and $\widehat x=0.32$, giving an absolute error of $0.01$. Calibration and outlier handling affect accuracy.

| Method | Key idea |
|---|---|
| PTQ | Quantize trained model, usually no gradient retraining |
| QAT | Train with simulated/real quantization effects |
| Weight-only | Low-bit weights, higher-precision activations |
| W8A8 or FP8 | Compress weights/activations, needs compatible kernels |
| GPTQ | Approximate second-order reconstruction |
| AWQ | Activation-aware preservation/scaling of salient weights |
| NF4 | Nonuniform four-bit codebook suited to approximately normal weights, used by QLoRA |
| KV cache quant | Reduce cache memory; quality and scaling must be validated |
| Per-tensor/channel/group | Scale granularity; capacity vs overhead |

INT4 storage does not guarantee 4× faster inference. Dequantization, layout, hardware and kernels can dominate; low-bit compute may not be natively supported. Distillation changes a trained student, pruning removes parameters/structures, quantization reduces numerical precision. Evaluate quality after compression.

## 6. Distributed inference
- Tensor parallelism: split matrices/heads, synchronize activations (all-reduce/all-gather); useful for model capacity and possibly latency, but network cost.
- Pipeline parallelism: split layers, pipeline microbatches; bubbles/latency.
- Data parallelism: independent replicas; scale throughput and availability, no per-model weight sharding.
- Expert parallelism: route tokens to sharded experts via all-to-all.
- Prefill/decode disaggregation: separate stages with KV transfer; helps specialized hardware/utilization only if transfer cost and scheduling justify.

For Intel CPU/NPU background: compare supported kernels/layouts, accelerator memory, CPU dispatch overhead, host-device transfers and synchronization. A low FLOPs model can still be bandwidth-bound. Do not infer GPU performance from theoretical arithmetic alone.

## 7. Metrics and benchmarking

| Metric | Definition |
|---|---|
| TTFT | Request arrival to first output token (define inclusion of client/network) |
| ITL | Time between consecutive output tokens |
| TPOT | Often (time last−time first)/(output tokens−1), for ≥2 output tokens |
| E2E | Completion timestamp−request timestamp |
| Throughput | output or total tokens/sec; label which |
| RPS | Completed requests/sec |
| Goodput | Useful completed work within declared service targets |
| P50/P95/P99 | Latency distribution percentiles |

For $200$ output tokens, $\mathrm{TTFT}=0.40\,\mathrm{s}$ and end-to-end latency $4.38\,\mathrm{s}$, the time per subsequent output token is $\mathrm{TPOT}=(4.38-0.40)/199=0.020\,\mathrm{s}$. That is about $50$ output tokens per second after the first token for this sequence. Report aggregate throughput separately.

### Benchmark protocol
1. Fix checkpoint/revision, quantization/backend, max context, sampling/generation policy and hardware.
2. Warm up; record cold start separately.
3. Define realistic joint input/output lengths, prompts, concurrency/arrival distribution and prefix reuse.
4. Sweep load; report p50/p95/p99, request failures, OOM, token throughput and resource utilization.
5. Compare fixed service objectives, not just max throughput.
6. Run a quality suite with unchanged prompting and evaluation; include long context and multilingual tasks.
7. Preserve machine, versions, driver, flags and dataset details.

**GuideLLM** = workload-driven serving benchmark tool; **lm-eval** = model capability evaluation harness; **LLM Compressor** = model compression workflows. They play different roles. Consult installed versions/documentation for exact invocation. Do not claim a benchmark without running it.

### Illustrative serving and client code
Version-dependent commands; not executed here. Replace names with a licensed accessible checkpoint and supported hardware backend.

```bash
# After installing a compatible vLLM version:
vllm serve YOUR_MODEL --host 127.0.0.1 --port 8000
```
```python
from openai import OpenAI
client=OpenAI(base_url="http://127.0.0.1:8000/v1",api_key="local")
r=client.chat.completions.create(
    model="YOUR_MODEL",messages=[{"role":"user","content":"Explain KV cache."}],
    temperature=0,max_tokens=128)
print(r.choices[0].message.content)
```
A production benchmark should stream responses, timestamp first/final tokens, use a controlled async workload, record failures and actual token usage, and avoid drawing performance conclusions from one request.

## 8. Diagnostic playbook

| Symptom | Diagnose | Respond |
|---|---|---|
| High TTFT, normal ITL | Queue, tokenization, input lengths, prefill, cold start | Prefix reuse, scheduler, prefill optimization |
| Low TTFT, slow ITL | Weight/cache bandwidth, communication, batch competition | Quantization, cache optimization, scheduling |
| OOM at high concurrency | Active KV tokens and workspace | Reduce admission/context, cache precision, shard |
| High throughput but violated P95 | Queuing or head-of-line blocking | Rate limits, load-aware batching and replicas |
| Quality loss after quantization | Layer outliers/calibration, unsupported kernels | Calibrate, higher precision sensitive parts |
| Low utilization | CPU/tokenization, launch overhead, tiny kernels | Profile, batch, optimize runtime |
| Prefix hit low | Nonidentical tokens, routing, eviction | Stable templates and cache-aware routing |
| Speculative throughput worse | Low acceptance, draft overhead | Measure acceptance and actual latency; disable if net loss |

## 9. Interview Q&A
**Does KV cache speed prefill?** Within-request cache primarily avoids recomputing earlier tokens during decode; prefix reuse across requests reduces prefill.

**Does PagedAttention compress values?** No; manages allocation/access, separately from numerical quantization.

**Is dynamic batching always better?** No. It increases utilization but can worsen queueing/tail latency; tune token budget and load.

**What is the latency–throughput trade-off?** Large batch yields more aggregate tokens/s but a single request may wait longer. Measure goodput under SLOs.

**What is arithmetic intensity?** FLOPs/byte; compare to peak/BW. For 300 TFLOP/s and 2 TB/s, ridge 150 FLOPs/byte.

**Why cache size GQA-dependent?** K/V tensors use KV head count, not query head count. Example 32 Q/8 KV: 4× smaller than MHA.

**How can quantized student outperform teacher on deployment?** Smaller model and quantization reduce cost but quality must be measured. Domain specialization can preserve target accuracy.

**How does long context affect prefill and decode?** Dense prefill attention scales as $O(T^2)$ in length, holding dimensions fixed. The attention for one new query against cached keys scales as $O(T)$, and KV storage grows linearly in $T$. Weight reads and MLPs contribute additional runtime.

**Build a concurrent server:** model pool, routing, scheduler/admission, batching, KV management, streaming, request limits, observability, backpressure, tenant isolation and rollback.

## 10. Detailed interview questions and worked cases

### Why does inference have different prefill and decode bottlenecks?

During prefill, the entire prompt is available. The model processes prompt positions in parallel, computes causal attention and stores each layer's keys and values. With a substantial prompt batch, matrix operations can achieve high utilization; long-context attention can nevertheless dominate. During ordinary autoregressive decoding, the next token depends on the token just generated, so a sequence advances sequentially. At low concurrency the model may read large weight tensors for relatively few tokens, making memory bandwidth a common bottleneck. Large batches, long contexts and accelerator characteristics can change that diagnosis; profile the actual workload.

**What to measure:** TTFT includes queueing and prefill; time per output token captures subsequent decode behavior; end-to-end latency includes both and response transmission. A long prompt, high arrival rate or scheduling policy may increase TTFT even if decode is fast.

### Calculate KV memory for GQA, and explain why INT4 weights do not eliminate it.

For layers $L$, KV heads $H_{kv}$, head size $d_h$, cached tokens $N$ and cache bytes per value $b$, $M=2LH_{kv}d_hNb$. The 2 is for keys and values. With 32 layers, 8 KV heads, 128 dimensions, BF16 cache (2 bytes) and 4096 tokens, memory is $2\cdot32\cdot8\cdot128\cdot4096\cdot2=536{,}870{,}912$ bytes = 512 MiB. Eight independent equal sequences require about 4 GiB before overhead. Weight-only INT4 reduces model weight storage but does not automatically change KV cache precision. Account separately for the cache, runtime buffers, quantization metadata and allocator overhead.

### How is PagedAttention different from FlashAttention and prefix caching?

PagedAttention organizes the KV cache into logical blocks mapped to physical blocks, which allows flexible allocation and compatible prefix sharing. Its final block can still be partly unused. FlashAttention is an IO-aware attention algorithm that tiles attention computation and avoids writing the complete score matrix to high-bandwidth memory; exact dense attention still has quadratic arithmetic in sequence length. Prefix caching reuses previously computed cache blocks for compatible repeated token prefixes. These techniques address different costs and can coexist. Prefix reuse requires matching relevant token IDs, model/adapter state and cache semantics; it must respect tenant isolation.

### How would you debug high p95 time to first token?

Instrument request arrival, queue entry, scheduling, tokenization, prefill start/end and first output emission. Break down p95 by prompt length, arrival rate, tenant and cache hit. If most time is queueing, test admission control, capacity, batching and traffic shaping. If prefill dominates, inspect prompt length, cache reuse, kernel support and chunking. Compare at the same request distribution and quality. Increasing concurrency may raise throughput while worsening queueing, so select a point that satisfies both throughput and latency SLOs.

### How do you validate a quantized model and a serving benchmark?

Evaluate the exact served artifact on the same held-out quality and safety suite as the higher-precision baseline, then benchmark it on the target accelerator. Report model and engine versions, quantization format, context and output lengths, request arrival pattern, concurrency, cache settings, p50/p95/p99 TTFT and inter-token latency, throughput, errors and memory. Warm up before measurement. A 4-bit checkpoint may be smaller but slower if the hardware or kernel requires expensive conversions; do not infer speed from bit width alone. Use the current GuideLLM and lm-eval documentation for supported commands and metric definitions.


### How would you use LLM Compressor, vLLM, GuideLLM and lm-eval in one experiment?

LLM Compressor produces a compressed model artifact. Choose a weight or activation scheme supported by the intended accelerator and serving kernels. If the method needs calibration, use representative prompts outside the final test set. Save the model, tokenizer, compression recipe and versions. Load the artifact in vLLM and confirm the serving path uses the intended backend and precision.

Run lm-eval for comparable model capabilities and add a task-specific test for instruction following, factuality or structured output. Then send realistic traffic to the serving endpoint using GuideLLM. Sweep offered request rates with the same workload for the original and compressed checkpoints. Record lengths, concurrency, cache settings and success metrics. Publish the quality and latency results together because a faster artifact can still fail the task.

| Illustrative result at the same offered rate | BF16 weights | Compressed weights |
|---|---:|---:|
| Held-out task accuracy | 85% | 84% |
| p95 TTFT | 480 ms | 390 ms |
| Successful requests per second within every SLO | 28 | 34 |

If the requirement is at least 84% accuracy and p95 TTFT below 450 ms, only the compressed candidate passes these illustrative point estimates. Before promotion, check uncertainty on the quality difference and mandatory regression slices. Goodput counts requests meeting the stated service criteria per unit time. Throughput can include completed requests that exceeded those targets.

## Sources
[DeepLearning.AI course announcement](https://community.deeplearning.ai/t/new-course-enroll-in-fast-efficient-llm-inference-with-vllm/892601)
[ vLLM documentation](https://docs.vllm.ai/) · [PagedAttention paper](https://arxiv.org/abs/2309.06180) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [Speculative decoding](https://arxiv.org/abs/2211.17192) · [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978)
