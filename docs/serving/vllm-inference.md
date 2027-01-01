# vLLM and efficient inference — Q1501–1625

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. Serving request lifecycle

### Q1501. What is Serving request lifecycle, and why does it matter?

**Fundamental.** A request progresses through admission, tokenization, prefill, iterative decoding, detokenization and streaming. Each stage has distinct latency and resource costs.

Prefill computes representations for prompt tokens and initializes each layer's key/value cache. Decode repeatedly samples a next token while reusing cached keys and values. The first-token latency includes queueing and prefill; time between later tokens is influenced by decode scheduling and execution. Capacity planning must account for both prompt and generated lengths and concurrent requests.

### Q1502. How does Serving request lifecycle work in practice?

**Mechanism.** The scheduler selects active sequences, builds a ragged batch and invokes model execution; completed sequences release their blocks.

Continuous batching allows new work to join as other sequences finish, avoiding the idle time of a fixed batch waiting for its longest response. Paged KV allocation maps logical blocks to physical blocks and reduces contiguous-allocation waste, but partially filled blocks and metadata still consume memory. Throughput depends on traffic, scheduling and hardware; batching more aggressively may increase queueing and p95 latency.

### Q1503. Where should you instrument a 3-second first-token delay?

**Scenario / numerical.** Record arrival, queue entry, prefill start/end and first emitted token separately; otherwise network and model work are confounded.

For instance, an illustrative 3 seconds could contain 1.8 s queueing, 0.9 s prefill and 0.3 s tokenization/network/other overhead. In that case a prefill kernel improvement cannot eliminate the queueing component. Compare p50 and p95 at realistic arrival rates, inspect prompt length and prefix-cache hit distributions, then test admission and batching changes against both throughput and latency targets.

### Q1504. Why can GPU speed improve but user latency remain unchanged?

A serving request passes through queueing, tokenization, prefill, decoding and output transmission. Speeding up a GPU kernel only helps the time spent in that kernel. If most of a three-second first-token delay is queueing, cutting prefill by 100 milliseconds will not fix the main bottleneck. Trace each stage at the same traffic level and compare the p50 and p95 delays. Check streaming and client-side timing before attributing the whole delay to model computation.

### Q1505. How do you design overload behavior?

Set admission limits that account for input length, maximum output length and available KV cache. Reject excess requests promptly or route to a suitable overflow deployment once queueing would violate the latency target. For example, a system can have a small queue for interactive traffic and a separate queue for long offline jobs. Load test bursts and mixed lengths, recording first-token delay, rejections, throughput and fairness across workloads.

## 02. Prefill compute intensity

### Q1506. What is Prefill compute intensity, and why does it matter?

**Fundamental.** Prefill computes prompt representations and writes the KV cache. Large token batches enable efficient matrix multiplication but long-context attention can dominate.

### Q1507. How does Prefill compute intensity work in practice?

**Mechanism.** With prompt length $L$ and fixed head dimension $d$, dense attention computes pairwise scores in $O(L^2d)$ arithmetic per head. FlashAttention reduces memory traffic while retaining dense arithmetic.

### Q1508. What happens when prompt length doubles from 2k to 4k?

For dense attention, each prompt token interacts with many other prompt tokens. Doubling prompt length from roughly 2,000 to 4,000 therefore makes the attention score computation roughly four times larger. The per-token projections and the amount of KV cache stored scale roughly with the number of tokens, so those components about double. Real latency depends on their relative contribution plus memory, batching and kernels. Measure separately rather than predicting exactly four times the end-to-end latency.

### Q1509. Why does increasing prefill batch size eventually hurt latency?

Large prefill batches can improve accelerator throughput, but they can also fill the scheduler's token budget for longer intervals. That delays new requests and can interrupt progress of active decoding. Watch first-token delay and time between generated tokens together while varying the prefill budget under mixed prompt lengths. Consider smaller prefill chunks if long prompts monopolize work. Choose settings based on the number of requests meeting latency targets, not only peak tokens per second.

### Q1510. How would you isolate prefill throughput?

**Advanced design.** Use fixed input lengths, generate one token, warm the runtime, and report processed prompt tokens per second with synchronized timing.

## 03. Decode memory bottleneck

### Q1511. What is Decode memory bottleneck, and why does it matter?

**Fundamental.** Autoregressive decoding usually handles one new token per sequence per step. At small batch sizes, repeatedly reading weights and KV can dominate compute.

### Q1512. How does Decode memory bottleneck work in practice?

**Mechanism.** Batching amortizes weight reads; longer contexts increase the attention cache traffic. The actual bottleneck depends on GPU bandwidth and arithmetic intensity.

### Q1513. What changes if batch size rises from 1 to 32?

**Scenario / numerical.** Weight traffic is shared across more output tokens, potentially increasing throughput, but larger active cache and per-step latency may offset benefit.

### Q1514. Why is GPU utilization high while tokens per second are low?

**Debugging / analysis.** Utilization alone does not distinguish memory stalls, communication or inefficient kernels; profile bandwidth and achieved FLOPs.

A high utilization counter may indicate the accelerator is busy stalling on memory or executing inefficient kernels. Inspect achieved memory bandwidth, kernel shapes, communication, tokens per iteration and padding. Compare short and long contexts and vary concurrency to isolate the dominant resource.

### Q1515. How do you optimize decode for an edge NPU?

**Advanced design.** Measure supported kernels and offload boundaries, reduce weight traffic with validated quantization, fuse operations and control context length.

## 04. KV capacity calculation for serving

### Q1516. What is KV capacity calculation for serving, and why does it matter?

**Fundamental.** KV cache memory is proportional to sequence tokens, layer count, KV heads, head dimension and element bytes; both keys and values are retained.

### Q1517. How does KV capacity calculation for serving work in practice?

**Mechanism.** The theoretical cache cost per token is $2LH_{\mathrm{KV}}d_hb$ bytes for $L$ layers, $H_{\mathrm{KV}}$ KV heads, head dimension $d_h$ and $b$ bytes per scalar. Multiply by active cached tokens and account for allocator overhead.

### Q1518. How much BF16 KV memory is needed for 32 layers, 8 KV heads, 128 dimensions and 4096 tokens?

**Scenario / numerical.** Per token = 131072 bytes; total = 536870912 bytes, exactly 512 MiB for one sequence, excluding overhead.

Each cached token needs $2\cdot32\cdot8\cdot128$ scalar entries for keys and values. At two bytes each, 4,096 tokens occupy 536,870,912 bytes, or 512 MiB. Sum prompt and generated tokens across independent sequences and reserve room for allocator overhead.

### Q1519. Why does a 4-bit weight model still exhaust cache?

**Debugging / analysis.** Weight precision and cache precision are independent; long prompts and concurrency can dominate remaining memory.

### Q1520. How do you estimate safe concurrent sequences?

**Advanced design.** Reserve weights, activations, workspaces and margin, divide remaining KV memory by realistic token-length distribution, then load-test.

A 6 GiB cache budget and 512 MiB per full sequence imply space for 12 sequences before overhead. Round to the engine's allocation granularity, model the prompt-plus-output length distribution, and stress-test KV pressure, preemption and latency at realistic request arrival rates.

## 05. Paged KV block allocation

### Q1521. What is Paged KV block allocation, and why does it matter?

**Fundamental.** Paged allocation stores logical token blocks in noncontiguous physical blocks, reducing external fragmentation and avoiding large contiguous reservations.

### Q1522. How does Paged KV block allocation work in practice?

**Mechanism.** A block table maps each sequence's logical block index to physical cache slots; attention kernels follow the table directly.

### Q1523. How many logical blocks for 65 tokens with block size 16?

**Scenario / numerical.** Ceiling(65/16)=5 blocks, with 15 unused slots in the final block.

Use $\lceil65/16\rceil=5$. Four blocks hold 64 tokens and the fifth uses one slot, leaving 15 unused slots. The blocks can live at noncontiguous physical locations because the scheduler and kernel use a block table.

### Q1524. Why does paged caching not eliminate all wasted memory?

**Debugging / analysis.** Partly filled tail blocks, reserved pages, metadata and allocation policy still incur overhead.

Block paging avoids the need to reserve a maximum-sized contiguous buffer for each request. The last allocated block can still contain unused token slots, and tables and allocator state add overhead. Smaller blocks reduce tail waste but can increase lookup overhead. Benchmark supported block sizes at the same workload.

### Q1525. How do you select block size?

**Advanced design.** Trade tail waste against metadata, kernel efficiency and reuse granularity; benchmark actual length distributions.

## 06. Prefix cache identity

### Q1526. What is Prefix cache identity, and why does it matter?

**Fundamental.** Prefix caching reuses KV computed for identical effective token prefixes under compatible model execution settings.

### Q1527. How does Prefix cache identity work in practice?

**Mechanism.** A content-addressed block chain can include prior prefix identity, tokens and relevant model or adapter identity; only compatible blocks may be shared.

### Q1528. Two users send the same string but different LoRA adapters. Can their cache be shared?

**Scenario / numerical.** Not unless the runtime proves identical relevant KV computation; adapter-dependent states ordinarily require distinct namespaces.

### Q1529. Why is a visually identical prompt missing cache hits?

**Debugging / analysis.** Whitespace, template, tokenizer ids, adapter, multimodal inputs or cache namespace might differ; inspect exact token sequences.

Compare actual token IDs after applying the chat template. Extra whitespace, system instructions or special tokens can break prefix identity even when displayed text looks alike. If IDs match, inspect adapter/model revision, cache eviction, block eligibility and the cache namespace.

### Q1530. How do you prevent cross-tenant prefix leakage?

**Advanced design.** Partition or salt cache identity for trust boundaries and validate timing side-channel risk; do not rely on textual equality alone.

## 07. Cache block sharing and copy-on-write

### Q1531. What is Cache block sharing and copy-on-write, and why does it matter?

**Fundamental.** Shared prefix blocks can be referenced by several sequences until a write would modify shared contents.

### Q1532. How does Cache block sharing and copy-on-write work in practice?

**Mechanism.** Reference counts prevent reclamation; a partially filled shared block may be copied before divergent appends, preserving branch isolation.

### Q1533. Three beams share a prefix and one appends to a shared partial block. What happens?

**Scenario / numerical.** Allocate a private writable copy for that beam when required by the implementation; the other beams keep the original.

### Q1534. Why can a beam-heavy workload increase cache sharply?

**Debugging / analysis.** Divergence reduces sharing and each live candidate consumes additional blocks; measure unique blocks, not only requests.

### Q1535. How do you test copy-on-write correctness?

**Advanced design.** Branch identical prefixes with different suffixes, compare logits against independent execution, and stress reference-count release paths.

## 08. KV eviction and reuse policy

### Q1536. What is KV eviction and reuse policy, and why does it matter?

**Fundamental.** Cache eviction releases reusable but unreferenced blocks when memory is needed; active request blocks must remain safe.

### Q1537. How does KV eviction and reuse policy work in practice?

**Mechanism.** A policy can prioritize recent or frequently used prefixes, accounting for their reuse benefit and resident footprint.

### Q1538. Which would you retain, a 10k prefix used once or a 1k prefix used 100 times?

**Scenario / numerical.** Estimate expected avoided prefill work per byte; the hot short prefix often wins, but verify actual arrival and length costs.

### Q1539. Why does cache hit rate improve while throughput drops?

**Debugging / analysis.** Hit count may hide long cold misses, eviction overhead or reduced capacity for active requests; track saved prompt tokens and goodput.

### Q1540. How do you handle stale cache on model update?

**Advanced design.** Version namespaces by exact weights, adapter and execution compatibility; drain or invalidate old entries before reuse.

## 09. Continuous batching scheduler

### Q1541. What is Continuous batching scheduler, and why does it matter?

**Fundamental.** Continuous batching admits and removes sequences at iteration granularity instead of waiting for every sequence in a static batch to finish.

### Q1542. How does Continuous batching scheduler work in practice?

**Mechanism.** At each step the scheduler builds a batch from runnable requests under token and memory limits, allowing short jobs to exit independently.

### Q1543. What happens if one generation finishes at 10 tokens and another at 100?

**Scenario / numerical.** The first can release capacity when it finishes, and a waiting request can consume that capacity without waiting for the longer job.

### Q1544. Why might continuous batching increase p99 for some requests?

**Debugging / analysis.** Aggressive admission raises competition and per-step time; fairness and SLO-aware budgets matter.

### Q1545. How do you compare static and continuous batching fairly?

**Advanced design.** Replay the same arrivals, prompt/output lengths, hardware, decoding options and SLOs and report goodput and latency distributions.

## 10. Scheduler token budgeting

### Q1546. What is Scheduler token budgeting, and why does it matter?

**Fundamental.** A token budget limits total prompt and decode work admitted in a scheduling iteration, not simply the number of requests.

### Q1547. How does Scheduler token budgeting work in practice?

**Mechanism.** Decode tokens and prefill chunks share a finite capacity; scheduler policies may prioritize decode to protect inter-token latency.

### Q1548. Can 100 requests with one token each be cheaper than one 100k prompt?

**Scenario / numerical.** Yes: prompt attention and cache demands depend on context lengths and work type, so request count alone is misleading.

### Q1549. Why does an extremely small token budget underutilize hardware?

**Debugging / analysis.** Too few concurrent tokens produce small GEMMs and idle bandwidth; check load and memory constraints.

### Q1550. How do you tune a token budget?

**Advanced design.** Sweep budgets on representative traffic, measure TTFT, TPOT, goodput and cache pressure, select a Pareto-efficient operating point.

## 11. Chunked prefill scheduling

### Q1551. What is Chunked prefill scheduling, and why does it matter?

**Fundamental.** Chunked prefill divides a long prompt into bounded execution chunks to coexist with decoding.

### Q1552. How does Chunked prefill scheduling work in practice?

**Mechanism.** Each prompt chunk extends the cached prefix; subsequent chunks attend to earlier context using a proper causal mask.

### Q1553. How does splitting a 16k prompt into 2k chunks influence decode latency?

**Scenario / numerical.** It limits individual prefill scheduling bursts, reducing interference with active decodes, but may increase the new prompt's TTFT.

### Q1554. Why does chunking not make dense attention linear in total prompt length?

**Debugging / analysis.** Later chunks still attend to earlier keys; total causal pairs remain quadratic absent another attention approximation.

### Q1555. How do you choose chunk size for interactive and offline traffic?

**Advanced design.** Use smaller chunks for latency isolation and larger chunks for throughput when SLOs allow; measure workload-specific gains.

## 12. Request preemption and recomputation

### Q1556. What is Request preemption and recomputation, and why does it matter?

**Fundamental.** Preemption frees resources by temporarily interrupting requests; recomputation restores KV state from tokens when resumed.

### Q1557. How does Request preemption and recomputation work in practice?

**Mechanism.** Schedulers may recompute or move state using supported mechanisms; both have latency and bandwidth costs.

### Q1558. A cache is full while many long prefilled requests wait. What is the first fix?

**Scenario / numerical.** Reduce admission or max output/context budgets, then examine scheduler and cache metrics before relying on repeated preemption.

### Q1559. Why can preemption storms collapse throughput?

**Debugging / analysis.** The engine repeatedly spends compute rebuilding states rather than generating useful tokens; demand exceeds sustainable capacity.

### Q1560. How would you prevent starvation?

**Advanced design.** Use aging, per-tenant quotas, bounded retries and explicit request priorities while enforcing memory admission.

## 13. Speculative draft verification

### Q1561. What is Speculative draft verification, and why does it matter?

**Fundamental.** Speculative decoding generates candidate tokens with a cheaper draft and verifies several in one target-model pass.

### Q1562. How does Speculative draft verification work in practice?

**Mechanism.** For a token $x$ proposed by draft distribution $q$, accept with probability $\min(1,p(x)/q(x))$ under the target distribution $p$. A rejection triggers sampling from the normalized residual.

### Q1563. If p(x)=0.3 and q(x)=0.6, what is the acceptance probability?

**Scenario / numerical.** 0.5 conditional on that proposal; average acceptance depends on the whole distribution and context.

### Q1564. Why can naive acceptance of any high-probability draft token bias output?

**Debugging / analysis.** The proposal distribution differs from the target; without the correct acceptance and residual correction, the final distribution changes.

### Q1565. How do you validate exact speculative sampling?

**Advanced design.** Compare empirical generated-token distributions with target-only sampling across controlled prompts and sampling settings, allowing statistical error.

## 14. Speculative residual correction

### Q1566. What is Speculative residual correction, and why does it matter?

**Fundamental.** After a draft rejection, the replacement is drawn from normalized positive differences between target and draft probabilities.

### Q1567. How does Speculative residual correction work in practice?

**Mechanism.** Define residual mass as $r(x)=\max(p(x)-q(x),0)$. On rejection, sample from $r(x)/\sum_u r(u)$ when the total residual mass is positive.

### Q1568. For p=(0.7,0.3), q=(0.4,0.6), what does the residual sample?

**Scenario / numerical.** Positive difference is (0.3,0), so choose token 1 with probability 1 after a rejection.

### Q1569. What if p=q exactly?

**Debugging / analysis.** All proposed tokens are accepted; residual mass is zero and rejection sampling is unnecessary.

### Q1570. How should constrained decoding interact with speculation?

**Advanced design.** Apply consistent allowed-token transformations and ensure the verifier uses the intended target distribution after constraints.

## 15. Draft quality and speculation cost

### Q1571. What is Draft quality and speculation cost, and why does it matter?

**Fundamental.** Speedup depends on accepted draft tokens per verification relative to draft and target costs, not merely acceptance rate.

### Q1572. How does Draft quality and speculation cost work in practice?

**Mechanism.** A longer proposal may amortize target dispatch while increasing draft compute, discarded suffixes and temporary cache use.

### Q1573. If a draft+verify round costs 6 ms and yields 3 tokens, what is average output time?

**Scenario / numerical.** 2 ms/token excluding queueing and other overhead; compare against target-only per-token time.

### Q1574. Why can speculation slow a highly batched server?

**Debugging / analysis.** Baseline target batching may already be efficient; drafting and verification compete for compute and memory, especially with low acceptance.

### Q1575. How would you choose draft length adaptively?

**Advanced design.** Estimate recent accepted prefix lengths and latency savings, cap by resource limits, and evaluate against fixed-length baselines.

## 16. Streaming response pipeline

### Q1576. What is Streaming response pipeline, and why does it matter?

**Fundamental.** Streaming delivers incremental decoded text while generation continues, improving perceived latency but not necessarily total compute time.

### Q1577. How does Streaming response pipeline work in practice?

**Mechanism.** The generator pushes token or text deltas through detokenization and transport; output boundaries can differ from tokenizer boundaries.

### Q1578. Why can a token arrive but no character be emitted?

**Scenario / numerical.** A byte-level token may contain an incomplete UTF-8 sequence or the detokenizer may buffer a boundary.

### Q1579. How can a slow client impact server performance?

**Debugging / analysis.** Unbounded output buffers consume memory and may block workers; isolate transport backpressure and cancel disconnected requests.

### Q1580. How do you test stream correctness?

**Advanced design.** Concatenate all deltas and compare against nonstream output under deterministic decoding; test Unicode, cancellations and stop sequences.

## 17. First-token latency decomposition

### Q1581. What is First-token latency decomposition, and why does it matter?

**Fundamental.** Time to first token (TTFT) measures arrival-to-first-output latency and includes queueing plus request processing and prefill.

### Q1582. How does First-token latency decomposition work in practice?

**Mechanism.** Instrument consistent timestamps for admission, tokenizer, prefill and first network emission; client-observed and server TTFT may differ.

### Q1583. Arrival is 0 ms, scheduled 80 ms, prefill ends 240 ms, first emission 255 ms. What is TTFT?

**Scenario / numerical.** 255 ms at that observation point; queueing contributes 80 ms and prefill plus later work 175 ms.

### Q1584. Why can cached prompts still have high TTFT?

**Debugging / analysis.** They may wait in queues, acquire resources or execute uncached suffixes; inspect the timing breakdown.

### Q1585. How do you report TTFT for a benchmark?

**Advanced design.** Specify client/server observation, percentiles, prompt distributions, cache warmth, arrival process and treatment of failed requests.

## 18. Inter-token latency and TPOT

### Q1586. What is Inter-token latency and TPOT, and why does it matter?

**Fundamental.** Inter-token latency measures gaps between streamed outputs; time per output token summarizes generation after the first token.

### Q1587. How does Inter-token latency and TPOT work in practice?

**Mechanism.** A common TPOT calculation is (last-token time minus first-token time)/(output tokens minus one), undefined for single-token output.

### Q1588. First token at 100 ms, last of 11 tokens at 300 ms. What is TPOT?

**Scenario / numerical.** (300−100)/10 = 20 ms per subsequent token.

### Q1589. Why can acceptable average TPOT hide bad user experience?

**Debugging / analysis.** Large individual pauses create stream jitter even when other tokens arrive quickly; report ITL percentiles too.

### Q1590. How do you diagnose periodic ITL spikes?

**Advanced design.** Correlate with prefill batches, scheduler stalls, collectives, cache moves, runtime graph misses and host networking.

## 19. Serving throughput versus goodput

### Q1591. What is Serving throughput versus goodput, and why does it matter?

**Fundamental.** Throughput counts completed work per time; goodput counts useful completions satisfying defined quality and latency targets.

### Q1592. How does Serving throughput versus goodput work in practice?

**Mechanism.** An overloaded service might output more raw tokens while missing TTFT or TPOT SLOs, lowering customer-visible value.

### Q1593. Out of 100 requests/s, 82 meet all SLOs. What is request goodput?

**Scenario / numerical.** 82 requests/s, if every completion also meets the agreed quality conditions.

### Q1594. Why may output-token throughput favor verbose models?

**Debugging / analysis.** A model generating unnecessary tokens appears productive while solving fewer tasks; also measure successful tasks/s and cost/task.

### Q1595. What objective would you optimize for enterprise chat?

**Advanced design.** Maximize SLO-qualified, quality-qualified completions per dollar under defined fairness and reliability constraints.

## 20. Load generation and benchmark validity

### Q1596. What is Load generation and benchmark validity, and why does it matter?

**Fundamental.** A benchmark should model arrival process, input/output distributions, decoding and warmup; closed-loop and open-loop tests measure different conditions.

### Q1597. How does Load generation and benchmark validity work in practice?

**Mechanism.** Closed-loop clients wait for completions before sending more; open-loop arrivals expose queue buildup at a target offered load.

### Q1598. Why can a closed-loop benchmark hide overload?

**Scenario / numerical.** As latency rises, clients issue requests less frequently, reducing offered load automatically.

### Q1599. Why are random uniform prompts not enough?

**Debugging / analysis.** They omit prefix locality, real token lengths, burstiness and application-specific constrained output behavior.

### Q1600. How do you build a reproducible inference workload?

**Advanced design.** Freeze sanitized tokenized traces or generators, seed sampling, document hardware/runtime and report confidence intervals over repeated runs.

## 21. Tail latency under load

### Q1601. What is Tail latency under load, and why does it matter?

**Fundamental.** High percentile latency captures slow requests often concealed by means; queueing grows sharply near saturation.

### Q1602. How does Tail latency under load work in practice?

**Mechanism.** In the simplified single-server M/M/1 model, mean time in the system is $1/(\mu-\lambda)$ for arrival rate $\lambda<\mu$, where $\mu$ is service rate. This illustrates why delay rises near capacity.

### Q1603. If μ=100/s and λ=90/s, what is model mean response time?

**Scenario / numerical.** 1/(100−90)=0.1 seconds under M/M/1 assumptions, not a direct prediction for dynamic GPU batches.

### Q1604. Why might p99 worsen at unchanged mean throughput?

**Debugging / analysis.** Burstiness, long prompts, cache churn or uneven replicas can concentrate delays in a small subset.

### Q1605. How do you reduce tail latency safely?

**Advanced design.** Admission limits, workload separation, adaptive batching and capacity headroom; compare per-class latency rather than global averages alone.

## 22. Serving SLO admission control

### Q1606. What is Serving SLO admission control, and why does it matter?

**Fundamental.** An SLO assigns measurable latency, success and availability targets; admission control rejects or defers work predicted to violate capacity.

### Q1607. How does Serving SLO admission control work in practice?

**Mechanism.** Estimate workload cost from prompt and max generation tokens, cache headroom and queue state rather than only HTTP request rate.

### Q1608. What do you do when interactive SLO is 500 ms but batch jobs fill all slots?

**Scenario / numerical.** Separate priorities or pools and enforce reservations or admission; do not let batch traffic monopolize decode capacity.

### Q1609. Why is unconstrained max_tokens dangerous?

**Debugging / analysis.** A few huge output reservations or long generations can consume cache and delay other users; cap by policy and budget.

### Q1610. How do you design tenant fairness?

**Advanced design.** Allocate token-based quotas and priority classes, monitor per-tenant SLO attainment and define retry/backoff behavior.

## 23. Replica routing and affinity

### Q1611. What is Replica routing and affinity, and why does it matter?

**Fundamental.** Routing chooses a serving replica with available resources; prefix affinity may reduce prefill cost but must balance queue load.

### Q1612. How does Replica routing and affinity work in practice?

**Mechanism.** A router can estimate queue delay, cache locality, model/adaptor availability and capacity; avoid hard affinity that overloads a single replica.

### Q1613. Replica A has a cached prefix but a long queue; B has no prefix and is idle. Which wins?

**Scenario / numerical.** Estimate queue delay plus uncached prefill and generation time, choose the shorter predicted SLO-compliant route.

### Q1614. Why can round-robin be poor for heterogeneous requests?

**Debugging / analysis.** Equal request counts do not imply equal token work, cache footprint or model availability.

### Q1615. How do you roll out a new replica version?

**Advanced design.** Use versioned routing, readiness checks and gradual traffic shifts; retain rollback and prevent incompatible cache reuse.

## 24. Graph capture and kernel fusion

### Q1616. What is Graph capture and kernel fusion, and why does it matter?

**Fundamental.** GPU graph capture reduces repeated launch overhead for stable execution patterns; fusion avoids intermediate memory writes and dispatches.

### Q1617. How does Graph capture and kernel fusion work in practice?

**Mechanism.** Dynamic shapes may use padded shape buckets or fallbacks; graph memory and compilation time are additional costs.

### Q1618. Why might graph capture help single-token decode more than huge prefills?

**Scenario / numerical.** Decode may be dominated by many small launches, while large prefill GEMMs already spend more time in kernels.

### Q1619. Why does adding many graph buckets consume memory?

**Debugging / analysis.** Each capture can retain buffers and workspace; profile graph-pool and activation allocations.

### Q1620. How do you validate fused kernels?

**Advanced design.** Compare against a high-precision reference across shapes, masks, edge lengths and dtypes, then benchmark warmed and cold paths.

## 25. Disaggregated prefill and decode

### Q1621. What is Disaggregated prefill and decode, and why does it matter?

**Fundamental.** Prefill/decode disaggregation places the stages on different resources to optimize distinct compute and memory regimes.

### Q1622. How does Disaggregated prefill and decode work in practice?

**Mechanism.** The prefill worker produces KV states; transfer to decode workers incurs bandwidth, serialization and routing costs.

### Q1623. When is moving 2 GiB KV over 25 GB/s a concern?

**Scenario / numerical.** The ideal transfer alone is about 86 ms (2 GiB/25 decimal GB/s), before protocol and queue overhead.

### Q1624. Why might disaggregation lose for short prompts?

**Debugging / analysis.** Transfer and extra orchestration may exceed saved scheduling interference or hardware specialization gains.

### Q1625. How do you evaluate disaggregation?

**Advanced design.** Compare total TTFT, TPOT, goodput and infrastructure cost including interconnect saturation, failure recovery and cache reuse.

## Deep-dive laboratory: memory sizing and serving diagnosis

In a standard full-attention cache, each active token uses $2LH_{\mathrm{KV}}d_hb$ bytes. For $L=32$, $H_{\mathrm{KV}}=8$, $d_h=128$ and BF16 cache values ($b=2$), that is $131{,}072\,\mathrm{bytes}=128\,\mathrm{KiB}$. An $8\,\mathrm{GiB}$ budget fits $65{,}536$ tokens before overhead, equivalent to $16$ sequences of $4096$ cached tokens under these assumptions.

```mermaid
flowchart TD
 A["Incoming requests"] --> B["Admission and scheduling"]
 B --> C["Prefill or decode batch"]
 C --> D["GPU model execution"]
 D --> E["Token sampler"]
 E --> B
 C <--> F["Paged KV blocks"]
 E --> G["Stream to clients"]
```

```python
import math
def kv_bytes(tokens,layers,kv_heads,head_dim,bytes_per_value):
    return 2*tokens*layers*kv_heads*head_dim*bytes_per_value
assert kv_bytes(4096,32,8,128,2)==512*1024**2
assert (8*1024**3)//kv_bytes(4096,32,8,128,2)==16
assert math.ceil(65/16)==5
```

**Benchmark plan:** pin exact model and runtime, run realistic arrivals with prompt and output lengths, record cache reuse, TTFT and TPOT percentiles, errors, preemptions, peak memory and useful tokens/s. Separate cold/warm measurements and evaluate quality with the same sampling constraints. vLLM's scheduling and flags evolve; consult the exact installed version's documentation, rather than memorize flags that may change.

