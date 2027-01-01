# Advanced Transformer internals — Q51–100
★ = high priority. Model-specific configurations must be checked.

## Q51. ★ Why positional information?
Unmasked self-attention without positions is permutation equivariant. Causal masking adds order constraints but explicit positions represent relative distances and order. RoPE, ALiBi, absolute positions and relative biases differ in where and how they operate.

Consider two sequences that contain the same words in different orders, such as “dog chased cat” and “cat chased dog.” In unrestricted attention without position information, permuting the rows of the input permutes the rows of $Q,K,V$, and the output follows the same permutation. Causal masking changes which keys each position can see, so a causal stack does carry ordering signals. Explicit position mechanisms give the attention calculation a direct way to distinguish adjacent evidence from evidence hundreds of tokens away.

## Q52. Sinusoidal encoding?
$PE(p,2i)=\sin(p/10000^{2i/d})$; odd dimensions use cosine. Many frequencies encode varied positional resolutions. Angle addition represents shifts as rotations. Computable new positions do not guarantee generalization beyond training.

At position zero each sine channel starts at 0 and its matching cosine channel at 1. For a fixed frequency, moving one position rotates the two-dimensional pair by a constant angle. Multiple frequencies represent shifts at different scales. In the original Transformer these vectors are added to token embeddings. Computing the formula at position 100,000 is easy, but the learned network may have seen very different attention patterns during training.

## Q53. Learned absolute embeddings?
$h_i=E_{token}[x_i]+E_{position}[i]$. A 4096×4096 position table adds 16.78M parameters. Extension requires adaptation or interpolation; contrast with RoPE rotation inside attention.

Position 17 uses the same learned position vector regardless of which token occupies it. The token and position contributions are mixed by the first layer's projections. A checkpoint with 4,096 learned entries does not have a trained entry at index 4,096. Extending the table can involve initializing new rows or interpolating old ones and then adapting on longer sequences. Both approaches need short- and long-context regression checks.

## Q54. ★ RoPE?
Rotate Q/K dimension pairs by position times frequency: $R_\phi=\begin{bmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{bmatrix}$. Example (1,0) at 45° → (.707,.707); norm preserved. Pairs rotate at different frequencies.

RoPE is applied to query and key components inside attention, rather than adding a positional vector to the input embedding. If position $m$ rotates a query by $R_m$ and position $n$ rotates a key by $R_n$, their dot product becomes $q^TR_m^TR_nk=q^TR_{n-m}k$. Thus position enters their compatibility through a relative offset. A supported position index is not evidence that the model will reliably reason at that context length; evaluate the trained checkpoint on long-context tasks.

In each two-channel plane the angle is position multiplied by that plane's frequency. The unrotated dot product uses content alone. With rotation, identical content vectors $q=k=(1,0)$ at positions $m,n$ give a score contribution of $\cos((n-m)\theta)$. Two different planes can respond differently to the same offset. Compare the rotation layout and rotary dimension in the checkpoint config before substituting your own kernel.

## Q55. ★ Relative-position proof?
$q'_m=R_mq$, $k'_n=R_nk$. Dot product = $q^TR_m^TR_nk=q^TR_{n-m}k$, since rotation transpose equals inverse. Thus positional interaction depends on offset even though each rotation uses absolute position.

Write the rotated dot product as $(R_m q)^T(R_n k)$. Orthogonality gives $R_m^T=R_{-m}$, and rotations in the same plane add their angles. Shifting both indices by five leaves $n-m$ unchanged, so this positional term is unchanged for fixed $q,k$. Hidden states themselves still depend on context, and a change to the mask or visible tokens can change the model output.

## Q56. ★ RoPE frequency?
Pair $i$ has angular frequency $\theta_i=b^{-2i/d_{\mathrm{rot}}}$. With $d_{\mathrm{rot}}=8$ and $b=10000$, the frequencies are $1,0.1,0.01,0.001$ radians per token. Changing the base changes the frequency spectrum and may require further training.

Each plane advances by $\theta_i$ radians per token. A 1-radian channel wraps in about 6.28 positions, while a 0.001-radian channel takes about 6,283. The model can combine information across these channels to distinguish offsets. Changing the base changes most frequencies and hence the query–key scores that pretrained weights expect. Treat base and scaling as checkpoint settings and validate both ends of the context range.

## Q57. PyTorch RoPE implementation.
```python
import torch
def rope(x, positions, base=10000.):
    # x [B,H,T,D], positions [B,T]
    d=x.shape[-1]
    assert d%2==0
    f=base**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    a=positions[:,None,:,None].float()*f
    e,o=x[...,0::2].float(),x[...,1::2].float()
    return torch.stack((e*a.cos()-o*a.sin(),e*a.sin()+o*a.cos()),-1).flatten(-2).to(x.dtype)
x=torch.randn(2,4,16,64)
y=rope(x,torch.arange(16).expand(2,-1))
assert torch.allclose(x.norm(dim=-1),y.norm(dim=-1),atol=1e-5)
```
Illustrative interleaved convention: real models may use split-half, partial rotary dimensions and cache position offsets.

The broadcast angle tensor has shape `[B,1,T,D/2]`, so all heads share frequencies while each sequence uses its own position indices. The implementation performs trigonometric work in FP32 and restores the input dtype at the end. Besides the norm check, compare position zero with the input, check a hand-computed 90-degree pair, and test one-token decode at a nonzero cache offset. A layout mismatch can preserve norms while still giving wrong logits.

## Q58. ★ Why rotate Q/K, not V?
QK determines attention compatibility, so rotation encodes position in weight calculation. V carries content for aggregation; standard RoPE needs no rotation there.

The weights come from query–key comparisons. Once those weights are computed, the value vectors supply the content to combine. Rotating values at different positions would change the content directions fed to the weighted sum and would define a different layer. Standard RoPE stores or computes the keys in the form expected by its attention kernel and keeps values in their usual representation.

## Q59. ★ ALiBi?
For causal head h, add $-m_h(i-j)$ to attention scores for j≤i. With slope .5 and distance 10 the bias is -5. No learned absolute table. Recency bias can limit distant evidence, despite useful extrapolation.

If two keys have identical dot-product scores but one is ten tokens farther away, a slope of 0.5 multiplies its unnormalized softmax weight relative to the nearer key by $e^{-5}$, about 0.00674. The causal mask still excludes future keys. Different slopes give heads different recency preferences, so test examples where a distant passage contains the only correct evidence.

## Q60. ★ RoPE vs ALiBi vs absolute?
RoPE rotates Q/K; ALiBi adds head-specific distance penalties to logits; learned absolute adds vectors to input. The first two need no standard learned position table. Preserve pretrained positional mechanism unless deliberately adapting and evaluating.

The change happens in three different places. An absolute position table modifies the input representation, RoPE modifies query and key vectors, and ALiBi modifies scalar attention scores after they are formed. This matters for weight compatibility and cached decoding. Comparing trained models on long-context tasks is more informative than replacing a pretrained mechanism with another at inference time.

## Q61. ★ Maximum vs effective context?
Maximum supported token window depends on training, architecture, cache and runtime. Effective context is length over which tasks work reliably. Evaluate different evidence positions and multi-hop reasoning, not only acceptance of large inputs.

A server can accept a 64K prompt while the model misses evidence buried at 24K. Measure accuracy over a grid of context lengths and evidence positions with realistic distractors, including tasks that require combining two separated passages. Also reserve tokens for the answer, since an engine's length limit frequently applies to prompt plus generation. Report quality and serving cost separately.

## Q62. ★ Position interpolation?
To extend 4096 to 16384, set scale s=4; use p'=p/4 for rotations. All 16K tokens still processed, positions compressed; reduced resolution may require finetuning.

```mermaid
flowchart LR
 A["16K positional indices"] -->|"divide by 4"| B["4K positional range"]
 B --> C["16K tokens still computed"]
```

If the new and old context lengths differ by a factor of four, the new position 12,000 is passed to RoPE as 3,000. Every adjacent pair of tokens now changes phase by a quarter of the original amount. This preserves the broad phase range at the price of less separation between close positions. The tokens and attention pairs are still present, so budget memory and computation for the actual 16K sequence.

## Q63. NTK-aware scaling, YaRN and LongRoPE?
NTK-aware methods adjust frequency base; dynamic variants scale with length. YaRN uses frequency-dependent interpolation plus attention scaling; LongRoPE nonuniform scaling and progressive adaptation. Exact settings checkpoint-specific.

A single interpolation factor compresses all phase increments equally. Frequency-dependent schemes preserve some local positional distinctions while stretching other bands to cover longer offsets. The effective frequencies, attention scaling and supported lengths depend on the method and checkpoint. In an interview, explain the problem and compare a baseline, a scaling-only run and a run adapted on long data with identical evaluation inputs.

## Q64. ★ Lost-in-the-middle?
Some models retrieve beginning/end information better than middle evidence. Test a length × position grid with distractors. Improve retrieval selection, reranking, position-diverse data and long-context training; empirical tendency, not guarantee.

Construct prompts with the same answer and distractors and move the gold passage from the beginning to the middle and end. Repeat across lengths and place multiple passages when the task requires combining evidence. This isolates position sensitivity more cleanly than comparing different documents. If moving decisive evidence earlier fixes the error, test reranking and context selection before paying for training.

## Q65. ★ Extend 8K to 128K.
Baseline, choose scaling, curate varied long sequences, progressively adapt, optimize kernels/checkpointing/context parallelism. Evaluate retrieval across positions, multi-hop and short-context regression. 16× length → 256× dense attention arithmetic and 16× KV storage, holding architecture fixed.

First check whether retrieval over shorter prompts meets the use case. For native length extension, choose a checkpoint-supported positional scheme and train or adapt on representative long examples. Measure correct use of distant evidence, instruction following at short context, and memory and TTFT under concurrent load. For the Q67 architecture, one 131,072-token BF16 cache would occupy 16 GiB per sequence even before weights and workspaces.

## Q66. ★ What's cached?
Each layer stores previous K/V (often K after positional transform). New Q attends to old and new K/V; past Q unnecessary.

```mermaid
flowchart LR
 A["Previous cached keys and values"] --> D["Append new key and value"]
 B["Current token projections"] -->|"Key and value"| D
 B -->|"Query"| C["Attention for the current token"]
 D --> C
```

A layer's previous keys and values are unchanged by later tokens under the causal mask. During a decode step the layer computes the new token's projections, appends the new key and value, and uses the new query against the cache. Older queries already served their own prediction steps. Cache bookkeeping must preserve sequence boundaries and position IDs across prefill, chunking and decode.

## Q67. ★ KV cache formula.
For $B$ equal-length sequences of length $T$, the cache stores $M=2BLTH_{\mathrm{KV}}d_hs$ bytes. With $L=32$, $H_{\mathrm{KV}}=8$, $d_h=128$ and BF16 ($s=2$ bytes), one cached token uses $131{,}072$ bytes, or $128\,\mathrm{KiB}$. Add the real sequence lengths for a variable-length batch. Paging, sharing and sharding affect physical allocation.

The two tensors are keys and values. With the stated configuration, one 8192-token sequence uses $8192\times128$ KiB = 1 GiB, so eight independent sequences need approximately 8 GiB. This excludes block rounding, metadata, model weights and workspaces. Grouped-query attention saves KV memory by sharing fewer KV heads across query heads; it does not eliminate the cost of storing the cached tokens.

For a batch of unequal lengths use the sum of retained cached tokens, with separate accounting if layers use different attention schemes. When sizing a GPU, start from usable device memory, subtract weights and runtime reserve, and divide the resulting cache budget by bytes per token. Then benchmark near the intended concurrency to account for cache block rounding and other implementation overheads.

## Q68. ★ Complexity with/without cache?
Without KV caching, recomputing attention for a full prefix of length $t$ costs $O(t^2d)$ per step, or $O(T^3d)$ over generation from scratch. KV caching lets only the new query attend to the cached keys and values, costing $O(td)$ per step and $O(T^2d)$ in total. These estimates describe attention arithmetic.

For a prompt of $P$ tokens and $G$ generated tokens, prefill costs roughly $O(P^2d)$. With caching, the subsequent attention work is proportional to $\sum_{j=1}^G(P+j)d$, ignoring layers and fixed head factors. Each new query still reads its visible keys and values. This explains why the cache avoids recomputing old projections while longer prompts can still slow decode.

## Q69. ★ Decode memory bandwidth?
At low batch, weights must be streamed for little compute per weight. 7B BF16=14 GB; 2 TB/s theoretical bandwidth gives 7ms idealized weight-read time, ~143 steps/s ignoring all other work. Higher batch improves reuse.

The 7 ms estimate assumes that 14 GB of weights are streamed once and the GPU sustains its advertised 2 TB/s bandwidth. KV reads, launches and other computation reduce real throughput. With a batch of eight, weights can serve eight sequences in a model step, so aggregate tokens per second can rise while an individual request still sees one token per ordinary step. Profile memory traffic in both short- and long-context cases.

## Q70. Arithmetic intensity/roofline?
Arithmetic intensity $I$ is FLOPs per byte. The roofline bound is $P_{\mathrm{max}}=\min(P_{\mathrm{peak}},\mathrm{BW}\cdot I)$. At $300\,\mathrm{TFLOP/s}$ and $2\,\mathrm{TB/s}$, the ridge point is $150$ FLOPs per byte. At $I=30$, the bandwidth ceiling is $60\,\mathrm{TFLOP/s}$.

The point where bandwidth and compute bounds meet is peak FLOPs per second divided by peak bytes per second. Below this arithmetic intensity, reducing bytes moved can raise the ceiling. Above it, improving compute utilization is more promising. Apply the estimate per representative kernel and check measured utilization, since low occupancy or launch overhead can keep a kernel far below either theoretical ceiling.

## Q71. ★ FlashAttention?
IO-aware exact attention tiles Q/K/V, uses on-chip memory and online softmax, avoiding full score matrices in HBM. Reduces intermediate memory and traffic; floating-point order may differ.

```mermaid
flowchart LR
 A["QKV tiles"] --> B["Tile scores"]
 B --> C["Running max and normalizer"]
 C --> D["Weighted value sum"]
 D --> E["Output"]
```

For each query tile, a fused kernel reads key/value tiles into on-chip memory and updates the running softmax maximum, denominator and weighted values. Rescaling earlier contributions when a new maximum arrives gives the same mathematical softmax as processing the entire row. Comparing outputs against a reference implementation with tolerance is appropriate because floating-point addition is order dependent.

## Q72. ★ Does FlashAttention make attention linear?
Dense attention retains $O(T^2d)$ arithmetic while auxiliary score memory can scale approximately linearly with $T$. Sparse and sliding-window attention evaluate fewer pairs. Linear attention changes the formulation.

Doubling the full sequence length still requires about four times the pairwise dot-product work for dense attention. The savings come from avoiding storage and repeated high-bandwidth-memory traffic for the full score and probability matrices. A causal sliding window of fixed width changes the number of pairs examined. Keep arithmetic, temporary memory and wall-clock speed distinct when discussing the benefit.

## Q73. ★ Online softmax?
For new scores $x_j$, update $m'=\max(m,\max_j x_j)$ and $\ell'=e^{m-m'}\ell+\sum_j e^{x_j-m'}$. Rescale the old weighted numerator in the same way, then divide the new numerator by $\ell'$. For tiles $[1,2]$ and $[3,4]$, the final maximum is $4$ and the denominator is $e^{-3}+e^{-2}+e^{-1}+1$.

If a row has seen scores [1,2], its normalized contributions are represented relative to max 2. When max 4 arrives, multiply the old denominator and weighted numerator by $e^{2-4}$, then add the new contributions relative to 4. This gives a single consistent scale for the final division. A fully masked row requires an explicit convention rather than computing an invalid difference of infinities.

This scalar-value exercise shows how to obtain the same weighted output from tiles and from a single stable softmax. In attention each value is a vector, so the numerator update applies to every vector component.

```python
from math import exp, isclose

scores = [1.0, 2.0, 3.0, 4.0]
values = [10.0, 20.0, 30.0, 40.0]
maximum = float("-inf")
denominator = 0.0
numerator = 0.0

for start in (0, 2):
    tile_scores = scores[start:start + 2]
    tile_values = values[start:start + 2]
    new_maximum = max(maximum, max(tile_scores))
    old_scale = exp(maximum - new_maximum)
    weights = [exp(score - new_maximum) for score in tile_scores]
    denominator = old_scale * denominator + sum(weights)
    numerator = old_scale * numerator + sum(
        weight * value for weight, value in zip(weights, tile_values)
    )
    maximum = new_maximum

full_weights = [exp(score - max(scores)) for score in scores]
reference = sum(w * v for w, v in zip(full_weights, values)) / sum(full_weights)
assert isclose(numerator / denominator, reference, rel_tol=1e-12)
```

## Q74. FlashAttention 1,2,3?
FA1 tiled exact attention; FA2 improves work partitioning and parallelism; FA3 exploits supported hardware asynchronous execution and low precision, particularly Hopper. Kernel availability/performance depend on accelerator, dtype and shapes.

All three versions aim to compute dense attention efficiently. The second improves parallel work partitioning and cuts unnecessary operations. The third uses features of suitable accelerators to overlap computation and data movement, with low-precision paths in supported settings. Compare exact hardware, shape, dtype, mask and software version before explaining a measured speedup.

## Q75. ★ Sliding window attention?
Each token attends to nearest W permitted positions: O(TWd). Fixed W gives linear arithmetic in T. Cache may be bounded for local layers. Global/hybrid layers can preserve distant context.

For a left-to-right window of 512 tokens, position 2,000 can attend directly only to its permitted local window. Stacking layers can propagate information farther, and hybrid architectures can include layers with global access. A strictly local layer may retain a bounded cache at decode if the implementation supports eviction. Benchmark tasks requiring distant exact copies before relying on local attention.

## Q76. Sparse, block-sparse, linear attention?
Sparse selects positions, block-sparse selects structured blocks, sliding is local sparsity. Linear attention uses alternative kernel/factorization, unlike exact dense FlashAttention.

Block sparsity groups selected query/key pairs into tiles, which can be more hardware-friendly than scattered individual indices. A fixed window is one selection pattern. Linear attention commonly changes the attention form to permit an associative computation or recurrent state. For each approach ask what information is available to a query, which arithmetic is removed, and which kernels are supported.

## Q77. ★ FlashAttention vs PagedAttention?
FlashAttention optimizes attention IO. PagedAttention manages logical KV blocks mapped to noncontiguous physical blocks (A:[4,0,7], B:[3,5]). They complement each other; paging reduces memory waste, not arithmetic.

A serving engine can use efficient attention math while selecting cached keys and values through paged block tables. With a hypothetical block size of 16, a 35-token sequence needs three physical blocks with 13 unused tail slots. Paging limits this per-request allocation waste and supports recycling, while FlashAttention primarily changes how attention operations move data across the memory hierarchy.

## Q78. ★ OOM at longer context?
Cache grows with token count; weights fixed. Profile cache, active lengths, temporary attention memory and concurrent requests. Reduce context/concurrency, quantize cache or weights where supported, use GQA, shard, tune kernels. Measure quality and latency after modifications.

Log the failing request's prompt length, generated length, concurrent active tokens and memory use before and after prefill. Reproduce with one request to distinguish a single-request limit from aggregate cache pressure. If allocation growth tracks active tokens, adjust capacity or cache precision. If the spike occurs only during prefill, inspect kernel and workspace selection. Recheck quality and latency after experimenting.

## Q79. Prefix caching?
Reuse KV blocks for identical token prefixes, eliminating repeated prefill. Key by model, adapter, token IDs, position configuration and appropriate tenant isolation. Does not remove novel output generation.

If many requests begin with the same 1,024-token system prompt, the engine can reuse compatible cached prefix blocks when available. The part after the first divergent token still needs work. Benefits depend on cache eviction, block boundaries and exact tokenization. Evaluate both cold and warm traffic and compare cache-hit rates with the observed TTFT distribution.

## Q80. ★ High TTFT, fast decode?
Separate queue, tokenization, prefill, communication, cold start and networking. Check lengths, scheduler, prefix hit rate and GPU traces. Try prefix reuse, chunked prefill and prompt trimming; measure p95 TTFT and latency/goodput trade-off.

A representative trace might show 1.5 seconds queueing and 0.3 seconds prefill. That points to arrival rate, batch scheduling or capacity as the first experiment. If prefill dominates, plot TTFT against prompt length and prefix hits. Compare waiting time, time between output tokens and goodput under realistic arrivals after changing chunk sizes or admission limits.

## Q81. ★ MoE architecture?
Router selects subset of expert FFNs for each token, increasing total capacity without activating all parameters.

```mermaid
flowchart TD
 X["Token"] --> R["Router"]
 R --> E1["Expert 1"]
 R --> E3["Expert 3"]
 R -. not selected .-> E2["Expert 2"]
 R -. not selected .-> E4["Expert 4"]
 E1 --> S["Weighted sum"]
 E3 --> S
```

A sparse mixture-of-experts Transformer commonly replaces a dense feed-forward sublayer with a router and multiple feed-forward experts. The router chooses one or more experts per token, then the outputs are combined. Attention and other layers can remain shared. More available experts raise total capacity, while routing, expert load balance and device transfers affect the real cost of using that capacity.

## Q82. ★ MoE routing math?
For token representation $x$, compute router logits $z=W_r x$ and probabilities $p=\operatorname{softmax}(z)$. Select $S=\operatorname{TopK}(p,k)$ and combine the outputs as $y=\sum_{i\in S}g_i E_i(x)$. Some implementations renormalize the selected weights $g_i$. Track routing statistics and the balancing objective.

If router probabilities are [0.6,0.3,0.1] and top-2 routing renormalizes the chosen weights, the first two expert outputs receive weights $2/3$ and $1/3$. Other designs may keep the original selected probabilities. Validate which implementation runs, because renormalization, capacity enforcement and dropped assignments change the output and gradient behavior.

## Q83. ★ Active vs total parameters?
2B shared + eight 6B experts = 50B total. Top-2 active ≈14B. Total storage persistent; active compute lower. Communication means latency isn't same as dense 14B.

The shared 2B parameters are used for each token and top-2 selects 12B expert parameters in this simplified model. Tokens in a batch can choose different experts, so the batch may touch many or all 50B parameters. Plan storage for the total model and estimate computation from active experts, then measure communication and skew before predicting latency.

## Q84. ★ Load balancing?
Prevent router collapse/uneven utilization. Top-1 auxiliary example $N\sum_i f_iP_i$ where f_i dispatch fraction, P_i mean probability. Uniform gives 1. Architectures differ; preserve useful specialization.

With four experts and balanced traffic, $f_i=P_i=0.25$ for all experts, giving $4(4 \cdot 0.25^2)=1$. A router concentrating assignments on a subset can leave other devices idle and create a straggler. Track both requested and accepted assignments, dropped tokens where applicable, and per-expert latency. Useful specialization can coexist with a healthy load distribution.

## Q85. Expert capacity?
$C=\lceil Tkc/N\rceil$. 1024 tokens, k=2, 8 experts, factor 1.25 →320 assignments/expert. Overflow may drop/reroute or use dropless execution.

Top-2 routing on 1,024 tokens produces up to 2,048 assignments. Equal routing to eight experts averages 256 each, and multiplying by 1.25 gives 320 slots per expert in this capacity scheme. An expert receiving 400 assignments has 80 beyond its capacity, even if other experts have room. Dropless implementations shift the issue toward variable work and stragglers.

## Q86. ★ Expert parallelism?

```mermaid
flowchart LR
 A["Tokens and routes"] --> B["All-to-all dispatch"]
 B --> C["GPU0 experts"]
 B --> D["GPU1 experts"]
 C --> E["All-to-all collect"]
 D --> E
 E --> F["Combine outputs"]
```
Optimize load balance, expert placement, grouped GEMM and communication overlap.

An all-to-all collective sends token activations to the devices that own the selected experts. After local computation, outputs travel back for combination using the routing weights. Top-2 routing may send the same token to two destinations. Profile dispatch, expert compute, return transfers and the slowest ranks, especially across nodes where link bandwidth can dominate.

## Q87. ★ Dense vs MoE?
Dense simpler and predictable at low batch; MoE increases capacity under active compute budget but stores total weights and introduces communication/routing. Benchmark measured quality, memory, latency and cost.

Compare candidates at fixed deployment goals such as p95 latency, accelerator memory and minimum domain accuracy. Dense models often have simpler execution profiles. An MoE can provide high total capacity at lower per-token expert compute but may use more weight memory or require faster interconnect. A controlled test with short and long prompts and realistic concurrency makes the tradeoff visible.

## Q88. ★ LoRA on MoE?
Adapt shared attention, expert FFNs or both. Freeze router first or monitor explicit router adaptation. Fused experts may need specialized integration. Track per-expert counts and adapter gradients; cold experts get fewer updates.

Shared attention adapters receive signals from all routed traffic. An expert-specific adapter updates only when its expert receives tokens, which can create uneven training coverage. Inspect actual module names and tensor layouts, confirm target matches, and log routing counts plus per-expert gradient norms. Compare shared-only and shared-plus-expert adapters under a matched parameter or compute budget.

## Q89. MLA?
Multi-head latent attention caches compressed projected KV representation plus necessary positional component. Compatible projections may be absorbed rather than reconstruct full heads. Requires matching architecture/kernel.

Multi-head latent attention stores a lower-dimensional shared representation from which head-specific key/value contributions can be obtained, alongside any positional components required by the design. GQA instead saves storage by reducing the number of distinct KV heads. Use the original model's cache specification when estimating bytes per token and verify actual allocations in the engine.

## Q90. ★ Encoder-only, decoder-only, encoder-decoder?
Encoder (BERT): bidirectional, representations/classification. Decoder (GPT/Llama): causal autoregressive generation. Encoder-decoder (T5/BART): bidirectional source + causal target, cross-attention. Choose based on task and available checkpoint.

For classification or retrieval embeddings, an encoder can use evidence from both sides of each token. A decoder generates one token at a time using only its prefix. An encoder–decoder first computes a bidirectional representation of the source, then generates an output with a causal decoder that cross-attends to it. Pick the architecture supported by the task, checkpoint and deployment stack, and compare on a common test set.

## Q91. ★ Numerical instability?
NaN/Inf, overflow/underflow, exploding gradients or undefined masking/normalization. Find first invalid operation, audit data, precision, LR, optimizer states and masks. All-ignored target batches and all-masked attention rows can be invalid.

Capture the earliest invalid tensor by replaying one saved batch and tracing activations, loss and gradients. If labels are all ignored, a mean loss can divide by zero. If valid logits are finite but gradients become nonfinite, check precision, scaling and gradient norms before the update. Use a short higher-precision replay to distinguish numeric overflow from invalid data or a mask bug.

## Q92. ★ BF16 vs FP16?
FP16 1 sign/5 exponent/10 fraction bits, max 65504. BF16 1/8/7, max ~3.39e38. FP32 1/8/23. BF16 greater range, FP16 greater significand precision. Use suitable accumulation and accelerator support.

Both formats use two bytes per number. BF16 has roughly the FP32 exponent range and coarser spacing between representable numbers, while FP16 has finer spacing near 1 and a much smaller range. For example 100,000 overflows FP16 but is representable approximately in BF16. Use higher-precision accumulators where needed and check the accelerator's supported operations.

## Q93. ★ Mixed precision?
Low-precision operations for throughput; high-precision reductions/states as needed. Autocast does not imply every parameter/state is BF16.
```python
optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
    loss=model(**batch).loss
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
optimizer.step()
```

In the example autocast selects operation-level dtypes for the forward pass. Gradients and optimizer states depend on model storage and optimizer implementation, and sensitive reductions can use FP32. Log the actual dtypes before calculating memory usage. On an FP16 path with a gradient scaler, unscale before clipping so the threshold is applied to the true gradient norm.

## Q94. ★ Loss scaling?
Scale loss S, backward yields Sg, unscale before update and clipping. Useful for FP16 underflow; dynamic scaler skips overflow updates and adjusts S. Example 1e-9 ×4096≈4.1e-6. BF16 often doesn't require it.

If the true gradient is $10^{-9}$, multiplying by 4,096 makes it about $4.096\times10^{-6}$ during the scaled calculation. The optimizer should ultimately receive the unscaled gradient. Dynamic scaling checks for nonfinite gradients and can skip a failed optimizer step, so scheduler and logging logic should follow the framework's actual update count.

## Q95. ★ Stable softmax?
Subtract max m before exponentiating. [1000,1001,1002] →[-2,-1,0]→[.09003,.24473,.66524]. Use optimized built-ins; special-case fully masked rows.

Softmax is invariant to adding a constant to all logits because the common factor cancels between numerator and denominator. For [1000,1001,1002], subtracting 1002 makes the largest exponential 1, preventing overflow. If every position is masked to minus infinity, the row has no valid probability distribution. Define how the kernel or caller handles that case.

## Q96. ★ Log-sum-exp?
$\operatorname{LSE}(z)=m+\log\sum_i e^{z_i-m}$; log-softmax=z−LSE. Prefer F.log_softmax(logits.float(),dim=-1) and DPO -F.logsigmoid(beta*margin) over logarithms of separately computed probabilities.

For logits [1,2], the log-normalizer is $2+\ln(1+e^{-1})\approx2.3133$, so the less likely token has log-probability about -1.3133. Summing such log probabilities preserves numerical range across long completions. In DPO, use stable log-sigmoid or softplus on the margin to avoid a separate probability calculation rounding to zero before the logarithm.

## Q97. Xavier, He and Transformer initialization?
Xavier initialization uses variance $2/(\mathrm{fan}_{\mathrm{in}}+\mathrm{fan}_{\mathrm{out}})$ under its usual gain convention. He initialization for ReLU uses $2/\mathrm{fan}_{\mathrm{in}}$ in the fan-in convention. Transformers may also use residual depth scaling. Preserve pretrained weights and initialize new heads or adapters deliberately.

Xavier initialization balances fan-in and fan-out when trying to stabilize signal and gradient variance. He initialization uses a larger variance adapted to the effect of ReLU-like activations. Deep residual stacks can use depth-aware scaling to control growth across layers. When adapting a checkpoint, inspect which parameters are newly created and initialize those according to their role. Verify that an intended zero-effect adapter reproduces the base logits.

## Q98. ★ Why one LoRA matrix zero?
Write $W'=W+cBA$ and $G=\partial\mathcal L/\partial W'$. The adapter gradients are $\partial\mathcal L/\partial A=cB^\top G$ and $\partial\mathcal L/\partial B=cGA^\top$. Initializing $B=0$ and $A$ randomly preserves the base function while allowing a nonzero gradient into $B$. Initializing both at zero blocks both gradients.

With $B=0$ and random $A$, $BA=0$, so the initial forward output matches the base model. The derivative for $A$ starts at zero, while $GA^T$ can move $B$. After $B$ becomes nonzero, gradients can update both factors. If gradients stay zero after several steps, inspect module targeting, masked data, and whether parameters appear in optimizer groups.

## Q99. ★ NaN at step 300?
Reproduce batch/seed/checkpoint; inspect token IDs, labels, mask and first nonfinite tensor; check logits, optimizer states and gradient norms. FP16 overflow, high LR and empty targets are possible. For RL inspect reward variance, ratios, advantages, KL; for DPO inspect boundaries/reference. Correct cause and retest.

Replay the last good checkpoint with the exact failing batch if available, including scheduler and scaler state. Identify whether the first invalid value appears before loss, during backward or after the optimizer step. DPO adds checks for completion masks and frozen reference scores. PPO adds checks for action log-probability ratios and rollout versions. Confirm the fix on the reproducer and use a short resumed run before committing more compute.

## Q100. ★ Design enterprise post-training architecture?
Start from compatible 7–14B dense GQA/RoPE checkpoint as a hypothesis. Baseline domain/general/safety tasks; optional domain training; PEFT SFT; DPO or RLVR if objectives justify; distill/quantize after evaluations. Serve using supported vLLM backend. Compare ablations under identical data and compute, quality-cost frontier, latency and reproducibility.

For an enterprise support assistant, establish task accuracy, evidence support, abstention, safety, p95 latency and a cost target. Compare licensed base or instructional checkpoints with the same retrieval and evaluation settings. Run a small LoRA SFT baseline, then add DPO for a measured preference gap or online RL for a reliable verifiable reward. Re-evaluate the served checkpoint after quantization and run a capped canary. Explain which experiment you would drop first if the budget were cut.

## Papers
[RoFormer](https://arxiv.org/abs/2104.09864) · [ALiBi](https://arxiv.org/abs/2108.12409) · [YaRN](https://arxiv.org/abs/2309.00071) · [LongRoPE](https://arxiv.org/abs/2402.13753) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [Switch Transformers](https://arxiv.org/abs/2101.03961) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
