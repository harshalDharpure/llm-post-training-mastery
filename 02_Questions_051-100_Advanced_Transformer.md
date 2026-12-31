# Advanced Transformer internals — Q51–100
★ = high priority. Model-specific configurations must be checked.

## Q51. ★ Why positional information?
Unmasked self-attention without positions is permutation equivariant. Causal masking adds order constraints but explicit positions represent relative distances and order. RoPE, ALiBi, absolute positions and relative biases differ in where and how they operate.

## Q52. Sinusoidal encoding?
$PE(p,2i)=\sin(p/10000^{2i/d})$; odd dimensions use cosine. Many frequencies encode varied positional resolutions. Angle addition represents shifts as rotations. Computable new positions do not guarantee generalization beyond training.

## Q53. Learned absolute embeddings?
$h_i=E_{token}[x_i]+E_{position}[i]$. A 4096×4096 position table adds 16.78M parameters. Extension requires adaptation or interpolation; contrast with RoPE rotation inside attention.

## Q54. ★ RoPE?
Rotate Q/K dimension pairs by position times frequency: $R_\phi=\begin{bmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{bmatrix}$. Example (1,0) at 45° → (.707,.707); norm preserved. Pairs rotate at different frequencies.

## Q55. ★ Relative-position proof?
$q'_m=R_mq$, $k'_n=R_nk$. Dot product = $q^TR_m^TR_nk=q^TR_{n-m}k$, since rotation transpose equals inverse. Thus positional interaction depends on offset even though each rotation uses absolute position.

## Q56. ★ RoPE frequency?
$\theta_i=b^{-2i/d_{rot}}$. d_rot=8, b=10000 → frequencies 1, .1, .01, .001 radians/position. Changing base changes frequency spectrum and may require further training; not guaranteed long-context improvement.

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

## Q58. ★ Why rotate Q/K, not V?
QK determines attention compatibility, so rotation encodes position in weight calculation. V carries content for aggregation; standard RoPE needs no rotation there.

## Q59. ★ ALiBi?
For causal head h, add $-m_h(i-j)$ to attention scores for j≤i. With slope .5 and distance 10 the bias is -5. No learned absolute table. Recency bias can limit distant evidence, despite useful extrapolation.

## Q60. ★ RoPE vs ALiBi vs absolute?
RoPE rotates Q/K; ALiBi adds head-specific distance penalties to logits; learned absolute adds vectors to input. The first two need no standard learned position table. Preserve pretrained positional mechanism unless deliberately adapting and evaluating.

## Q61. ★ Maximum vs effective context?
Maximum supported token window depends on training, architecture, cache and runtime. Effective context is length over which tasks work reliably. Evaluate different evidence positions and multi-hop reasoning, not only acceptance of large inputs.

## Q62. ★ Position interpolation?
To extend 4096 to 16384, set scale s=4; use p'=p/4 for rotations. All 16K tokens still processed, positions compressed; reduced resolution may require finetuning.
```mermaid
flowchart LR
 A[16K positional indices] -->|divide by 4| B[4K positional range]
 B --> C[16K tokens still computed]
```

## Q63. NTK-aware scaling, YaRN and LongRoPE?
NTK-aware methods adjust frequency base; dynamic variants scale with length. YaRN uses frequency-dependent interpolation plus attention scaling; LongRoPE nonuniform scaling and progressive adaptation. Exact settings checkpoint-specific.

## Q64. ★ Lost-in-the-middle?
Some models retrieve beginning/end information better than middle evidence. Test a length × position grid with distractors. Improve retrieval selection, reranking, position-diverse data and long-context training; empirical tendency, not guarantee.

## Q65. ★ Extend 8K to 128K.
Baseline, choose scaling, curate varied long sequences, progressively adapt, optimize kernels/checkpointing/context parallelism. Evaluate retrieval across positions, multi-hop and short-context regression. 16× length → 256× dense attention arithmetic and 16× KV storage, holding architecture fixed.

## Q66. ★ What's cached?
Each layer stores previous K/V (often K after positional transform). New Q attends to old and new K/V; past Q unnecessary.
```mermaid
flowchart LR
 A[Cached K and V] --> C[Attention]
 B[New Q K V] --> C
 B --> D[Append K V]
 D --> A
```

## Q67. ★ KV cache formula.
$M=2BLTH_{kv}d_hs$. For L=32, Hkv=8, dh=128, BF16 s=2, per token=131072 bytes=128 KiB. Eight 8192-token requests=8 GiB. Sum real sequence lengths for variable batches; paging/sharing/sharding affect physical allocation.

## Q68. ★ Complexity with/without cache?
Without caching, attention cost per t is O(t²d), total O(T³d). With caching, O(td) per step and O(T²d) overall. This describes attention for generation from scratch, excluding MLP and other work.

## Q69. ★ Decode memory bandwidth?
At low batch, weights must be streamed for little compute per weight. 7B BF16=14 GB; 2 TB/s theoretical bandwidth gives 7ms idealized weight-read time, ~143 steps/s ignoring all other work. Higher batch improves reuse.

## Q70. Arithmetic intensity/roofline?
I=FLOPs/bytes; ceiling min(peak compute, bandwidth×I). 300 TFLOP/s and 2 TB/s gives ridge 150 FLOPs/byte. At 30 FLOPs/byte ceiling is 60 TFLOP/s; actual performance depends on execution efficiency.

## Q71. ★ FlashAttention?
IO-aware exact attention tiles Q/K/V, uses on-chip memory and online softmax, avoiding full score matrices in HBM. Reduces intermediate memory and traffic; floating-point order may differ.
```mermaid
flowchart LR
 A[QKV tiles] --> B[Tile scores]
 B --> C[Running max and normalizer]
 C --> D[Weighted value sum]
 D --> E[Output]
```

## Q72. ★ Does FlashAttention make attention linear?
No; dense arithmetic remains O(T²d), auxiliary score memory can become approximately linear in T. Sparse/sliding-window attention changes computation pattern; linear attention changes formulation.

## Q73. ★ Online softmax?
Block update $m'=max(m,max(x))$, $l'=e^{m-m'}l+\sum_j e^{x_j-m'}$. Similarly rescale accumulated weighted numerator u; output u/l. For scores [1,2] then [3,4], final m=4 and l=e^-3+e^-2+e^-1+1, exact stable denominator.

## Q74. FlashAttention 1,2,3?
FA1 tiled exact attention; FA2 improves work partitioning and parallelism; FA3 exploits supported hardware asynchronous execution and low precision, particularly Hopper. Kernel availability/performance depend on accelerator, dtype and shapes.

## Q75. ★ Sliding window attention?
Each token attends to nearest W permitted positions: O(TWd). Fixed W gives linear arithmetic in T. Cache may be bounded for local layers. Global/hybrid layers can preserve distant context.

## Q76. Sparse, block-sparse, linear attention?
Sparse selects positions, block-sparse selects structured blocks, sliding is local sparsity. Linear attention uses alternative kernel/factorization, unlike exact dense FlashAttention.

## Q77. ★ FlashAttention vs PagedAttention?
FlashAttention optimizes attention IO. PagedAttention manages logical KV blocks mapped to noncontiguous physical blocks (A:[4,0,7], B:[3,5]). They complement each other; paging reduces memory waste, not arithmetic.

## Q78. ★ OOM at longer context?
Cache grows with token count; weights fixed. Profile cache, active lengths, temporary attention memory and concurrent requests. Reduce context/concurrency, quantize cache or weights where supported, use GQA, shard, tune kernels. Measure quality and latency after modifications.

## Q79. Prefix caching?
Reuse KV blocks for identical token prefixes, eliminating repeated prefill. Key by model, adapter, token IDs, position configuration and appropriate tenant isolation. Does not remove novel output generation.

## Q80. ★ High TTFT, fast decode?
Separate queue, tokenization, prefill, communication, cold start and networking. Check lengths, scheduler, prefix hit rate and GPU traces. Try prefix reuse, chunked prefill and prompt trimming; measure p95 TTFT and latency/goodput trade-off.

## Q81. ★ MoE architecture?
Router selects subset of expert FFNs for each token, increasing total capacity without activating all parameters.
```mermaid
flowchart TD
 X[Token] --> R[Router]
 R --> E1[Expert 1]
 R --> E3[Expert 3]
 R -.not selected.-> E2[Expert 2]
 R -.not selected.-> E4[Expert 4]
 E1 --> S[Weighted sum]
 E3 --> S
```

## Q82. ★ MoE routing math?
z=W_rx, p=softmax(z), selected S=TopK(p,k), $y=\sum_{i\in S}g_iE_i(x)$. Selected scores may be renormalized. Track route statistics and auxiliary objective.

## Q83. ★ Active vs total parameters?
2B shared + eight 6B experts = 50B total. Top-2 active ≈14B. Total storage persistent; active compute lower. Communication means latency isn't same as dense 14B.

## Q84. ★ Load balancing?
Prevent router collapse/uneven utilization. Top-1 auxiliary example $N\sum_i f_iP_i$ where f_i dispatch fraction, P_i mean probability. Uniform gives 1. Architectures differ; preserve useful specialization.

## Q85. Expert capacity?
$C=\lceil Tkc/N\rceil$. 1024 tokens, k=2, 8 experts, factor 1.25 →320 assignments/expert. Overflow may drop/reroute or use dropless execution.

## Q86. ★ Expert parallelism?
```mermaid
flowchart LR
 A[Tokens and routes] --> B[All-to-all dispatch]
 B --> C[GPU0 experts]
 B --> D[GPU1 experts]
 C --> E[All-to-all collect]
 D --> E
 E --> F[Combine outputs]
```
Optimize load balance, expert placement, grouped GEMM and communication overlap.

## Q87. ★ Dense vs MoE?
Dense simpler and predictable at low batch; MoE increases capacity under active compute budget but stores total weights and introduces communication/routing. Benchmark measured quality, memory, latency and cost.

## Q88. ★ LoRA on MoE?
Adapt shared attention, expert FFNs or both. Freeze router first or monitor explicit router adaptation. Fused experts may need specialized integration. Track per-expert counts and adapter gradients; cold experts get fewer updates.

## Q89. MLA?
Multi-head latent attention caches compressed projected KV representation plus necessary positional component. Compatible projections may be absorbed rather than reconstruct full heads. Requires matching architecture/kernel.

## Q90. ★ Encoder-only, decoder-only, encoder-decoder?
Encoder (BERT): bidirectional, representations/classification. Decoder (GPT/Llama): causal autoregressive generation. Encoder-decoder (T5/BART): bidirectional source + causal target, cross-attention. Choose based on task and available checkpoint.

## Q91. ★ Numerical instability?
NaN/Inf, overflow/underflow, exploding gradients or undefined masking/normalization. Find first invalid operation, audit data, precision, LR, optimizer states and masks. All-ignored target batches and all-masked attention rows can be invalid.

## Q92. ★ BF16 vs FP16?
FP16 1 sign/5 exponent/10 fraction bits, max 65504. BF16 1/8/7, max ~3.39e38. FP32 1/8/23. BF16 greater range, FP16 greater significand precision. Use suitable accumulation and accelerator support.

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

## Q94. ★ Loss scaling?
Scale loss S, backward yields Sg, unscale before update and clipping. Useful for FP16 underflow; dynamic scaler skips overflow updates and adjusts S. Example 1e-9 ×4096≈4.1e-6. BF16 often doesn't require it.

## Q95. ★ Stable softmax?
Subtract max m before exponentiating. [1000,1001,1002] →[-2,-1,0]→[.09003,.24473,.66524]. Use optimized built-ins; special-case fully masked rows.

## Q96. ★ Log-sum-exp?
$LSE(z)=m+\log\sum_i e^{z_i-m}$; log-softmax=z−LSE. Prefer F.log_softmax(logits.float(),dim=-1) and DPO -F.logsigmoid(beta*margin) over logarithms of separately computed probabilities.

## Q97. Xavier, He and Transformer initialization?
Xavier variance 2/(fan_in+fan_out), He 2/fan_in for ReLU-like activations. Transformers may use residual depth scaling and specific normal std. Preserve pretrained weights; initialize new heads/adapters deliberately.

## Q98. ★ Why one LoRA matrix zero?
$W'=W+cBA$, random A, zero B gives original function. G=∂L/∂W': gradients cBᵀG and cGAᵀ. If both zero, both gradients zero. Random A enables B learning.

## Q99. ★ NaN at step 300?
Reproduce batch/seed/checkpoint; inspect token IDs, labels, mask and first nonfinite tensor; check logits, optimizer states and gradient norms. FP16 overflow, high LR and empty targets are possible. For RL inspect reward variance, ratios, advantages, KL; for DPO inspect boundaries/reference. Correct cause and retest.

## Q100. ★ Design enterprise post-training architecture?
Start from compatible 7–14B dense GQA/RoPE checkpoint as a hypothesis. Baseline domain/general/safety tasks; optional domain training; PEFT SFT; DPO or RLVR if objectives justify; distill/quantize after evaluations. Serve using supported vLLM backend. Compare ablations under identical data and compute, quality-cost frontier, latency and reproducibility.

## Papers
[RoFormer](https://arxiv.org/abs/2104.09864) · [ALiBi](https://arxiv.org/abs/2108.12409) · [YaRN](https://arxiv.org/abs/2309.00071) · [LongRoPE](https://arxiv.org/abs/2402.13753) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [Switch Transformers](https://arxiv.org/abs/2101.03961) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
