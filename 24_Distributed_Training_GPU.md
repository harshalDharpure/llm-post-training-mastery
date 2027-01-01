# Distributed training and GPU optimization — Q1701–1800

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. Distributed data parallel gradient reduction

### Q1701. What is Distributed data parallel gradient reduction, and why does it matter?

**Fundamental.** DDP replicates parameters on workers, computes local gradients on distinct examples and synchronizes gradients before each optimizer step.

### Q1702. How does Distributed data parallel gradient reduction work in practice?

**Mechanism.** An all-reduce usually sums and averages gradients across ranks; effective sample or token weighting requires matching local loss reductions.

Each data-parallel rank processes a distinct local microbatch and computes gradients for the same replicated parameters. Frameworks commonly average these gradients during all-reduce, but verify the actual implementation. With variable valid-token counts, averaging local token means equally weights ranks rather than tokens. Accumulate local token-summed gradients and account for both the global token count and the framework's rank-averaging convention.

### Q1703. Four equally weighted ranks produce gradients 1,3,5,7. What gradient is applied?

**Scenario / numerical.** The arithmetic mean is 4, assuming the desired objective weights all ranks equally.

### Q1704. Why is averaging local means wrong for variable supervised token counts?

**Debugging / analysis.** Ranks with fewer valid labels receive disproportionate weight; aggregate gradient sums and divide by the global valid-token count.

For two equally averaged ranks, suppose rank 1 has 10 tokens with mean loss 2 and rank 2 has 90 with mean loss 1. Averaging rank means gives 1.5, but the global token mean is $(10\cdot2+90\cdot1)/100=1.1$. The same weighting issue applies to gradients. Confirm a distributed update against a single-device update on the exact same tokens, disabling stochastic differences where possible.

### Q1705. How do you verify DDP against one GPU?

**Advanced design.** Use identical effective examples and initialization, control randomness and compare gradients and updates within numeric tolerance.

## 02. Collective communication cost

### Q1706. What is Collective communication cost, and why does it matter?

**Fundamental.** All-reduce, all-gather and reduce-scatter exchange tensors across ranks; latency and bandwidth determine the cost.

### Q1707. How does Collective communication cost work in practice?

**Mechanism.** A simplified ring all-reduce transfers about 2(P−1)/P times tensor bytes per rank, ignoring protocol overhead.

### Q1708. For 8 ranks reducing 1 GB, what is ideal ring traffic per rank?

**Scenario / numerical.** About 1.75 GB, since 2(8−1)/8=1.75.

### Q1709. Why can Ethernet clusters scale poorly compared with fast GPU fabrics?

**Debugging / analysis.** Communication bandwidth and latency can dominate fine-grained collectives; topology and network contention matter.

### Q1710. How do you profile communication overlap?

**Advanced design.** Use runtime timelines, identify collective durations and uncovered gaps, distinguish rank imbalance from link bandwidth.

## 03. ZeRO optimizer stage 1

### Q1711. What is ZeRO optimizer stage 1, and why does it matter?

**Fundamental.** ZeRO-1 partitions optimizer-state storage across data-parallel ranks while retaining replicated parameters and gradients.

### Q1712. How does ZeRO optimizer stage 1 work in practice?

**Mechanism.** Each rank maintains a shard of optimizer states and updates corresponding parameters; synchronization ensures consistent model copies.

### Q1713. What does ZeRO-1 save for Adam?

**Scenario / numerical.** It shards the first and second moments and any associated optimizer-owned master weight states according to implementation.

### Q1714. Why does ZeRO-1 not solve activation OOM?

**Debugging / analysis.** It targets optimizer state memory, not activations, which grow with batch and sequence length.

### Q1715. When is ZeRO-1 a good starting point?

**Advanced design.** When optimizer states dominate and full replicated parameters/gradients fit; evaluate communication and optimizer implementation.

## 04. ZeRO gradients and parameters stages 2–3

### Q1716. What is ZeRO gradients and parameters stages 2–3, and why does it matter?

**Fundamental.** ZeRO-2 additionally partitions gradients; ZeRO-3 partitions model parameters too, materializing necessary weights during execution.

### Q1717. How does ZeRO gradients and parameters stages 2–3 work in practice?

**Mechanism.** Reduce-scatter can produce gradient shards; parameter all-gathers reconstruct layer weights before compute and may be overlapped.

### Q1718. Why choose stage 3 over stage 2 for a model that cannot fit one GPU?

**Scenario / numerical.** Stage 3 shards parameters, while stage 2 retains full parameter copies; peak layer materialization must still fit.

### Q1719. Why can stage 3 be slower for a small model?

**Debugging / analysis.** Frequent parameter collectives may cost more than the memory savings justify.

### Q1720. How would you configure a sharded run?

**Advanced design.** Estimate memory by category and largest materialized layer, tune prefetch and bucket sizes, and test checkpoint recovery.

## 05. Fully sharded data parallel

### Q1721. What is Fully sharded data parallel, and why does it matter?

**Fundamental.** FSDP shards model states across ranks and gathers parameters around execution according to its sharding and wrapping policy.

### Q1722. How does Fully sharded data parallel work in practice?

**Mechanism.** Sharding boundaries determine collective granularity, peak memory and opportunities to overlap compute; auto-wrap must respect model structures.

### Q1723. Why can wrapping an entire model as one unit lead to OOM?

**Scenario / numerical.** All-gather may materialize too many parameters at once, eroding sharding savings.

### Q1724. Why does every rank need compatible parameter traversal?

**Debugging / analysis.** Mismatched collective order can lead to invalid execution or hangs; use consistent model construction and control flow.

### Q1725. How do you choose FSDP wrapping boundaries?

**Advanced design.** Use transformer-block granularity as a starting point; compare memory peaks, all-gather frequency and checkpoint semantics.

## 06. Tensor parallel projections

### Q1726. What is Tensor parallel projections, and why does it matter?

**Fundamental.** Tensor parallelism splits large weight matrices across devices and combines partial outputs as needed.

### Q1727. How does Tensor parallel projections work in practice?

**Mechanism.** Column partitioning produces feature shards; row partitioning computes partial sums requiring reduction, with compatible attention/head layout.

### Q1728. For a 4096×4096 matrix split column-wise over four ranks, what shard shape results?

**Scenario / numerical.** 4096×1024 for the stated matrix layout, excluding bias or padding.

### Q1729. Why does tensor parallelism suffer on slow interconnects?

**Debugging / analysis.** Frequent layer-level communication lies on the critical path; high bandwidth and low latency matter.

### Q1730. How do you select tensor parallel degree?

**Advanced design.** Ensure divisibility and kernel efficiency, minimize cross-node collectives, compare memory fit with latency.

## 07. Pipeline stage bubbles

### Q1731. What is Pipeline stage bubbles, and why does it matter?

**Fundamental.** Pipeline parallelism partitions consecutive layers into stages; different microbatches occupy stages concurrently.

### Q1732. How does Pipeline stage bubbles work in practice?

**Mechanism.** For a simple fill/drain schedule with p equal stages and m microbatches, nominal utilization is m/(m+p−1), under idealized assumptions.

### Q1733. What is ideal utilization with four stages and twelve microbatches?

**Scenario / numerical.** 12/(12+3)=80% for that simplified schedule.

### Q1734. Why is increasing microbatches not free?

**Debugging / analysis.** Smaller microbatches may reduce GEMM efficiency and increase launch overhead; activation lifetimes depend on the schedule.

### Q1735. How do you balance pipeline stages?

**Advanced design.** Partition by measured forward/backward compute, activation and communication, not raw layer count alone.

## 08. Sequence and context parallelism

### Q1736. What is Sequence and context parallelism, and why does it matter?

**Fundamental.** Sequence parallelism distributes certain activation operations across sequence positions; context parallelism partitions long-context attention work across ranks.

### Q1737. How does Sequence and context parallelism work in practice?

**Mechanism.** Context-parallel attention exchanges K/V or partial attention information while maintaining mathematically correct normalization across blocks.

### Q1738. Why does splitting context into independent chunks change dense attention?

**Scenario / numerical.** A query loses access to keys in other chunks unless the algorithm exchanges needed information and respects causal positions.

### Q1739. Why might context parallelism be useful for 128k inputs?

**Debugging / analysis.** It distributes long-sequence activation and attention resource costs; communication may then dominate.

### Q1740. How do you verify correctness?

**Advanced design.** Compare logits and gradients with dense attention on smaller examples, including ragged lengths and causal boundary conditions.

## 09. Expert parallel routing

### Q1741. What is Expert parallel routing, and why does it matter?

**Fundamental.** MoE expert parallelism distributes experts across ranks and routes token representations to the selected experts.

### Q1742. How does Expert parallel routing work in practice?

**Mechanism.** An all-to-all or equivalent exchange dispatches token features and returns expert outputs; routing imbalance affects capacity and communication.

### Q1743. What happens when routing sends 70% of tokens to one expert?

**Scenario / numerical.** That expert can bottleneck execution or overflow capacity; monitor routing distribution and token assignment policy.

### Q1744. Why can adding experts increase parameter count without proportional FLOPs?

**Debugging / analysis.** Sparse top-k routing activates only a subset per token, although communication and load imbalance add costs.

### Q1745. How do you place experts across a cluster?

**Advanced design.** Respect topology, balance expected routing loads, test hot-expert traffic and profile all-to-all transfer.

## 10. Topology-aware placement

### Q1746. What is Topology-aware placement, and why does it matter?

**Fundamental.** Parallelism strategy must consider intra-device links, intra-node fabric and slower cross-node network.

### Q1747. How does Topology-aware placement work in practice?

**Mechanism.** Place frequent fine-grained collective groups on fast links where possible; use larger, less frequent data exchanges across nodes.

### Q1748. Two nodes have eight GPUs each. Where would you place high-frequency TP communication first?

**Scenario / numerical.** Prefer within each node's faster fabric, if the model fits; use another dimension across nodes.

### Q1749. Why can an identical 16-GPU count yield very different training speed?

**Debugging / analysis.** Topology, link bandwidth, placement, NUMA locality and network congestion change communication costs.

### Q1750. How do you measure topology impact?

**Advanced design.** Run collective microbenchmarks by group size and placement, then compare complete training step timelines.

## 11. Gradient accumulation and token normalization

### Q1751. What is Gradient accumulation and token normalization, and why does it matter?

**Fundamental.** Accumulation combines gradients from multiple microbatches before one optimizer step to reach a larger effective batch.

### Q1752. How does Gradient accumulation and token normalization work in practice?

**Mechanism.** With equal-sized microbatches, $B_{\mathrm{eff}}=B_{\mathrm{micro}}G_{\mathrm{accum}}N_{\mathrm{DP}}$. Token-average objectives use the global valid-token count for normalization.

### Q1753. For local batch 2, accumulation 8 and 4 DDP ranks, what is global batch?

**Scenario / numerical.** 2×8×4=64 examples, ignoring incomplete batches.

### Q1754. Why can an accumulated update differ from a large batch?

**Debugging / analysis.** Dropout randomness, normalization, token weighting, clipping timing and numeric accumulation order can differ.

### Q1755. How do you validate accumulation?

**Advanced design.** Compare total-token-weighted gradients before clipping on a deterministic small model with the concatenated-batch reference.

## 12. Communication overlap and bucket sizing

### Q1756. What is Communication overlap and bucket sizing, and why does it matter?

**Fundamental.** Communication overlap hides collective latency behind independent forward or backward work.

### Q1757. How does Communication overlap and bucket sizing work in practice?

**Mechanism.** Gradient buckets become ready when their tensors' gradients are computed; asynchronous reductions may run while earlier layers backpropagate.

### Q1758. Why can a bucket be too large?

**Scenario / numerical.** Communication starts late, leaving less overlap; too small buckets instead add launch and protocol overhead.

### Q1759. Why is overlap limited when backward compute is tiny?

**Debugging / analysis.** There is insufficient independent computation to hide the transfer; latency remains exposed.

### Q1760. How do you tune bucket size?

**Advanced design.** Sweep candidate sizes with identical global batch, profile backward/collective overlap and peak temporary buffers.

## 13. Activation checkpointing tradeoff

### Q1761. What is Activation checkpointing tradeoff, and why does it matter?

**Fundamental.** Activation checkpointing stores selected intermediate states and recomputes missing activations during backward.

### Q1762. How does Activation checkpointing tradeoff work in practice?

**Mechanism.** This trades extra forward computation for reduced activation memory; random-state handling matters for stochastic operations.

### Q1763. What can you fit if saved activation bytes drop by half?

**Scenario / numerical.** Potentially larger batches or sequences, but full capacity depends on weights, optimizer, KV and workspaces.

### Q1764. Why can checkpointing change gradients when dropout is present?

**Debugging / analysis.** Incorrect RNG restoration can recompute different masks; use supported checkpoint policies and test.

### Q1765. How do you choose checkpoints?

**Advanced design.** Profile per-block activation memory and recompute cost; preserve costly boundaries where feasible.

## 14. Host and NVMe offload

### Q1766. What is Host and NVMe offload, and why does it matter?

**Fundamental.** Offload moves selected parameter, optimizer or activation states to slower memory tiers to reduce device residency.

### Q1767. How does Host and NVMe offload work in practice?

**Mechanism.** Prefetch and asynchronous transfer can hide some traffic; PCIe and storage throughput may become limiting.

### Q1768. What is ideal time to move 8 GB across 16 GB/s?

**Scenario / numerical.** 0.5 seconds ignoring all overhead, before compute or competing traffic.

### Q1769. Why can NVMe offload slow training despite eliminating OOM?

**Debugging / analysis.** Storage bandwidth and access latency are far lower than device memory; transfers and paging can dominate the step.

### Q1770. How do you decide whether to offload?

**Advanced design.** Compare step time and max achievable model/batch against sharding or recomputation; account for host RAM and storage endurance.

## 15. Mixed-precision distributed reductions

### Q1771. What is Mixed-precision distributed reductions, and why does it matter?

**Fundamental.** Mixed precision uses selected low-precision tensors for compute or communication while retaining adequate accumulation precision.

### Q1772. How does Mixed-precision distributed reductions work in practice?

**Mechanism.** Loss scaling can help FP16 gradients avoid underflow; BF16's wider exponent range often reduces that need but precision remains finite.

### Q1773. If a scaled gradient overflows to inf, should the optimizer update?

**Scenario / numerical.** No; detect nonfinite gradients consistently across ranks, skip the update if needed and adjust scaler according to policy.

### Q1774. Why might low-precision all-reduced gradients lose small updates?

**Debugging / analysis.** Summation and rounding can erase small values relative to larger magnitudes; reduction dtype and accumulation matter.

### Q1775. How do you validate numerical behavior across ranks?

**Advanced design.** Track nonfinite flags, gradient norms and loss curves, compare with a higher-precision short baseline.

## 16. Training memory budget accounting

### Q1776. What is Training memory budget accounting, and why does it matter?

**Fundamental.** Training memory includes parameters, gradients, optimizer states, optional master weights, activations, buffers and allocator overhead.

### Q1777. How does Training memory budget accounting work in practice?

**Mechanism.** For N parameters, BF16 params and gradients plus FP32 Adam moments and FP32 master weights total roughly 16N bytes under that particular layout.

### Q1778. How much unsharded model-state memory do 7B parameters require at 16 bytes each?

**Scenario / numerical.** 112 GB decimal excluding activations and buffers; exact frameworks differ in master-weight and state choices.

### Q1779. Why can memory measured after initialization underpredict peak?

**Debugging / analysis.** Optimizer states may be allocated on the first step; backward creates gradients and temporary buffers.

### Q1780. How do you budget a LoRA training run accurately?

**Advanced design.** Separate frozen base storage, trainable adapter states, forward/backward activations and runtime overhead; measure actual peak after warmup.

## 17. Roofline model for training kernels

### Q1781. What is Roofline model for training kernels, and why does it matter?

**Fundamental.** The roofline bound is $P_{\mathrm{max}}=\min(P_{\mathrm{peak}},\,\mathrm{BW}\cdot I)$, where $\mathrm{BW}$ is memory bandwidth and $I$ is arithmetic intensity in FLOPs per byte.

### Q1782. How does Roofline model for training kernels work in practice?

**Mechanism.** Arithmetic intensity is FLOPs per byte of memory traffic; low intensity suggests bandwidth-bound kernels.

### Q1783. With 100 TFLOP/s peak, 1 TB/s bandwidth and 20 FLOP/byte, what is roofline bound?

**Scenario / numerical.** 20 TFLOP/s, since bandwidth×intensity is below peak.

### Q1784. Why can a kernel fall below both roofline limits?

**Debugging / analysis.** Launch overhead, occupancy, synchronization, data dependencies, shape inefficiency or instruction mix may limit it.

### Q1785. How do you optimize measured bottlenecks?

**Advanced design.** Improve reuse and fusion for bandwidth-bound work, tensor-core utilization for compute-bound work, and overlap for communication-bound steps.

## 18. Distributed training hang triage

### Q1786. What is Distributed training hang triage, and why does it matter?

**Fundamental.** A distributed hang can arise from mismatched collectives, rank failure, data imbalance or network/runtime conditions.

### Q1787. How does Distributed training hang triage work in practice?

**Mechanism.** All participating ranks must invoke compatible collectives in the expected order; earlier rank errors can surface as remote timeouts.

### Q1788. One rank logs OOM and the others wait in all-reduce. What is root cause?

**Scenario / numerical.** The first rank's OOM prevented collective participation; fix that allocation before treating the timeout as a network issue.

### Q1789. Why can different dataset lengths cause a deadlock?

**Debugging / analysis.** Some ranks may finish the dataloader earlier and skip later collective calls; align steps or use supported uneven-input handling.

### Q1790. What is your incident procedure?

**Advanced design.** Capture first error and rank logs, reproduce with fewer ranks and deterministic batches, validate rendezvous and collective order.

## 19. Sharded checkpoint and resume

### Q1791. What is Sharded checkpoint and resume, and why does it matter?

**Fundamental.** A distributed checkpoint must preserve model shards, optimizer and scheduler states and sufficient RNG/data progress for the desired resume fidelity.

### Q1792. How does Sharded checkpoint and resume work in practice?

**Mechanism.** Rank-local state requires metadata mapping shards and compatible restoration; resharding support depends on the checkpoint format.

### Q1793. Why does loading weights alone fail to resume Adam faithfully?

**Scenario / numerical.** Moments, step counters, learning-rate state and often sampler position are lost, changing subsequent updates.

### Q1794. What do you do if a job restarts with a different GPU count?

**Debugging / analysis.** Use a checkpoint format supporting resharding or explicitly reconstruct compatible states; verify before continuing.

### Q1795. How do you make checkpointing fault tolerant?

**Advanced design.** Write atomically with manifests/checksums, retain last known good generations and run periodic restore tests.

## 20. Effective training throughput and scaling efficiency

### Q1796. What is Effective training throughput and scaling efficiency, and why does it matter?

**Fundamental.** Training throughput tracks useful tokens per second rather than padded tokens, and scaling efficiency compares speedup with resource count.

### Q1797. How does Effective training throughput and scaling efficiency work in practice?

**Mechanism.** For equal workload, efficiency at P devices is throughput(P)/(P×throughput(1)); weak-scaling and strong-scaling conditions differ.

### Q1798. One GPU processes 1000 tokens/s and eight process 6000. What is efficiency?

**Scenario / numerical.** 6000/(8×1000)=75%, assuming matched useful-token definition and comparable workload.

### Q1799. Why might loss decrease slower despite more tokens/s?

**Debugging / analysis.** Global batch size, LR, data order or token weighting changed; throughput is not the same as learning progress.

### Q1800. How do you report time-to-quality?

**Advanced design.** Measure wall time and cost to reach a fixed held-out threshold with matched evaluation cadence and multiple seeds where feasible.

## Deep-dive laboratory: distributed batch, memory and bandwidth

The effective sequence batch is $B_{\mathrm{eff}}=N_{\mathrm{DP}}B_{\mathrm{micro}}G_{\mathrm{accum}}$. Tensor-parallel ranks work on the same examples. Use the global supervised-token count for a token-average objective. In an ideal eight-rank ring all-reduce, each rank sends $2(8-1)/8=1.75$ times the tensor size and receives the same amount. A BF16-weights/BF16-gradients setup with FP32 Adam moments and FP32 master weights uses $2+2+8+4=16$ bytes per trainable parameter before activations.

```mermaid
flowchart TD
 A["Global data"] --> B["Rank 0 microbatches"]
 A --> C["Rank 1 microbatches"]
 B --> D["Gradient sums"]
 C --> E["Gradient sums"]
 D --> F["Collective reduction"]
 E --> F
 F --> G["Normalize and clip"]
 G --> H["Optimizer and checkpoint"]
```

```python
dp, microbatch, accum = 4,2,8
assert dp*microbatch*accum==64
params=7_000_000_000
assert params*16==112_000_000_000
p=8
assert 2*(p-1)/p==1.75
# Weighted loss with 4 tokens of mean 2 and 12 of mean 1.
assert (4*2+12*1)/(4+12)==1.25
```

When estimating an FSDP/ZeRO-3 run, divide only the actually sharded categories by the sharding degree and reserve transient layer materialization, activations, optimizer workspace and communication buffers. Compare step time and peak memory, then profile input pipeline and communication stalls. Verify checkpoint resumption and target-quality convergence before increasing scale.

