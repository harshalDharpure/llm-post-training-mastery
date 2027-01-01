# LoRA, QLoRA and PEFT — Q526–675

For further adapter parameter and memory calculations, see the [LoRA and QLoRA deep dive](../interview/interview-deep-dive.md#2-lora-qlora-and-training-memory).

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. low-rank weight update

### Q526. What is low-rank weight update, and why does it matter?

**Fundamental.** LoRA freezes pretrained matrix W and learns low-rank factors A,B, reducing trainable parameters. Frozen base weights remain unchanged, but the combined model can still forget or regress on prior tasks.

The learned update is constrained to rank at most $r$ for each adapted matrix. This often works well because useful task adaptations can be represented in a relatively small subspace, but it is an empirical design choice rather than a guarantee. Evaluate the combined base and adapter on the new task and on a fixed general regression suite.

### Q527. How does low-rank weight update work in practice?

**Mechanism.** Write $W_{\mathrm{new}}=W+(\alpha/r)BA$ with $A\in\mathbb R^{r\times d_{\mathrm{in}}}$ and $B\in\mathbb R^{d_{\mathrm{out}}\times r}$. The two branches compute $Wx$ and $(\alpha/r)B(Ax)$, then add their outputs.

For an input $x$, the output is $Wx+(\alpha/r)B(Ax)$. The base matrix remains frozen, while gradients update A and B. One factor is often initialized to zero to make the initial update zero; this also means the other factor can initially have zero gradient. Rank affects update capacity, and scaling affects its magnitude; compare configurations under the same evaluation and compute budget.

### Q528. For W shape 3072×4096 and rank8, trainable parameters?

**Scenario / numerical.** 8*(3072+4096)=57,344 versus 12,582,912 original entries (~0.456%).

The factors have $8\times4096=32,768$ and $3072\times8=24,576$ parameters. Their sum is 57,344; dividing by $3072\times4096=12,582,912$ gives approximately 0.456%. This is for one projection matrix, not the percentage for the whole model. Activation and frozen-weight storage remain, so total GPU memory does not fall by the same percentage.

### Q529. Why adapter branch shape mismatch?

**Debugging / analysis.** Check input/output orientations, fan-in/fan-out convention and fused projection storage; inspect module dimensions.

### Q530. Why low-rank update can express useful tasks?

**Advanced design.** Adaptations often lie in lower-dimensional subspaces, but rank limits expressiveness; test against full tuning.

## 02. rank and expressivity

### Q531. What is rank and expressivity, and why does it matter?

**Fundamental.** Rank bounds matrix update rank and trainable parameter count, controlling adapter capacity.

### Q532. How does rank and expressivity work in practice?

**Mechanism.** The product obeys $\mathrm{rank}(BA)\le r$ and the trainable count is $r(d_{\mathrm{in}}+d_{\mathrm{out}})$. Increasing rank enlarges the family of representable updates.

### Q533. Rank8→32 for same projection increases parameter count how much?

**Scenario / numerical.** Fourfold adapter parameters and optimizer state; wall-clock overhead may change differently.

For a fixed projection, adapter count is $r(d_{\rm in}+d_{\rm out})$. Rank 32 uses four times as many parameters as rank 8. With standard LoRA and the same alpha, $\alpha/r$ simultaneously becomes one quarter as large. Report the scaling convention if attributing the result to rank.

### Q534. Why higher rank doesn't improve accuracy?

**Debugging / analysis.** Data quality, optimization, target set or overfit may dominate; compare fixed token budgets.

Larger rank increases the allowed update subspace, but performance can plateau because data quality, optimization, layer targets or task ambiguity limit gains. Inspect the validation learning curve and compare training and held-out scores. When changing rank at fixed alpha, also remember that the scale $\alpha/r$ changes.

### Q535. How select rank?

**Advanced design.** Use small sweep (e.g. 8/16/32/64) with task and retention gates, choose Pareto point.

## 03. alpha scaling

### Q536. What is alpha scaling, and why does it matter?

**Fundamental.** Adapter multiplier controls update magnitude independently of rank parameter budget.

### Q537. How does alpha scaling work in practice?

**Mechanism.** Standard LoRA scale alpha/r; gradients and effective step depend on multiplier and optimizer.

### Q538. With alpha32,r16 and BAx=.4, adapter contribution?

**Scenario / numerical.** 32/16*.4=.8 before dropout/other transformations.

The LoRA branch adds $(32/16)\cdot0.4=0.8$ to the base projection. This scalar example represents one output coordinate. In the full layer $B(Ax)$ is a vector, and its scale interacts with initialization, optimizer and rank.

### Q539. Why changing rank at fixed alpha harms comparison?

**Debugging / analysis.** Scale changes as 1/r, affecting training dynamics; tune scaling and rank jointly.

### Q540. Should alpha equal rank?

**Advanced design.** Often reasonable starting ratio, not universal; examine adapter norm and validation not fixed convention.

## 04. adapter initialization

### Q541. What is adapter initialization, and why does it matter?

**Fundamental.** Standard random A, zero B gives zero initial delta while allowing B to learn.

### Q542. How does adapter initialization work in practice?

**Mechanism.** For $G=\partial\mathcal L/\partial W'$ and $W'=W+cBA$, the two gradients are $cB^\top G$ for $A$ and $cGA^\top$ for $B$. At $B=0$, the initial gradient of $A$ is zero while the gradient of $B$ can be nonzero.

### Q543. Both factors zero: what happens?

**Scenario / numerical.** Both gradients zero by bilinear structure; update stuck absent other signals.

### Q544. Why initial loss differs from base at step0?

**Debugging / analysis.** Adapter not zero initialized, dropout/model train mode, precision or wrong base; compare eval logits.

### Q545. When use alternate initialization?

**Advanced design.** Data- or weight-informed initialization may improve convergence; confirm initial function preservation and fair comparison.

## 05. LoRA dropout

### Q546. What is LoRA dropout, and why does it matter?

**Fundamental.** Randomly dropout adapter input during training to regularize learned delta; frozen base path remains.

### Q547. How does LoRA dropout work in practice?

**Mechanism.** Apply dropout before A, then linear B and scale. Disable in eval; implementation varies.

### Q548. Training output noisy but evaluation deterministic: plausible?

**Scenario / numerical.** Yes, dropout enabled only train mode; also compare base dropout and sampling.

### Q549. Why huge dropout underfits small adapters?

**Debugging / analysis.** Reduces usable input signal and effective adaptation; tune p or remove if validation worsens.

### Q550. When omit dropout?

**Advanced design.** Large clean datasets or constrained capacity may not need it; compare validation and retention.

## 06. attention projection targeting

### Q551. What is attention projection targeting, and why does it matter?

**Fundamental.** LoRA can target Q/K/V/O projections to adapt attention patterns while leaving MLP weights fixed.

### Q552. How does attention projection targeting work in practice?

**Mechanism.** Inspect exact model named_modules; attention projection shapes may vary with GQA and fusion.

### Q553. 32 layers, four square 2048 matrices, rank8: adapters?

**Scenario / numerical.** 32*4*8*(2048+2048)=4,194,304 trainable weights.

One projection uses $8(2048+2048)=32{,}768$ parameters. Four per layer over 32 layers give $128\times32{,}768=4{,}194{,}304$. Real GQA checkpoints can have narrower K and V projections, so total the actual matrix shapes.

### Q554. Why target q_proj hits nothing?

**Debugging / analysis.** Model uses different module names or fused QKV; inspect and validate trainable count explicitly.

A checkpoint can fuse Q, K and V into one module or use a different name. List the actual module names and weight shapes, then inspect which matrices received adapters and how many parameters are trainable. Run a backward pass on supervised tokens and confirm the intended adapters receive a signal.

### Q555. Attention-only vs all linear targets?

**Advanced design.** Attention-only cheaper; adding MLP often improves capacity. Compare domain and memory rather than assuming.

## 07. MLP projection adapters

### Q556. What is MLP projection adapters, and why does it matter?

**Fundamental.** Gate/up/down adapter updates can adapt token-wise features and task transformations.

### Q557. How does MLP projection adapters work in practice?

**Mechanism.** For d→d_ff, rank r adds r(d+d_ff) per matrix; SwiGLU has three projections.

### Q558. d=4096,d_ff=11008,r=16: a single adapter count?

**Scenario / numerical.** 16*15104=241,664; three similar shape projections total 724,992 per layer.

### Q559. Why MLP adaptation raises memory more than expected?

**Debugging / analysis.** Wider intermediate activations plus more adapters; profile activation and optimizer states separately.

### Q560. When target MLP only?

**Advanced design.** Experiment if errors concern feature/domain behavior; attention-only may better change routing, but measure.

## 08. GQA adapter shapes

### Q561. What is GQA adapter shapes, and why does it matter?

**Fundamental.** Grouped-query attention has fewer K/V projection outputs than Q, altering adapter counts.

### Q562. How does GQA adapter shapes work in practice?

**Mechanism.** Q/O often d×d, K/V output H_kv*d_h. Calculate using actual shape rather than uniform assumption.

### Q563. d4096,Hkv8,dh128,r16: K adapter count?

**Scenario / numerical.** 16*(4096+1024)=81,920, less than square Q adapter 131,072.

### Q564. Why parameter estimate off for GQA?

**Debugging / analysis.** Assumed all projections square or expanded K/V; inspect checkpoint dimensions and tied modules.

### Q565. How adapt K/V without excessive drift?

**Advanced design.** Compare Q/O-only and all attention, monitor long-context retrieval and cache-compatible serving.

## 09. multi-adapter deployment

### Q566. What is multi-adapter deployment, and why does it matter?

**Fundamental.** Several lightweight deltas share one frozen base, enabling task-specific versions without full model duplication.

### Q567. How does multi-adapter deployment work in practice?

**Mechanism.** Select appropriate adapter per request, version with base checkpoint and tokenizer; isolate cache by adapter identity.

### Q568. Three 20M BF16 adapters storage?

**Scenario / numerical.** 3*20M*2=120 decimal MB before metadata, versus three full models.

### Q569. Why cross-adapter cache reuse wrong?

**Debugging / analysis.** Different weights may produce different K/V states for identical text; include adapter and model identities.

### Q570. Single mixed adapter vs several specialized?

**Advanced design.** Separate reduces interference but routing/operations more complex; compare latency, accuracy and governance.

## 10. adapter merge

### Q571. What is adapter merge, and why does it matter?

**Fundamental.** Algebraically add scaled BA to base matrix to produce equivalent dense projection for single adapter.

### Q572. How does adapter merge work in practice?

**Mechanism.** Merge in compatible precision using exact factor orientation; disable separate branch, save full weights and tokenizer.

### Q573. W=2, adapter delta=.3, merged value?

**Scenario / numerical.** 2.3; running branch again would produce 2.6 in scalar illustration.

### Q574. Why merged model differs slightly?

**Debugging / analysis.** Floating-point accumulation, dropout, precision and quantization/re-quantization; test logits in eval and task scores.

### Q575. When leave adapters unmerged?

**Advanced design.** Multiple dynamic adapters, limited storage or quantized merge constraints; serving support determines overhead.

## 11. adapter composition

### Q576. What is adapter composition, and why does it matter?

**Fundamental.** Multiple low-rank updates can be combined by addition or weighted combination, but behavior interaction is nonlinear.

### Q577. How does adapter composition work in practice?

**Mechanism.** W'=W+sum_i c_i B_iA_i; concatenating factor columns/rows can represent sum with scaled factors.

### Q578. Two rank8 deltas sum: max rank?

**Scenario / numerical.** At most 16 and at most matrix dimension; gradients/behavior may interfere.

### Q579. Why independently good adapters combine poorly?

**Debugging / analysis.** Deltas conflict and interact through nonlinear network; compare weighted combinations and task slices.

### Q580. How choose mixing coefficients?

**Advanced design.** Tune validation with explicit constraints, not test performance. Use routing if tasks incompatible.

## 12. adapter checkpoint compatibility

### Q581. What is adapter checkpoint compatibility, and why does it matter?

**Fundamental.** Adapter states are tied to module paths, shapes and base revision; tokenizer changes require special care.

### Q582. How does adapter checkpoint compatibility work in practice?

**Mechanism.** Store PEFT config, exact base hash, revision, target modules, dtype, added tokens and any saved heads.

### Q583. Adapter trained on variant A loaded into variant B same size; assume works?

**Scenario / numerical.** No, same shape may hide different weights/token semantics; require matching revision and evaluate.

### Q584. Why loading succeeds but quality garbage?

**Debugging / analysis.** Checkpoint compatibility or tokenizer/template mismatch; compare frozen base and known checksum.

### Q585. How distribute adapter securely?

**Advanced design.** Versioned manifest, permitted base license, safe tensor formats, integrity checks and access controls.

## 13. frozen base gradients

### Q586. What is frozen base gradients, and why does it matter?

**Fundamental.** Freezing base weights avoids their parameter gradients/optimizer states; backprop still traverses layers to train upstream adapters.

### Q587. How does frozen base gradients work in practice?

**Mechanism.** Set requires_grad=False for base, but do not detach entire forward path; trainable branch needs differentiable activations.

### Q588. Why LoRA memory isn't simply adapter size?

**Scenario / numerical.** Base weights, saved activations, logits and temporary buffers persist; profiling essential.

### Q589. Why all adapter gradients None?

**Debugging / analysis.** Wrapped forward in no_grad, detached hidden states or wrong optimizer group; inspect graph.

### Q590. When enable gradient checkpointing with PEFT?

**Advanced design.** When activations dominate memory, use compatible implementation and check requires_grad on necessary paths.

## 14. QLoRA frozen quantization

### Q591. What is QLoRA frozen quantization, and why does it matter?

**Fundamental.** QLoRA stores base in low bit form while low-rank adapters train at suitable precision, reducing resident base weight memory.

### Q592. How does QLoRA frozen quantization work in practice?

**Mechanism.** Quantized base block dequantizes in compute path; updates only adapters. Measure quantization constants and buffers.

### Q593. 7B 4-bit theoretical storage?

**Scenario / numerical.** 3.5 decimal GB excluding scales, metadata, other tensors and runtime overhead.

### Q594. Why QLoRA OOM despite weights fit?

**Debugging / analysis.** Activation/logits, optimizer states, dequantization workspace, sequence length or fragmentation; profile peak allocation.

### Q595. When prefer BF16 LoRA?

**Advanced design.** If enough memory and supported fast kernels, avoids quantization error/overhead; compare validation and throughput.

## 15. NF4 codebook

### Q596. What is NF4 codebook, and why does it matter?

**Fundamental.** Nonuniform 4-bit NormalFloat codebook designed for approximately normal-distributed weights; differs from uniform INT4.

### Q597. How does NF4 codebook work in practice?

**Mechanism.** Scale blocks to normalized range and map to 16 representable levels chosen nonuniformly; decode via codebook and scale.

### Q598. Why NF4 represents weights differently than INT4?

**Scenario / numerical.** NF4 levels denser where normal weights common, INT4 evenly spaced; actual approximation depends distribution.

### Q599. Why some layers quantize poorly?

**Debugging / analysis.** Weight outliers or non-normal distribution, sensitive layers; inspect reconstruction/output error by module.

### Q600. When choose alternative quantization?

**Advanced design.** If backend lacks NF4 or activation/weight characteristics favor another format; measure accuracy memory and speed.

## 16. double quantization

### Q601. What is double quantization, and why does it matter?

**Fundamental.** Quantize the quantization constants/scales themselves to reduce metadata overhead.

### Q602. How does double quantization work in practice?

**Mechanism.** Use secondary representation for primary scales and additional secondary scale/offset; exact block layout implementation-specific.

### Q603. Primary scales consume .5 bits/weight; compress to .1 bits/weight saving?

**Scenario / numerical.** .4 bits/weight; for 7B about350 MB decimal (illustrative).

### Q604. Why raw 4-bit memory estimates inaccurate?

**Debugging / analysis.** Scales, zero points, alignment and higher-precision layers add storage; count actual tensors.

### Q605. When avoid nested quantization?

**Advanced design.** If backend unsupported or error/latency outweighed benefit; validate quantized baseline.

## 17. paged optimizer

### Q606. What is paged optimizer, and why does it matter?

**Fundamental.** Paged optimizer uses managed-memory/paging mechanisms to mitigate transient memory spikes in compatible implementations.

### Q607. How does paged optimizer work in practice?

**Mechanism.** Optimizer states can migrate between device and host as required; not same as PagedAttention.

### Q608. Why CPU memory traffic rises on spikes?

**Scenario / numerical.** State pages may move over host-device link; monitor page faults and update time.

### Q609. Why paging doesn't fix arbitrary OOM?

**Debugging / analysis.** Activations and model tensors may not be pageable; host RAM/link and allocator still finite.

### Q610. When choose paged vs standard optimizer?

**Advanced design.** If memory spikes dominate and supported; measure slowdown and host pressure compared with offload.

## 18. k-bit training preparation

### Q611. What is k-bit training preparation, and why does it matter?

**Fundamental.** Low-bit frozen model needs correctly configured trainable adapters and numerically stable supporting modules.

### Q612. How does k-bit training preparation work in practice?

**Mechanism.** Prepare compatible base for k-bit training, set dtype and grad flags, attach adapters, inspect module support and count.

### Q613. What verify before first QLoRA step?

**Scenario / numerical.** Base frozen, adapter grads finite, tokenizer IDs valid, target modules found and optimizer contains trainable params.

### Q614. Why optimizer includes entire quantized base?

**Debugging / analysis.** Incorrect freezing or parameter selection; filter requires_grad and check actual states allocated.

### Q615. Can all hardware use identical QLoRA backend?

**Advanced design.** No; check accelerator/runtime-specific support and kernels, with fallback to BF16 or supported formats.

## 19. adapter learning-rate tuning

### Q616. What is adapter learning-rate tuning, and why does it matter?

**Fundamental.** Adapter scale, initialization and rank change gradient geometry relative to full FT; tune effective update.

### Q617. How does adapter learning-rate tuning work in practice?

**Mechanism.** Sweep adapter LR with rank/alpha fixed, track delta norms, grad norms and validation; tune jointly later.

### Q618. LoRA LR=.0002 vs full=.00002 ratio?

**Scenario / numerical.** 10× numerically, but not equivalent update magnitude due to subspace and scaling.

### Q619. Why adapter performance unstable at high LR?

**Debugging / analysis.** Delta may dominate base and diverge; lower LR, clipping, warmup and inspect norms.

### Q620. Choose LR by what metric?

**Advanced design.** Validation task score and general retention under fixed budget; train loss alone insufficient.

## 20. rsLoRA

### Q621. What is rsLoRA, and why does it matter?

**Fundamental.** Rank-stabilized LoRA commonly uses $\alpha/\sqrt r$ to mitigate rank-dependent update shrinkage.

### Q622. How does rsLoRA work in practice?

**Mechanism.** Compare the standard scale $\alpha/r$ with the rank-stabilized scale $\alpha/\sqrt r$. Hold other inputs fixed for a numerical comparison and retune optimization as needed.

### Q623. r64,alpha16: standard vs rs scale?

**Scenario / numerical.** .25 versus 2; eightfold scale ratio, not guaranteed eightfold learning effect.

### Q624. Why naive comparison unfair?

**Debugging / analysis.** Changing scaling changes effective updates; tune LR/alpha and rank under comparable compute.

### Q625. When test rsLoRA?

**Advanced design.** Especially higher ranks if standard scaling appears underpowered; assess actual quality and stability.

## 21. DoRA

### Q626. What is DoRA, and why does it matter?

**Fundamental.** Weight-decomposed low-rank adaptation separates magnitude from direction, adapting direction with low-rank updates and learned magnitude.

### Q627. How does DoRA work in practice?

**Mechanism.** Conceptually normalize adapted directions and scale by learned magnitude; implementation axes match weight layout.

### Q628. Why adapt magnitude separately?

**Scenario / numerical.** Full fine-tuning can change direction and magnitude differently; explicit magnitude adds flexibility.

### Q629. Why merge behavior differs from vanilla LoRA?

**Debugging / analysis.** Normalization/magnitude transforms not simple raw additive BA; use supported merge and verify.

### Q630. When choose DoRA over LoRA?

**Advanced design.** If extra quality warrants added compute/memory and deployment compatibility; controlled comparison.

## 22. AdaLoRA

### Q631. What is AdaLoRA, and why does it matter?

**Fundamental.** Adaptive rank allocation distributes limited rank budget to more important layers or singular directions.

### Q632. How does AdaLoRA work in practice?

**Mechanism.** Estimate importance during training, prune/reallocate rank over schedule, keep total budget controlled.

### Q633. If total rank budget fixed but task needs MLP adaptation?

**Scenario / numerical.** Allocate more rank to useful MLP directions based on measured importance, not uniform assumption.

### Q634. Why early rank pruning hurts?

**Debugging / analysis.** Importance estimates noisy before training settles; warmup and schedule pruning carefully.

### Q635. When prefer fixed rank?

**Advanced design.** Simpler predictable kernels/configuration or limited budget; compare adaptive overhead and benefit.

## 23. prefix tuning

### Q636. What is prefix tuning, and why does it matter?

**Fundamental.** Learns continuous prefix representations (often attention K/V prefixes) without changing ordinary backbone weights.

### Q637. How does prefix tuning work in practice?

**Mechanism.** Parameterize virtual prefix per layer, concatenate compatible prefix states to attention context.

### Q638. Prefix length20 at 32 layers and KV width1024: raw K/V values?

**Scenario / numerical.** 2*20*32*1024=1,310,720 values ignoring parameterization; cache/memory overhead.

### Q639. Why prefix consumes context or KV capacity?

**Debugging / analysis.** Extra attention positions must be handled along with user input; check implementation's positional semantics.

### Q640. Prefix vs LoRA?

**Advanced design.** Prefix changes context conditioning and may add sequence cost; LoRA changes projections and avoids virtual positions.

## 24. soft prompt tuning

### Q641. What is soft prompt tuning, and why does it matter?

**Fundamental.** Learn a small set of virtual input embeddings instead of discrete prompt text or base weights.

### Q642. How does soft prompt tuning work in practice?

**Mechanism.** Prepend trainable embeddings of length P and width d, freeze model, optimize task loss.

### Q643. P=50,d=4096 trainable embedding entries?

**Scenario / numerical.** 204,800 parameters, excluding optional projection/network.

### Q644. Why virtual prompt can't decode to meaningful words?

**Debugging / analysis.** Continuous embeddings not required equal real token vectors; evaluate behavior not decoded text.

### Q645. When prefer soft prompts?

**Advanced design.** Very small trainable budget and supported serving; LoRA may offer more capacity without prefix tokens.

## 25. bottleneck adapters

### Q646. What is bottleneck adapters, and why does it matter?

**Fundamental.** Insert lightweight trainable down/nonlinear/up modules into transformer blocks, freezing backbone.

### Q647. How does bottleneck adapters work in practice?

**Mechanism.** Adapter often residual x+W_up act(W_down x); parameter count near 2dr with biases extra.

### Q648. d=1024,r=32: two matrices parameters?

**Scenario / numerical.** 65,536 excluding biases, added per adapter insertion.

### Q649. Why adapter increases inference latency?

**Debugging / analysis.** Extra sequential operations unless fused; measure kernel launches and throughput.

### Q650. Adapter modules vs LoRA?

**Advanced design.** Adapters add nonlinear capacity and new operations; LoRA merge can avoid extra branch for fixed adapter.

## 26. IA3

### Q651. What is IA3, and why does it matter?

**Fundamental.** Parameter-efficient adaptation learns multiplicative scaling vectors for selected activations rather than large matrices.

### Q652. How does IA3 work in practice?

**Mechanism.** Apply learned element-wise factors to designated key/value/FFN activations; frozen base.

### Q653. Scaling one 4096-element vector adds how many parameters?

**Scenario / numerical.** 4096; much smaller than low-rank 4096-square adapter at typical ranks.

### Q654. Why overly small PEFT capacity fails?

**Debugging / analysis.** Scaling cannot represent arbitrary rotations/new features; compare LoRA or full fine-tuning.

### Q655. When select IA3?

**Advanced design.** Extreme efficiency requirements and simple adaptation tasks; benchmark target performance.

## 27. trainable embeddings with PEFT

### Q656. What is trainable embeddings with PEFT, and why does it matter?

**Fundamental.** Added token embeddings and output rows need explicit training if base frozen.

### Q657. How does trainable embeddings with PEFT work in practice?

**Mechanism.** Resize tokenizer/model consistently; unfreeze/save appropriate rows or modules, respect tied weights and precision.

### Q658. New 100 tokens with d4096: input rows count?

**Scenario / numerical.** 409,600 trainable entries if only rows, output extra if untied; resizing whole layer may unfreeze more.

### Q659. Why new token always ignored?

**Debugging / analysis.** Rows frozen or insufficient examples; inspect gradients and probability, ensure valid targets.

### Q660. How prevent broad embedding drift?

**Advanced design.** Train only new rows if supported, preserve old and tie semantics, compare regression.

## 28. LoRA on fused QKV

### Q661. What is LoRA on fused QKV, and why does it matter?

**Fundamental.** Some architectures store attention projections in one packed matrix, so adapter targeting differs.

### Q662. How does LoRA on fused QKV work in practice?

**Mechanism.** Inject into fused matrix or supported subsets with correct layout; verify outputs/shape and tensor-parallel shards.

### Q663. Fused output d_q+d_k+d_v=6144,input4096,r8: params?

**Scenario / numerical.** 8*(6144+4096)=81,920 if single full fused delta.

### Q664. Why split adapter cannot load fused module?

**Debugging / analysis.** Module names/shapes/packing convention differ; convert explicitly or train matching architecture.

### Q665. When use selective Q/V adaptation in fused projection?

**Advanced design.** If implementation supports precise masked slices; avoid assuming identical capacity to separate factors.

## 29. LoRA on MoE layers

### Q666. What is LoRA on MoE layers, and why does it matter?

**Fundamental.** Adapters can target shared parts and individual expert matrices, but routing frequency creates imbalanced training.

### Q667. How does LoRA on MoE layers work in practice?

**Mechanism.** Account for fused expert parameter storage, trainability, router policy and per-expert gradients.

### Q668. Top-2 of eight experts, expert7 rarely selected; issue?

**Scenario / numerical.** Its adapter receives few learning signals; monitor activity and quality; adjust data/routing if justified.

### Q669. Why adaptation destabilizes routing?

**Debugging / analysis.** Changing shared representations or router can shift traffic; inspect expert load and auxiliary balance.

### Q670. Freeze router vs train?

**Advanced design.** Freeze for stable initial comparison; train only if target needs routing adaptation and utilization monitored.

## 30. PEFT versus full fine-tuning

### Q671. What is PEFT versus full fine-tuning, and why does it matter?

**Fundamental.** PEFT trades capacity and flexibility for fewer trainable states and simpler task-specific artifacts.

### Q672. How does PEFT versus full fine-tuning work in practice?

**Mechanism.** Compare equal data and evaluation, tune methods fairly; full updates all weights, PEFT restricted subspace/modules.

### Q673. A 7B model with 20M trainable adapters: fraction?

**Scenario / numerical.** 20M/7B=.002857=0.286% trainable, excluding other modules.

### Q674. Why PEFT can fail severe domain shift?

**Debugging / analysis.** Restricted capacity may not encode enough new behavior; consider continued training/full FT or larger rank.

### Q675. How choose method for enterprise?

**Advanced design.** Evaluate quality, general retention, budget, licensing/operational complexity and deployability; don't assume one always wins.

## Deep-dive laboratory: LoRA rank, scaling and deployment

Let $W_0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$, $A\in\mathbb R^{r\times d_{\mathrm{in}}}$ and $B\in\mathbb R^{d_{\mathrm{out}}\times r}$. The forward pass is $y=(W_0+(\alpha/r)BA)x$. The adapter has $r(d_{\mathrm{in}}+d_{\mathrm{out}})$ parameters. For a $4096\times4096$ projection and $r=16$, this is $131{,}072$ adapter parameters compared with $16{,}777{,}216$ entries in the original matrix.

For $G=\partial\mathcal L/\partial W_{\mathrm{eff}}$, $\partial\mathcal L/\partial B=(\alpha/r)GA^\top$ and $\partial\mathcal L/\partial A=(\alpha/r)B^\top G$. If $B=0$ initially, the initial gradient of $A$ is zero while $B$ may learn. LoRA variants can use different scales.

```mermaid
flowchart LR
 X["Input"] --> W["Frozen W0"]
 X --> A["Trainable A"]
 A --> B["Trainable B"]
 B --> S["Multiply alpha/r"]
 W --> Y["Sum output"]
 S --> Y
```

```python
d_in=d_out=4096
r=16
trainable=r*(d_in+d_out)
assert trainable==131072
assert trainable/(d_in*d_out)==0.0078125
# One-dimensional toy update: W0=2, A=3, B=.5, alpha/r=2.
x=4
unmerged=2*x+2*.5*3*x
merged=(2+2*.5*3)*x
assert unmerged==merged==20
```

**Production checklist:** target exact module paths, confirm trainable parameters and gradient flow, compare saved/reloaded and merged/unmerged logits; keep tokenizer and base revision pinned. In QLoRA, a frozen quantized base is dequantized as required for compute while adapters train in a supported compute dtype. Do not assume a merged low-bit checkpoint is numerically identical to unmerged execution.

