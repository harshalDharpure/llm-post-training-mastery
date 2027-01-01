# Quantization and compression — Q1626–1700

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. Symmetric affine weight quantization

### Q1626. What is Symmetric affine weight quantization, and why does it matter?

**Fundamental.** Symmetric quantization approximates values by integer codes around zero with scale s, often zero-point 0.

### Q1627. How does Symmetric affine weight quantization work in practice?

**Mechanism.** With $q_{\max}=127$, choose $s=\max_i\lvert w_i\rvert/127$ for a nonzero tensor. Encode with $q_i=\operatorname{clip}(\operatorname{round}(w_i/s),-127,127)$ and reconstruct $\widehat w_i=sq_i$.

For weights [-1.27, 0.42, 0.80], the scale is 0.01, giving integer codes [-127, 42, 80] and the same reconstructed values in this idealized example. Other values round to the nearest representable level, introducing error; values outside a chosen clipped range saturate. Handle an all-zero tensor explicitly to avoid division by zero. Per-channel or per-group scales can reduce errors when ranges vary, at the cost of scale metadata and kernel complexity.

### Q1628. What code represents 0.42 with scale 0.01?

**Scenario / numerical.** q=42 and reconstructed value 0.42; values outside the representable range saturate.

### Q1629. Why can an outlier dramatically reduce resolution?

**Debugging / analysis.** A single large magnitude sets the scale and spreads all codes over a range wider than most weights need.

If most weights lie near zero but one is 100 times larger, a single scale for the entire tensor gives few representable levels to the common values. Compare smaller groups, outlier-aware methods and calibrated clipping on held-out task quality and target hardware. Lower numerical reconstruction error is useful but does not by itself guarantee better end-task accuracy or lower serving latency.

### Q1630. How would you compare clipping schemes?

**Advanced design.** Sweep clipping thresholds on calibration data; compare reconstruction and downstream quality alongside actual kernel throughput.

## 02. Asymmetric affine quantization

### Q1631. What is Asymmetric affine quantization, and why does it matter?

**Fundamental.** Asymmetric quantization uses a scale and integer zero point to fit a range not centered at zero.

### Q1632. How does Asymmetric affine quantization work in practice?

**Mechanism.** For scale $s$ and zero point $z$, use $q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max})$ and reconstruct $\widehat x=s(q-z)$. The integer code $z$ corresponds to real zero when it lies within range.

### Q1633. For s=0.1 and z=10, what code represents 0.3?

**Scenario / numerical.** round(3)+10=13; dequantization gives 0.1(13−10)=0.3.

### Q1634. Why might nonzero zero-points complicate kernels?

**Debugging / analysis.** Matrix multiplication needs offsets or compensation terms; supported packing and kernels determine real speed.

### Q1635. When would symmetric quantization be preferable?

**Advanced design.** For roughly zero-centered weights and optimized kernels, it simplifies computation; measure quality tradeoffs.

## 03. Groupwise weight quantization

### Q1636. What is Groupwise weight quantization, and why does it matter?

**Fundamental.** Groupwise quantization assigns a scale (and optionally zero-point) to subsets of weight elements, reducing local range mismatch.

### Q1637. How does Groupwise weight quantization work in practice?

**Mechanism.** Smaller groups capture local distributions more accurately but add metadata and may hurt efficient kernel packing.

### Q1638. How much scale metadata for 128 weights grouped by 32 using FP16 scales?

**Scenario / numerical.** Four 2-byte scales = 8 bytes, excluding zero-points and padding; 4-bit codes themselves are 64 bytes.

### Q1639. Why does nominal 4-bit storage exceed exactly 0.5 bytes per weight?

**Debugging / analysis.** Scales, zeros, packing padding and unquantized layers contribute overhead.

### Q1640. How do you select group size?

**Advanced design.** Compare calibration accuracy, effective bits per parameter and supported kernel speed on target hardware.

## 04. Calibration distribution for PTQ

### Q1641. What is Calibration distribution for PTQ, and why does it matter?

**Fundamental.** Calibration estimates activation ranges, sensitivity or reconstruction objectives using representative data before quantization.

### Q1642. How does Calibration distribution for PTQ work in practice?

**Mechanism.** Sample realistic context lengths, domains and tasks; avoid leaking held-out evaluation and retain evidence of coverage.

### Q1643. A chat-only calibration set is used for code generation. What risk arises?

**Scenario / numerical.** Different token and activation distributions can lead to inappropriate clipping and quality loss on code.

### Q1644. Why does simply increasing calibration set size not guarantee better quantization?

**Debugging / analysis.** A large biased distribution may still miss rare but important activations; coverage matters more than raw count.

### Q1645. How would you validate calibration?

**Advanced design.** Hold calibration separate from test, stratify relevant inputs, repeat subsets and compare layerwise error and end-task metrics.

## 05. GPTQ reconstruction

### Q1646. What is GPTQ reconstruction, and why does it matter?

**Fundamental.** GPTQ is a post-training weight quantization method using approximate second-order local information to minimize layer output error.

### Q1647. How does GPTQ reconstruction work in practice?

**Mechanism.** An input-derived Hessian approximation guides sequential quantization and updates to remaining weights to compensate for errors.

### Q1648. Why use activation information even though only weights are quantized?

**Scenario / numerical.** The output error depends on activation directions; equally sized weight errors can have very different functional effects.

### Q1649. What if the calibration covariance is ill-conditioned?

**Debugging / analysis.** Damping and numerically robust decomposition help; inspect calibration coverage and avoid unstable inverse computations.

### Q1650. How would you compare GPTQ with naive round-to-nearest?

**Advanced design.** Match bits, group size, calibration and runtime, compare perplexity and task quality plus packing and serving speed.

## 06. Activation-aware weight quantization

### Q1651. What is Activation-aware weight quantization, and why does it matter?

**Fundamental.** AWQ uses activation statistics to identify weight channels important to functional accuracy and applies equivalent rescaling before low-bit weight quantization.

### Q1652. How does Activation-aware weight quantization work in practice?

**Mechanism.** For compatible linear transformations, reciprocal scaling of activation channels and weight columns preserves the full-precision function before quantization.

### Q1653. Why might a large-activation channel deserve special treatment?

**Scenario / numerical.** Weight error in that channel can be amplified by large inputs, causing disproportionate output error.

### Q1654. Does AWQ imply every salient weight is stored FP16?

**Debugging / analysis.** No; activation-aware scaling can protect salient channels without a standard mixed-precision layout; implementations vary.

### Q1655. How do you choose AWQ vs GPTQ?

**Advanced design.** Compare end-task quality, calibration cost, kernel compatibility and latency using the same model/configuration.

## 07. FP8 format choices

### Q1656. What is FP8 format choices, and why does it matter?

**Fundamental.** FP8 uses a floating-point exponent and mantissa field with eight total bits; E4M3 and E5M2 trade precision for dynamic range.

### Q1657. How does FP8 format choices work in practice?

**Mechanism.** Scaling values preserves useful representability; format variants and accumulator precision differ by hardware/runtime.

### Q1658. Which format generally has wider exponent range, E4M3 or E5M2?

**Scenario / numerical.** E5M2 generally provides wider range but fewer mantissa bits; check the exact format variant.

### Q1659. Why can FP8 training still overflow or underflow?

**Debugging / analysis.** Poor scaling or rapid distribution shifts can push values outside representable range; higher precision accumulation does not recover already lost information.

### Q1660. How do you qualify an FP8 deployment?

**Advanced design.** Check hardware support for real FP8 kernels, track clipping and compare task quality and throughput with BF16.

## 08. NF4 codebook and uniform INT4

### Q1661. What is NF4 codebook and uniform INT4, and why does it matter?

**Fundamental.** NF4 uses nonuniform quantization levels designed for approximately normally distributed weights; uniform INT4 uses evenly spaced integer codes.

### Q1662. How does NF4 codebook and uniform INT4 work in practice?

**Mechanism.** NF4 storage typically includes block scales and dequantization to computation dtype; its codebook is not simply signed integer arithmetic.

### Q1663. Why might NF4 outperform uniform quantization on pretrained weights?

**Scenario / numerical.** More representational levels near common magnitudes can reduce error for approximately normal values.

### Q1664. Why does NF4 not guarantee fast inference?

**Debugging / analysis.** It may require dequantization and specialized kernels; memory savings alone do not imply lower latency.

### Q1665. How do you choose a format on an NPU?

**Advanced design.** Prioritize real supported operations and packing, test numerical fidelity, profile conversion costs and compare end-to-end performance.

## 09. Post-training quantization versus quantization-aware training

### Q1666. What is Post-training quantization versus quantization-aware training, and why does it matter?

**Fundamental.** PTQ quantizes an existing model without conventional retraining; QAT simulates quantization during adaptation to improve robustness.

### Q1667. How does Post-training quantization versus quantization-aware training work in practice?

**Mechanism.** QAT often uses fake quantization and a straight-through estimator for rounding, while retaining trainable higher-precision weights or selected parameters.

### Q1668. Your 4-bit PTQ model loses 10 accuracy points. What next?

**Scenario / numerical.** Try better calibration or mixed precision first, then evaluate QAT if retraining data and compute are available.

### Q1669. Why can fake-quantized training metrics differ from deployed results?

**Debugging / analysis.** Rounding, accumulator dtype, kernels and packing may differ; match the deployment quantizer and compare real outputs.

### Q1670. How do you plan a QAT experiment?

**Advanced design.** Start from a strong baseline, align quantization simulation to target kernels, monitor both quality and cost, and evaluate saved packed artifacts.

## 10. Weight-only versus weight-activation quantization

### Q1671. What is Weight-only versus weight-activation quantization, and why does it matter?

**Fundamental.** Weight-only modes compress stored weights, often compute using wider activations; weight-activation modes reduce both and can use integer or FP low-precision matrix multiplication.

### Q1672. How does Weight-only versus weight-activation quantization work in practice?

**Mechanism.** Weight-only primarily targets bandwidth and capacity; W8A8 or analogous formats may also increase operation throughput on supported hardware.

### Q1673. Why does W4A16 often benefit decode?

**Scenario / numerical.** Weight bandwidth can dominate low-batch decode; halving or quartering weight traffic helps when dequantization overhead is controlled.

### Q1674. Why might activation quantization hurt more on outliers?

**Debugging / analysis.** Dynamic hidden-state magnitudes and rare channels may saturate or reduce scale resolution; calibration and smoothing can help.

### Q1675. How do you compare W4A16 and W8A8 for workload selection?

**Advanced design.** Profile memory-bound decode and compute-heavy prefill separately, then compare quality and total serving cost at representative concurrency.

## 11. KV cache quantization precision

### Q1676. What is KV cache quantization precision, and why does it matter?

**Fundamental.** KV quantization changes the storage precision of attention keys and values, independent of compressed model weights.

### Q1677. How does KV cache quantization precision work in practice?

**Mechanism.** It reduces cache bytes and memory traffic but introduces errors in attention scores and weighted values; scaling may differ for K and V.

### Q1678. What theoretical cache reduction comes from FP16 to INT8?

**Scenario / numerical.** Approximately 2× before scale metadata and padding; actual capacity gain depends on implementation.

### Q1679. Why might long-context accuracy degrade disproportionately?

**Debugging / analysis.** Attention involves many stored positions and retrieval-sensitive scores; quantization can change which distant evidence is selected.

### Q1680. How do you qualify KV quantization?

**Advanced design.** Run long-context retrieval, multi-turn and generation tests at intended lengths; measure memory headroom, bandwidth and actual kernel support.

## 12. Layerwise precision sensitivity

### Q1681. What is Layerwise precision sensitivity, and why does it matter?

**Fundamental.** Some layers or tensors produce larger quality degradation under the same quantization error, motivating selective higher precision.

### Q1682. How does Layerwise precision sensitivity work in practice?

**Mechanism.** Measure sensitivity by quantizing subsets independently or using activation-weighted metrics; combine candidates under a memory budget.

### Q1683. If quantizing attention output projection causes severe degradation, what do you try?

**Scenario / numerical.** Keep that component at higher precision while quantizing others, and validate interactions across layers.

### Q1684. Why is raw weight MSE a weak standalone criterion?

**Debugging / analysis.** It ignores activations, nonlinear propagation, attention routing and task-specific consequences.

### Q1685. How do you formulate mixed precision allocation?

**Advanced design.** Minimize measured or estimated quality loss subject to storage/latency constraints, then verify joint assignments.

## 13. Magnitude pruning and recovery

### Q1686. What is Magnitude pruning and recovery, and why does it matter?

**Fundamental.** Pruning removes weights or structures considered less important; sparse representations only accelerate if supported by hardware and kernels.

### Q1687. How does Magnitude pruning and recovery work in practice?

**Mechanism.** Unstructured pruning can zero small magnitudes; structured pruning removes entire channels or heads and changes matrix shapes.

### Q1688. If 50% of weights are zero in a dense tensor, does storage halve?

**Scenario / numerical.** No, dense storage still allocates every element; sparse formats or structural compaction are necessary.

### Q1689. Why can immediate pruning degrade a pretrained transformer?

**Debugging / analysis.** Small weights can still cooperate in sensitive pathways; evaluate structured sensitivity and recovery training.

### Q1690. How do you decide between pruning and quantization?

**Advanced design.** Compare compatible runtime kernels, effective memory reduction, latency and quality; combine only when the joint format is accelerated.

## 14. Structured sparsity constraints

### Q1691. What is Structured sparsity constraints, and why does it matter?

**Fundamental.** Structured sparsity restricts zeros to a pattern such as N:M in groups, permitting predictable storage and compute kernels.

### Q1692. How does Structured sparsity constraints work in practice?

**Mechanism.** A 2:4 scheme retains up to two of each four eligible elements according to hardware-specific layout rules.

### Q1693. How many nonzero values are allowed across 1024 weights under 2:4 sparsity?

**Scenario / numerical.** At most 512 if all groups satisfy the specified pattern; metadata still costs space.

### Q1694. Why might nominal sparse speedup fail?

**Debugging / analysis.** Unsupported shapes, format conversion, bandwidth overhead and non-sparse layers reduce end-to-end gain.

### Q1695. How would you validate sparse inference?

**Advanced design.** Check every eligible group's pattern, compare logits and profile actual sparse kernel execution against dense baselines.

## 15. Compression release gates

### Q1696. What is Compression release gates, and why does it matter?

**Fundamental.** Compression is acceptable only when its memory and latency savings satisfy downstream quality, safety and operational thresholds.

### Q1697. How does Compression release gates work in practice?

**Mechanism.** Freeze a baseline and run matched end-task and systems benchmarks, including edge cases that may amplify approximation errors.

### Q1698. A compressed model is 30% faster but exact-match drops 3 points. Ship?

**Scenario / numerical.** Only if predefined quality gates, cost objectives and risk requirements permit it; otherwise adjust precision or reject.

### Q1699. Why can perplexity remain similar while structured output reliability drops?

**Debugging / analysis.** Average token likelihood can mask failures in rare delimiters, schema tokens and decision-critical outputs.

### Q1700. How do you design rollback for a quantized model?

**Advanced design.** Version packed weights, kernel requirements and calibration metadata; canary traffic and keep a compatible validated baseline ready.

## Deep-dive laboratory: affine quantization and effective bits

Signed symmetric integer quantization uses $q=\operatorname{clip}(\operatorname{round}(w/s),q_{\min},q_{\max})$ and $\widehat w=sq$. The ideal in-range rounding error is at most $s/2$. Saturation can cause larger errors. For $128$ weights in groups of $32$, four-bit codes take $64$ bytes and four FP16 scales take $8$ bytes. The total is $72$ bytes, or $4.5$ bits per weight before padding and zero points.

```mermaid
flowchart LR
 A["FP weights"] --> B["Representative calibration"]
 B --> C["Choose scales and format"]
 C --> D["Pack integer or FP codes"]
 D --> E["Target kernel"]
 E --> F["Quality and latency gates"]
```

```python
def quantize(x,s):
    q=max(-127,min(127,round(x/s)))
    return q,q*s
q,w=quantize(.42,.01)
assert q==42 and abs(w-.42)<1e-12
assert quantize(2.,.01)[0]==127
effective_bits=(128*4+4*16)/128
assert effective_bits==4.5
```

Inference speed depends on actual packed kernel support, activation dtype, memory bandwidth, shape and conversion overhead. A 4-bit artifact is not by itself evidence of 4× speed. Run quantized versus original logits and end-task metrics, including long-context, structured output and precision-sensitive cases.

