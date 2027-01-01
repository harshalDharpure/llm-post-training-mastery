# One-day interview deep dive: post-training and LLM systems

This independent interview guide focuses on SFT, preference optimization, distillation, evaluation, and serving. Work through examples on paper, explain the answers aloud, and use the linked chapters for additional practice.

## How to use your day

For 12 focused hours: fundamentals and SFT 90 minutes; data and LoRA 90; RLHF and PPO 90; DPO and GRPO 90; distillation 60; evaluation 90; vLLM 90; accuracy and system design 60; mock interview 60. Take breaks and protect sleep. If time is shorter, prioritize SFT, LoRA, DPO, evaluation, distillation and the end-to-end scenario. The numerical examples below are illustrative.

```mermaid
flowchart TD
 A["Business task and constraints"] --> B["Independent baseline and error analysis"]
 B --> C{"What fails?"}
 C -->|"Missing current evidence"| D["Retrieval and verification"]
 C -->|"Task behavior"| E["Curated SFT"]
 C -->|"Preference tradeoffs"| F["DPO or reward-based RL"]
 C -->|"Verifiable reasoning"| G["Online RL with verifier"]
 D --> H["Evaluation and regression gates"]
 E --> H
 F --> H
 G --> H
 H --> I["Distill or quantize if needed"]
 I --> J["Serve, benchmark, monitor"]
```

Evaluation is continuous; the branches can be combined and are not mandatory sequential stages.

## 1. Foundations and SFT

### Practice 1. What is the difference between pretraining, continued pretraining, SFT and preference optimization?

An autoregressive model learns $p_\theta(x_t\mid x_{<t})$. Pretraining fits next-token prediction to broad data; it learns language and many capabilities but is not explicitly optimized to obey a user's intent. Continued pretraining uses additional unlabeled domain text, useful when the model lacks domain language or knowledge. SFT uses curated prompt–response demonstrations to teach desired behavior. Preference optimization uses comparisons or rewards to improve characteristics such as helpfulness, correctness or style. None guarantees factual accuracy; retrieval and verification may be better for changing facts.

**Interview follow-up:** a semiconductor model that understands documents but produces invalid JSON is a candidate for SFT and schema validation. If it lacks terminology, compare continued pretraining as well. If it needs today's component prices, retrieve current authoritative data rather than relying solely on weights.

### Practice 2. Explain causal attention, teacher forcing and completion-only loss.

In causal attention, each position may attend to itself and earlier positions, never future positions. In teacher forcing, the correct previous tokens are supplied during training, permitting parallel computation across positions. At generation, previous tokens are model outputs, so errors can compound.

For prompt $x$, response $y$, and response-token mask $m_t$, a common token-average objective is

$$
L=-\frac{\sum_t m_t\log p_\theta(y_t\mid x,y_{<t})}{\sum_t m_t}.
$$

The prompt remains visible as context even when its labels are ignored. Attention masks govern visibility; loss masks govern which targets contribute gradients. Frameworks commonly use `-100` for ignored labels. The training code normally shifts logits and labels for next-token prediction; verify this contract before manually shifting. Include the intended end-of-turn token in supervision where appropriate.

**Worked example:** target probabilities 0.8, 0.5 and 0.25 give summed NLL $-\ln(0.8\cdot0.5\cdot0.25)=2.3026$ nats and token-mean loss 0.7675. A lower training loss alone does not demonstrate better task accuracy.

### Practice 3. How do you construct and debug a reliable SFT dataset?

Collect permitted, representative examples; remove secrets and near duplicates; validate factual and format correctness; group related documents, users or conversations before splitting; and reserve an untouched test set. Preserve role boundaries using the model's actual chat template. Decide whether to supervise all assistant turns or just the final one; do not train on user or tool-result text unless intended. Inspect decoded tokens and label masks manually, including truncation and end-of-turn markers.

Packing combines short examples to reduce padding. If unrelated examples share a packed sequence, use an implementation that enforces the intended attention boundaries and handles positions correctly; an EOS token alone does not prevent cross-example attention. For multi-turn data verify that earlier assistant answers are correct if they are supervised.

**Debugging decreasing loss but worse quality:** first reproduce the same evaluation on the base checkpoint, inspect chat templates and generation parameters, then check label shifting/masks, train-validation leakage, truncation, task mix and hyperparameters. Compare checkpoints, general capability and task slices; fix the measured cause rather than immediately increasing the learning rate.

### Practice 4. What do batch size, learning rate and accumulation actually change?

For equal per-worker microbatches, effective batch in sequences is `microbatch × accumulation steps × data-parallel workers`. With 2 sequences, 8 accumulation steps and 4 workers, it is 64 sequences per optimizer step. With variable lengths, count supervised tokens too: 64 sequences do not imply a constant token count. When averaging losses across microbatches or workers with unequal valid-token counts, weight by token counts to reproduce the intended global token-average loss. Accumulation reduces peak activation memory relative to an equivalent large microbatch but does not reduce total work.

Choose learning rate and epochs by controlled validation and early checkpoints; no fixed range is universally correct. Too high a learning rate may destabilize training and erase general skills; too many epochs may overfit. Record seeds, software versions, model and dataset revisions, token counts, optimizer state and template.

### Practice 5. What is catastrophic forgetting and how do you detect it?

Adaptation can improve the target task while degrading previously useful behavior. Causes include narrow data, aggressive updates and distribution mismatch. Measure target performance and a fixed suite of general, safety and original-domain tests before and after training. Experiment with lower learning rate, earlier stopping, representative replay or a broader data mix. LoRA can reduce the number of updated parameters but does not guarantee freedom from forgetting.

More practice: [SFT Q276–425](../training/supervised-fine-tuning.md), [data Q426–525](../training/training-and-synthetic-data.md).

## 2. LoRA, QLoRA and training memory

### Practice 6. How does LoRA work and what does rank mean?

For a frozen matrix $W_0\in\mathbb R^{d_{out}\times d_{in}}$, train $A\in\mathbb R^{r\times d_{in}}$ and $B\in\mathbb R^{d_{out}\times r}$ with $W=W_0+(\alpha/r)BA$. The update has rank at most $r$. This is an empirical parameter-efficient constraint, not proof that every task has a low-rank solution. Rank controls capacity; alpha controls scaling, and changing rank or scaling changes optimization. Apply adapters to selected attention and/or MLP projections and test the tradeoff.

For a 4096 × 4096 matrix, full tuning has 16,777,216 weights. Rank 16 uses $16(4096+4096)=131,072$ adapter weights, 0.78125% of that matrix. This is **per matrix**, not the whole model. Typically one factor is initialized to zero so the initial adapter update is zero; the zero-initialized factor receives gradients first, while the other can initially have zero gradient.

LoRA saves gradient and optimizer-state memory, but activations and forward computation through the base model still matter. A merged adapter can reduce separate adapter computation for compatible dense weights; validate numerical parity and model/tokenizer version.

### Practice 7. How is QLoRA different from LoRA and inference quantization?

QLoRA keeps a quantized frozen base and trains higher-precision adapters, backpropagating through operations involving the base. NF4 uses nonuniform levels designed for approximately normally distributed weights; double quantization compresses quantization constants. Actual compute precision, quantization metadata and supported kernels depend on the implementation. Standard low-bit inference can quantize weights without any adapter training. Quantization errors can change quality; evaluate the exact served checkpoint and hardware. Merging into or requantizing a low-bit model can introduce additional error.

### Practice 8. Can a 7B model fit on a 24 GB GPU?

For inference, raw BF16 weights are approximately $7\cdot10^9\cdot2=14$ billion bytes, about 13.04 GiB. This may fit, but KV cache, runtime buffers, activations, other processes and the distinction between GB and GiB decide actual capacity. For a common illustrative full-Adam setup, 2 bytes each for model weights and gradients plus 4 bytes each for FP32 master weights and two moments is 16 bytes/parameter: about 112 GB decimal for 7B parameters before activations and overhead. Other optimizers, mixed-precision implementations and sharding have different accounting. QLoRA reduces frozen-weight and trainable optimizer storage, but long sequences can still OOM due to activations.

More practice: [PEFT Q526–675](../training/parameter-efficient-fine-tuning.md), [distributed training](../training/distributed-training.md).

## 3. RLHF and PPO

### Practice 9. Explain traditional RLHF end to end.

1. Train or select an SFT policy and freeze a reference checkpoint.
2. Sample candidate responses for prompts; label preferred and rejected answers with a clear rubric and quality checks.
3. Train a reward model on preference comparisons; validate on independent comparisons and adversarial examples.
4. Generate fresh policy rollouts and optimize reward with an RL algorithm, commonly PPO, while controlling drift from the reference.
5. Select using independent task, human and safety evaluations, not reward alone.

The policy generates text, the reward model scores it, the reference supplies a regularization baseline, and a critic estimates returns in typical PPO implementations. Some components can share weights or be implemented differently. A conceptual objective is $\max_\theta E_{y\sim\pi_\theta}[r(x,y)]-\beta D_{KL}(\pi_\theta(\cdot\mid x)\Vert\pi_{ref}(\cdot\mid x))$; expectation over prompts is implicit. A larger KL coefficient usually discourages drift more strongly in this RL objective.

### Practice 10. How is a reward model trained? What can go wrong?

For chosen $y_w$ and rejected $y_l$, Bradley–Terry models $P(\mathrm{choose}\ y_w\mid x,y_w,y_l)=\sigma(r_w-r_l)$, giving loss $-\log\sigma(r_w-r_l)$. If rewards are 2 and 0, predicted preference probability is 0.8808 and loss 0.1269. The scores are relative: adding the same constant to both scores changes neither prediction nor loss. The model learns annotator preferences, which may disagree with truth or contain length and style bias.

If reward rises while human quality falls, suspect reward overoptimization or distribution shift. Inspect sampled outputs and held-out comparisons, stratify by length and difficulty, compare KL and output diversity, and use calibrated human and verifiable checks. Improving a proxy is not proof of improving the actual objective.

### Practice 11. Explain PPO clipping and advantage with numbers.

The advantage estimates how much better an action was than a baseline. PPO compares the new policy with the **old rollout policy** using $\rho_t=\pi_\theta(a_t\mid s_t)/\pi_{old}(a_t\mid s_t)$ and maximizes

$$
E[\min(\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)].
$$

For $A=2$, $\epsilon=0.2$ and $\rho=1.5$, the terms are 3.0 and 2.4, so the objective is 2.4. For $A=-2$ and $\rho=0.5$, the terms are -1.0 and -1.6, so the objective is -1.6. Clipping limits incentives in these directions; it is not a hard bound on the actual policy ratio or KL. The old policy in the ratio and the frozen reference used for KL are different concepts. Typical implementations also train a value model and may use entropy bonuses and generalized advantage estimation.

**GAE intuition:** $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$ and $\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$. Lower $\lambda$ emphasizes bootstrapping; higher $\lambda$ uses longer observed returns and often trades bias for variance.

More practice: [RLHF](../alignment/reward-modeling-and-rlhf.md), [PPO](../alignment/ppo-and-policy-gradients.md).

## 4. DPO, GRPO and reasoning

### Practice 12. Derive the intuition behind DPO. Why is there no explicit reward model?

For a fixed prompt, the optimizer of a KL-regularized reward objective has the form $\pi^*(y\mid x)\propto\pi_{ref}(y\mid x)e^{r(x,y)/\beta}$. Rearranging gives $r(x,y)=\beta\log[\pi^*(y\mid x)/\pi_{ref}(y\mid x)]+\beta\log Z(x)$. The prompt-dependent normalization cancels in a pairwise reward difference. Substituting this expression into a Bradley–Terry preference likelihood gives the DPO loss:

$$
L=-\log\sigma\left(\beta\left[(\log\pi_\theta(y_w\mid x)-\log\pi_{ref}(y_w\mid x))-(\log\pi_\theta(y_l\mid x)-\log\pi_{ref}(y_l\mid x))\right]\right).
$$

The learned policy's reference-relative log probabilities parameterize an implicit reward, so standard offline DPO needs no separately trained reward model or online PPO rollouts. This derivation assumes the chosen preference model and KL-regularized formulation; it does not mean any dataset or preference is correct. The reference is usually a frozen SFT checkpoint.

If both reference log probabilities are -3, and policy chosen/rejected log probabilities are -2 and -4, the margin is 2. With $\beta=0.1$, loss is $-\log\sigma(0.2)=0.5981$. If policy equals reference, margin is zero and loss is $\log2\approx0.6931$, but gradients can still be nonzero. DPO increases the relative chosen-versus-rejected margin; both absolute likelihoods can fall. Beta influences both scale and effective regularization under the derivation, so avoid claiming a universal monotonic outcome without specifying the setup and optimization.

### Practice 13. When do you choose SFT, DPO, PPO or GRPO?

| Method | Supervision | Reason to choose | Main limitation |
|---|---|---|---|
| SFT | Demonstrations | Teach task and output format | Imitates errors and lacks explicit comparative objective |
| Offline DPO | Chosen/rejected pairs | Simpler preference training without online RL | Restricted by preference-data coverage and label quality |
| PPO-based RLHF | Reward and fresh rollouts | Optimize complex preferences on current policy outputs | Reward exploitation and rollout/critic complexity |
| GRPO/RLVR | Groups of samples and reward/verifier | Explore tasks with reliable automatic checks | Verifier loopholes, sparse rewards and rollout cost |

These are options rather than a fixed maturity ladder. Evaluate the simplest viable method against identical baselines and resource constraints.

### Practice 14. How does GRPO calculate a learning signal?

Sample several answers to the same prompt, score them, and compare each score with the group. One common illustrative advantage is $A_i=(r_i-\bar r)/(\mathrm{std}(r)+\epsilon)$; exact normalization, clipping and KL terms vary by implementation. For rewards [1, 0, 1, 0], population mean and standard deviation are 0.5, yielding approximately [1, -1, 1, -1] when epsilon is tiny. Sample-standard-deviation conventions produce different numbers. If all rewards match, the relative reward advantages are zero; other terms, such as a configured KL term, may still have gradients. GRPO typically avoids a separately trained critic, not the cost of multiple rollouts.

RLVR uses automatically checkable rewards, such as code tests or exact mathematical answers. An outcome verifier may reward a correct final answer without proving the reasoning is sound. A process reward evaluates intermediate steps but requires reliable step labels or checks. Guard against weak tests, parser exploits and solutions that game the verifier; keep hidden tests and human audits.

More practice: [DPO](../alignment/direct-preference-optimization.md), [GRPO](../alignment/grpo-and-verifiable-rewards.md).

## 5. Distillation

### Practice 15. What is distillation and why can soft targets help?

Distillation trains a student to imitate a teacher, often to reduce inference cost. Sequence distillation trains on teacher-generated answers; logit distillation matches token distributions; feature distillation compares internal representations, sometimes through learned projections. Soft distributions convey information about alternatives that a one-hot target omits. They also transfer teacher mistakes and biases, so filter using reliable checks and evaluate independently.

For compatible token vocabularies and aligned contexts, define $q_T=\mathrm{softmax}(z_{teacher}/T)$ and $p_T=\mathrm{softmax}(z_{student}/T)$. A common loss is

$$
L=\alpha T^2D_{KL}(q_T\Vert p_T)+(1-\alpha)L_{CE}.
$$

$T>1$ softens distributions. The $T^2$ factor compensates approximately for temperature-dependent gradient shrinkage; it is a convention, not a guarantee of matching gradient magnitudes in every setup. Forward KL penalizes a student for missing teacher-supported probability mass; reverse KL tends to penalize student mass in regions the teacher rates unlikely. The mode-covering/mode-seeking shorthand depends on model capacity and distributions.

**Numerical example:** teacher [0.8, 0.2], student [0.5, 0.5], $T=1$: $D_{KL}=0.8\ln(1.6)+0.2\ln(0.4)\approx0.1927$ nats. The teacher's entropy is not part of the student's gradient when the teacher is frozen.

### Practice 16. How would you distill a 70B teacher into a 7B model?

Define the task, latency budget, allowed teacher access and licensing. Establish teacher and student baselines on a held-out distribution. Sample diverse representative prompts, generate teacher answers, filter with executable tests, trusted evidence or expert review, and deduplicate against evaluation. Train the student using answer-level SFT; if aligned teacher logits are available, test token-level KL too. Different tokenizers make direct token-index KL invalid without a principled alignment; sequence-level distillation remains an option. If permitted, compare offline teacher outputs with on-policy student contexts and teacher corrections. Evaluate factuality, task accuracy, safety, latency and cost, including slices where the student loses to the teacher. A student can exceed the teacher on a narrow benchmark with better labels or specialization, but that is not guaranteed.

More practice: [distillation Q1201–1350](../training/knowledge-distillation.md).

## 6. Evaluation and research

### Practice 17. How do you tell whether a fine-tune really improved the model?

Define the target population, primary metric and minimum meaningful gain before experiments. Split by the source of dependence—customer, document, repository or time—not merely individual rows. Build development and untouched test sets. Freeze the prompt template, decoding, model revision, evaluator, tools and timeouts for comparable runs. Track task outcomes and general, safety, subgroup and latency regressions. Use examples from observed failures to define slices; do not repeatedly tune on the final test.

For paired comparisons, evaluate both models on the same examples. If 100 independent cases contain 20 where only B succeeds and 8 where only A succeeds, B's accuracy gain is 12 percentage points. The difference is based on paired outcomes, not two independent samples. Use paired bootstrap confidence intervals or an appropriate paired test; resample at the independent cluster level if cases share users or documents. The number alone does not establish significance or business importance.

For generated code, $\mathrm{pass@k}=1-\binom{n-c}{k}/\binom nk$, for $n$ sampled outputs, $c$ passing, and $k\le n$, assuming a suitable sampling procedure. With $n=10,c=2,k=2$, pass@2 = $1-28/45=0.3778$. It estimates the probability of at least one passing sample, not the fraction of outputs that pass.

### Practice 18. How should an LLM judge be used?

Use a specific rubric, blind model identity where possible, randomize and swap answer order, and calibrate to independent human ratings on representative cases. Measure agreement and inspect disagreements by task and length. Judges may prefer their own style, verbosity or the first answer. A judge is a measurement instrument, not ground truth; use execution, deterministic checks and expert review where possible. Record judge version and prompt, and avoid using the same judge as the sole training reward and final evaluator.

### Practice 19. What is a useful ablation?

An ablation changes one important factor while controlling others. Example: compare identical SFT runs with and without synthetic data under a fixed token budget, then break down by domain and difficulty. Repeat seeds where feasible and report compute, uncertainty and failure examples. Equal epochs are not necessarily equal compute when dataset sizes differ. A single improved score without a baseline, uncertainty or error analysis does not establish why a method worked.

More practice: [evaluation](../evaluation/evaluation-benchmarks-and-safety.md), [research design](../engineering/research-and-system-design.md).

## 7. vLLM, quantization and inference

### Practice 20. Explain prefill, decode, KV cache and continuous batching.

Prefill processes prompt tokens, produces the first output distribution and stores past keys and values. Decode generates subsequent tokens autoregressively while reusing those cached keys and values. Prefill is often compute-heavy; decode at low batch sizes is often limited by memory bandwidth, but actual bottlenecks depend on hardware and workload. Continuous batching admits and removes requests as they progress so finished sequences need not keep occupying a static batch.

For $L$ layers, $H_{kv}$ KV heads, head size $d_h$, $N$ total cached tokens across active sequences and $b$ bytes per element:

$$
M_{KV}=2LH_{kv}d_hNb.
$$

The factor 2 represents keys and values. For 32 layers, 8 KV heads, head dimension 128, BF16 cache, and 4096 tokens: $2\cdot32\cdot8\cdot128\cdot4096\cdot2=536,870,912$ bytes = 512 MiB per sequence. Eight such independent sequences need approximately 4 GiB, excluding metadata, fragmentation, weights and workspaces. Shared prefixes, cache precision, sliding windows and parallel sharding can change the actual allocation. GQA uses fewer KV heads than query heads, saving cache relative to full multi-head attention.

### Practice 21. What are PagedAttention, FlashAttention and prefix caching?

PagedAttention organizes KV cache into logical blocks mapped to physical blocks, reducing the need for large contiguous allocations and enabling flexible sharing. It does not eliminate KV memory or all fragmentation; partially filled blocks still waste space. FlashAttention is an IO-aware exact attention algorithm that reduces memory traffic and avoids materializing the full attention matrix in high-bandwidth memory; dense attention's arithmetic remains quadratic in sequence length. Prefix caching reuses eligible KV blocks for matching token prefixes, potentially reducing repeated prefill. Cache hits depend on exact compatible inputs and implementation; measure benefit under the actual request distribution.

### Practice 22. How do you benchmark serving and debug latency?

Measure time to first token (TTFT), inter-token latency or time per output token, end-to-end latency, request throughput, input/output token throughput, error rate and GPU memory. Report p50/p95/p99, concurrency, arrival pattern, prompt/output length distributions, cache hit rate, hardware, quantization, engine version and decoding settings. Warm up and use realistic traffic; compare systems at the same quality and SLO. Higher throughput under overload may coexist with unacceptable queueing and tail latency.

For high TTFT, inspect queueing, long prefills and prefix-cache misses. For slow decode, inspect memory bandwidth, batch size, model size and output length. For OOM despite 4-bit weights, calculate KV and temporary buffers; reduce concurrency/context or adjust cache configuration after measurement. Speculative decoding uses a draft model and verifies proposals with the target; acceptance and overhead determine speedup, and exactness depends on the specific algorithm and implementation.

More practice: [vLLM](../serving/vllm-inference.md), [compression](../serving/quantization-and-compression.md).

## 8. Accuracy, Text-to-SQL and deployment

### Practice 23. How do RAG, SFT, memory tuning and verification differ?

RAG supplies retrieved evidence at inference, useful for frequently changing or attributable facts; retrieval can still miss or surface misleading context. SFT changes behavior and can encode knowledge, but updates and provenance are harder. Memory tuning is a family of techniques for encoding specific facts in weights/adapters; it does not guarantee exact recall or prevent interference. A mixture-of-memory-experts approach routes queries to specialized memory components; routing errors and scale, updates and evaluation must be measured. Exact product implementation details vary; consult the provider's current materials. Self-reflection can catch errors but can also confidently repeat them; independent retrieval, execution or a verifier is stronger evidence when available.

### Practice 24. Design an accurate Text-to-SQL assistant.

Retrieve the relevant schema, relationships and business definitions; generate SQL; validate schema identifiers and syntax; execute with read-only, least-privilege access, timeouts and resource limits; compare results or ask for clarification; and return an interpretable answer. Test with databases containing edge cases, not only exact string match: multiple SQL strings may be equivalent, while matching one database instance can hide semantic errors. Measure execution accuracy, semantic correctness across fixtures, safety, clarification quality and latency. Synthetic SQL examples require schema validation and execution checks; split by schema or database to test generalization.

### Practice 25. How would you launch a post-training initiative from zero?

Start with a representative high-value task and measurable quality, safety, latency and budget thresholds. Create a versioned, leakage-resistant evaluation set and establish baseline model plus retrieval performance. Compare a small number of licensed models, inspect errors and estimate hardware requirements. Curate SFT data, run a small LoRA baseline, then test DPO or verifiable RL only if the failure and supervision justify it. Evaluate held-out slices and regressions after every stage. Distill or quantize only when serving constraints require it, and re-evaluate the exact artifact. Benchmark under realistic load, run a limited canary with monitoring and rollback, and collect reviewed feedback for the next iteration. Document dataset provenance, experiment configs, artifacts, failure cases and decisions.

**Mock follow-ups:** What would you do with no preference labels? Start with demonstrations and human rubric collection. Reward goes up but quality down? Audit proxy exploitation and stop selection by reward alone. Quality rises but p95 latency fails? Profile serving and evaluate smaller/quantized models at the same quality target. A stakeholder asks for 100% accuracy? Define the risk, abstention and escalation path; report measured coverage and errors.

More practice: [accuracy and memory tuning](../evaluation/accuracy-and-memory-tuning.md), [course guides](../../README.md#course-guides).

## 9. Rapid oral practice

Answer each in 60–90 seconds without notes, then explain one failure and one measurement: (1) SFT labels and masking; (2) LoRA rank and memory; (3) reward-model pairwise loss; (4) PPO ratio versus reference KL; (5) DPO derivation and initial loss; (6) GRPO equal-reward groups; (7) teacher–student loss and tokenizer mismatch; (8) paired evaluation and leakage; (9) KV cache sizing and PagedAttention; (10) end-to-end system and release gates. If you have not run an experiment yourself, describe it as a proposed experiment rather than personal experience.

## Sources for further study

- [LoRA](https://arxiv.org/abs/2106.09685); [QLoRA](https://arxiv.org/abs/2305.14314); [InstructGPT](https://arxiv.org/abs/2203.02155).
- [PPO](https://arxiv.org/abs/1707.06347); [DPO](https://arxiv.org/abs/2305.18290); [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300).
- [Knowledge distillation](https://arxiv.org/abs/1503.02531); [HumanEval and pass@k](https://arxiv.org/abs/2107.03374).
- [PagedAttention](https://arxiv.org/abs/2309.06180); [FlashAttention](https://arxiv.org/abs/2205.14135); [vLLM documentation](https://docs.vllm.ai/).
- See the four existing course guides for provider links. Verify current course content, model licensing and library APIs against their official sources.
