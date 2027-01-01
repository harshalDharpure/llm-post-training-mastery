# LLM post-training formula sheet and interview practice
For one day of review, start with SFT, LoRA and QLoRA, RLHF and preference optimization, distillation, and evaluation. Then work through inference and factual accuracy examples.

Before moving to the next topic, explain it aloud using four steps: what problem it solves, the mechanism or objective, one numerical example, and one failure to test. For expanded model answers and worked calculations, use the [interview deep dive](interview-deep-dive.md) together with the detailed sections in each course guide.

## A. 12-hour study plan (breaks and sleep outside study time)

| Duration | Topic | File |
|---:|---|---|
| 45 min | Transformer, tokenization, likelihood and loss | Q1–200 selective ★ |
| 75 min | SFT, data, templates and masking | Course 3 |
| 60 min | LoRA/QLoRA and training memory | Course 3/4 |
| 90 min | RM, RLHF, PPO and GAE | Course 4 |
| 75 min | DPO derivation and alternatives | Course 3 |
| 45 min | GRPO/RLVR and verifiers | Course 4 |
| 60 min | Teacher-student distillation | [Distillation supplement](distillation-evaluation-and-research.md#part-a--knowledge-distillation) |
| 75 min | Evaluation, ablation and release | [Model evaluation](distillation-evaluation-and-research.md#part-b--model-evaluation-and-experimentation) |
| 60 min | KV cache, vLLM, quantization | Course 2 |
| 45 min | Accuracy, hallucinations, SQL, memory tuning | Course 1 |
| 30 min | Distributed training/debug | Course 4 |
| 60 min | Oral scenario mock | [Research scenarios](distillation-evaluation-and-research.md#part-c--research-leadership-interview-scenarios) |
| **720 min** | **12 hours** | Prioritize post-training |

Use the Oral check column without notes at the end of each block. If you cannot give the mechanism, calculate the example and name the first diagnostic, return to the linked answers before moving on.

| Topic | Oral check | Where to study |
|---|---|---|
| SFT and data | Draw shifted inputs and labels, then compute NLL and explain token weighting. | [SFT Q276–285](../training/supervised-fine-tuning.md#q276-what-is-instruction-response-sft-and-why-does-it-matter), [Nexusflow/UW](../courses/llm-post-training.md#8-detailed-interview-questions-and-worked-cases) |
| PEFT | Calculate adapter parameters and distinguish weights, optimizer states and activations. | [LoRA and QLoRA](../training/parameter-efficient-fine-tuning.md) |
| RLHF and PPO | Draw actor, reference, reward model and critic. Solve clipping for both advantage signs. | [AMD](../courses/fine-tuning-and-reinforcement-learning.md#9-detailed-interview-questions-and-worked-cases) |
| DPO and GRPO | Compute a reference-relative margin and a normalized group advantage. Explain zero-margin DPO and equal-reward GRPO. | [DPO](../alignment/direct-preference-optimization.md), [GRPO](../alignment/grpo-and-verifiable-rewards.md) |
| Distillation and evaluation | Choose a target for mismatched tokenizers. Design a paired comparison and explain test leakage. | [Distillation](../training/knowledge-distillation.md), [evaluation](../evaluation/evaluation-benchmarks-and-safety.md) |
| Inference | Size BF16 KV cache, explain page allocation and diagnose high TTFT. | [Red Hat](../courses/efficient-llm-inference.md#10-detailed-interview-questions-and-worked-cases), [advanced Transformer Q51–100](../foundations/transformer-internals.md) |
| Accuracy and research | Diagnose a wrong SQL result, then propose the first experiment you would run on a new team. | [Lamini/Meta](../courses/improving-llm-accuracy.md#9-detailed-interview-questions-and-worked-cases), [research design](../engineering/research-and-system-design.md) |

## B. Formula sheet — reproduce on whiteboard

### Language modeling and loss

**Sequence probability**

```math
P(x_{1:T})=\prod_{t=1}^{T}p(x_t\mid x_{<t})
```

**Negative log-likelihood (NLL)**

```math
\mathcal{L}_{\mathrm{NLL}}=-\sum_t\log p_t
```

**Softmax**

```math
p_i=\dfrac{e^{z_i-m}}{\sum_j e^{z_j-m}},\quad m=\max_j z_j
```

**Log-sum-exp**

```math
\mathrm{LSE}(z)=m+\log\sum_j e^{z_j-m}
```

**Cross-entropy gradient**

```math
\dfrac{\partial\mathcal{L}_{\mathrm{CE}}}{\partial z_i}=p_i-y_i
```

**Entropy**

```math
H(P)=-\sum_i p_i\log p_i
```

**KL divergence**

```math
D_{\mathrm{KL}}(P\Vert Q)=\sum_i p_i\log\dfrac{p_i}{q_i}
```

**Cross-entropy identity**

```math
H(P,Q)=H(P)+D_{\mathrm{KL}}(P\Vert Q)
```

**Perplexity**

```math
\mathrm{PPL}=\exp\!\left(-\dfrac{1}{N}\sum_{t=1}^{N}\log p_t\right)
```

**SFT**

```math
\mathcal{L}_{\mathrm{SFT}}=-\dfrac{\sum_t m_t\log p_t}{\sum_t m_t}
```

### Transformer architecture

**Attention**

```math
\mathrm{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_h}}+M\right)V
```

**RoPE**

```math
R_m^\top R_n=R_{n-m}
```

**RMSNorm**

```math
y_i=\dfrac{\gamma_i x_i}{\sqrt{d^{-1}\sum_{j=1}^{d}x_j^2+\epsilon}}
```

**MHA weights**

```math
4d^2
```

**SwiGLU weights**

```math
3d\,d_{\mathrm{ff}}
```

### Fine-tuning and optimization

**LoRA**

```math
W_{\mathrm{eff}}=W_0+\dfrac{\alpha}{r}BA
```

**LoRA parameter count**

```math
r(d_{\mathrm{in}}+d_{\mathrm{out}})
```

**Effective batch**

```math
B_{\mathrm{eff}}=B_{\mathrm{micro}}\,G_{\mathrm{accum}}\,N_{\mathrm{DP}}
```

**Gradient clipping**

```math
g_{\mathrm{clip}}=g\min\!\left(1,\dfrac{c}{\lVert g\rVert_2}\right)
```

**Adam**

```math
\theta_{t+1}=\theta_t-\eta\dfrac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}
```

**AdamW**

```math
\theta_{t+1}=(1-\eta\lambda)\theta_t-\eta\dfrac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}
```

### Reward modeling and preference optimization

**Reward model loss (RM)**

```math
\mathcal{L}_{\mathrm{RM}}=-\log\sigma(r_{\mathrm{chosen}}-r_{\mathrm{rejected}})
```

**RLHF objective**

```math
J(\theta)=\mathbb{E}_{y\sim\pi_\theta}[r(x,y)]-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
```

**PPO ratio**

```math
\rho_t=\dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
```

**PPO clipped objective**

```math
\min\!\left(\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\right)
```

**GAE**

```math
\widehat A_t=\sum_{\ell\geq 0}(\gamma\lambda)^\ell\delta_{t+\ell}
```

**DPO margin**

```math
\Delta=(\ell_{\theta,w}-\ell_{\theta,l})-(\ell_{\mathrm{ref},w}-\ell_{\mathrm{ref},l})
```

**DPO**

```math
\mathcal{L}_{\mathrm{DPO}}=-\log\sigma(\beta\Delta)
```

**GRPO**

```math
A_i=\dfrac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)+\epsilon}
```

### Distillation and embeddings

**Knowledge distillation (KD)**

```math
\mathcal{L}_{\mathrm{KD}}=(1-\alpha)\mathcal{L}_{\mathrm{CE}}+\alpha T^2 D_{\mathrm{KL}}(q_T\Vert p_T)
```

**Cosine similarity**

```math
\cos(a,b)=\dfrac{a^\top b}{\lVert a\rVert_2\lVert b\rVert_2}
```

**InfoNCE**

```math
\mathcal{L}_{\mathrm{NCE}}=-\log\dfrac{e^{s_+/\tau}}{\sum_j e^{s_j/\tau}}
```

### Inference and evaluation

**KV cache size in bytes**

```math
M_{\mathrm{KV}}=2LH_{\mathrm{KV}}d_h\,s\sum_b T_b
```

**Raw weights**

```math
M_{\mathrm{weights}}=N_{\mathrm{params}}\dfrac{b_{\mathrm{weight}}}{8}
```

**Roofline**

```math
P_{\mathrm{bound}}=\min(P_{\mathrm{peak}},\,\mathrm{BW}\cdot I)
```

**Dense pretraining FLOPs**

```math
C\approx 6ND
```

**pass@k**

```math
1-\dfrac{\binom{n-c}{k}}{\binom{n}{k}}
```

**F1**

```math
F_1=\dfrac{2PR}{P+R}
```

In the formula sheet, $p_t$ is the probability of the target token and $m_t$ is its loss mask. For DPO, $\ell_{\theta,w}$ and $\ell_{\theta,l}$ are the policy’s chosen and rejected completion log probabilities. The reference scores use the same prompts and completions. Distillation uses teacher probabilities $q_T$ and student probabilities $p_T$ at temperature $T$. KV size uses $s$ bytes per cache value, and raw weight size uses $b_{\mathrm{weight}}$ bits per parameter.

## C. Solved whiteboard numericals

1. **SFT masked token loss.** With response target probabilities $(0.8,0.4,0.5)$, mean NLL is $-\tfrac13\ln(0.8\cdot0.4\cdot0.5)\approx0.61086$ nats. Perplexity is $e^{0.61086}\approx1.842$.
2. **One LoRA projection.** With $d=4096$ and $r=16$, the two factors have $2dr=131{,}072$ parameters. The original matrix has $d^2=16{,}777{,}216$ weights. The ratio is $0.78125\%$.
3. **LoRA across layers.** For $32$ layers, each with four square $4096\times4096$ targets at rank $16$, the total is $32\times4\times131{,}072=16{,}777{,}216$. Adjust for narrower GQA projections where applicable.
4. **QLoRA base storage.** Raw four-bit storage for $7\times10^9$ weights is $7\times10^9\times4/8=3.5\times10^9$ bytes, or $3.5\,\mathrm{GB}$. Budget additional memory for metadata, activations and trainable state.
5. **Full Adam training state.** At $16$ bytes per trainable parameter, $7\times10^9$ parameters need $112\,\mathrm{GB}$ before activation memory. Per-device savings depend on the actual sharding configuration.
6. **Effective batch.** With two sequences per microbatch, eight accumulation steps and four data-parallel ranks, $B_{\mathrm{eff}}=2\times8\times4=64$ sequences per update.
7. **Token normalization.** Ten tokens at mean loss $2$ and ninety at mean loss $1$ yield $(10\times2+90\times1)/100=1.1$. An unweighted mean across the two microbatches gives $1.5$.
8. **Warmup.** For $\eta_{\max}=2\times10^{-4}$, $W=100$ and update $t=25$, the warmup learning rate is $\eta_t=(2\times10^{-4})(25/100)=5\times10^{-5}$.
9. **Gradient clipping.** For $g=(3,4)$ and threshold $c=1$, $\lVert g\rVert_2=5$. The clipped gradient is $(3/5,4/5)=(0.6,0.8)$.
10. **Forward and reverse KL.** For $P=(0.8,0.2)$ and $Q=(0.5,0.5)$, $D_{\mathrm{KL}}(P\Vert Q)\approx0.192745$ nats and $D_{\mathrm{KL}}(Q\Vert P)\approx0.223144$ nats.
11. **Reward model.** If the chosen reward is $2$ and rejected reward is $0$, $\sigma(2)\approx0.8808$ and $-\ln\sigma(2)\approx0.1269$ nats.
12. **DPO.** Policy log probabilities $(-2,-4)$ and reference log probabilities $(-3,-3)$ give margin $\Delta=2$. With $\beta=0.1$, $-\ln\sigma(0.2)\approx0.598139$. Identical policy and reference scores give $\ln2\approx0.693147$.
13. **PPO with positive advantage.** For $\rho=1.5$, $A=1$ and $\epsilon=0.2$, the surrogate is $\min(1.5,1.2)=1.2$.
14. **PPO with negative advantage.** For $\rho=0.5$, $A=-1$ and $\epsilon=0.2$, the surrogate is $\min(-0.5,-0.8)=-0.8$.
15. **GAE.** Rewards $(0,1)$, values $(0.2,0.4)$, terminal value zero and $\gamma=1$ yield residuals $(0.2,0.6)$. With $\lambda=0.95$, the advantages are $(0.2+0.95\cdot0.6,0.6)=(0.77,0.6)$.
16. **GRPO.** Rewards $(1,0,1,0)$ have mean and population standard deviation $0.5$. Their normalized advantages approach $(1,-1,1,-1)$ as the denominator epsilon approaches zero. Equal rewards yield zero relative advantage.
17. **Distillation.** For teacher $(0.7,0.2,0.1)$ and student $(0.5,0.3,0.2)$ at $T=1$, forward KL is approximately $0.08512$. If the first class is correct, its hard-label loss is $-\ln(0.5)\approx0.6931$. With $\alpha=0.6$, the combined loss is approximately $0.3283$.
18. **KV cache.** With $32$ layers, $8$ KV heads, head dimension $128$ and BF16, one token uses $2\times32\times8\times128\times2=128\,\mathrm{KiB}$. Eight sequences of $8192$ cached tokens require $8\,\mathrm{GiB}$ before overhead.
19. **Weight reads.** At $2000\,\mathrm{GB/s}$, streaming $14\,\mathrm{GB}$ takes $14/2000=0.007\,\mathrm{s}$, about $143$ weight reads per second in this idealized calculation.
20. **Roofline.** With peak $300\,\mathrm{TFLOP/s}$, bandwidth $2\,\mathrm{TB/s}$ and intensity $30$ FLOPs per byte, the ceiling is $\min(300,2\cdot30)=60\,\mathrm{TFLOP/s}$. The ridge point is $300/2=150$ FLOPs per byte.
21. **Attention length.** Doubling $T$ quadruples dense attention pairs. Growing context from $8192$ to $131{,}072$ tokens multiplies length by $16$ and dense pairwise work by $16^2=256$ at fixed architecture.
22. **Quantization.** An INT8 absolute maximum of $2.54$ gives $s=2.54/127=0.02$. For $x=0.31$, ties-to-even at the ideal ratio $15.5$ gives $q=16$. The reconstructed value is $0.32$, an absolute error of $0.01$.
23. **Latency.** With $200$ outputs, $\mathrm{TTFT}=0.4\,\mathrm{s}$ and final latency $4.38\,\mathrm{s}$, $\mathrm{TPOT}=(4.38-0.4)/(200-1)=0.02\,\mathrm{s}$.
24. **Pass@2.** For $n=10$ attempts and $c=3$ successes, $\widehat{\mathrm{pass@}2}=1-\binom{7}{2}/\binom{10}{2}=1-21/45\approx0.5333$.
25. **Evaluation uncertainty.** For $80$ correct of $100$, the approximate binomial standard error is $\sqrt{0.8(0.2)/100}=0.04$. The normal approximation gives $0.8\pm1.96(0.04)$, or about $[0.722,0.878]$. Use an interval appropriate to the sampling and comparison design.
26. **F1.** With $\mathrm{TP}=80$, $\mathrm{FP}=20$ and $\mathrm{FN}=10$, $F_1=2(80)/(2(80)+20+10)\approx0.8421$.

## D. Rapid comparisons and standard interview traps

| Don't say | Say |
|---|---|
| SFT teaches everything | SFT optimizes demonstrations; task evaluation decides |
| Prompt mask hides prompt from attention | Loss mask excludes direct target; prompt remains context |
| Train/test template can differ harmlessly | Role/EOT/whitespace mismatch changes training distribution |
| Padding token always different from EOS | May share ID; mask via position/attention |
| LoRA means no activation memory | Frozen weights but gradients flow through intermediate computations |
| QLoRA computes every operation INT4 | Quantized base, suitable higher-precision compute and adapters |
| Both LoRA matrices zero | Both adapter gradients zero |
| PPO old policy equals reference | Old = rollout snapshot; reference = fixed regularization anchor |
| DPO requires explicit RM | Standard DPO directly uses preference pairs/reference |
| DPO chosen likelihood always increases | Relative margin can improve while both likelihoods decrease |
| GRPO has no rewards | Group-relative advantage still needs reward |
| All reward increases = better model | Reward hacking possible; independent eval |
| Distillation is quantization | Teacher-student training vs reduced precision |
| Teacher and student token IDs interchangeable | Need compatible events or sequence KD |
| FlashAttention linearizes dense math | IO optimized, arithmetic still quadratic |
| PagedAttention is attention kernel like FlashAttention | Primarily paged KV memory and access |
| MoE only stores active parameters | Total expert weights needed |
| BF16 more precise than FP16 | Greater range, less fraction precision |
| Lower PPL = better reasoning | Different downstream metrics |
| Larger throughput = lower individual latency | Trade-off and queueing |
| Benchmark win means production ready | Safety, regression, latency, cost and monitoring |

## E. Top 30 interview drills
Answer aloud with definition, formula, mechanism, failure mode, and concrete example. Each drill is answered in the indicated original course guide or question bank.

| # | Prompt | Answer location |
|---:|---|---|
| 1 | Full post-training lifecycle | Q6, Course 3 |
| 2 | Pretraining vs continued vs SFT | Q7–9 |
| 3 | Derive SFT objective | [Course 3, Section 2](../courses/llm-post-training.md#2-supervised-fine-tuning-sft) |
| 4 | LoRA math | [Course 3, Section 3](../courses/llm-post-training.md#3-lora-and-qlora-mathematics) |
| 5 | QLoRA NF4 double quant | [Course 3, Section 3](../courses/llm-post-training.md#3-lora-and-qlora-mathematics) |
| 6 | Tune 7B limited memory | [Limited-memory training](distillation-evaluation-and-research.md#c5-train-7b-with-limited-device-memory) |
| 7 | SFT data pipeline | [Course 3, Section 2](../courses/llm-post-training.md#2-supervised-fine-tuning-sft) |
| 8 | RLHF end to end | [Course 4, Section 2](../courses/fine-tuning-and-reinforcement-learning.md#2-rlhf-pipeline) |
| 9 | Reward model training | [Course 4, Section 2](../courses/fine-tuning-and-reinforcement-learning.md#2-rlhf-pipeline) |
| 10 | Bradley-Terry | [Course 4, Section 2](../courses/fine-tuning-and-reinforcement-learning.md#2-rlhf-pipeline) |
| 11 | KL in RLHF | [Course 4, Section 2](../courses/fine-tuning-and-reinforcement-learning.md#2-rlhf-pipeline) |
| 12 | PPO clipped objective | [Course 4, Section 3](../courses/fine-tuning-and-reinforcement-learning.md#3-ppo--proximal-policy-optimization) |
| 13 | Actor critic RM reference roles | [Course 4, Section 2](../courses/fine-tuning-and-reinforcement-learning.md#2-rlhf-pipeline) |
| 14 | DPO loss | [Course 3, Section 5](../courses/llm-post-training.md#5-dpo-derivation-and-numerical-example) |
| 15 | DPO vs PPO | Course 3/4 |
| 16 | GRPO why no critic | [Course 4, Section 4](../courses/fine-tuning-and-reinforcement-learning.md#4-grpo--group-relative-policy-optimization) |
| 17 | RLVR | [Course 4, Section 4](../courses/fine-tuning-and-reinforcement-learning.md#4-grpo--group-relative-policy-optimization) |
| 18 | Reward hacking | [Course 4, Section 5](../courses/fine-tuning-and-reinforcement-learning.md#5-failure-modes-and-mitigations) |
| 19 | KD math | [Temperature and soft targets](distillation-evaluation-and-research.md#a2-dark-knowledge-softmax-and-temperature) |
| 20 | Temperature and T² | [Temperature and soft targets](distillation-evaluation-and-research.md#a2-dark-knowledge-softmax-and-temperature) |
| 21 | Distill 70B→7B | [Distillation pipeline](distillation-evaluation-and-research.md#part-a--knowledge-distillation) |
| 22 | Evaluate a finetuned LLM | [Model evaluation](distillation-evaluation-and-research.md#part-b--model-evaluation-and-experimentation) |
| 23 | Catastrophic forgetting | [Forgetting scenario](distillation-evaluation-and-research.md#c2-your-fine-tuned-model-improves-domain-accuracy-but-loses-coding) |
| 24 | Ablation design | [Experimental design](distillation-evaluation-and-research.md#b4-experimental-design-and-statistical-inference) |
| 25 | Loss down score down | Q43, Q149 |
| 26 | PagedAttention/batching | [Course 2, Section 3](../courses/efficient-llm-inference.md#3-pagedattention-and-continuous-batching) |
| 27 | Training/inference memory | Q46,Q67; Course 4 |
| 28 | Quantization and quality | [Course 2, Section 5](../courses/efficient-llm-inference.md#5-quantization-and-compression) |
| 29 | Reduce hallucinations | Course 1 |
| 30 | Build complete platform | [Domain LLM scenario](distillation-evaluation-and-research.md#c1-build-a-domain-llm-from-zero-using-existing-base-checkpoint) |

## F. Oral mastery checklist
- [ ] Derive SFT cross-entropy and verify shift/mask.
- [ ] Show LoRA rank/dimensions, QLoRA precision and adapter gradients.
- [ ] Derive RLHF reward model, policy gradient, KL and PPO clipping.
- [ ] Derive DPO from optimal KL-regularized policy.
- [ ] Compute GRPO advantages and explain equal-reward groups.
- [ ] Derive KD and explain the $T^2$ scale, cross-tokenizer and black-box approaches.
- [ ] Design an independent benchmark and a controlled ablation.
- [ ] Calculate KV, weight and optimizer state memory.
- [ ] Debug NaN, OOM, never-ending generation and poor task accuracy.
- [ ] Explain vLLM scheduler, prefix cache, quantization and SLO testing.
- [ ] Explain SQL validation, memory tuning vs RAG and factual accuracy.
- [ ] Describe one real personal engineering accomplishment, without inventing experiments.

## G. Research papers — prioritization
Must know motivation, equation, contribution, limitations:
[InstructGPT](https://arxiv.org/abs/2203.02155), [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), [DPO](https://arxiv.org/abs/2305.18290), [PPO](https://arxiv.org/abs/1707.06347), [DeepSeekMath](https://arxiv.org/abs/2402.03300), [Hinton distillation](https://arxiv.org/abs/1503.02531).
Next: [MiniLLM](https://arxiv.org/abs/2306.08543), [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [PagedAttention](https://arxiv.org/abs/2309.06180), [FlashAttention](https://arxiv.org/abs/2205.14135), [Speculative decoding](https://arxiv.org/abs/2211.17192), [Constitutional AI](https://arxiv.org/abs/2212.08073), [SimPO](https://arxiv.org/abs/2405.14734), [ORPO](https://arxiv.org/abs/2403.07691), [KTO](https://arxiv.org/abs/2402.01306).

## H. Completed question-bank roadmap (2,000 delivered)

| Range | Module | Count |
|---|---|---:|
| 1–100 | LLM and Transformer | 100 |
| 101–175 | Tokenization, embeddings, attention | 75 |
| 176–275 | Training math and optimization | 100 |
| 276–425 | SFT | 150 |
| 426–525 | Data and synthetic data | 100 |
| 526–675 | LoRA, QLoRA, PEFT | 150 |
| 676–750 | RL fundamentals | 75 |
| 751–875 | RLHF and RM | 125 |
| 876–975 | PPO, policy gradients, actor-critic | 100 |
| 976–1100 | DPO and preference variants | 125 |
| 1101–1200 | GRPO, RLVR and reasoning | 100 |
| 1201–1350 | Distillation | 150 |
| 1351–1500 | Evaluation and safety | 150 |
| 1501–1625 | vLLM inference | 125 |
| 1626–1700 | Quantization/compression | 75 |
| 1701–1800 | Distributed training/GPU | 100 |
| 1801–1875 | Accuracy, memory tuning and hallucinations | 75 |
| 1876–2000 | Research, debugging and system design | 125 |

The expanded pack contains Q1–2000, exactly once. Q201–2000 use 360 five-angle topic groups (fundamentals, mechanisms, application/numericals, debugging/analysis and advanced research/design), replacing the original proposed difficulty distribution. See the [master index](question-bank.md).
