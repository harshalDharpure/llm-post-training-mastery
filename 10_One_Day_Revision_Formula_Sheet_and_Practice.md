# One-day rapid revision: HCLTech LLM post-training
Start with SFT, LoRA/QLoRA, RLHF/PPO/DPO/GRPO, distillation and evaluation. The recruiter explicitly named these; vLLM and accuracy improvement are the other certification topics. One day gives intensive revision, not guaranteed mastery.

## A. 12-hour study plan (breaks and sleep outside study time)
| Duration | Topic | File |
|---:|---|---|
| 45 min | Transformer, tokenization, likelihood and loss | Q1–200 selective ★ |
| 75 min | SFT, data, templates and masking | Course 3 |
| 60 min | LoRA/QLoRA and training memory | Course 3/4 |
| 90 min | RM, RLHF, PPO and GAE | Course 4 |
| 75 min | DPO derivation and alternatives | Course 3 |
| 45 min | GRPO/RLVR and verifiers | Course 4 |
| 60 min | Teacher-student distillation | Recruiter |
| 75 min | Evaluation, ablation and release | Recruiter |
| 60 min | KV cache, vLLM, quantization | Course 2 |
| 45 min | Accuracy, hallucinations, SQL, memory tuning | Course 1 |
| 30 min | Distributed training/debug | Course 4 |
| 60 min | Oral scenario mock | This file + recruiter |
| **720 min** | **12 hours** | Prioritize post-training |

## B. Formula sheet — reproduce on whiteboard
| Concept | Formula |
|---|---|
| Sequence probability | $\prod_t p(x_t|x_{<t})$ |
| NLL | $-\sum_t\log p_t$ |
| Softmax | $e^{z_i-m}/\sum_j e^{z_j-m}$ |
| Log-sum-exp | $m+\log\sum_j e^{z_j-m}$ |
| CE gradient | $p-y$ |
| Entropy | $-\sum p\log p$ |
| KL | $\sum p\log(p/q)$ |
| Cross-entropy identity | $H(P,Q)=H(P)+KL(P||Q)$ |
| Perplexity | $\exp(mean\ NLL)$ |
| SFT | $-\sum m_t\log p_t/\sum m_t$ |
| Attention | $softmax(QK^T/\sqrt{d_h}+M)V$ |
| RoPE | $R_m^TR_n=R_{n-m}$ |
| RMSNorm | $\gamma x/\sqrt{mean(x²)+\epsilon}$ |
| MHA weights | $4d²$ |
| SwiGLU weights | $3dd_{ff}$ |
| LoRA | $W'=W+(\alpha/r)BA$ |
| LoRA params | $r(d_{in}+d_{out})$ |
| Effective batch | microbatch × accum × DP workers |
| Gradient clipping | $g\min(1,c/||g||)$ |
| Adam | EMA(g), EMA(g²), bias correction, adaptive update |
| AdamW | $(1-\eta\lambda)\theta-\eta\hat m/(\sqrt{\hat v}+\epsilon)$ |
| RM | $-\log\sigma(r_w-r_l)$ |
| RLHF | $E[r]-\beta KL(\pi||\pi_{ref})$ |
| PPO ratio | $\exp(\log\pi-\log\pi_{old})$ |
| PPO clip | $\min(\rho A,clip(\rho,1-\epsilon,1+\epsilon)A)$ |
| GAE | $\sum_l(\gamma\lambda)^l\delta_{t+l}$ |
| DPO margin | $(\log\pi_w-\log\pi_l)-(\log\pi_{ref,w}-\log\pi_{ref,l})$ |
| DPO | $-\log\sigma(\beta\Delta)$ |
| GRPO | $(r_i-mean(r))/(std(r)+\epsilon)$ |
| KD | $(1-\alpha)CE+\alpha T²KL(p_T^{(T)}||p_S^{(T)})$ |
| Cosine | $a^Tb/(||a||||b||)$ |
| InfoNCE | $-\log[e^{s_+/\tau}/\sum_j e^{s_j/\tau}]$ |
| KV bytes | $2L H_{kv} d_h s \sum_b T_b$ |
| Raw weights | params × bits/8 |
| Roofline | min(peak FLOPs/s, bandwidth×arithmetic intensity) |
| Dense pretraining FLOPs | ≈6ND |
| pass@k | $1-\binom{n-c}{k}/\binom{n}{k}$ |
| F1 | $2PR/(P+R)$ |

## C. Solved whiteboard numericals
1. **SFT masked token loss:** prompt labels ignored, response p=[.8,.4,.5]. NLL mean .61086; PPL e^.61086≈1.842.
2. **Parameter count:** d=4096, r=16 LoRA A/B matrices, 2×4096×16=131072 vs full 16777216, 0.78125% trainable.
3. **LoRA layers:** 32 layers with four 4096×4096 projections each and rank16, 32×4×131072=16,777,216 trainable. Actual GQA projections may smaller.
4. **QLoRA raw base storage:** 7B 4-bit=3.5 GB; metadata, activations and trainable states extra. Do not claim 3.5 GB total memory.
5. **Full Adam states:** 7B×16 bytes≈112 GB, before activations. Divide by data-parallel worker count only if actual sharding permits.
6. **Batch:** microbatch2 accumulation8 DP4→64 sequences/update, not ×tensor-parallel workers.
7. **Token-normalization:** 10 supervised tokens loss2, 90 loss1 →1.1, not mean of means1.5.
8. **Warmup:** target2e-4, W=100, step25→5e-5.
9. **Gradient clip:** [3,4], threshold1→[.6,.8].
10. **Forward KL:** [.8,.2]||[.5,.5]→.192745 nats; reverse .223144.
11. **RM:** chosen2,rejected0: sigmoid2=.8808; loss=.1269.
12. **DPO:** policy(-2,-4), reference(-3,-3), β=.1→margin2, loss .598139. Identical policy/ref →.693147.
13. **PPO positive advantage:** ρ=1.5, A=1, ε=.2 →1.2 objective.
14. **PPO negative advantage:** ρ=.5, A=-1, ε=.2 →-.8, not -.5.
15. **GAE:** rewards [0,1], values [.2,.4], γ=1, λ=.95→δ=[.2,.6], advantages [.77,.6].
16. **GRPO:** [1,0,1,0] population std .5→relative +1,-1,+1,-1; all same→zero relative.
17. **KD:** teacher [.7,.2,.1], student [.5,.3,.2], KL≈.08512, at T=1 alpha=.6 with hard class1 CE=.6931, combined≈.3283.
18. **KV:** 32 layers,8 KV heads,128 dimension,BF16→128 KiB/token. 8×8192 tokens→8 GiB.
19. **Weight read:** 14 GB/2000 GB/s=.007s, ideal 143 steps/s before all overhead.
20. **Roofline:** peak300 TFLOP/s, BW2 TB/s, intensity30→60 TFLOP/s ceiling, ridge150.
21. **Attention:** length doubling increases dense score matrix elements 4×; 8K→128K is 16× length and 256× dense arithmetic.
22. **Quantization:** symmetric int8 absmax2.54→scale.02; x=.31→q16→.32 (default nearest tie convention), error .01.
23. **Latency:** 200 outputs, TTFT .4s, end4.38s→(4.38−.4)/199=.02s TPOT.
24. **Pass@2:** n10,c3, 1−C(7,2)/C(10,2)=.5333.
25. **Eval:** 80/100 correct, approximate binomial SE .04; 95% normal range .722–.878; use appropriate interval and paired test for rigorous analysis.
26. **F1:** TP80 FP20 FN10, F1=160/(160+20+10)=.8421.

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
| 3 | Derive SFT objective | Course 3 §2 |
| 4 | LoRA math | Course 3 §3 |
| 5 | QLoRA NF4 double quant | Course 3 §3 |
| 6 | Tune 7B limited memory | Recruiter C5 |
| 7 | SFT data pipeline | Course 3 §2 |
| 8 | RLHF end to end | Course 4 §2 |
| 9 | Reward model training | Course 4 §2 |
| 10 | Bradley-Terry | Course 4 §2 |
| 11 | KL in RLHF | Course 4 §2 |
| 12 | PPO clipped objective | Course 4 §3 |
| 13 | Actor critic RM reference roles | Course 4 §2 |
| 14 | DPO loss | Course 3 §5 |
| 15 | DPO vs PPO | Course 3/4 |
| 16 | GRPO why no critic | Course 4 §4 |
| 17 | RLVR | Course 4 §4 |
| 18 | Reward hacking | Course 4 §5 |
| 19 | KD math | Recruiter A2–3 |
| 20 | Temperature and T² | Recruiter A2–3 |
| 21 | Distill 70B→7B | Recruiter A6 |
| 22 | Evaluate a finetuned LLM | Recruiter B |
| 23 | Catastrophic forgetting | Q43; Course 3/4; Recruiter C2 |
| 24 | Ablation design | Recruiter B4 |
| 25 | Loss down score down | Q43, Q149 |
| 26 | PagedAttention/batching | Course 2 §3 |
| 27 | Training/inference memory | Q46,Q67; Course 4 |
| 28 | Quantization and quality | Course 2 §5 |
| 29 | Reduce hallucinations | Course 1 |
| 30 | Build complete platform | Q100, Recruiter C1 |

## F. Oral mastery checklist
- [ ] Derive SFT cross-entropy and verify shift/mask.
- [ ] Show LoRA rank/dimensions, QLoRA precision and adapter gradients.
- [ ] Derive RLHF reward model, policy gradient, KL and PPO clipping.
- [ ] Derive DPO from optimal KL-regularized policy.
- [ ] Compute GRPO advantages and explain equal-reward groups.
- [ ] Derive KD and explain T², cross-tokenizer and black-box approaches.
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

The expanded pack contains Q1–2000, exactly once. Q201–2000 use 360 five-angle topic groups (fundamentals, mechanisms, application/numericals, debugging/analysis and advanced research/design), replacing the original proposed difficulty distribution. See the [master index](00_HCLTech_2000_Question_Bank_Index.md).
