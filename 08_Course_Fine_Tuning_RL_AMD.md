# Course 4 — Fine-tuning & RL for LLMs: Intro to Post-training (AMD)
## Interview master notes: reinforcement learning, research, training systems and release

The public course emphasizes SFT and RLHF, evaluation-driven improvement, model promotion and production cost. This companion extends the curriculum with math and systems concepts needed for the HCLTech research-engineering role. Read Course 3 for SFT, PEFT and DPO derivation.

## 1. Reinforcement learning foundations
A causal LM is a policy. State s_t = prompt and generated prefix; action a_t = next token; trajectory = completion; transition appends token; reward measures outcome or process. Policy πθ(a|s) is probability distribution. Return $G_t=\sum_{k\ge0}\gamma^k r_{t+k}$. Value V(s)=E[G|s]; Q(s,a)=E[G|s,a]; advantage A=Q−V. Positive advantage indicates better-than-expected action; negative worse. Gamma discounts later rewards; many completion tasks use gamma near 1. Credit assignment determines which earlier actions caused later outcomes.

### Policy gradient (REINFORCE)
For trajectory y sampled from πθ, objective J=E[R(y)]. Using ∇π=π∇logπ:
$$\nabla J=E[R(y)\nabla\log\pi_\theta(y|x)]=E[R(y)\sum_t\nabla\log\pi_\theta(a_t|s_t)].$$
Subtract state-dependent baseline b that doesn't depend on sampled action; expectation of b∇logπ=0. This reduces variance, producing advantage-weighted gradients. A single high-reward sample is noisy; use many prompts, rollouts and reliable reward.

On-policy learns from current policy (often a snapshot for PPO updates). Off-policy uses data from another behavior policy; importance ratios correct mismatch in principle but high variance can be problematic. Offline DPO uses static preference data, not online trajectory optimization.

Importance sampling: $E_{a\sim p}f(a)=E_{a\sim q}[(p(a)/q(a))f(a)]$ if q covers p support. Ratio instability grows with sequence length; use log ratios and monitor clipping.

## 2. RLHF pipeline
```mermaid
flowchart TD
 A[Pretrained model] --> B[SFT demonstrations]
 B --> C[Policy actor]
 B --> D[Frozen reference]
 C --> E[Sample responses]
 E --> F[Human or AI preference pairs]
 F --> G[Train reward model]
 C --> H[Online rollouts]
 G --> I[Score rollouts]
 H --> I
 D --> J[Reference KL]
 H --> J
 I --> K[Advantage via critic]
 J --> K
 K --> L[PPO updates actor and critic]
 L --> C
```
Traditional PPO-based RLHF may use actor, frozen reference, reward model and critic/value model. Actor produces and updates policy; reference penalizes drift; reward model estimates preference; critic predicts return. Some share base networks or use separate/scalar heads. Distinguish old behavior policy snapshot from fixed reference: old policy defines importance ratio; reference defines KL regularization.

### Reward model objective
Pairwise Bradley–Terry preference: $P(y_w\succ y_l|x)=\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))$.
Loss $-\log\sigma(r_w-r_l)$. If rewards 2 and 0, preference prob=.880797, loss=.126928. Adding same constant to both scores changes neither probability nor loss; reward scale matters for RL. Train held-out preference accuracy and calibration, monitor length/position/sycophancy bias; evaluate on policy-generated responses to detect distribution shift.

Typical RM architecture: decoder backbone and scalar head, select final valid response position. Unlike token-level LM head output V logits, RM returns scalar preference score (process rewards may score steps). Reward not reliable ground truth.

```python
import torch.nn.functional as F
def reward_pair_loss(chosen,rejected):
    return -F.logsigmoid(chosen-rejected).mean()
```

KL-regularized objective:
$$J(\theta)=E_{y\sim\pi_\theta}[r(x,y)]-\beta KL(\pi_\theta||\pi_{ref}).$$
At sampled token, logπ(a|s)−logπ_ref(a|s) is a sample estimate; may be negative individually; expected KL nonnegative. Sequence KL sums conditional expected KL over states. Reference penalty balances improvement and drift. Reference-free variants exist. Use exact direction and normalization when describing metrics.

## 3. PPO — Proximal Policy Optimization
Let old policy be the policy that sampled rollouts:
$$\rho_t=\frac{\pi_\theta(a_t|s_t)}{\pi_{old}(a_t|s_t)}=e^{\log\pi_\theta-\log\pi_{old}}.$$
Clipped surrogate to maximize:
$$L_{clip}=E_t[\min(\rho_tA_t,clip(\rho_t,1-\epsilon,1+\epsilon)A_t)].$$
For A=+1, ε=.2, ρ=1.5, objective min(1.5,1.2)=1.2. For A=−1, ρ=.5, objective min(−.5,−.8)=−.8. Favorable direction is capped; harmful direction still penalized. Clipping is not a strict hard KL bound.

### GAE (generalized advantage estimation)
Temporal difference residual $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$. Terminal next value zero. $A_t^{GAE}=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$. λ near 0 emphasizes short bootstrapped returns (bias; lower variance); λ near1 longer returns (higher variance). For rewards [0,1], values [.2,.4], terminal0, γ=1: δ0=.2, δ1=.6. λ=.95 gives A0=.77, A1=.6. Value target often A+V_old. Train critic with squared error or clipped value loss; entropy bonus can encourage exploration.

Full implementation may minimize -L_clip + c_v value loss − c_e entropy plus KL penalties, depending on framework. Mask prompt/padding, keep old logp fixed and detach advantages/targets. Recompute policy logits after each update. Use multiple optimization epochs per collected batch cautiously to avoid excessive off-policy drift.
```python
import torch
def ppo_policy_loss(new_logp,old_logp,adv,mask,eps=.2):
    ratio=(new_logp.float()-old_logp.detach().float()).exp()
    a=adv.detach()
    obj=torch.minimum(ratio*a,ratio.clamp(1-eps,1+eps)*a)
    return -obj[mask.bool()].mean()
```
Educational core only; production needs validation of finite ratios, empty masks, value/entropy/KL terms, rollout version and distributed normalization.

### PPO observability
Reward mean/std (overall and task slices), external score, KL, clip fraction, policy entropy, value loss, explained variance, advantage moments, response length, invalid outputs, ratio distribution, rollout speed, train speed. If reward skyrockets and external correctness drops, inspect hacking and reward overoptimization. Clip fraction near 1 suggests large updates/mismatch; reduce LR/update epochs or collect fresher rollouts.

## 4. GRPO — Group Relative Policy Optimization
Generate G responses for same prompt. Score each reward r_i and calculate relative advantages:
$$A_i=(r_i-\bar r)/(std(r)+\varepsilon).$$
Using population sd, rewards [1,0,1,0] have mean .5, sd .5, advantages ≈[1,-1,1,-1]. Uses group baseline instead of learned critic. One illustrative original-style objective averages clipped policy surrogate over tokens within responses and optionally subtracts reference KL. Token weighting, clipping, KL estimator and importance sampling vary by implementation.

```mermaid
flowchart TD
 P[Prompt] --> R1[Rollout 1 reward 1]
 P --> R2[Rollout 2 reward 0]
 P --> R3[Rollout 3 reward 1]
 P --> R4[Rollout 4 reward 0]
 R1 --> N[Group normalization]
 R2 --> N
 R3 --> N
 R4 --> N
 N --> U[Advantage-weighted policy update]
```
```python
def group_advantages(rewards,eps=1e-6):
    # [prompts, group_size]
    return (rewards-rewards.mean(-1,keepdim=True))/(rewards.std(-1,unbiased=False,keepdim=True)+eps)
```
All equal rewards produce zero relative advantages (other objective terms may contribute). Larger groups improve chance of valid contrast but cost generation. Group normalization can create biases across problem difficulty; newer variants differ in normalization/token weighting. Track fraction all-correct/all-wrong groups, sample diversity and actual performance.

### RLVR and reasoning
Reinforcement learning with verifiable rewards: math final answer, executed code tests, SQL result, schema validity or successful tool result. Outcome reward scores final completion; process reward scores intermediate steps (PRM). ORM gives sequence-level score. Sparse reward makes exploration/credit assignment hard. Reward shaping can help but creates shortcuts. Use robust verifier, hidden test cases, separate format and semantic reward, timeouts and isolated execution. Never trust superficial matches or regex alone.

Rejection sampling / best-of-N: sample N, rank/check, select valid completions. Offline SFT on accepted responses differs from policy gradient RL. Test-time compute scaling increases sampling or search cost; measure pass@1 and pass@k with budget, not only selected best outputs. Reasoning distillation trains smaller model on verified teacher solutions; may transfer errors or verbosity if unfiltered.

## 5. Failure modes and mitigations
| Issue | Mitigation |
|---|---|
| Reward hacking | Verify with independent hidden tests and human audit |
| Reward overoptimization | Track true task score vs reward; stop/rollback |
| Length bias | Length-matched pairs, normalize/evaluate by length |
| Sycophancy | Contradictory prompt tests and truthfulness rubric |
| Mode collapse | Monitor entropy/diversity; calibrate reward and regularization |
| Sparse rewards | SFT warm start, curriculum, diverse rollouts, reliable shaping |
| KL too high/low | Monitor drift vs capability; tune coefficient |
| Exploding ratios | Check old policy and masks; reduce steps/LR/clipping; fresh samples |
| Critic bad predictions | Validate returns, value loss; adequate capacity and training |
| Rollout staleness | Version weights; synchronize worker/learner; limit lag |
| All equal GRPO rewards | More useful prompts or sampling, stronger warm start, group size |
| Verifier false positives | Test adversarial candidates, strengthen checks |

## 6. Advanced training optimization (missing curriculum added)
Learning rate warmup ramps to target over W updates to reduce early instability. Linear warmup η_t=η_max t/W. Cosine decay after warmup: η_min+.5(η_max−η_min)[1+cos(πu)], u normalized decay progress. Scheduler steps on optimizer updates, not microbatches. Example ηmax=.0002, warmup100, update25→.00005.

Gradient accumulation: microbatch2 × 8 accumulation ×4 data-parallel workers =64 sequences/update. If supervised token counts differ, averaging per-microbatch means is biased relative to global token mean. Example count10 with mean2, count90 with mean1: global mean(20+90)/100=1.1, not1.5. Accumulate summed token losses and normalize globally with correct DDP averaging. Clip after accumulation/unscale; synchronize once per update when supported.

Optimizer state memory: typical mixed precision Adam configuration per trainable parameter BF16 weights2, grads2, FP32 master4, moments8=16 bytes. Some frameworks use different states so count actual tensors. 7B×16=112 GB before activations; LoRA avoids most trainable states but base resident and backprop activations remain. Gradient checkpointing saves activations via recompute. AdamW decouples weight decay; Adafactor factorizes moment estimates for matrices, Lion uses momentum/sign update, Muon uses approximate orthogonalization of matrix updates in variants. They have compatibility, memory and tuning trade-offs; benchmark instead of assuming superior.

Second-order methods use curvature/Hessian or approximations; Fisher information relates to local KL: for small δ, KL(πθ||πθ+δ)≈.5 δᵀFδ under regularity. Natural gradient uses F⁻¹g; trust-region concept motivates constrained policy updates. PPO clipping is cheaper surrogate, not exact trust region. Sharpness measures sensitivity to perturbations, not universal generalization proof.

| Parallelism | Partition |
|---|---|
| DDP | Replicate model, all-reduce gradients |
| ZeRO-1 | optimizer state |
| ZeRO-2 | optimizer + gradients |
| ZeRO-3/FSDP full shard | parameters too, all-gather around computation |
| Tensor parallel | partition projections/weights across devices |
| Pipeline parallel | layers/stages and microbatches |
| Context/sequence parallel | sequence computation/state |
| Expert parallel | MoE experts and token all-to-all |

Precision: BF16 greater exponent range than FP16; FP32 sensitive reductions and optimizer states. Activation checkpointing, packed sequences, fused attention, efficient optimizers, offloading, parallelism and hardware topology. AMD GPU uses ROCm-supported stack, Intel/cross-vendor backends differ; verify supported ops/precision. Benchmark kernel and end-to-end performance.

## 7. Research evaluation and production
1. Baseline exact checkpoint with frozen benchmark.
2. Set target accuracy, safety and cost thresholds.
3. Build train/validation/test sets with provenance; separate tuning from final test.
4. Compare SFT, DPO, PPO/GRPO only when justified by task.
5. Control data, tokens, compute, decoding and seeds; report variance and paired comparisons.
6. Red-team and check general/regression/safety, calibration and multilingual performance.
7. Distill or quantize candidate and re-evaluate before serving.
8. Canary deployment, monitor quality/latency/failures, rollback and feedback.

**Ablation:** remove one component (e.g. verified reward vs format-only reward) with comparable budgets. Baseline and ablation must use same evaluation. Multiple seeds and uncertainty support claims. Do not tune repeatedly on final test. See dedicated recruiter file for metrics.

## 8. Oral interview Q&A
**Policy vs model?** Policy is conditional probability distribution induced by LM parameters and generation definition.
**Why four models in PPO RLHF?** Actor generates; reference defines anchor; RM scores preference; critic estimates return. Some share components, or verifier replaces RM.
**Reference vs old policy?** Reference is fixed anchor; old policy sampled rollout and determines ratio in PPO.
**Why not directly backpropagate discrete reward through sampling?** Sampled token decisions not ordinarily differentiable; score-function policy gradient uses log probability gradient.
**Why GAE?** Variance-bias trade-off estimating token advantages.
**PPO vs DPO vs GRPO?** PPO online with critic, DPO offline paired objective, GRPO online group advantage avoiding separate critic. Reward choices and implementations vary.
**Why use KL?** Constrain destructive drift and preserve useful prior behavior; tune empirically.
**What if policy reward improves but human evaluation declines?** Reward exploitation or distribution shift. Inspect failure cases, improve reward and rollback.
**DPO reference log-probs cached?** Yes for fixed model/data/template, subject to consistent preprocessing. Online changed data requires rescoring.
**How to train reasoning on limited budget?** Start SFT on verified samples; run small DPO/RLVR experiments on verifiable tasks; measure marginal improvement/cost; distill if deployment constraints.
**How to debug unstable RL training?** Confirm masks, old/new/reference identities, reward variance, ratios, advantage normalization, KL, LR, mixed precision and gradient norms.
**Why does GRPO need several rollouts?** Group relative comparison baseline; same scores yield no relative signal, so diverse candidates matter.

## Sources
[Course announcement](https://community.deeplearning.ai/t/enroll-in-fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training/882302)
[InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438) · [DeepSeekMath/GRPO](https://arxiv.org/abs/2402.03300) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [Constitutional AI](https://arxiv.org/abs/2212.08073) · [AdamW](https://arxiv.org/abs/1711.05101) · [ZeRO](https://arxiv.org/abs/1910.02054) · [PyTorch FSDP](https://pytorch.org/docs/stable/fsdp.html)
