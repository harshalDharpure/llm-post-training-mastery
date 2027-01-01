# Course 4 — Fine-tuning & RL for LLMs: Intro to Post-training (AMD)
## Interview master notes: reinforcement learning, research, training systems and release

The public course emphasizes SFT and RLHF, evaluation-driven improvement, model promotion and production cost. This companion adds math and systems concepts for model training and release. [SFT, PEFT and DPO companion guide](llm-post-training.md)

## 1. Reinforcement learning foundations
A causal LM policy $\pi_\theta(a\mid s)$ defines a distribution over next tokens. The state $s_t$ contains the prompt and generated prefix, and the action $a_t$ appends a token. The return is $G_t=\sum_{k\ge0}\gamma^k r_{t+k}$. Under policy $\pi$, $V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s]$ and $Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a]$. The advantage $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ compares the action with the baseline for that state.

### Policy gradient (REINFORCE)
For a response sampled from the model, the goal is to increase its expected reward. We can differentiate the probability assigned to the response even though the sampled token IDs are discrete. When reward depends on the sampled response and has no direct dependence on model weights, write the probability gradient as the probability times the gradient of its log. That lets the optimizer use a sampled response's score as a weight on its log-probability gradient.

$$
\nabla J=E[R(y)\nabla\log\pi_\theta(y\mid x)]=E[R(y)\sum_t\nabla\log\pi_\theta(a_t\mid s_t)].
$$

An action-independent baseline is an estimate of typical reward for the same state. If a response earns 0.8 and the baseline predicts 0.6, the response's advantage is 0.2. If it earns 0.4 instead, its advantage is minus 0.2. Subtracting a baseline that is the same for every possible action in a given state preserves the expected policy gradient and can reduce variance.

On-policy learns from current policy (often a snapshot for PPO updates). Off-policy uses data from another behavior policy; importance ratios correct mismatch in principle but high variance can be problematic. Offline DPO uses static preference data, not online trajectory optimization.

Importance sampling: $E_{a\sim p}f(a)=E_{a\sim q}[(p(a)/q(a))f(a)]$ if q covers p support. Ratio instability grows with sequence length; use log ratios and monitor clipping.

## 2. RLHF pipeline

```mermaid
flowchart TD
 A["Pretrained model"] --> B["SFT demonstrations"]
 B --> C["Policy actor"]
 B --> D["Frozen reference"]
 C --> E["Sample responses"]
 E --> F["Human or AI preference pairs"]
 F --> G["Train reward model"]
 C --> H["Online rollouts"]
 G --> I["Score rollouts"]
 H --> I
 D --> J["Reference KL"]
 H --> J
 I --> K["Advantage via critic"]
 J --> K
 K --> L["PPO updates actor and critic"]
 L --> C
```
Traditional PPO-based RLHF may use actor, frozen reference, reward model and critic/value model. Actor produces and updates policy; reference penalizes drift; reward model estimates preference; critic predicts return. Some share base networks or use separate/scalar heads. Distinguish old behavior policy snapshot from fixed reference: old policy defines importance ratio; reference defines KL regularization.

### Reward model objective
Given prompt $x$ and responses $y_w$ (chosen) and $y_l$ (rejected), Bradley–Terry models the probability of preferring the chosen response. $P(\mathrm{choose}\ y_w\mid x,y_w,y_l)=\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))$.
Loss $-\log\sigma(r_w-r_l)$. If rewards 2 and 0, preference prob=.880797, loss=.126928. Adding same constant to both scores changes neither probability nor loss; reward scale matters for RL. Train held-out preference accuracy and calibration, monitor length/position/sycophancy bias; evaluate on policy-generated responses to detect distribution shift.

Typical RM architecture: decoder backbone and scalar head, select final valid response position. Unlike token-level LM head output V logits, RM returns scalar preference score (process rewards may score steps). Reward not reliable ground truth.

```python
import torch.nn.functional as F
def reward_pair_loss(chosen,rejected):
    return -F.logsigmoid(chosen-rejected).mean()
```

KL-regularized objective:

$$
J(\theta)=E_{y\sim\pi_\theta}[r(x,y)]-\beta \mathrm{KL}(\pi_\theta\Vert \pi_{ref}).
$$

At sampled token, logπ(a|s)−logπ_ref(a|s) is a sample estimate; may be negative individually; expected KL nonnegative. Sequence KL sums conditional expected KL over states. Reference penalty balances improvement and drift. Reference-free variants exist. Use exact direction and normalization when describing metrics.

## 3. PPO — Proximal Policy Optimization
Let old policy be the policy that sampled rollouts:

$$
\rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{old}(a_t\mid s_t)}=e^{\log\pi_\theta-\log\pi_{old}}.
$$

Clipped surrogate to maximize:

$$
L_{clip}=E_t[\min(\rho_tA_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)].
$$

For $A=1$, $\rho=1.5$ and $\epsilon=0.2$, the surrogate is $\min(1.5,1.2)=1.2$. For $A=-1$ and $\rho=0.5$ with the same $\epsilon$, it is $\min(-0.5,-0.8)=-0.8$. Clipping caps the surrogate's incentive in the favorable direction. The actual ratio and KL can still move beyond the clipping range.

### GAE (generalized advantage estimation)
The temporal-difference residual is $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$, with next value zero at a true terminal state. GAE uses $\widehat A_t=\sum_{\ell\ge0}(\gamma\lambda)^\ell\delta_{t+\ell}$. Smaller $\lambda$ emphasizes shorter, bootstrapped estimates. With rewards $(0,1)$, values $(0.2,0.4)$, $\gamma=1$ and terminal next value zero, the residuals are $(0.2,0.6)$. At $\lambda=0.95$, the advantages are $(0.77,0.6)$. A common value target is $\widehat A_t+V_{\mathrm{old}}(s_t)$.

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

$$
A_i=(r_i-\bar r)/(\mathrm{std}(r)+\varepsilon).
$$

Using population sd, rewards [1,0,1,0] have mean .5, sd .5, advantages ≈[1,-1,1,-1]. Uses group baseline instead of learned critic. One illustrative original-style objective averages clipped policy surrogate over tokens within responses and optionally subtracts reference KL. Token weighting, clipping, KL estimator and importance sampling vary by implementation.

```mermaid
flowchart TD
 P["Prompt"] --> R1["Rollout 1 reward 1"]
 P --> R2["Rollout 2 reward 0"]
 P --> R3["Rollout 3 reward 1"]
 P --> R4["Rollout 4 reward 0"]
 R1 --> N["Group normalization"]
 R2 --> N
 R3 --> N
 R4 --> N
 N --> U["Advantage-weighted policy update"]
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
During linear warmup, $\eta_t=\eta_{\max}t/W$ for $0\le t\le W$. The post-warmup cosine schedule can be written as $\eta(u)=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi u))$ with $u\in[0,1]$. Count optimizer updates rather than microbatches. For $\eta_{\max}=2\times10^{-4}$, $W=100$ and $t=25$, the learning rate is $5\times10^{-5}$.

Gradient accumulation with two sequences per microbatch, eight microbatches and four data-parallel ranks gives $B_{\mathrm{eff}}=2\times8\times4=64$ sequences per update. For $10$ supervised tokens at mean loss $2$ and $90$ at mean loss $1$, the global token mean is $(20+90)/100=1.1$. An unweighted average of local means gives $1.5$. Normalize summed token losses using the global count and the actual DDP averaging convention. Clip after accumulation and unscaling.

Optimizer state memory: typical mixed precision Adam configuration per trainable parameter BF16 weights2, grads2, FP32 master4, moments8=16 bytes. Some frameworks use different states so count actual tensors. 7B×16=112 GB before activations; LoRA avoids most trainable states but base resident and backprop activations remain. Gradient checkpointing saves activations via recompute. AdamW decouples weight decay; Adafactor factorizes moment estimates for matrices, Lion uses momentum/sign update, Muon uses approximate orthogonalization of matrix updates in variants. They have compatibility, memory and tuning trade-offs; benchmark instead of assuming superior.

For a small parameter displacement $\delta$, the Fisher matrix $F$ gives the local approximation $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\theta+\delta})\approx\tfrac12\delta^\top F\delta$ under regularity conditions. The natural-gradient direction is $F^{-1}g$ when the inverse exists. PPO clipping approximates a constrained policy update. Sharpness measures sensitivity to perturbations and gives limited evidence on generalization by itself.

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

For an ablation, change one component, such as using a format-only reward in place of verified correctness. Keep the baseline and ablation on the same evaluation set and compare under similar compute budgets. Use validation for tuning and reserve the final test. [Reproducible experiments](../engineering/reproducible-experiments.md)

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

## 9. Detailed interview questions and worked cases

### How do you explain the policy gradient without differentiating through a sampled word?

Treat the prompt and generated prefix as state, the sampled next token as action and the complete answer as a trajectory. Sampling a discrete token does not offer a normal gradient through the token ID. The score-function identity instead estimates the gradient from $R\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$ when reward has no explicit parameter derivative. Subtracting an action-independent state baseline leaves the expected gradient unchanged and can reduce variance. A positive advantage encourages the sampled behavior relative to the baseline; shared parameters can affect many other outputs too.

### Distinguish the old policy, reference model, reward model and critic in PPO RLHF.

The **old policy** generated the rollout and supplies the denominator of the PPO probability ratio. The frozen **reference** is an anchor for KL regularization and may be the SFT checkpoint. The **reward model** estimates how desirable a response is, often from pairwise preference training. The **critic** estimates expected return and helps compute advantages. Actor and critic may share components; a rule-based verifier can replace a learned reward model. Confusing the old policy with the reference produces the wrong ratio and changes the optimization problem.

### Work through PPO clipping for both signs of advantage.

For $\epsilon=0.2$, the surrogate is $\min(\rho A,\mathrm{clip}(\rho,0.8,1.2)A)$. If $A=2$ and $\rho=1.5$, the terms are 3.0 and 2.4, yielding 2.4. If $A=-2$ and $\rho=0.5$, they are -1.0 and -1.6, yielding -1.6. The minimum acts differently depending on the sign; clipping curbs incentive for excessive movement in the beneficial direction. It does not impose a hard bound on the final ratio or KL divergence. Track actual KL, clip fraction and independent task quality.

### What happens when all GRPO responses have the same reward?

For a group of four rewards [1,1,1,1], the centered rewards are all zero, so normalized group-relative reward advantages are zero even when an epsilon avoids division by zero. The same applies to [0,0,0,0]. A separately configured KL or other objective can still have a gradient. Diagnose whether the verifier is too coarse, sampling is insufficiently diverse or the tasks are uniformly too hard/easy. A larger group can improve the chance of mixed scores but increases rollout cost and cannot fix a broken verifier.

### Reward increases while independent human preference decreases. What do you do?

Stop selecting checkpoints solely by reward and inspect representative rollouts, including length, format and reward components. Check whether the reward model has distribution shift, rewards verbosity, or can be exploited by superficial patterns. Re-evaluate the earlier checkpoint on an independent human rubric, correct the reward data or verifier, and rerun controlled comparisons with appropriate KL and update budgets. Monitor factuality, safety and task performance alongside proxy reward. Reward-model preference accuracy on an old held-out set does not guarantee reliability on newly optimized outputs.

## Sources
[Course announcement](https://community.deeplearning.ai/t/enroll-in-fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training/882302)
[InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438) · [DeepSeekMath/GRPO](https://arxiv.org/abs/2402.03300) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [Constitutional AI](https://arxiv.org/abs/2212.08073) · [AdamW](https://arxiv.org/abs/1711.05101) · [ZeRO](https://arxiv.org/abs/1910.02054) · [PyTorch FSDP](https://pytorch.org/docs/stable/fsdp.html)
