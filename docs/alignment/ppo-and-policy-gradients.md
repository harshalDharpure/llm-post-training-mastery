# PPO, policy gradients and actor-critic — Q876–975

Compare the objective for a positive and a negative advantage as the probability ratio changes. [PPO clipping animation](../animations.md#3-ppo-clipping)

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. policy gradient theorem for sequences

### Q876. What is policy gradient theorem for sequences, and why does it matter?

**Fundamental.** Expected reward derivative uses log-probability score function, enabling optimization through discrete text sampling.

For a language model the state is the prompt plus generated prefix, the action is the next token, and a trajectory is a complete generated response. We cannot normally differentiate through a sampled token ID or a human preference judgment. The score-function estimator instead uses the gradient of the log probability assigned to sampled actions, weighted by an estimate of their advantage.

### Q877. How does policy gradient theorem for sequences work in practice?

**Mechanism.** grad E[R]=E[R*sum_t grad log pi(a_t∣s_t)] when reward independent of theta explicitly; sample trajectories.

This follows from $\nabla p=p\nabla\log p$. A positive advantage encourages the sampled action relative to the baseline; a negative advantage discourages it, though shared parameters also change probabilities of other sequences. The estimator can have high variance; a value baseline and multiple samples help. If reward depends explicitly on policy parameters, its derivative requires additional terms beyond this simplified expression.

### Q878. Why negative reward decreases sampled path probability?

**Scenario / numerical.** Gradient ascent multiplies log-prob gradient by negative advantage; parameter sharing means other actions also change.

### Q879. Why can't backprop directly through argmax?

**Debugging / analysis.** Discrete selection nondifferentiable; score function handles stochastic actions without gradient through sampled ID.

### Q880. When use differentiable surrogate?

**Advanced design.** For continuous or relaxed objectives with justified gradient estimator; standard text RL uses logprob.

## 02. baseline subtraction

### Q881. What is baseline subtraction, and why does it matter?

**Fundamental.** Action-independent baseline leaves expected policy gradient unchanged while reducing variance.

### Q882. How does baseline subtraction work in practice?

**Mechanism.** E_a[b(s)grad log pi(a∣s)]=b(s)grad sum pi=0; use advantage R-b.

The cancellation holds for a baseline that does not depend on the sampled action at that state and whose contribution is treated appropriately in the policy gradient. A learned value function approximates expected return and is typically fitted with its own loss. An imperfect baseline can still reduce variance; it does not change the expected score-function gradient merely by subtraction under the stated assumptions.

### Q883. Reward1 and baseline.7: policy weight?

**Scenario / numerical.** .3; baseline estimates typical return rather than changing preference itself.

### Q884. Why baseline depending sampled action can bias?

**Debugging / analysis.** Expectation cancellation no longer guaranteed; use legitimate state baselines or designed estimators.

### Q885. Critic vs prompt-group baseline?

**Advanced design.** Critic generalizes state values but costs training; group relative simpler with multiple samples.

A critic predicts expected return from state and can vary by token prefix. It adds training and memory costs and can introduce poor advantage estimates if miscalibrated. A prompt-group baseline estimates relative quality by generating sibling completions and scoring them. It saves critic training and trades that cost for additional samples and reliance on score diversity.

## 03. PPO rollout snapshot

### Q886. What is PPO rollout snapshot, and why does it matter?

**Fundamental.** PPO uses behavior policy that sampled batch as denominator, distinct from fixed reference.

### Q887. How does PPO rollout snapshot work in practice?

**Mechanism.** Store old log probs before updates; don't recompute with changed actor; refresh rollouts after limited epochs.

Store generated token IDs, masks and old log probabilities with the actor snapshot. Keep those old scores fixed through optimization epochs on the rollout, and recompute new scores for the same prefixes as actor weights change. A separate frozen reference can provide KL scores across many such batches.

### Q888. Actor updated 3 epochs; old policy should be?

**Scenario / numerical.** Original collection snapshot throughout those epochs, not previous minibatch or reference.

### Q889. Why ratios all exactly1 after every update?

**Debugging / analysis.** Old logprob recomputed from current policy, defeating importance correction; fix stored snapshot.

### Q890. How choose rollout refresh interval?

**Advanced design.** Limit drift via KL/clip fraction and resource budget; stale samples increase bias/variance.

## 04. PPO probability ratio

### Q891. What is PPO probability ratio, and why does it matter?

The PPO ratio compares the probability of a sampled action under the updated policy with the probability under the policy that originally produced it. A ratio of 1 means that action's probability is unchanged for that context. Above 1 means it became more probable. PPO multiplies the ratio by the advantage, which indicates whether the action did better or worse than its baseline. The ratio therefore measures change, while advantage tells you the direction the training signal favors.

### Q892. How does PPO probability ratio work in practice?

**Mechanism.** Compute $\rho_t=\exp(\ell_{\theta,t}-\ell_{\mathrm{old},t})$ from matched action log probabilities, using FP32 for numerical stability where appropriate. Reduce over valid generated actions.

### Q893. Old probability .2,new .3: ratio?

**Scenario / numerical.** 1.5; log difference ln1.5=.405465.

### Q894. Why overflow from ratio?

**Debugging / analysis.** Extreme log diff due drift, mismatch/masks or precision; diagnose before applying clipping.

The ratio is computed by exponentiating the difference between new and old log probabilities. A large positive difference can overflow in low precision. Inspect matching token IDs, masks, behavior sampling configuration and stored old log probabilities. Compute ratios with adequate precision and diagnose stale rollouts or updates that are too large using log-ratio histograms and clip statistics.

### Q895. Token vs sequence ratios?

**Advanced design.** Token ratio typical PPO; sequence product can huge variance and objective differs. Follow algorithm definition.

Multiplying token ratios yields the sequence ratio, so a modest discrepancy at every token compounds. A ratio of 1.05 at each of 100 tokens gives $1.05^{100}\approx131.5$. Token-level PPO instead uses ratios at individual sampled actions. The right aggregation depends on the objective, and switching between them changes its behavior.

## 05. clipped surrogate positive advantage

### Q896. What is clipped surrogate positive advantage, and why does it matter?

Positive advantage means the sampled action did better than expected, so the optimizer should generally make it more likely. The clipped PPO objective caps the incentive once its probability ratio exceeds the upper clipping threshold. For example, with a positive advantage of 1 and a threshold of 20%, ratios of 1.2 and 1.5 both give a clipped surrogate value of 1.2. This cap applies to the sample's contribution to the objective. Other tokens or shared parameters can still change the actual ratio.

### Q897. How does clipped surrogate positive advantage work in practice?

**Mechanism.** Maximize $\min(\rho_tA_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)$. For $A_t>0$, the surrogate gain is capped when $\rho_t>1+\epsilon$.

### Q898. A=2,rho=1.6,eps=.2: surrogate?

**Scenario / numerical.** The clipped surrogate is $\min(3.2,2.4)=2.4$. Increasing the ratio beyond the upper clip gives no additional gain for this positive-advantage sample.

The unclipped term is $1.6(2)=3.2$. With $\epsilon=0.2$, the clipped ratio is 1.2 and gives 2.4. The minimum yields 2.4. The surrogate stops rewarding further increases for this positive-advantage sample, while the actual ratio can still exceed 1.2.

### Q899. Why ratio below lower bound still penalized for A positive?

With positive advantage, making the action less likely should still hurt the objective. For example, with advantage 2 and ratio 0.5, the raw contribution is 1.0. At a clipping threshold of 20%, the clipped ratio is 0.8 and would produce a contribution of 1.6. PPO takes the smaller of the two and keeps 1.0. The lower boundary therefore does not hide an unfavorable action-probability decrease when its advantage is positive.

### Q900. Does clipping bound final policy change?

**Advanced design.** No hard guarantee across all actions and batches; monitor actual KL.

## 06. clipped surrogate negative advantage

### Q901. What is clipped surrogate negative advantage, and why does it matter?

**Fundamental.** For negative advantage, reduction of bad action probability beyond lower boundary stops increasing surrogate.

### Q902. How does clipped surrogate negative advantage work in practice?

**Mechanism.** A<0 changes ordering under min; clip applies appropriate pessimistic bound.

### Q903. A=-2,rho=.4,eps=.2: objective?

**Scenario / numerical.** The clipped surrogate is $\min(-0.8,-1.6)=-1.6$. The negative advantage reverses the ordering of the ratio terms.

### Q904. Why negative advantage ratio above upper bound not capped?

**Debugging / analysis.** Unclipped product more negative, so increasing bad action strongly penalized.

### Q905. How implement safely?

**Advanced design.** Compute min of two signed products, never clip advantage or force simplistic ratio cutoff.

## 07. PPO clip fraction

### Q906. What is PPO clip fraction, and why does it matter?

**Fundamental.** Fraction of sampled ratios outside clipping interval is drift diagnostic, not exact fraction of zero gradients.

### Q907. How does PPO clip fraction work in practice?

**Mechanism.** Measure valid-token ratios relative to [1-eps,1+eps]; also track sign-aware clipping and KL.

### Q908. 90% ratios outside range soon after update: concern?

**Scenario / numerical.** Large steps or mismatch; check old logprobs, reduce LR/epochs, fresh samples.

### Q909. Why clip fraction can be high despite low average KL?

**Debugging / analysis.** Ratios vary by token/task; mean hides tails. Inspect quantiles and slices.

### Q910. When adjust epsilon?

**Advanced design.** Only after verifying correctness; tune stability and actual quality, not simply increasing allowable drift.

## 08. GAE temporal residual

### Q911. What is GAE temporal residual, and why does it matter?

**Fundamental.** Generalized advantage estimation accumulates discounted TD residuals, balancing bias and variance.

### Q912. How does GAE temporal residual work in practice?

**Mechanism.** Form the residual $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$ and accumulate $\widehat A_t=\sum_{\ell\ge0}(\gamma\lambda)^\ell\delta_{t+\ell}$ over the valid trajectory.

### Q913. Deltas [.1,.5], gamma1,lambda.8: initial advantage?

**Scenario / numerical.** .1+.8*.5=.5; final .5.

### Q914. Why advantage at pad positions nonzero?

**Debugging / analysis.** Mask recursion or termination broken; reset at boundaries and mask invalid tokens.

### Q915. Lambda near0 vs1?

**Advanced design.** 0 uses local TD lower variance/more critic bias; 1 approaches long returns, often noisier.

## 09. value function regression

### Q916. What is value function regression, and why does it matter?

**Fundamental.** Critic predicts expected return/bootstrapped target; trained independently from policy surrogate.

### Q917. How does value function regression work in practice?

**Mechanism.** Target often A+V_old (detached); optimize MSE or clipped value loss with masks.

### Q918. Prediction .4,target1: squared error?

**Scenario / numerical.** (.4-1)^2=.36; factor half depends implementation.

### Q919. Why actor gradient leaks into value target?

**Debugging / analysis.** Targets/adv detached incorrectly; freeze computed targets for batch and inspect graph.

### Q920. When critic shares actor layers?

**Advanced design.** Saves compute, but gradient interference and optimizer weighting require testing; separate critic clearer.

## 10. value loss clipping

### Q921. What is value loss clipping, and why does it matter?

**Fundamental.** Some PPO implementations constrain critic change relative to old estimated value to stabilize updates.

### Q922. How does value loss clipping work in practice?

**Mechanism.** Compute unclipped squared error and clipped value prediction error; often take maximum per sample.

### Q923. Old V=.5,new1.2,target1,eps=.2: losses?

**Scenario / numerical.** Unclipped .04, clipped V=.7 error .09; pessimistic max .09 before coefficients.

### Q924. Why value clipping slows learning?

**Debugging / analysis.** Critic may need large legitimate changes; tune clipping and reward scale.

### Q925. Should value clipping mandatory?

**Advanced design.** No; algorithms differ. Compare value prediction and policy stability under controlled settings.

## 11. explained variance of critic

### Q926. What is explained variance of critic, and why does it matter?

**Fundamental.** Measures how well critic predicts variation in returns relative to residual variance.

### Q927. How does explained variance of critic work in practice?

**Mechanism.** Explained variance is $\mathrm{EV}=1-\dfrac{\mathrm{Var}(y-\widehat y)}{\mathrm{Var}(y)}$ for targets $y$ and predictions $\widehat y$. It is undefined when targets have zero variance.

### Q928. Target variance4,residual variance1: EV?

**Scenario / numerical.** .75; negative EV means residual variance exceeds target variance.

### Q929. Why EV NaN?

**Debugging / analysis.** Constant returns or empty valid targets; record degenerate batches rather than divide zero.

### Q930. What does high EV miss?

**Advanced design.** Constant prediction bias can coexist with high EV; inspect calibration, MSE and slices.

## 12. advantage whitening

### Q931. What is advantage whitening, and why does it matter?

**Fundamental.** Normalize advantage statistics to stabilize scale and gradient magnitudes; may change weighting.

### Q932. How does advantage whitening work in practice?

**Mechanism.** A'=(A-mean)/(std+eps), computed on intended valid tokens or groups; detach.

### Q933. Adv [1,3,5], population sd√(8/3): middle standardized?

**Scenario / numerical.** 0, endpoints approximately ±1.2247.

### Q934. Why normalizing padded zeros wrong?

**Debugging / analysis.** They shift mean/std and violate valid target weighting; mask first.

### Q935. Normalize global vs per-prompt?

**Advanced design.** Global preserves some relative prompt scale; group treats local difficulty comparatively; objective differs.

## 13. entropy bonus in PPO

### Q936. What is entropy bonus in PPO, and why does it matter?

**Fundamental.** Encourages policy distribution diversity by rewarding entropy in optimization.

### Q937. How does entropy bonus in PPO work in practice?

**Mechanism.** Minimize policy loss + value loss - c_e*H; sign matters. Optional reference KL separate.

### Q938. H increases .2 with c_e=.01: objective bonus change?

**Scenario / numerical.** +.002 in maximized objective (or -.002 minimized loss), assuming same units.

### Q939. Why entropy too high reduces accuracy?

**Debugging / analysis.** Uncertainty and random choices rewarded beyond task; tune and check rollout success.

### Q940. Entropy versus KL?

**Advanced design.** Entropy encourages distribution spread; KL anchors relative to reference, not necessarily increases entropy.

## 14. PPO minibatch epochs

### Q941. What is PPO minibatch epochs, and why does it matter?

**Fundamental.** Reuse one rollout batch several times to improve sample efficiency while keeping old policy fixed.

### Q942. How does PPO minibatch epochs work in practice?

**Mechanism.** Shuffle valid examples, recompute new logprobs, use frozen old values/advantages, limit epochs by drift.

### Q943. More epochs increase training speed per rollout but risk?

**Scenario / numerical.** Growing off-policy mismatch and overfit to sampled batch; monitor ratios and fresh evaluation.

### Q944. Why last PPO minibatch unstable?

**Debugging / analysis.** Variable tokens, outliers or ordering; use correct reduction and inspect data, not just average.

### Q945. How pick update-to-rollout ratio?

**Advanced design.** Sweep wall-clock/quality and KL, ensure enough on-policy refresh and stable infrastructure.

## 15. masked token-level RL objective

### Q946. What is masked token-level RL objective, and why does it matter?

**Fundamental.** Only generated valid response tokens should enter policy, entropy, KL and value losses unless algorithm defines others.

### Q947. How does masked token-level RL objective work in practice?

**Mechanism.** Use completion mask aligned to sampled actions and shifted logits; exclude prompt/pads, handle EOS consistently.

### Q948. Prompt 1000, answer20 tokens: include prompt ratios?

**Scenario / numerical.** Normally no; response actions sampled. Prompt context influences representations though not policy loss.

### Q949. Why policy loss changes with padding?

**Debugging / analysis.** Wrong reduction or masks, positions and logprob alignment; test same trajectories padded/unpadded.

### Q950. How handle tool observation tokens?

**Advanced design.** Environment outputs aren't actor actions; exclude from policy gradient, use in state/context and mask accordingly.

## 16. KL inside PPO reward

### Q951. What is KL inside PPO reward, and why does it matter?

**Fundamental.** RLHF may subtract sampled ref log-ratio as per-token reward shaping, with terminal RM score added.

### Q952. How does KL inside PPO reward work in practice?

**Mechanism.** r'_t=r_t-beta*(logpi_behavior-logpi_ref); other methods use explicit loss KL; avoid double penalty unintentionally.

### Q953. Terminal reward2, sampled KL .5 summed,beta.2: shaped return?

**Scenario / numerical.** 1.9 under gamma1 and simplified sum, each token contribution depends on placement.

### Q954. Why KL penalty applied twice?

**Debugging / analysis.** Reward shaping plus extra objective KL without design; inspect objective definitions and units.

### Q955. When exact KL loss better?

**Advanced design.** If full distributions available and desired differentiable penalty; compare memory/variance and intended formulation.

## 17. PPO loss sign conventions

### Q956. What is PPO loss sign conventions, and why does it matter?

**Fundamental.** Libraries minimize scalar losses; mathematical policy objective usually maximized, requiring negative surrogate.

### Q957. How does PPO loss sign conventions work in practice?

**Mechanism.** total=-surrogate+c_v*value_loss-c_e*entropy+specified KL. Keep signs explicit and detached targets.

### Q958. Surrogate .8,value .2,c_v=.5,entropy .4,c_e=.01: total?

**Scenario / numerical.** -.8+.1-.004=-.704, excluding KL.

### Q959. Why rewards go down immediately with updates?

**Debugging / analysis.** Potential sign flip, incorrect advantage or stale ratio; test scalar examples and gradients.

### Q960. How unit-test custom PPO?

**Advanced design.** Verify positive/negative clipping cases, masks, detached old values, exactly computed gradients on toy logits.

## 18. RL rollout logprob collection

### Q961. What is RL rollout logprob collection, and why does it matter?

**Fundamental.** Store sampled tokens, actual old logprobs, masks, reward/values and version to reproduce objective.

### Q962. How does RL rollout logprob collection work in practice?

**Mechanism.** Generation backend and scoring model must agree on sampling distribution or correction; save precision and template.

### Q963. Generation temperature .7 but learner uses raw logp: issue?

**Scenario / numerical.** Behavior probabilities differ; align scoring convention or apply method-specific correction, otherwise ratios wrong.

### Q964. Why cached old logps mismatch recomputation?

**Debugging / analysis.** Different tokenizer, weights, precision, sampling settings or shift; compare exact trajectories.

### Q965. How use vLLM rollout workers?

**Advanced design.** Synchronize actor revisions securely, track old behavior and adapter identity; test parity against learner.

## 19. PPO nonfinite debugging

### Q966. What is PPO nonfinite debugging, and why does it matter?

**Fundamental.** NaN/Inf often signals exponentials, empty masks, unstable reward/value scale or precision errors.

### Q967. How does PPO nonfinite debugging work in practice?

**Mechanism.** Record first nonfinite tensor, old/new logp ranges, ratio/advantage and gradients, exact batch.

### Q968. std reward zero and epsilon absent: what occurs?

**Scenario / numerical.** Division by zero in whitening; handle degenerate batch and guard eps.

### Q969. Why clipping after exp not sufficient?

**Debugging / analysis.** exp can overflow before clamp and signed objective may still use unbounded term; diagnose log ratio causes.

### Q970. What is safe recovery?

**Advanced design.** Skip invalid update only with logging, restore known checkpoint and fix data/numerics; don't silently hide repeated failure.

## 20. PPO versus TRPO

### Q971. What is PPO versus TRPO, and why does it matter?

**Fundamental.** TRPO approximates constrained optimization under KL trust region; PPO uses simpler first-order surrogate clipping/penalty.

### Q972. How does PPO versus TRPO work in practice?

**Mechanism.** TRPO solves approximate constrained step with curvature; PPO repeated minibatch SGD and clipped ratio.

### Q973. Why PPO easier at LLM scale?

**Scenario / numerical.** No expensive explicit trust-region second-order solves; simpler distributed gradient updates.

### Q974. Why PPO still may exceed KL target?

**Debugging / analysis.** Clipping local samples not hard constraint; monitor KL and early stop/adaptive control.

### Q975. When select alternatives?

**Advanced design.** If verifier and group sampling support critic-free RL or offline pairs available, compare PPO cost with GRPO/DPO.

## Deep-dive laboratory: PPO clipping and GAE

For action $a_t$ at state $s_t$, use $\rho_t=\pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)=\exp(\ell_{\theta,t}-\ell_{\mathrm{old},t})$. The clipped objective is

$$
\mathcal J_{\mathrm{clip}}=\mathbb E_t\!\left[\min\!\left(\rho_tA_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\right)\right].
$$

The old policy generated the rollout. The frozen reference anchors regularization and typically stays fixed across many rollouts.

GAE uses $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$ and $\widehat A_t=\delta_t+\gamma\lambda\,\widehat A_{t+1}$ at nonterminal steps. Distinguish true completion from a time-limit truncation and follow the objective's bootstrapping rule.

```mermaid
flowchart LR
 A["Old policy rollout"] --> B["Rewards and value estimates"]
 B --> C["GAE advantages"]
 C --> D["New policy logprobs"]
 D --> E["Clipped surrogate"]
 E --> F["Actor and value updates"]
 F --> G["Fresh rollout"]
```

```python
def surrogate(ratio,adv,eps=.2):
    clipped=max(1-eps,min(1+eps,ratio))
    return min(ratio*adv,clipped*adv)
assert surrogate(1.5,2.)==2.4
assert surrogate(1.5,-2.)==-3.
assert surrogate(.5,-2.)==-1.6
```

The numerical example illustrates why clipping depends on advantage sign. Log the ratio distribution, clip fraction, policy KL, entropy, value error and reward by length and task. Excessive epochs on stale rollouts can invalidate the intended proximal behavior. For variable-length sequences, normalize the masked objective according to the chosen algorithm, not by padded length.

### Tensor-level PPO objective (PyTorch)

```python
import torch
def ppo_actor_loss(new_lp, old_lp, advantage, mask, eps=.2):
    # Inputs aligned over completion tokens; old_lp and A are fixed.
    valid = mask.bool()
    log_ratio = new_lp[valid].float() - old_lp.detach()[valid].float()
    adv = advantage.detach()[valid].float()
    if log_ratio.numel() == 0:
        raise ValueError("Empty completion batch")
    ratio = log_ratio.exp()
    surrogate = torch.minimum(ratio * adv,
        ratio.clamp(1-eps, 1+eps) * adv)
    return -surrogate.mean()
```

This isolates the clipped actor term; a complete PPO system also needs rollout generation, value-function loss, GAE, reference regularization (if used), distributed reduction, and numerical checks. Monitor nonfinite ratios rather than silently clipping log-ratios without recording the change in objective.

