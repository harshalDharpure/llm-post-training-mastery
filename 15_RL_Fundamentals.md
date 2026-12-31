# Reinforcement learning foundations — Q676–750

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. Markov decision process for generation

### Q676. What is Markov decision process for generation, and why does it matter?

**Fundamental.** An MDP models states, actions, transition, reward and horizon; causal LM state can be prompt plus generated prefix.

### Q677. How does Markov decision process for generation work in practice?

**Mechanism.** Action appends token; terminal EOS/limit; transition often deterministic given token; reward may depend entire response.

### Q678. For prefix '2+2=' and action '4', next state?

**Scenario / numerical.** Append sampled token, then transition to EOS or next generation position; reward from chosen verifier.

### Q679. Why state missing history invalidates model?

**Debugging / analysis.** Transition/reward may depend earlier context, so insufficient state violates Markov assumption; include full relevant prefix.

### Q680. How model tool use?

**Advanced design.** Include tool results and environment state, termination and action schema; trajectories may involve nondeterministic external effects.

## 02. policy distribution

### Q681. What is policy distribution, and why does it matter?

**Fundamental.** A policy maps state to probability distribution over available actions, e.g. vocabulary tokens.

### Q682. How does policy distribution work in practice?

**Mechanism.** pi_theta(a∣s)=softmax(logits) under defined decoding distribution; sampling filters change behavior policy.

### Q683. Logits [0,0,0]: action probabilities?

**Scenario / numerical.** Uniform 1/3 each at ordinary softmax; masks or decoding settings can change support.

### Q684. Why collection policy differs learner logprobs?

**Debugging / analysis.** Temperature/top-p or version mismatch; record actual behavior distribution and scoring convention.

### Q685. How ensure policy gradients valid?

**Advanced design.** Use compatible samples, log probabilities, masks and objective; account for off-policy corrections where required.

## 03. reward versus return

### Q686. What is reward versus return, and why does it matter?

**Fundamental.** Immediate reward scores transition/action; return sums future discounted rewards from time t.

### Q687. How does reward versus return work in practice?

**Mechanism.** G_t=sum_k gamma^k r_(t+k); for terminal-only reward and gamma1 every prior return equals terminal reward.

### Q688. Rewards [0,0,3], gamma=.9, initial return?

**Scenario / numerical.** .9²*3=2.43; final immediate reward 3.

### Q689. Why reward scale changes optimization?

**Debugging / analysis.** Gradient/advantage magnitudes and KL tradeoff change; normalize or tune coefficients with observed metrics.

### Q690. When use gamma close to one?

**Advanced design.** Whole-completion objectives often need long credit assignment; discounting can introduce length preferences.

## 04. value function

### Q691. What is value function, and why does it matter?

**Fundamental.** State value estimates expected future return under a policy; baseline reduces policy gradient variance.

### Q692. How does value function work in practice?

**Mechanism.** V_pi(s)=E[G_t∣s]; Q_pi(s,a)=E[G_t∣s,a]; critic predicts values from states.

### Q693. If expected return .7 and actual return1, simple advantage?

**Scenario / numerical.** 1-.7=.3 using Monte Carlo return and baseline.

### Q694. Why critic predicts all zero?

**Debugging / analysis.** Reward sparsity, wrong masks, insufficient training or detached gradient; inspect targets and value loss.

### Q695. When omit learned value model?

**Advanced design.** Group/Monte Carlo baselines can reduce cost when reliable relative samples available; may increase variance.

## 05. advantage estimation

### Q696. What is advantage estimation, and why does it matter?

**Fundamental.** Advantage quantifies action return relative to expected state return; positive encourages action, negative discourages.

### Q697. How does advantage estimation work in practice?

**Mechanism.** A(s,a)=Q(s,a)-V(s); samples estimate with returns, TD or GAE.

### Q698. Q=2.5,V=3, advantage?

**Scenario / numerical.** -.5; action worse than expected despite positive absolute reward.

### Q699. Why raw scores not enough?

**Debugging / analysis.** Prompt difficulty and baseline differences confound comparisons; center appropriately to lower variance.

### Q700. When normalize advantages?

**Advanced design.** Can improve scale stability; group or batch normalization introduces weighting choices and small-variance issues.

## 06. temporal difference learning

### Q701. What is temporal difference learning, and why does it matter?

**Fundamental.** Bootstraps value from next state to reduce long-horizon variance but depends on critic accuracy.

### Q702. How does temporal difference learning work in practice?

**Mechanism.** delta=r+gamma V_next-V_current, V updates toward r+gamma V_next; terminal next value zero.

### Q703. r=.2,gamma=.9,V_next=.5,V=.6: delta?

**Scenario / numerical.** .2+.45-.6=.05 positive TD residual.

### Q704. Why terminal bootstrap wrong?

**Debugging / analysis.** No future reward after termination; set next state value zero unless truncation convention allows bootstrap.

### Q705. TD versus Monte Carlo?

**Advanced design.** TD lower variance with bias from critic; Monte Carlo unbiased under on-policy sampling but noisy.

## 07. discount factor

### Q706. What is discount factor, and why does it matter?

**Fundamental.** Gamma weights future rewards relative to immediate ones, influential for credit assignment and horizon.

### Q707. How does discount factor work in practice?

**Mechanism.** For gamma in [0,1], delayed reward at k weighted gamma^k; episodic terminal tasks often gamma1.

### Q708. Terminal reward1 after 10 transitions, gamma=.9; weight?

**Scenario / numerical.** If delay k=10, .9^10=.3487; indexing depends current transition.

### Q709. Why gamma creates length bias?

**Debugging / analysis.** Longer trajectories with same terminal reward receive lower early return if gamma<1; evaluate objective alignment.

### Q710. How choose gamma?

**Advanced design.** By actual task horizon and reward semantics; tune and record rather than inherit control-task defaults.

## 08. exploration and exploitation

### Q711. What is exploration and exploitation, and why does it matter?

**Fundamental.** Explore diverse actions to discover better responses while exploiting existing high-reward behavior.

### Q712. How does exploration and exploitation work in practice?

**Mechanism.** Sample policy with entropy/temperature and structured curriculum; balance validity and diversity.

### Q713. All greedy rollouts identical: what risk?

**Scenario / numerical.** No variation for relative rewards; sample diverse candidates where objective permits.

### Q714. Why extreme temperature hurts?

**Debugging / analysis.** Too much probability on low-quality tokens reduces valid solutions and stable log-ratios; measure diversity and pass rate.

### Q715. How balance exploration?

**Advanced design.** Track entropy, reward variance, verifier success and final accuracy; schedule sampling based on task difficulty.

## 09. policy entropy

### Q716. What is policy entropy, and why does it matter?

**Fundamental.** Measures uncertainty of action distribution; can diagnose collapse/exploration and appear as regularization.

### Q717. How does policy entropy work in practice?

**Mechanism.** H(pi)=-sum_a pi(a)ln pi(a); finite uniform maximizes log V.

### Q718. Two equally likely actions entropy?

**Scenario / numerical.** ln2=.6931 nats (1 bit). Greedy deterministic entropy zero.

### Q719. Why high entropy not automatically good?

**Debugging / analysis.** May signal random poor outputs instead of useful exploration; judge correctness and diversity together.

### Q720. When use entropy bonus?

**Advanced design.** When premature concentration impedes learning; tune relative to reward/KL and avoid rewarding randomness.

## 10. on-policy versus off-policy

### Q721. What is on-policy versus off-policy, and why does it matter?

**Fundamental.** On-policy learns from current behavior; off-policy uses trajectories generated by another policy and needs appropriate treatment.

### Q722. How does on-policy versus off-policy work in practice?

**Mechanism.** PPO collects old snapshot, updates limited epochs; off-policy methods may use importance sampling or other algorithms.

### Q723. Learner version v5 trains rollouts from v1; concern?

**Scenario / numerical.** Large policy mismatch, stale logprobs, high ratios and bias; bound lag or collect fresher data.

### Q724. Why replay old RL rollouts risky?

**Debugging / analysis.** Behavior distribution drifts and rewards may differ; use method designed for replay and validate.

### Q725. When offline preference training preferable?

**Advanced design.** Static labeled pairs available and online reward/rollout compute limited; DPO isn't online RL.

## 11. importance support in RL

### Q726. What is importance support in RL, and why does it matter?

**Fundamental.** Importance ratio corrects target-vs-behavior expectations only when target probability mass covered by behavior.

### Q727. How does importance support in RL work in practice?

**Mechanism.** rho=pi(a∣s)/mu(a∣s); compute log difference and clip where objective intended.

### Q728. Behavior probability zero but target positive: ratio?

**Scenario / numerical.** Undefined/infinite; target event never sampled, cannot estimate from behavior alone.

### Q729. Why top-k behavior complicates ratios?

**Debugging / analysis.** Truncates support; learner raw probabilities differ from actual sampled distribution; record consistent semantics.

### Q730. How handle mismatch in practice?

**Advanced design.** Collect fresh diverse samples, align sampling/scoring, monitor distribution drift; use objective-specific corrections.

## 12. Monte Carlo policy gradient

### Q731. What is Monte Carlo policy gradient, and why does it matter?

**Fundamental.** REINFORCE estimates reward-weighted log-probability gradients without differentiating discrete sampled action.

### Q732. How does Monte Carlo policy gradient work in practice?

**Mechanism.** grad J=E[R sum_t grad log pi(a_t∣s_t)]; subtract action-independent baseline to reduce variance.

### Q733. If reward negative, how change sampled action?

**Scenario / numerical.** Gradient ascent with negative weight decreases its log probability locally, all else equal.

### Q734. Why variance high for long sequences?

**Debugging / analysis.** One terminal reward assigned many uncertain actions; many samples and baseline/GAE can help.

### Q735. When simplest REINFORCE useful?

**Advanced design.** Short verified tasks or reference implementation; compare critic/group variants for stability and cost.

## 13. credit assignment in language RL

### Q736. What is credit assignment in language RL, and why does it matter?

**Fundamental.** Attribute final reward to token decisions and intermediate tool/actions across long trajectory.

### Q737. How does credit assignment in language RL work in practice?

**Mechanism.** Outcome reward propagates to tokens; dense/process rewards or critic estimates may improve attribution, but introduce biases.

### Q738. Answer wrong due to one arithmetic token; how detect?

**Scenario / numerical.** Verifier final reward alone doesn't locate error; use step checking, corrective data or process model.

### Q739. Why arbitrary per-step bonuses problematic?

**Debugging / analysis.** Model optimizes proxy (length/format) instead of outcome; validate independently.

### Q740. When use process supervision?

**Advanced design.** Reliable intermediate labels/checks available; evaluate final correctness and checker exploitation.

## 14. episodic termination and truncation

### Q741. What is episodic termination and truncation, and why does it matter?

**Fundamental.** EOS/task success ends episode; max-length/time cap truncates it and may have different bootstrap semantics.

### Q742. How does episodic termination and truncation work in practice?

**Mechanism.** Mask invalid padding, distinguish terminal vs truncated, assign reward consistent with task outcome.

### Q743. Max tokens reached before answer: mark successful?

**Scenario / numerical.** No unless verifier establishes success; record truncation separately and use proper terminal/bootstrap policy.

### Q744. Why reward for partial sequence noisy?

**Debugging / analysis.** Incomplete outputs not comparable; explicit truncation reward/handling and max-length tuning.

### Q745. How choose horizon?

**Advanced design.** Based on required reasoning/tool steps and cost; measure truncation and length gaming.

## 15. reward shaping

### Q746. What is reward shaping, and why does it matter?

**Fundamental.** Modify sparse rewards with intermediate signals to guide search; may alter optimal policy depending shaping.

### Q747. How does reward shaping work in practice?

**Mechanism.** Potential-based form gamma Phi(s')−Phi(s) preserves optimal policies under suitable assumptions; arbitrary bonuses may not.

### Q748. Format bonus .9, correctness1: risk?

**Scenario / numerical.** Incorrect formatted output can approach correct score; balance/scaffold and verify actual success.

### Q749. Why reward proxy exploited?

**Debugging / analysis.** Model discovers high-score shortcuts; inspect adversarial outputs, strengthen verifier and separate metrics.

### Q750. When use shaping?

**Advanced design.** When sparse reward prevents useful exploration and intermediate signals reliable; compare outcome-only ablation.

## Deep-dive laboratory: from return to policy gradient

For transition (s_t,a_t,r_t,s_(t+1)), discounted return G_t=Σ_(k≥0)γ^k r_(t+k). The Bellman expectation equation is V^π(s)=E_π[r+γV^π(s')]. The policy gradient follows from ∇p= p∇log p:

$$\nabla_\theta J=\mathbb E[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)(G_t-b(s_t))].$$

An action-independent baseline has expectation zero in the gradient term and can reduce variance; using an action-dependent baseline without correction may introduce bias.

```mermaid
flowchart LR
 S[Prompt or state] --> A[Sample token action]
 A --> E[Environment or next prefix]
 E --> R[Reward]
 E --> S
 R --> G[Return and advantage]
 G --> U[Policy update]
```

```python
rewards=[0.,0.,1.]
gamma=.9
returns=[]
g=0.
for reward in reversed(rewards):
    g=reward+gamma*g
    returns.append(g)
returns.reverse()
assert all(abs(a-b)<1e-12 for a,b in zip(returns,[.81,.9,1.]))
```

For LLMs, states are prompt plus generated prefix, actions are tokens, and reward may arrive only at EOS. A correct final result is not evidence that every intermediate claim is correct. Sparse rewards require a feasible task distribution, exploratory samples and independent outcome tests.

