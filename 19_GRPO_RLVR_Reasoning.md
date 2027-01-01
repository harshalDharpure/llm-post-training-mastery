# GRPO, RLVR and reasoning — Q1101–1200

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. group relative policy optimization

### Q1101. What is group relative policy optimization, and why does it matter?

**Fundamental.** GRPO estimates relative advantages among sampled responses to the same prompt, avoiding a separate learned critic in its standard formulation.

The group supplies a prompt-specific baseline: responses scoring above their peers receive positive relative advantage and lower-scoring responses negative advantage. This is especially attractive where outcomes can be checked automatically, such as a verified mathematical answer or code tests. It avoids critic training, but it does not avoid generating, scoring and storing several responses per prompt.

### Q1102. How does group relative policy optimization work in practice?

**Mechanism.** Sample G responses, compute reward statistics per group, normalize and optimize masked clipped policy objective; optional reference KL.

A common illustration is $A_i=(r_i-\bar r)/(\mathrm{std}(r)+\epsilon)$, then apply those advantages to the generated response tokens in a policy objective. Implementations differ in standard-deviation convention, loss aggregation, clipping and KL handling, so inspect the actual trainer. For rewards [2,0,2,0], the population mean is 1 and standard deviation is 1, producing [1,-1,1,-1] before epsilon.

### Q1103. Rewards [2,0,2,0], population std?

**Scenario / numerical.** Mean1,std1, advantages [+1,-1,+1,-1] before epsilon.

### Q1104. Why no learning signal for identical rewards?

**Debugging / analysis.** Centered reward zero, so relative advantages zero; other terms may still contribute.

Both all-correct and all-incorrect groups can have this problem. Investigate task difficulty, reward parsing, rollout diversity and whether the verifier is too coarse. A larger group can increase the chance of mixed outcomes but costs more generation and may not help if all samples share the same systematic failure. A configured KL regularizer can still produce gradients even when the reward-derived advantages are zero.

### Q1105. When choose GRPO vs PPO?

**Advanced design.** Reliable prompt-level rewards and enough diverse samples; avoids critic memory but rollout group cost increases.

GRPO is attractive when several responses to one prompt can be scored reliably and mixed outcomes occur often enough. PPO offers a learned state-value baseline, which may be valuable for longer trajectories or sparse comparisons. Compare wall-clock compute spent generating each batch, memory for the critic and result quality against the same independent verifier.

## 02. group size and sample diversity

### Q1106. What is group size and sample diversity, and why does it matter?

Group size is the number of responses generated for a single prompt before estimating relative advantages. The useful signal comes from diversity in rewards. If four different responses all fail the verifier, they still provide no relative contrast for that prompt. Generating more responses increases compute and can improve the chance of observing both success and failure. Measure mixed-reward groups, successful responses per unit of generation and downstream quality when choosing a size.

### Q1107. How does group size and sample diversity work in practice?

**Mechanism.** With $G$ independent binary outcomes and success probability $p$, the chance of seeing both outcomes is $1-p^G-(1-p)^G$. Actual sampled completions may be correlated.

### Q1108. p=.5,G4: chance nonconstant group?

**Scenario / numerical.** 1-2*(.5)^4=.875 under independence.

At $p=0.5$ and $G=4$, there are 16 equally likely ordered binary outcomes under independence. Two outcomes are constant, so $14/16=87.5\%$ are mixed. Estimate the observed rate by prompt difficulty because actual rollouts can share failure modes.

### Q1109. Why bigger group still all fail?

**Debugging / analysis.** Prompt too difficult, correlated decoding or reward bug; improve SFT warm start, curriculum and verifier.

Check raw model answers and individual reward components. If known-good answers are scored zero, debug the verifier. If all outputs are genuinely wrong, test an SFT warm start or curriculum with solvable prompts. More samples offer limited benefit if the policy repeats the same failure.

### Q1110. How allocate generation budget?

At a fixed generation budget, you can spend tokens on more prompts or on more responses per prompt. Favor a larger group when there is measurable variation but too few groups include both good and bad completions. Favor prompt coverage when a small group already has useful contrast, or when the model repeats the same failure regardless of group size. Run a controlled comparison with equal total generated tokens and track the share of groups that produce a useful training signal.

## 03. reward standardization in GRPO

### Q1111. What is reward standardization in GRPO, and why does it matter?

Reward standardization measures how each response scores relative to the other responses for the same prompt. Start by subtracting the group's mean so above-average answers receive positive values and below-average answers receive negative values. Some versions also divide by the group's standard deviation to make updates less sensitive to the raw reward units. This changes how much different prompt groups contribute, so record which convention your implementation uses.

### Q1112. How does reward standardization in GRPO work in practice?

**Mechanism.** A common group advantage is $A_i=(r_i-\overline r)/(\mathrm{std}(r)+\epsilon)$. Check the chosen sample or population standard deviation and the trainer's normalization variant.

### Q1113. Rewards [0,1,2], population std√(2/3): advantages?

The mean reward is 1, so the three centered rewards are minus 1, 0 and plus 1. The population variance is $(1+0+1)/3=2/3$, and its square root is about 0.8165. Dividing each centered score by 0.8165 gives advantages of about **minus 1.225, 0 and plus 1.225** when epsilon is small. A sample standard deviation would yield a different number, so state the convention.

### Q1114. Why tiny variance causes instability?

When reward differences are tiny, subtracting the mean and dividing by a tiny standard deviation can make small scoring differences look important. Those differences may come from evaluator noise. Add a denominator floor or use a normalization variant suitable for the reward scale, then log low-variance groups and inspect example scores. An exactly constant group has zero centered rewards, while a nearly constant group can still produce a strong normalized contrast.

### Q1115. Should divide by std always?

**Advanced design.** No; normalization changes weighting across difficulty/reward scales. Compare variants and document.

## 04. GRPO equal-reward groups

### Q1116. What is GRPO equal-reward groups, and why does it matter?

**Fundamental.** All responses receive identical outcome, so group-relative contrast carries no reward learning signal.

### Q1117. How does GRPO equal-reward groups work in practice?

**Mechanism.** Track all-correct/all-wrong groups and nonzero-advantage fraction; adjust sampling/curriculum.

### Q1118. Group [1,1,1,1]: advantage for each?

**Scenario / numerical.** Zero after subtracting mean; no relative reward gradient in standard normalization.

### Q1119. Why large training batch has near-zero gradients?

**Debugging / analysis.** Many degenerate groups or broken reward; inspect group reward variance and prompt difficulty.

### Q1120. How use difficult but informative prompts?

**Advanced design.** Select tasks with mixed success around current capability; avoid only impossible/trivial prompts and keep coverage.

## 05. GRPO token versus response reduction

### Q1121. What is GRPO token versus response reduction, and why does it matter?

**Fundamental.** Averaging tokens per response then responses differs from global token mean and affects length weighting.

### Q1122. How does GRPO token versus response reduction work in practice?

**Mechanism.** Define objective reduction over valid tokens and group responses; apply same masks for ratios/KL.

### Q1123. One 10-token and one 100-token response: per-token global weight?

**Scenario / numerical.** Long response has ten times number of terms; response-average weighting gives each equal top-level weight.

### Q1124. Why reasoning length increases during GRPO?

**Debugging / analysis.** Reward, normalization and truncation may favor long outputs; inspect length-conditioned accuracy and cost.

### Q1125. How compare reduction variants?

**Advanced design.** Use exact definition, match budget, analyze response length and quality; avoid unqualified claims.

## 06. verifiable reward design

### Q1126. What is verifiable reward design, and why does it matter?

**Fundamental.** RLVR uses automatic correctness feedback where outcome can be checked reliably, rather than solely subjective RM.

### Q1127. How does verifiable reward design work in practice?

**Mechanism.** Use executable tests, exact algebra/equivalence, schema/result checks; handle invalid/timeouts and security separately.

### Q1128. Model outputs correct number with incorrect units: reward?

**Scenario / numerical.** Task verifier must validate units and format, not just numeric substring; reject if required semantics wrong.

### Q1129. Why regex answer matching exploitable?

**Debugging / analysis.** Model may include many candidates or exploit parsing; define final answer extraction and validate exact outcome.

### Q1130. How choose verifier?

**Advanced design.** Prefer deterministic complete test, adversarial audit, held-out checks and expert review for ambiguous tasks.

## 07. math answer verification

### Q1131. What is math answer verification, and why does it matter?

**Fundamental.** Mathematical equivalence can require normalization, symbolic comparison or numerical tolerance, not exact string equality.

### Q1132. How does math answer verification work in practice?

**Mechanism.** Parse final expression safely; check domain, units and constraints; use exact rational or validated symbolic rules.

### Q1133. Answers 1/2 and 0.5: equivalent?

**Scenario / numerical.** Yes for exact numeric question; parse rational/decimal consistently and check required form.

### Q1134. Why numerical spot checks insufficient for identities?

**Debugging / analysis.** Distinct functions may agree on sample points; include symbolic equivalence/domain or robust tests, label uncertainty.

### Q1135. When require proof verification?

**Advanced design.** When final answer insufficient to establish reasoning; formal verifier or human proof rubric where possible.

## 08. code reward from tests

### Q1136. What is code reward from tests, and why does it matter?

**Fundamental.** Execute candidate programs in restricted test environment and score behavior, not mere syntax.

### Q1137. How does code reward from tests work in practice?

**Mechanism.** Use trusted hidden tests, deterministic limits, sandbox isolation, timeout and result validation; don't execute arbitrary code unrestricted.

### Q1138. Code passes sample but fails empty input: reward?

**Scenario / numerical.** Sample pass insufficient; hidden edge cases determine actual completion correctness.

### Q1139. Why model exploits test harness?

**Debugging / analysis.** Weak tests or accessible expected outputs; isolate runner and prevent source/data leakage.

### Q1140. How score partial correctness?

**Advanced design.** Use predefined weighted test cases if meaningful; avoid shaping that incentivizes bypassing full requirements.

## 09. SQL execution reward

### Q1141. What is SQL execution reward, and why does it matter?

**Fundamental.** Verify generated SQL by actual query result against expected answer on safe isolated databases.

### Q1142. How does SQL execution reward work in practice?

**Mechanism.** Parse allowed read-only queries, execute under limits and compare results on diverse snapshots.

### Q1143. Query correct on one snapshot accidentally: what test?

**Scenario / numerical.** Vary data, duplicate rows and nulls; compare semantics/result across snapshots.

### Q1144. Why execution success is bad standalone reward?

**Debugging / analysis.** Syntactically valid wrong queries pass; check expected result and access constraints.

### Q1145. How handle equivalent SQL?

**Advanced design.** Execution or semantic equivalence rather than literal match; include sort/multiset criteria.

## 10. structured-output reward

### Q1146. What is structured-output reward, and why does it matter?

**Fundamental.** Syntax and semantic validation provide distinct signals for JSON/tool calls and structured generation.

### Q1147. How does structured-output reward work in practice?

**Mechanism.** Parse, validate schema then check fields/task outcome; separate format from correctness.

### Q1148. JSON valid but wrong product ID: reward?

**Scenario / numerical.** Format success only; semantic validation fails. Avoid treating format as complete reward.

### Q1149. Why output contains many alternatives?

**Debugging / analysis.** Checker accepts any substring; require single valid answer and strict parsing.

### Q1150. Constrained decoding vs format RL?

**Advanced design.** Grammar ensures syntax; RL/SFT can improve semantic choices. Combine if needed.

## 11. verifier exploitation audit

### Q1151. What is verifier exploitation audit, and why does it matter?

**Fundamental.** Search for responses that receive reward without satisfying intended task to prevent proxy optimization.

### Q1152. How does verifier exploitation audit work in practice?

**Mechanism.** Generate adversarial candidates, compare reward to independent ground truth, categorize loopholes and fix.

### Q1153. Actor returns boilerplate that passes keyword checker: action?

**Scenario / numerical.** Disable vulnerable reward path, inspect data, add semantic tests and roll back checkpoint.

### Q1154. Why reward hacking increases over time?

**Debugging / analysis.** RL explores loopholes and reinforces them; static checker weaknesses amplified.

### Q1155. How release verifier version?

**Advanced design.** Version tests/rubric, compare old/new scores on frozen cases and validate false positives/negatives.

## 12. outcome versus process supervision in reasoning

### Q1156. What is outcome versus process supervision in reasoning, and why does it matter?

**Fundamental.** Outcome reward evaluates final solution; process supervision evaluates steps, potentially improving credit assignment.

### Q1157. How does outcome versus process supervision in reasoning work in practice?

**Mechanism.** Combine verified final correctness with step labels if reliable; process reward needs robust aggregation and alternative reasoning coverage.

### Q1158. Correct final result via wrong intermediate proof: concern?

**Scenario / numerical.** Outcome-only may reward lucky answer; assess proof correctness if that's task requirement.

### Q1159. Why PRM favors common style?

**Debugging / analysis.** Training labels/rubric may conflate style with logic; diversify verified solution paths.

### Q1160. How choose approach?

**Advanced design.** Outcome if robust complete verifier; process if valid step supervision and credit assignment valuable.

## 13. reasoning SFT warm start

### Q1161. What is reasoning SFT warm start, and why does it matter?

**Fundamental.** Verified worked solutions establish useful behavior before online RL, reducing all-failure rollouts.

### Q1162. How does reasoning SFT warm start work in practice?

**Mechanism.** Curate accurate traces and final answers, filter verbosity/errors, train SFT and measure initial pass rate.

### Q1163. Base pass@1 1%, every GRPO group fails: first intervention?

**Scenario / numerical.** Warm start from verified simpler solutions or stronger checkpoint; adjust curriculum to attainable tasks.

### Q1164. Why teacher traces harm student?

**Debugging / analysis.** Wrong, unnecessarily long or incompatible reasoning patterns; verify and use student-appropriate examples.

### Q1165. When skip reasoning traces?

**Advanced design.** If task only requires answer and outcome RL works, compare concise SFT versus traces under cost limits.

## 14. rejection sampling versus online RL

### Q1166. What is rejection sampling versus online RL, and why does it matter?

**Fundamental.** Selection-based training retains valid generated answers for SFT; policy gradient RL updates from reward-weighted samples.

### Q1167. How does rejection sampling versus online RL work in practice?

**Mechanism.** Rejection sampling generates K then selects; RL uses ratios/advantages and possibly negative signals across evolving policy.

### Q1168. K=8, independent p=.1, chance success?

**Scenario / numerical.** 1-.9^8≈.5695; actual diversity determines benefit.

### Q1169. Why selected samples become homogeneous?

**Debugging / analysis.** Same high-frequency solution chosen repeatedly; dedup and preserve diverse verified strategies.

### Q1170. When rejection SFT enough?

**Advanced design.** Reliable demonstrations available and rollout budget modest; test incremental RL only if meaningful gains.

## 15. best-of-N inference

### Q1171. What is best-of-N inference, and why does it matter?

**Fundamental.** Generate N candidates and select with verifier/judge, exchanging extra inference compute for possible higher success.

### Q1172. How does best-of-N inference work in practice?

**Mechanism.** With $N$ independent attempts and success probability $p$, at least one succeeds with probability $1-(1-p)^N$. Final selected-answer accuracy also depends on the reliability of the selector.

### Q1173. p=.3,N4, ideal best success?

**Scenario / numerical.** 1-.7^4=.7599 if verifier perfect and samples independent.

### Q1174. Why best-of-N underperforms predicted?

**Debugging / analysis.** Correlated samples, weak verifier, latency caps and wrong ranking; measure actual pass and selection.

### Q1175. How benchmark fairly?

**Advanced design.** Compare same compute/latency budget and report pass@1, pass@N, selected accuracy and cost.

## 16. test-time compute scaling

### Q1176. What is test-time compute scaling, and why does it matter?

**Fundamental.** Extra search, sampling or reasoning tokens can improve complex task accuracy but increases cost/latency.

### Q1177. How does test-time compute scaling work in practice?

**Mechanism.** Sweep output budget, candidate count and verification; fit quality-resource frontier; distinguish training gains.

### Q1178. Longer budget doubles latency but accuracy +2 points: deploy?

**Scenario / numerical.** Depends SLA and business value; compare routing hard tasks and marginal gain per cost.

### Q1179. Why longer reasoning hurts?

**Debugging / analysis.** Drift, repetition or incorrect steps amplify; use termination/verifier and monitor length-conditioned errors.

### Q1180. How adaptive compute?

**Advanced design.** Route uncertain/hard prompts to extra samples based on calibrated difficulty, cost constraints and robust evaluation.

## 17. reasoning curriculum for RLVR

### Q1181. What is reasoning curriculum for RLVR, and why does it matter?

**Fundamental.** Choose tasks at appropriate difficulty to yield informative reward variation and progression.

### Q1182. How does reasoning curriculum for RLVR work in practice?

**Mechanism.** Estimate current pass rates by task family; mix easy anchors, medium informative prompts and harder tasks.

### Q1183. Most samples pass trivial questions: change what?

**Scenario / numerical.** Increase diverse medium/hard prompts with nonzero success while keeping retention and coverage.

### Q1184. Why only hard tasks fail to learn?

**Debugging / analysis.** All-zero groups and poor exploration signal; warm-start and gradually expand difficulty.

### Q1185. How prevent curriculum overfit?

**Advanced design.** Hold out independent problems, monitor general domains and keep mixed task types.

## 18. rollout worker synchronization

### Q1186. What is rollout worker synchronization, and why does it matter?

**Fundamental.** Online RL requires consistent actor revisions and sample identities across generator, verifier and learner.

### Q1187. How does rollout worker synchronization work in practice?

**Mechanism.** Tag checkpoint, tokenizer, sampling policy and old logps per rollout; bound staleness and validate parity.

### Q1188. Worker stale three updates: risk?

**Scenario / numerical.** Importance ratios drift; discard or use method-specific off-policy correction, not silent reuse.

### Q1189. Why same prompt gives incompatible scores?

**Debugging / analysis.** Backend/template/adapter/version mismatch or sampling configuration; compare token IDs and logged values.

### Q1190. How scale rollouts?

**Advanced design.** Separate generation and learner with bounded queues and version synchronization, profile rate bottlenecks.

## 19. GRPO failure analysis

### Q1191. What is GRPO failure analysis, and why does it matter?

**Fundamental.** A declining real score despite rising reward indicates objective, data, verifier or optimization problems.

### Q1192. How does GRPO failure analysis work in practice?

**Mechanism.** Inspect reward components, nonconstant groups, ratio/KL, entropy, response length, held-out pass@1 and rollout freshness.

### Q1193. Rewards improve but outputs always lengthy: likely?

**Scenario / numerical.** Length or format reward confound, token weighting; test fixed-length and correct outcome metrics.

### Q1194. Why KL spikes suddenly?

**Debugging / analysis.** Stale rollout, high LR or incorrect ref logp/masks; diagnose exact batch and compare expected ratios.

### Q1195. What recovery plan?

**Advanced design.** Rollback stable checkpoint, fix verifier/objective, isolate ablation, rerun small controlled experiment.

## 20. reasoning model evaluation

### Q1196. What is reasoning model evaluation, and why does it matter?

**Fundamental.** Assess answer correctness, robustness, compute, general retention and safe behavior rather than trace length.

### Q1197. How does reasoning model evaluation work in practice?

**Mechanism.** Use independent verified tasks, pass@k, correct parsing, token budgets and multiple seeds; benchmark hidden cases.

### Q1198. Pass@8 high but pass@1 low: meaning?

**Scenario / numerical.** Model sometimes finds solutions but default reliability low; quantify selection and compute cost.

### Q1199. Why reported benchmark inflated?

**Debugging / analysis.** Contamination, weak parsing, unequal sampling budget or judge bias; audit protocols.

### Q1200. How choose production reasoning model?

**Advanced design.** Quality-cost Pareto plus safety and latency under matched workload; route complex tasks if justified.

## Deep-dive laboratory: grouped advantages and verified rewards

GRPO generates a group of completions for each prompt and uses their rewards to estimate relative advantages. A common normalization is

$$
A_i=\frac{r_i-\overline r}{\mathrm{std}(r)+\epsilon}.
$$

Group standardization, token or sequence reduction, KL and clipping can differ across implementations. Record the exact training objective in an experiment.

```mermaid
flowchart LR
 A["Prompt"] --> B["Sample K responses"]
 B --> C["Independent verifier"]
 C --> D["Within-prompt reward group"]
 D --> E["Normalized advantages"]
 E --> F["Clipped policy objective and optional KL"]
 F --> G["New policy"]
```

**Worked calculation.** Rewards (1,1,0,0) have mean .5 and population standard deviation .5; advantages (+1,+1,−1,−1) before epsilon. A group of all equal rewards has centered rewards zero, hence no relative reward signal (other terms may still contribute).

```python
import statistics
def group_adv(rewards,eps=1e-8):
    mu=statistics.mean(rewards)
    std=statistics.pstdev(rewards)
    return [(r-mu)/(std+eps) for r in rewards]
a=group_adv([1,1,0,0])
assert abs(sum(a))<1e-12 and a[0]>.9999 and a[-1]<-.9999
assert group_adv([1,1,1])==[0.,0.,0.]
```

**Verifier design:** use exact answer checks or sandboxed execution where task-appropriate, validate hidden corner cases, reject ambiguous answer parsing and prevent exploit shortcuts. Track success versus length, per-prompt reward diversity, all-zero/all-one groups, fresh held-out task accuracy and cost. Do not mistake training reward for independent reasoning ability.

### Tensor-level GRPO advantage calculation (PyTorch)

```python
import torch
def relative_advantages(rewards, eps=1e-6):
    # rewards: [number of prompts, group size]
    rewards = rewards.detach().float()
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return centered/(std+eps)
```

Group shape is critical: never normalize unrelated prompts together if implementing a group-relative objective. This function implements population-standard-deviation normalization, not every GRPO variant. Expand or index the resulting response-level advantages over valid completion tokens; the rollout policy ratio, clipping, reduction and any KL penalty belong in the separately specified objective.

