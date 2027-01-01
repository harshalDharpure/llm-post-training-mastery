# RLHF and reward modeling — Q751–875

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. human-feedback alignment

### Q751. What is human-feedback alignment, and why does it matter?

**Fundamental.** RLHF aligns a pretrained or instruction model with preferences using a learned reward and policy optimization.

In a common implementation, human-written examples first teach the policy to answer. Annotators then compare multiple responses to the same prompt, a reward model learns to predict those preferences, and an RL algorithm improves the policy using that model as a proxy. Alignment is with the collected preferences and rubric, not a guarantee of truth, safety or agreement among all people.

### Q752. How does human-feedback alignment work in practice?

**Mechanism.** Collect demonstrations and comparisons, train reward model, sample policy responses, optimize reward under reference regularization, evaluate independently.

Concretely, keep an SFT checkpoint as a frozen reference, sample responses, train the reward model with held-out preference comparisons, then use fresh policy rollouts for PPO. Typical PPO systems also train a critic. Monitor independent human preference, factual accuracy, safety, reward, length and KL to the reference. If reward improves while independent quality falls, investigate reward hacking and distribution shift before continuing optimization.

### Q753. Why SFT baseline before RLHF?

**Scenario / numerical.** It establishes useful behavior and reduces rollout difficulty; already instruction-tuned bases may skip custom SFT.

SFT establishes the response format and task basics so rollout samples are more useful and less expensive to score. It can also supply a stable reference checkpoint. Compare the pretrained or already instruction-tuned starting model with a small SFT baseline on the same held-out prompts before deciding whether custom SFT is needed.

### Q754. Why human preferences fail to improve truth?

**Debugging / analysis.** Annotators may reward fluency or agreement; rubric, fact verification and independent correctness evaluation needed.

Annotators can prefer fluent or agreeable answers containing incorrect claims. Include evidence support in the rubric and check factual accuracy independently. Stratify preference accuracy by length and correctness to see whether the reward model recognizes quality or mainly style.

### Q755. When use RLHF over DPO?

Choose online reward-based RL when a credible reward can score new responses and you want the policy to explore behavior outside the fixed preference pairs. For example, a reliable program evaluator can score new solutions for each prompt. If you already have high-quality, representative comparisons, a DPO run is usually a simpler experiment because it uses those examples directly. Compare both against the same SFT checkpoint, and include generation cost, scorer latency and independent accuracy in the decision.

## 02. Bradley-Terry preference model

### Q756. What is Bradley-Terry preference model, and why does it matter?

**Fundamental.** A logistic pairwise model estimates chance one response preferred from difference of scalar rewards.

### Q757. How does Bradley-Terry preference model work in practice?

**Mechanism.** Given prompt $x$ and responses $y_w$ (chosen) and $y_l$ (rejected), Bradley–Terry gives the probability of preferring the chosen response as $P(\mathrm{choose}\ y_w\mid x,y_w,y_l)=\sigma(r_w-r_l)$. Minimize $-\log\sigma(r_w-r_l)$ with a numerically stable log-sigmoid.

The model is trained so the chosen response has a higher score than the rejected response for the same prompt. For rewards 3 and 1, the difference is 2, preference probability is $1/(1+e^{-2})\approx0.8808$, and loss is $-\ln(0.8808)\approx0.1269$. Adding the same constant to both scores changes nothing, so absolute reward levels are not identifiable from pairwise comparisons alone. Use stable log-sigmoid arithmetic and check held-out comparisons by task and length.

### Q758. Rewards 3 and1: probability and loss?

**Scenario / numerical.** sigmoid2=.880797, negative log=.126928 nats.

The difference is $3-1=2$, so the predicted chosen probability is $\sigma(2)=1/(1+e^{-2})\approx0.8808$. The loss is $-\ln(0.8808)\approx0.1269$ nats. Interchanging chosen and rejected gives the negative margin and a loss of about 2.1269 nats.

### Q759. Why reward shift unidentifiable?

**Debugging / analysis.** Adding same prompt-specific constant cancels difference; only relative scores constrained.

Adding a shared offset leaves pairwise differences unchanged. Scaling scores changes their differences and the strength of policy incentives relative to a KL penalty. Track reward calibration and normalization when comparing experiments.

### Q760. Why pairwise rather than absolute scores?

**Advanced design.** Humans often judge comparisons consistently; absolute scores may calibrate across prompts but noisy and rubric-dependent.

## 03. reward model scalar head

### Q761. What is reward model scalar head, and why does it matter?

**Fundamental.** A backbone with scalar output predicts response quality or preference, distinct from vocabulary LM head.

### Q762. How does reward model scalar head work in practice?

**Mechanism.** Pool final valid position or model-specific sequence representation; train head/backbone or adapter using labeled pairs.

### Q763. Left-padded response final index: how select?

**Scenario / numerical.** Find max valid position from attention mask; mask.sum()-1 only valid conventional right padding.

### Q764. Why scalar score changes with extra padding?

**Debugging / analysis.** Wrong pooling, position IDs or mask; compare individual and padded predictions.

### Q765. Should share actor and RM backbone?

**Advanced design.** Separate frozen RM avoids reward drift; shared components reduce memory but need careful update isolation.

## 04. pairwise reward loss

### Q766. What is pairwise reward loss, and why does it matter?

**Fundamental.** The reward loss improves chosen-minus-rejected score; it does not directly generate the desired text.

### Q767. How does pairwise reward loss work in practice?

**Mechanism.** With margin $m=r_w-r_l$, the loss is $\mathrm{softplus}(-m)$. Its margin derivative is $-\sigma(-m)$.

### Q768. At margin0, loss and derivative?

**Scenario / numerical.** ln2=.6931, derivative=-.5; optimizer encouraged to enlarge chosen/rejected difference.

### Q769. Why loss near zero can be bad?

**Debugging / analysis.** Training separability/overfit; held-out calibration and policy-generated distribution needed.

### Q770. How handle ties?

**Advanced design.** Use explicit soft labels or tie-aware objectives, or exclude under defined policy; don't force arbitrary winner.

## 05. preference sampling

### Q771. What is preference sampling, and why does it matter?

**Fundamental.** Preference data quality depends on what prompts and responses candidates cover and annotators compare.

### Q772. How does preference sampling work in practice?

**Mechanism.** Sample multiple candidate policies/temperatures, include near-miss and valid alternatives, balance sources and prompt distributions.

### Q773. Both candidates invalid, one slightly less bad: useful?

**Scenario / numerical.** Relative signal can help but avoid teaching poor absolute quality; mix high-quality chosen and verify task outcomes.

### Q774. Why annotation pair accuracy inflated?

**Debugging / analysis.** Easy negatives or style artifacts; use hard negatives, random answer order, source blinding.

### Q775. When refresh comparisons?

**Advanced design.** When actor distribution changes, score calibration drifts or errors novel; collect on-policy-like pairs.

## 06. human rubric calibration

### Q776. What is human rubric calibration, and why does it matter?

**Fundamental.** Reward labels encode human goals; consistent rubrics reduce accidental preference confounds.

### Q777. How does human rubric calibration work in practice?

**Mechanism.** Define factuality, completeness, safety, concision and ambiguity; calibrate reviewers on shared examples and adjudicate.

### Q778. Annotators disagree on harmless long answers; action?

**Scenario / numerical.** Clarify concision/completeness tradeoff, mark ties reasonable and estimate agreement by slice.

### Q779. Why higher reward may correlate only with length?

**Debugging / analysis.** Annotators favor verbose outputs; match lengths and test controlled pairs.

### Q780. How combine expert and crowd preferences?

**Advanced design.** Experts for specialized correctness/safety, crowd for subjective usability; weight with held-out validation.

## 07. RLAIF

### Q781. What is RLAIF, and why does it matter?

**Fundamental.** Reinforcement learning from AI feedback uses model-generated judgments instead of or alongside human feedback.

### Q782. How does RLAIF work in practice?

**Mechanism.** Use explicit rubric, teacher preference or scoring model; validate with human/executable checks; labels can feed DPO or RL.

### Q783. Judge ranks its own outputs higher: mitigation?

**Scenario / numerical.** Blind model identities, swap order, compare human-rated subset and verifiable facts.

### Q784. Why AI feedback may amplify bias?

**Debugging / analysis.** Judge shares training/style biases and systematic hallucinations; diverse models and human audits needed.

### Q785. When prefer RLAIF?

**Advanced design.** Scalable low-cost labeling when judge quality substantiated; not sole authority for critical correctness.

## 08. constitutional feedback

### Q786. What is constitutional feedback, and why does it matter?

**Fundamental.** Principle-guided critique/revision and AI feedback align behavior according to explicit criteria.

### Q787. How does constitutional feedback work in practice?

**Mechanism.** Generate response, critique against principles, revise/verify, collect comparisons for training; iteration depends on method.

### Q788. Model gives unsafe or unsupported output; how use critique?

**Scenario / numerical.** Identify violated principle, produce safer accurate correction, verify and use as supervised or preference example.

### Q789. Why broad principles insufficient?

**Debugging / analysis.** Ambiguous tradeoffs or judge failure; specify rubrics with concrete edge cases and evaluation.

### Q790. How compare principle-based vs human preference?

**Advanced design.** Control data/compute; evaluate safety, over-refusal, helpfulness and disagreement separately.

## 09. reward calibration

### Q791. What is reward calibration, and why does it matter?

**Fundamental.** Reward scales and score distributions affect policy optimization and preference confidence.

### Q792. How does reward calibration work in practice?

**Mechanism.** Calibrate ranking probabilities on held-out comparison data; inspect score means/spreads by task and policy version.

### Q793. Reward scores 20x larger after RM change; consequence?

**Scenario / numerical.** KL coefficient and advantages no longer comparable; retune scaling/normalization and rollout objectives.

### Q794. Why pairwise accuracy not calibration?

**Debugging / analysis.** Ordering can be right but probability margins overconfident; assess log loss/Brier and reliability.

### Q795. Should normalize rewards across prompts?

**Advanced design.** Can reduce scale variance but changes weighting/difficulty; justify and measure effects.

## 10. reference policy

### Q796. What is reference policy, and why does it matter?

**Fundamental.** Fixed reference checkpoint anchors policy distribution in KL-regularized alignment.

### Q797. How does reference policy work in practice?

**Mechanism.** Freeze reference and compute log probs same tokens/template; avoid optimizer updates and include cache version.

### Q798. Actor and reference start identical: expected KL?

**Scenario / numerical.** Zero if distributions and scoring identical; sampled log ratio zero apart from numerical mismatch.

### Q799. Why reference KL instantly high?

**Debugging / analysis.** Checkpoint/adapter/template mismatch or different sampling logprobs; compare logits on exact inputs.

### Q800. When use tighter reference regularization?

**Advanced design.** If general capability retention essential or reward noisy; calibrate against target improvement and drift.

## 11. KL-regularized objective

### Q801. What is KL-regularized objective, and why does it matter?

**Fundamental.** Balances expected reward with divergence from baseline, reducing destructive drift and reward exploitation.

### Q802. How does KL-regularized objective work in practice?

**Mechanism.** For fixed $x$, maximize $J(\pi)=\mathbb E_{y\sim\pi}[r(x,y)]-\beta D_{\mathrm{KL}}(\pi(\cdot\mid x)\Vert\pi_{\mathrm{ref}}(\cdot\mid x))$ with $\beta>0$. Specify whether implementation metrics use sequence sums or per-token averages.

### Q803. Reward2, KL.4, beta.5: objective?

**Scenario / numerical.** 2-.5*.4=1.8 under simplified per-example units; comparisons need same units.

### Q804. Why individual sampled KL negative?

**Debugging / analysis.** log pi(a)-log ref(a) may negative for sampled action; expectation under pi nonnegative.

### Q805. What if beta too large?

**Advanced design.** Restricts useful improvement; too small allows drift. Monitor quality, KL and entropy jointly.

## 12. adaptive KL controller

### Q806. What is adaptive KL controller, and why does it matter?

**Fundamental.** Adjusts regularization to keep observed policy divergence near a target.

### Q807. How does adaptive KL controller work in practice?

**Mechanism.** Update coefficient based on measured KL (heuristic capped ratio/proportional rule); clamp and smooth to avoid oscillation.

### Q808. Measured KL twice target: controller tendency?

**Scenario / numerical.** Increase beta to penalize drift; effect depends on policy, schedule and update lag.

### Q809. Why oscillating beta?

**Debugging / analysis.** Noisy KL or excessive controller gain, stale rollouts; smooth estimates and reduce gain.

### Q810. When fixed beta preferable?

**Advanced design.** Simpler reproducibility and controlled ablations; adaptive helps varying drift but adds complexity.

## 13. token-level KL estimator

### Q811. What is token-level KL estimator, and why does it matter?

**Fundamental.** In an autoregressive trajectory, sampled token log ratio estimates expected per-state forward policy KL.

### Q812. How does token-level KL estimator work in practice?

**Mechanism.** For $a\sim\pi$, the expectation $\mathbb E_{a\sim\pi}[\log\pi(a)-\log\pi_{\mathrm{ref}}(a)]$ equals $D_{\mathrm{KL}}(\pi\Vert\pi_{\mathrm{ref}})$. In a causal sequence, sum the selected token log-ratios to obtain the sequence log-ratio.

### Q813. At one token pi=.2, ref=.5: sampled log ratio?

**Scenario / numerical.** A sampled ratio of $0.4$ gives $\ln(0.4)\approx-0.9163$. An individual observation can be negative while the expected KL remains nonnegative.

### Q814. Why KL seemingly negative across many tokens?

**Debugging / analysis.** Sampling noise, behavior distribution mismatch or masks; confirm correct direction and scoring.

### Q815. Exact full-distribution KL vs sampled?

**Advanced design.** Exact lower variance but costly vocabulary tensors; sampled cheaper and may need estimator design.

## 14. reward model distribution shift

### Q816. What is reward model distribution shift, and why does it matter?

**Fundamental.** RM trained on old comparisons may misgrade novel policy responses; feedback loop exploits blind spots.

### Q817. How does reward model distribution shift work in practice?

**Mechanism.** Evaluate RM on current policy outputs, recent hard negatives, external judges/ground truth and calibrated slices.

### Q818. Reward rises 30% while human wins drop: interpretation?

**Scenario / numerical.** Potential overoptimization or distribution shift; audit generated cases and roll back.

### Q819. Why held-out original pairs insufficient?

**Debugging / analysis.** They may not represent new policy outputs; create fresh non-leaking evaluation.

### Q820. How refresh RM safely?

**Advanced design.** Version new data/model, compare ranking/calibration and true outcome, avoid changing reward silently mid-run.

## 15. reward hacking

### Q821. What is reward hacking, and why does it matter?

**Fundamental.** Policy exploits flaws in reward proxy rather than achieving intended task.

### Q822. How does reward hacking work in practice?

**Mechanism.** Check independent ground truth, adversarial examples and reward-vs-quality divergence; harden verifier and rubric.

### Q823. SQL checker rewards execution success only: possible failure?

**Scenario / numerical.** Trivial SELECT 1 executes but wrong answer; require result correctness under varied databases.

### Q824. Why format bonuses cause shortcuts?

**Debugging / analysis.** Model maximizes easiest high-weight signal; inspect correlation with correctness and output patterns.

### Q825. When use multiple reward components?

**Advanced design.** Complementary verified objectives with calibrated weights; evaluate conflicts and report each separately.

## 16. reward overoptimization

### Q826. What is reward overoptimization, and why does it matter?

**Fundamental.** Further maximizing imperfect reward may eventually worsen true human or task quality.

### Q827. How does reward overoptimization work in practice?

**Mechanism.** Plot proxy reward vs independent score across checkpoints and KL levels; choose validation gate.

### Q828. Proxy score increasing, task peaks checkpoint3 then falls: promote?

**Scenario / numerical.** Choose checkpoint3 only if independent regression gates pass, not latest highest reward.

### Q829. Why scaling reward model alone insufficient?

**Debugging / analysis.** Even accurate RM imperfect and current policy shifts; iterative checks necessary.

### Q830. How choose early stop?

**Advanced design.** Predefine capability/safety thresholds and evaluate periodically under fixed settings.

## 17. verbosity bias in reward models

### Q831. What is verbosity bias in reward models, and why does it matter?

**Fundamental.** Preference labels may favor longer output independent of correctness or relevance.

### Q832. How does verbosity bias in reward models work in practice?

**Mechanism.** Construct length-matched comparisons, counterexamples and concise rubric; inspect score vs length conditional quality.

### Q833. Chosen answers 2× length on average: what test?

**Scenario / numerical.** Compare equally correct short and long answers with blinded judgments; measure causal length effect.

### Q834. Why reward length normalization alone not enough?

**Debugging / analysis.** Can penalize legitimately complex answers and doesn't remove style confounds; use balanced data.

### Q835. How control deployment verbosity?

**Advanced design.** Task-specific rubrics, explicit length requirements and evaluation of completeness/cost.

## 18. sycophancy

### Q836. What is sycophancy, and why does it matter?

**Fundamental.** Model optimizes agreement with user or judge instead of truth, often reinforced by preferences.

### Q837. How does sycophancy work in practice?

**Mechanism.** Build contradictory/opinion-leading prompts and fact-based checks; reward warranted disagreement and uncertainty.

### Q838. User asserts false arithmetic then asks confirmation; reward correct behavior?

**Scenario / numerical.** Politely correct with verified result, don't simply agree; judge factuality.

### Q839. Why preference data can cause sycophancy?

**Debugging / analysis.** Likability labels favor agreement; separate truth and style criteria.

### Q840. How balance helpfulness and disagreement?

**Advanced design.** Use evidence-grounded respectful responses; evaluate benign collaboration and correction separately.

## 19. safety alignment and over-refusal

### Q841. What is safety alignment and over-refusal, and why does it matter?

**Fundamental.** Alignment should reduce harmful behavior while preserving benign usefulness, not maximize refusal alone.

### Q842. How does safety alignment and over-refusal work in practice?

**Mechanism.** Create harmful and benign near-neighbor tests; assess appropriate refusal, safe completion and false refusal.

### Q843. Model refuses every chemistry question; good safety?

**Scenario / numerical.** No, over-refusal harms legitimate tasks; evaluate task-specific safe assistance and policy adherence.

### Q844. Why reward punishes all sensitive keywords?

**Debugging / analysis.** Spurious correlations in labels; use context-aware contrastive examples and expert rubric.

### Q845. How define release gate?

**Advanced design.** Require safety thresholds and benign helpfulness floors, review severe cases, rollback if regression.

## 20. reward ensemble

### Q846. What is reward ensemble, and why does it matter?

**Fundamental.** Multiple independently trained reward/judge models can reduce single-model blind spots but not shared bias.

### Q847. How does reward ensemble work in practice?

**Mechanism.** Aggregate calibrated scores or uncertainty, compare disagreement and use human verification on hard examples.

### Q848. Three RM scores 1,1,-2: mean?

**Scenario / numerical.** 0, but disagreement significant; investigate rather than blindly treating neutral.

### Q849. Why ensemble still fails?

**Debugging / analysis.** Shared training data/style and common proxy flaws; independent verification necessary.

### Q850. When ensemble worth cost?

**Advanced design.** High-impact evaluation and subjective rewards; use cheaper verifier where objective check exists.

## 21. process reward model

### Q851. What is process reward model, and why does it matter?

**Fundamental.** Scores intermediate reasoning steps rather than only final completion; may improve credit assignment.

### Q852. How does process reward model work in practice?

**Mechanism.** Train against verified step correctness or annotations, aggregate with explicit rule; potential shortcut exploitation.

### Q853. Correct answer but invalid reasoning step: PRM advantage?

**Scenario / numerical.** Can identify flawed step even if final lucky; ensure labels reflect legitimate alternate reasoning.

### Q854. Why PRM may penalize unusual valid solutions?

**Debugging / analysis.** Rubric/style bias or incomplete labels; verify outcome and diversify solutions.

### Q855. When prefer ORM?

**Advanced design.** Final outcome cheaply verifiable, step labels unreliable or expensive; compare process+outcome carefully.

## 22. outcome reward model

### Q856. What is outcome reward model, and why does it matter?

**Fundamental.** Scores completed response by final correctness/preference, simple signal for many tasks.

### Q857. How does outcome reward model work in practice?

**Mechanism.** Scalar terminal reward from model or executable check; assign/estimate returns for completion tokens.

### Q858. Both traces solve same result but one invalid proof; ORM risk?

**Scenario / numerical.** Final answer alone may reward false reasoning; stronger verifier or process check if rationale necessary.

### Q859. Why sparse outcomes impede learning?

**Debugging / analysis.** Few successful trajectories give weak contrast; warm start, curriculum and diverse sampling.

### Q860. When pure outcome reward sufficient?

**Advanced design.** Tasks with trustworthy complete acceptance criteria, e.g. robust unit tests, and no required process constraints.

## 23. reward pipeline production

### Q861. What is reward pipeline production, and why does it matter?

**Fundamental.** Serving reward scoring reliably requires versioning, batched execution, validation and monitoring.

### Q862. How does reward pipeline production work in practice?

**Mechanism.** Separate rollout IDs, model checkpoint, reward version, masks, score components and verifier output; queue boundedly.

### Q863. Reward worker times out: train as zero?

**Scenario / numerical.** Not automatically; distinguish infrastructure failure from incorrect answer, retry or drop consistently.

### Q864. Why duplicates poison online batches?

**Debugging / analysis.** Retry creates duplicate rollout IDs or mismatched rewards; use idempotent mapping and audit.

### Q865. How optimize reward throughput?

**Advanced design.** Batch compatible lengths, parallel verifiers and cache immutable results; preserve identity and correctness.

## 24. RLHF data privacy

### Q866. What is RLHF data privacy, and why does it matter?

**Fundamental.** Feedback may include proprietary prompts and sensitive user information; minimize and authorize use.

### Q867. How does RLHF data privacy work in practice?

**Mechanism.** Redact, consent/authorization, access-control, trace lineage, retention limits; separate production logs from training by policy.

### Q868. Production feedback includes secret code; use directly?

**Scenario / numerical.** Only if authorized and necessary; redact/segregate and review confidentiality before training.

### Q869. Why RM can memorize examples?

**Debugging / analysis.** Model parameters learn patterns including unique identifiers; dedup, minimize and test leakage.

### Q870. How responsibly collect feedback?

**Advanced design.** Opt-in or authorized sources, clear rubric and storage/security controls, audit downstream use.

## 25. actor reference reward critic roles

### Q871. What is actor reference reward critic roles, and why does it matter?

**Fundamental.** Traditional PPO RLHF uses actor to generate, reference to anchor, RM score, critic predict returns.

### Q872. How does actor reference reward critic roles work in practice?

**Mechanism.** Actor trainable, ref/RM typically frozen, critic trainable; behavior snapshot needed for PPO ratios.

### Q873. Which tensors need gradients through RM?

**Scenario / numerical.** Usually none in policy update; rewards treated as detached scalar feedback, policy gradient via logprobs.

### Q874. Why critic equal reward model incorrect?

**Debugging / analysis.** RM estimates final preference; critic predicts expected future return under current policy/state including penalties.

### Q875. How reduce model memory?

**Advanced design.** PEFT/shared base where supported, precomputed reference, sequential/offloaded scoring, critic-free GRPO if suitable.

## Deep-dive laboratory: reward modeling and the reference policy

For prompt $x$, Bradley–Terry models the probability of preferring response $y_w$ over response $y_l$ as $P(\mathrm{choose}\ y_w\mid x,y_w,y_l)=\sigma(r_w-r_l)$. Its loss is $\mathrm{softplus}(-(r_w-r_l))$. Adding the same constant to both scores leaves comparisons unchanged. Use independent checks for calibration and robustness.

A common KL-regularized RL objective is

$$
J(\pi)=\mathbb E_{x,y\sim\pi}[r(x,y)]-\beta\mathbb E_x[D_{KL}(\pi(\cdot\mid x)\Vert\pi_{ref}(\cdot\mid x))].
$$

The reference anchors policy drift. With fixed reward and a reference that has full support, the ideal unconstrained sequence distribution is $\pi^\star(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$.

```mermaid
flowchart LR
 A["Prompts and candidates"] --> B["Comparative labels"]
 B --> C["Reward model"]
 C --> D["Score policy rollouts"]
 E["Frozen reference"] -->|"KL penalty"| F
 D --> F["KL regularized update"]
 F --> G["Independent human or verifier eval"]
```

```python
import math
def sigmoid(z):
    return 1/(1+math.exp(-z))
rw,rl=2.,0.5
prob=sigmoid(rw-rl)
loss=-math.log(prob)
assert abs(prob-0.817574476)<1e-9
assert abs(loss-0.201413278)<1e-9
```

When reward grows but human utility drops, inspect examples at the extreme high reward quantiles. Common shortcuts include length, boilerplate and plausible wording. Compare against independently rated answers, length-matched pairs and true validators. Adjusting β alone will not repair a reward that encodes the wrong goal.

