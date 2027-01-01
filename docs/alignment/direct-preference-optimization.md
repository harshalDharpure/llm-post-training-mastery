# DPO and preference optimization — Q976–1100

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. direct preference optimization objective

### Q976. What is direct preference optimization objective, and why does it matter?

**Fundamental.** DPO directly tunes policy from chosen/rejected pairs relative to fixed reference without separately fitting reward model in standard method.

Each training example has the *same prompt* and two candidate responses. The label says which response is preferred under a stated rubric. DPO increases their reference-relative preference margin; it does not automatically verify that the chosen answer is factual or safe. This makes label quality and an independent evaluation set central to success.

### Q977. How does direct preference optimization objective work in practice?

**Mechanism.** Use $\mathcal L_{\mathrm{DPO}}=-\log\sigma(\beta[(\ell_{\theta,w}-\ell_{\theta,l})-(\ell_{\mathrm{ref},w}-\ell_{\mathrm{ref},l})])$. Each $\ell$ sums the conditional log probabilities of the completion tokens.

For each response, teacher-force its tokens and sum their conditional log probabilities given the common prompt and earlier response tokens. Calculate the same quantities with the frozen reference. The scalar inside sigmoid compares how much more the trainable policy favors the chosen response than the reference does. Minimize the loss across pairs; prompt and padding positions should not enter the response sum.

### Q978. Policy chosen -3,rejected -5; ref -4,-4; beta .2: loss?

**Scenario / numerical.** The unscaled margin is $2$, and $\mathrm{softplus}(-0.4)\approx0.513015$ nats.

Step by step: policy gap is $-3-(-5)=2$; reference gap is $-4-(-4)=0$; the scaled margin is $0.2(2-0)=0.4$. Thus $-\ln\sigma(0.4)=\ln(1+e^{-0.4})\approx0.5130$. A negative margin gives loss above $\ln2$, indicating the policy favors the rejected answer relative to its reference more than desired.

### Q979. Why initial identical policy/reference loss .693?

**Debugging / analysis.** Both relative differences cancel, sigmoid0=.5; expected baseline of standard DPO.

This does not mean learning is stalled. The derivative with respect to the unscaled margin at zero is $-\beta/2$, so chosen and rejected log probabilities generally receive opposing gradient contributions. Verify matching policy/reference weights, same tokenization, correct prompt masking, no dropout differences during the reference forward pass, and nonzero trainable gradients.

### Q980. When choose DPO over PPO?

DPO is a good starting point when you have representative chosen and rejected answers and want to improve a known preference such as clarity or grounding. It scores pairs offline with a policy and reference. PPO-based RL can be useful when fresh generations and a reliable reward enable exploration, but it adds rollout and value estimation work. Compare both against a common SFT baseline and inspect independent generation quality, rather than selecting on preference loss or reward alone.

## 02. DPO KL-regularized derivation

### Q981. What is DPO KL-regularized derivation, and why does it matter?

The derivation asks which policy would earn high reward while staying close to a reference model. The optimal policy assigns extra probability to high-reward answers relative to the reference. You can rearrange that relationship to express a response reward using the policy and reference log probabilities. Subtract the rewards of two answers to the same prompt and the prompt-specific normalization term disappears. DPO uses that reward difference to fit the observed preferences directly.

### Q982. How does DPO KL-regularized derivation work in practice?

**Mechanism.** For a fixed prompt $x$, $\pi^\star(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}/Z(x)$. Rearranging gives $r(x,y)=\beta\log(\pi^\star(y\mid x)/\pi_{\mathrm{ref}}(y\mid x))+\beta\log Z(x)$. The two rewards in a comparison share the same normalizer.

The first expression is the optimum of expected reward minus $\beta$ times KL divergence to the reference, for a fixed prompt under the idealized formulation. Substituting the rearranged reward difference into a Bradley–Terry likelihood produces a logistic objective involving policy and reference probabilities. This avoids separately fitting an explicit reward model in standard DPO; it does not avoid the need for reliable preference labels.

### Q983. Why partition function cancels?

A normalization factor makes probabilities over all possible answers to a fixed prompt sum to one. Both answers in a preference pair share the same prompt, so that factor is identical for both. Taking the reward difference subtracts the identical terms and leaves only the policy-to-reference log-probability differences. That cancellation matters because enumerating every possible response to compute the normalizer would be impractical.

### Q984. What if prompt differs between pair?

A valid DPO pair compares two proposed answers to the same complete context. Different system messages, user histories or tool results can change what response is correct, even when the last user sentence is the same. The two answers would also have different prompt-dependent normalization terms, invalidating the standard cancellation. Validate pair data before training by comparing the full structured prompt and rendered token prefix for both branches.

The normalization constant depends on the prompt, so two different prompts generally have different constants. Comparing their responses as if the contexts were identical invalidates the standard derivation and makes the label ambiguous. Validate that system messages, conversation history and truncation match before computing pairwise loss.

### Q985. What assumptions behind derivation?

The derivation assumes a common prompt, a fixed reference that covers the compared responses, a positive regularization strength and a pairwise preference model based on differences in scalar reward. It describes an ideal optimal policy. Training on finite examples with a real model only approximates that setup. Human preferences may be inconsistent or depend on multiple criteria. Audit ties and disagreements, and test whether better pair fit produces better answers on unseen requests.

## 03. DPO preference margin

### Q986. What is DPO preference margin, and why does it matter?

**Fundamental.** Margin measures policy chosen-vs-rejected log odds change relative to reference.

### Q987. How does DPO preference margin work in practice?

**Mechanism.** With policy log probabilities $p_w,p_l$ and reference log probabilities $r_w,r_l$, the margin is $\Delta=(p_w-p_l)-(r_w-r_l)$. A larger positive margin lowers the loss for $\beta>0$.

### Q988. p_w=-5,p_l=-6,ref_w=-2,ref_l=-4: margin?

**Scenario / numerical.** 1-2=-1, negative despite chosen absolute logprob higher; loss >ln2 for beta>0.

### Q989. Why chosen higher probability still loss high?

**Debugging / analysis.** Reference may favor chosen more strongly; DPO relative not raw comparison.

For example, a policy chosen/rejected gap of 1 is positive, but a reference gap of 2 yields a DPO margin of -1. The model still prefers the chosen response in absolute terms, yet it prefers it less strongly than its reference. Monitor absolute chosen and rejected log probabilities as well as the margin: both can decrease while the relative gap improves.

### Q990. How monitor margin?

**Advanced design.** Track distribution, preference accuracy and actual generated correctness, alongside absolute logprob and length.

## 04. DPO beta

### Q991. What is DPO beta, and why does it matter?

**Fundamental.** Beta scales preference logits and is regularization parameter in underlying KL reward formulation.

### Q992. How does DPO beta work in practice?

**Mechanism.** The margin derivative is $\partial\mathcal L/\partial\Delta=-\beta\sigma(-\beta\Delta)$. Tune beta on independent validation using reliable preference and task-quality metrics.

Here margin means the unscaled difference of policy and reference gaps. At zero its derivative is $-\beta/2$; as the scaled margin becomes very positive, the gradient approaches zero. Beta also appears as the KL coefficient in the theoretical reward objective, but finite optimization, learning rate, noisy labels and model capacity interact. Select it with controlled experiments and measure both preference quality and regressions.

### Q993. Margin0, beta .1 vs .5: gradient?

**Scenario / numerical.** -.05 vs -.25; loss same ln2 at zero, gradient scaling differs.

When $L=-\log\sigma(\beta m)$, the derivative with respect to the unscaled margin is $-\beta\sigma(-\beta m)$. Both settings begin at $\ln2$ at zero margin but have slopes -0.05 and -0.25. Equal initial loss can hide a fivefold difference in local gradient scale.

### Q994. Why large beta not always high-quality alignment?

**Debugging / analysis.** Optimization, saturation, data noise and reference tradeoff interact; test validation and drift.

A stronger beta changes the margin scale and the local gradient. Easy positive margins can saturate while mislabeled or difficult pairs retain a strong signal. Observe generated answer quality and how far outputs shift from the reference. Tune beta and learning rate on validation with all other preprocessing fixed.

### Q995. How select beta?

**Advanced design.** Sweep with fixed data/compute, compare preference accuracy, generative quality, KL and retention.

## 05. DPO frozen reference

### Q996. What is DPO frozen reference, and why does it matter?

**Fundamental.** Reference provides fixed anchor and implicit reward ratios; same model family/tokenization needed for standard scoring.

### Q997. How does DPO frozen reference work in practice?

**Mechanism.** Freeze parameters, no grad; precompute reference sequence logps for static examples if versioned exactly.

Cache fixed-reference scores when the model, data and processing are fixed. Store the reference revision, tokenizer, template and truncation rules with the numbers. Rescore if those settings change. Verify identical policies initially give a near-zero preference margin under deterministic scoring.

### Q998. What if reference changed mid training?

**Scenario / numerical.** Objective changes; stored reference logps stale, comparison no longer consistent. Restart/recompute intentionally.

### Q999. Why reference scores NaN?

**Debugging / analysis.** Invalid labels, empty completion, mixed precision or wrong tokenizer; inspect boundary and stable log-softmax.

Check tokenizer/model compatibility, completion lengths, masks and nonfinite logits. An empty completion after truncation can generate an invalid mean if the scoring path divides by its length. Score one example in higher precision with dropout disabled as appropriate and compare gathered token log probabilities against a known-good forward pass.

### Q1000. Can use base as ref instead of SFT?

**Advanced design.** Possible, but anchors different behavior; select meaningful checkpoint and measure regression.

## 06. precompute reference scores

### Q1001. What is precompute reference scores, and why does it matter?

**Fundamental.** Fixed reference response logprobs can be cached to reduce repeated forwards in offline DPO.

### Q1002. How does precompute reference scores work in practice?

**Mechanism.** Store by exact example hash, model/tokenizer/template, truncation/mask and score convention; detach.

### Q1003. New pair appended after cache built: what do?

**Scenario / numerical.** Compute reference for new pair and validate cache metadata; don't use stale ID mapping.

### Q1004. Why precomputed and online scores differ?

**Debugging / analysis.** Dropout/eval mode, precision, preprocessing and shift mismatch; compare tolerance on same examples.

### Q1005. When precompute unsuitable?

**Advanced design.** Dynamic online pairs, variable augmentation or changing reference; score current data accurately.

## 07. DPO token boundary

### Q1006. What is DPO token boundary, and why does it matter?

**Fundamental.** Conditional response logprob must exclude prompt targets and score correct token shifts.

### Q1007. How does DPO token boundary work in practice?

**Mechanism.** Render jointly, identify response span, mask valid tokens; same prompt conditioning and termination for each response.

### Q1008. Prompt ends with partial subword; separate encode risk?

**Scenario / numerical.** Merges cross response boundary, so prompt token count may disagree; inspect joint serialization and masks.

### Q1009. Why preference accuracy suspicious?

**Debugging / analysis.** Prompt leakage or chosen padding counted, giving length/marker shortcut. Unit-test decoded labels.

### Q1010. How handle boundary ambiguity?

**Advanced design.** Use checkpoint template structural boundary and explicit spans; reject or standardize ambiguous cases.

## 08. DPO length bias

### Q1011. What is DPO length bias, and why does it matter?

**Fundamental.** Sequence sums scale with response length, and pair construction can create preference shortcuts.

### Q1012. How does DPO length bias work in practice?

**Mechanism.** Track chosen/rejected lengths, per-token and summed logp, controlled length-matched pairs and generation metrics.

### Q1013. Both equally correct but chosen always long: what risk?

**Scenario / numerical.** Policy may learn verbosity as preference proxy instead of correctness; balance labels and rubric.

### Q1014. Why dividing logp by length changes DPO?

**Debugging / analysis.** It changes sequence probability interpretation and objective; not equivalent standard derivation.

### Q1015. When use length-normalized variant?

**Advanced design.** If empirically needed and method explicitly defined; compare under matched eval and response budget.

## 09. DPO chosen likelihood decline

### Q1016. What is DPO chosen likelihood decline, and why does it matter?

**Fundamental.** Optimizing relative margin does not guarantee absolute chosen probability increases; both response scores may fall.

### Q1017. How does DPO chosen likelihood decline work in practice?

**Mechanism.** Delta grows if rejected falls faster than chosen; track both absolute scores and generation behavior.

### Q1018. Ref fixed; chosen -2→-3, rejected -3→-6: margin change?

**Scenario / numerical.** Chosen-vs-rejected difference from1 to3, gain2 despite chosen decrease.

### Q1019. Why loss improves but responses worse?

**Debugging / analysis.** Relative shortcut, drift to other outputs, poor pairs, masking or length bias; independent generation evaluation.

### Q1020. How mitigate?

**Advanced design.** Use better pair quality, lower update budget, reference tuning, optional SFT regularization in defined variant.

## 10. DPO preference accuracy metric

### Q1021. What is DPO preference accuracy metric, and why does it matter?

**Fundamental.** Fraction of pair examples whose implicit reward margin positive; only pair ranking proxy.

### Q1022. How does DPO preference accuracy metric work in practice?

**Mechanism.** Compute beta times margin sign; report held-out tie handling and score; compare generation.

### Q1023. 80 of100 margins positive, 5 ties: accuracy?

**Scenario / numerical.** 80% strict positive; if half-credit ties then82.5%, state convention.

### Q1024. Why validation accuracy high but factuality low?

**Debugging / analysis.** Preference rubric/labels may reward incorrect style, test leakage or data shift; use verified task eval.

### Q1025. What metrics besides accuracy?

**Advanced design.** DPO loss, absolute logp, margin, response lengths, KL/entropy and external win/quality.

## 11. offline preference pair quality

### Q1026. What is offline preference pair quality, and why does it matter?

**Fundamental.** Reliable pairs contain same prompt with meaningful chosen/rejected distinction and verified rubric.

### Q1027. How does offline preference pair quality work in practice?

**Mechanism.** Generate diverse candidates, adjudicate ties, remove duplicates, measure length/source bias and holdout by prompt.

### Q1028. Both candidates correct, one longer: label winner?

**Scenario / numerical.** Only if rubric justifies; allow tie, avoid forcing irrelevant differences.

### Q1029. Why random negatives yield poor generalization?

**Debugging / analysis.** Model learns trivial markers or style instead of subtle correctness; add verified hard negatives.

### Q1030. How build domain DPO dataset?

**Advanced design.** Use task-specific validators plus expert preference and difficult near misses; exclude benchmark leakage.

## 12. label noise in DPO

### Q1031. What is label noise in DPO, and why does it matter?

**Fundamental.** Incorrect or ambiguous preferences push policy toward unintended behavior and overfitting.

### Q1032. How does label noise in DPO work in practice?

**Mechanism.** Audit labels, use tie handling/soft labels or robust variants when justified; evaluate clean subset.

### Q1033. Pair label reversed for math answer; action?

**Scenario / numerical.** Correct using verifier or remove; avoid treating subjective ranking as known false when ambiguous.

### Q1034. Why loss cannot approach zero?

**Debugging / analysis.** Conflicting labels, uncertain examples and limited capacity; minimize calibrated objective, not necessarily eliminate.

### Q1035. How choose robust preference method?

**Advanced design.** Compare label smoothing/robust objectives against verified preference and generation metrics, not unsupported guarantees.

## 13. IPO objective

### Q1036. What is IPO objective, and why does it matter?

**Fundamental.** Identity preference optimization uses an alternative margin-target formulation in common implementations, reducing incentive toward infinite margins.

### Q1037. How does IPO objective work in practice?

**Mechanism.** Typical paired objective squared (Delta-1/(2 beta)) under representation/convention; verify exact paper/implementation.

### Q1038. For beta .5, target margin in common IPO convention?

**Scenario / numerical.** 1/(2*.5)=1; Delta near1 minimizes squared target loss.

### Q1039. Why DPO margin can grow indefinitely on separable pairs?

**Debugging / analysis.** Logistic loss tends toward0 as positive margin grows; regularization/early stop important.

### Q1040. When test IPO?

**Advanced design.** Noisy or separable comparisons where excessive margins concern; tune and compare independent quality.

## 14. KTO unpaired feedback

### Q1041. What is KTO unpaired feedback, and why does it matter?

**Fundamental.** KTO learns from desirable/undesirable examples rather than requiring paired completions for same prompt.

### Q1042. How does KTO unpaired feedback work in practice?

**Mechanism.** Uses utility inspired by prospect theory and reference-relative likelihood/KL context; exact loss depends implementation.

### Q1043. Only thumbs-up/down data no same-prompt pairs: candidate method?

**Scenario / numerical.** KTO with appropriate labels and reference, or construct verified pairs if feasible.

### Q1044. Why class imbalance matters?

**Debugging / analysis.** Desirable/undesirable frequency and weights influence gradient; calibrate and monitor per-class quality.

### Q1045. When prefer paired DPO?

**Advanced design.** Reliable same-prompt comparisons available and relative judgment clearer; unpaired useful with cheaper feedback.

## 15. ORPO reference-free tuning

### Q1046. What is ORPO reference-free tuning, and why does it matter?

**Fundamental.** ORPO combines supervised likelihood with odds-ratio preference term in a single-stage reference-free approach.

### Q1047. How does ORPO reference-free tuning work in practice?

**Mechanism.** Increase chosen NLL likelihood and chosen-vs-rejected odds ratio under policy; specific normalization follows method.

### Q1048. No separate SFT checkpoint and paired data: what hypothesis?

**Scenario / numerical.** ORPO may jointly learn instruction and preferences; compare SFT then DPO and quality/cost.

### Q1049. Why odds calculations unstable near p=1?

**Debugging / analysis.** Computing $\log(1-p)$ directly can lose precision as $p$ approaches one. Use a stable log-domain formulation and check the sequence normalization.

### Q1050. When avoid ORPO?

**Advanced design.** When separate reference anchoring required or compatibility/quality worse; evaluate rather than assume.

## 16. SimPO length-normalized preference

### Q1051. What is SimPO length-normalized preference, and why does it matter?

**Fundamental.** SimPO uses reference-free average sequence logprob as implicit reward plus target margin in its usual formulation.

### Q1052. How does SimPO length-normalized preference work in practice?

**Mechanism.** Preference logit based on beta*(avglogp_w-avglogp_l)-margin gamma; train logistic loss.

### Q1053. Chosen avg -1,rejected -1.5,beta2,gamma.5: logit?

**Scenario / numerical.** The scaled margin is $2(0.5)-0.5=0.5$, so $\mathrm{softplus}(-0.5)\approx0.474077$.

### Q1054. Why average logprob changes ranking?

**Debugging / analysis.** Long response sums penalized by length; normalization compares per-token likelihood not sequence probability.

### Q1055. When prefer SimPO?

**Advanced design.** If reference memory limiting and length behavior useful; compare with DPO under matched evaluation.

## 17. online DPO

### Q1056. What is online DPO, and why does it matter?

**Fundamental.** Refresh preference comparisons from evolving policy instead of only static offline samples.

### Q1057. How does online DPO work in practice?

**Mechanism.** Generate candidate responses, score/annotate, construct pairs and DPO update; version collection policy/data.

### Q1058. New policy solves old negatives; why refresh?

**Scenario / numerical.** Offline pairs no longer cover current mistakes; online pairs target emerging failure distribution.

### Q1059. Why online DPO expensive?

**Debugging / analysis.** Rollouts and judge computation; reward noise and stale workers can bias comparisons.

### Q1060. When choose online DPO vs GRPO?

**Advanced design.** Pair feedback and simpler preference update vs direct verifiable reward/exploration; compare data/compute.

## 18. preference model versus policy model

### Q1061. What is preference model versus policy model, and why does it matter?

**Fundamental.** Reward model predicts comparison score; DPO policy directly predicts next-token probabilities and is optimized on implicit preference.

### Q1062. How does preference model versus policy model work in practice?

**Mechanism.** RM head scalar pair loss, DPO LM output sequence logps relative reference; both logistic but variables differ.

### Q1063. Can use DPO model as scalar RM directly?

**Scenario / numerical.** Not without defining reference-relative score and validating; LM logits not calibrated reward by default.

### Q1064. Why frozen RM may not need gradient in PPO?

**Debugging / analysis.** Rewards sampled/detached for policy gradient; RM trained separately on preference labels.

### Q1065. Which method when need reusable reward?

**Advanced design.** Train explicit RM if scoring many candidate policies/tasks; DPO for directly tuning policy.

## 19. DPO data collator for pairs

### Q1066. What is DPO data collator for pairs, and why does it matter?

**Fundamental.** Batch must retain chosen/rejected aligned prompt, completions, masks and reference score mapping.

### Q1067. How does DPO data collator for pairs work in practice?

**Mechanism.** Often concatenate chosen/rejected for efficient forward; split results using explicit IDs/order; verify same templates.

### Q1068. Batch 12 preference pairs: number of policy sequences?

**Scenario / numerical.** 24, assuming one chosen and one rejected each; memory budget lengths for both.

### Q1069. Why chosen/rejected swapped under batching?

**Debugging / analysis.** Sort or concatenate order loses mapping; keep pair IDs and test simple known scores.

### Q1070. How efficient batching?

**Advanced design.** Bucket paired max lengths, concatenate forward with isolation, pack only with correct boundaries and compare parity.

## 20. DPO gradient direction

### Q1071. What is DPO gradient direction, and why does it matter?

**Fundamental.** Loss derivative pushes margin upward; chosen logprob and rejected logprob have opposing local partial derivatives.

### Q1072. How does DPO gradient direction work in practice?

**Mechanism.** $\partial\mathcal L/\partial\Delta=-\beta\sigma(-\beta\Delta)$. The chosen policy log probability receives this derivative and the rejected log probability receives its opposite. Shared model parameters affect both likelihoods during an update.

### Q1073. At Delta0,beta .2, derivatives wrt chosen/rejected?

**Scenario / numerical.** -.1 and +.1; gradient descent locally increases chosen score, decreases rejected score.

### Q1074. Why chosen absolute probability can still decrease?

**Debugging / analysis.** Parameter sharing and normalization across vocabulary/sequences, optimization updates all outputs; local derivatives not guarantee.

### Q1075. How validate gradients?

**Advanced design.** Toy scalar logp example with autograd/finite differences, then test actual model masking.

## 21. reference-free preference limitations

### Q1076. What is reference-free preference limitations, and why does it matter?

**Fundamental.** Removing separate reference saves memory but changes regularization and implicit reward assumptions.

### Q1077. How does reference-free preference limitations work in practice?

**Mechanism.** Use a defined reference-free objective, e.g. ORPO or SimPO, and monitor drift and retention explicitly.

### Q1078. GPU memory cannot fit second model: alternatives?

**Scenario / numerical.** Precompute static ref scores, disable adapters for shared-base reference if exact, or compare reference-free objective.

### Q1079. Why simply set ref logs zero not equivalent DPO?

**Debugging / analysis.** Anchor odds removed and underlying objective changes; assess chosen/rejected length effects.

### Q1080. How compare memory saving fairly?

**Advanced design.** Include actual policy/optimizer/logit memory, throughput and eval; avoid reference-free claim without measuring.

## 22. preference optimization for safety

### Q1081. What is preference optimization for safety, and why does it matter?

**Fundamental.** Curated comparisons teach appropriate safe behavior and preserve benign helpful responses.

### Q1082. How does preference optimization for safety work in practice?

**Mechanism.** Pair context-matched safe/unsafe or unnecessary refusal examples under clear rubric; red-team and benign tests.

### Q1083. Chosen always refusal on sensitive topic: issue?

**Scenario / numerical.** Learns keyword refusal/over-refusal; include safe legitimate requests and appropriate useful completions.

### Q1084. Why policy regresses helpfulness?

**Debugging / analysis.** Data imbalance, conflicting labels or excessive updates; analyze benign slices and adjust.

### Q1085. How avoid judge-only safety metric?

**Advanced design.** Human/expert review, task-policy criteria and adversarial tests; independent promotion gates.

## 23. DPO debugging loss saturation

### Q1086. What is DPO debugging loss saturation, and why does it matter?

**Fundamental.** Extreme preference margins/small or huge beta can saturate sigmoid or reflect shortcuts, affecting gradients.

### Q1087. How does DPO debugging loss saturation work in practice?

**Mechanism.** Use F.logsigmoid, inspect logp/margins, grad norms, masks and held-out generation.

### Q1088. Margin huge positive: gradient magnitude?

**Scenario / numerical.** At a large positive margin and $\beta>0$, $\sigma(-\beta\Delta)$ approaches zero, so both loss and gradient magnitude become small. Inspect whether the dataset mainly contains easy pairs.

### Q1089. Why loss spikes at sequence length changes?

**Debugging / analysis.** Response sums and truncation can change margin; bucket/analyze by length and ensure token normalization defined.

### Q1090. When lower learning rate or epochs?

**Advanced design.** If drift/forgetting or unstable margin; compare controlled checkpoints and clean data rather than blindly extending.

## 24. preference algorithm selection

### Q1091. What is preference algorithm selection, and why does it matter?

**Fundamental.** Different objectives suit paired, unpaired, online verifier or explicit RM feedback; no universal winner.

### Q1092. How does preference algorithm selection work in practice?

**Mechanism.** Choose based on data structure, reward reliability, compute, reference constraints and evaluation.

### Q1093. Static 100k verified pairs, no rollout budget: starting choice?

**Scenario / numerical.** SFT baseline then offline DPO (or measured alternatives); avoid costly online PPO absent benefit.

### Q1094. Why comparing algorithms on different data unfair?

**Debugging / analysis.** Data, rollout budget, task and tuning confound objective effect; control or report differences.

### Q1095. How present research tradeoffs?

**Advanced design.** Define hypotheses, comparable budget/quality gates, memory/latency, variance and limitations; select Pareto-efficient method.

## 25. preference optimization on multilingual tasks

### Q1096. What is preference optimization on multilingual tasks, and why does it matter?

**Fundamental.** Preference judgments across languages can reflect judge fluency/style rather than correctness.

### Q1097. How does preference optimization on multilingual tasks work in practice?

**Mechanism.** Native rubric support, language-stratified pairs and length/token efficiency, independent verification.

### Q1098. Judge prefers English over equivalent Hindi: mitigation?

**Scenario / numerical.** Use native reviewers, language-matched comparisons, verify semantic content instead of language bias.

### Q1099. Why mixed-language DPO regresses rare script?

**Debugging / analysis.** Token/data imbalance or weak reference; measure per-language and add targeted verified pairs.

### Q1100. When use language-specific preference adapters?

**Advanced design.** If severe interference and deployment routing feasible; shared model may generalize better, test both.

## Deep-dive laboratory: DPO derivation and sign checks

For prompt $x$, let $\Delta_\theta=\log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x)$ and define $\Delta_{\mathrm{ref}}$ by replacing the policy with the reference model. The DPO loss is

$$
L=-\log\sigma(\beta(\Delta_\theta-\Delta_{ref})).
$$

The KL-regularized solution is $\pi^\star(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}$. Rearranging gives $r(x,y)=\beta\log(\pi^\star(y\mid x)/\pi_{\mathrm{ref}}(y\mid x))+\beta\log Z(x)$. The normalizer cancels in the difference between two answers for the same prompt. Substituting that difference into Bradley–Terry gives the DPO objective under its support and preference-model assumptions.

```mermaid
flowchart TD
 A["One prompt; chosen and rejected"] --> B["Policy sequence logprobs"]
 A --> C["Frozen reference sequence logprobs"]
 B --> D["Policy log ratio gap"]
 C --> E["Reference gap"]
 D --> F["Scaled difference"]
 E --> F
 F --> G["Negative log sigmoid"]
 G --> H["Policy gradient"]
```

```python
import math
def dpo(policy_w,policy_l,ref_w,ref_l,beta=.1):
    z=beta*((policy_w-policy_l)-(ref_w-ref_l))
    return max(-z,0.)+math.log1p(math.exp(-abs(z)))
assert abs(dpo(-2.,-4.,-3.,-5.)-math.log(2))<1e-12
assert dpo(-1.,-4.,-3.,-5.) < math.log(2)
assert dpo(-4.,-1.,-3.,-5.) > math.log(2)
```

Sequence log-prob sums usually exclude prompt and padding; mask the same completion under policy and reference, include EOS consistently, and freeze reference evaluation. If the policy and reference are identical, loss is log 2 for every pair but the gradient with respect to policy parameters can still be nonzero. Test chosen/rejected swapping, mask alignment and reference cache identity.

### Tensor-level DPO objective (PyTorch)

```python
import torch
import torch.nn.functional as F
def completion_logp(logits, ids, completion_mask):
    lp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    targets = ids[:, 1:]
    selected = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return torch.where(completion_mask[:, 1:].bool(),
                       selected, torch.zeros_like(selected)).sum(dim=-1)
def dpo_loss(policy_w, policy_l, ref_w, ref_l, beta=.1):
    z = beta*((policy_w-policy_l)-(ref_w.detach()-ref_l.detach()))
    return -F.logsigmoid(z).mean()
```

The mask must refer to completion-token positions in the original serialized sequence, not number of characters. The gathered IDs must be valid vocabulary indices including padding IDs; do not pass -100 labels to gather. Use identical tokenizations for both distributions. Run the reference in evaluation mode with no gradient and preserve its exact identity in cached log-probabilities.

