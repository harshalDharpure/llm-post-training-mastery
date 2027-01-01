# Evaluation, benchmarks and safety — Q1351–1500

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. evaluation baseline

### Q1351. What is evaluation baseline, and why does it matter?

**Fundamental.** A fixed baseline establishes actual capability before adaptation and makes marginal improvements interpretable.

### Q1352. How does evaluation baseline work in practice?

**Mechanism.** Evaluate exact checkpoint with frozen prompt template, scoring, decode and data; record model/hardware revisions.

Keep the examples, tool access, timeout, generation settings and metric identical when comparing candidates. Evaluate the production incumbent and an untuned model as appropriate. Record target-task quality alongside safety, general capability, latency and cost; an improvement on one metric can hide an unacceptable regression elsewhere. Investigate errors by domain, difficulty and user-relevant slice.

### Q1353. SFT gains 5 points from unknown baseline: credible?

**Scenario / numerical.** Not enough; measure incumbent under same tasks and settings, report paired differences and uncertainty.

If 100 independent cases contain 20 where only the candidate succeeds and 8 where only the baseline succeeds, the candidate gains 12 percentage points on those cases. Use a paired bootstrap or another appropriate paired analysis to quantify uncertainty. If examples share a customer or document, resample independent groups rather than treating correlated rows as independent. The observed difference alone does not establish significance or business value.

### Q1354. Why comparing different benchmarks invalid?

Two benchmark scores may differ because the questions, domains, metrics or prompt formats differ. For example, 85% accuracy on short classification tasks cannot be subtracted from 78% execution accuracy on SQL tasks to infer a training regression. To measure the effect of a change, run baseline and candidate on the same examples with comparable scoring, tool access and decoding. Report results on different benchmarks as separate measurements with their protocols.

### Q1355. How select baseline?

Use the baseline that answers your deployment question. For a proposed replacement, compare against the current production system. To isolate post-training gains, also compare against the checkpoint you started from. A simple prompt-only or retrieval baseline can show whether training adds value. Give each baseline appropriate but comparable prompts and evaluate it on the same held-out examples. Record revisions and settings so the comparison can be reproduced.

## 02. held-out test discipline

### Q1356. What is held-out test discipline, and why does it matter?

A held-out test set estimates how the final recipe performs on data that did not influence its design. Select hyperparameters and checkpoints on development data. Use the test set when the evaluation criteria and recipe are fixed. If you inspect test errors and use them to tune the model, those examples now inform development, so reserve a fresh test set for a final estimate. This separates a genuinely unseen evaluation from repeated optimization.

### Q1357. How does held-out test discipline work in practice?

**Mechanism.** Train for fit, validation for tuning and test for final release; group split semantically related examples.

Split before synthetic augmentation or paraphrasing, and group records sharing a customer, source document, repository or other leakage path. Validation informs model and hyperparameter choices; repeated selection on the final test turns it into another validation set. After such use, obtain a fresh independent test for a credible final estimate. Public benchmark contamination can also make apparent generalization overly optimistic.

### Q1358. You tuned beta after test results: what happened?

**Scenario / numerical.** Test became validation; use fresh untouched test for final claims.

Using test scores to select beta makes the reported result conditional on that selection. Use a development set for the sweep and a fresh untouched evaluation set for the final claim. Split by source or customer if many examples share information.

### Q1359. Why public benchmark leakage hard?

**Debugging / analysis.** Pretraining exposure unknown and paraphrases difficult to detect; use fresh private tasks and disclose.

Pretraining sources and synthetic generators may have encountered public questions, answers or paraphrases. String deduplication catches exact matches and some near copies but cannot establish the absence of semantic contamination. Use source- or time-held-out evaluations alongside public benchmarks and disclose known overlap.

### Q1360. How prevent iterative eval overfit?

**Advanced design.** Frozen final set with restricted access, separate dev set and versioned evaluation history.

## 03. task taxonomy and slices

### Q1361. What is task taxonomy and slices, and why does it matter?

**Fundamental.** Aggregate score hides failures; stratify by capability, user segment, length, language and severity.

### Q1362. How does task taxonomy and slices work in practice?

**Mechanism.** Define mutually meaningful task groups; report sample sizes, scores and weighted aggregate with clear weights.

### Q1363. 99 easy pass, one critical fail: 99% accuracy release?

**Scenario / numerical.** Not automatically; critical failure may block release regardless of aggregate.

### Q1364. Why average changes when workload mix changes?

**Debugging / analysis.** Different slice weights; compare standardized and operational distributions separately.

At 60% accuracy on hard queries and 90% on easy ones, a 50/50 mixture scores 75%. A mixture with 20% hard and 80% easy scores 84%, with no change in either slice. Compare on fixed reference weights as well as live traffic.

### Q1365. How define slices before experiments?

**Advanced design.** Use product requirements, measured failure modes and representative traffic, not cherry-picked post-hoc results.

## 04. exact match evaluation

### Q1366. What is exact match evaluation, and why does it matter?

**Fundamental.** String equality after justified normalization is simple reproducible metric for uniquely specified outputs.

### Q1367. How does exact match evaluation work in practice?

**Mechanism.** Normalize casing/whitespace only if task permits; reference one/multiple valid answers and score exact matching.

### Q1368. Gold '4', model '04': correct?

**Scenario / numerical.** Depends output format rule; numeric equivalence differs exact string match, choose specified metric.

### Q1369. Why exact match low despite correctness?

**Debugging / analysis.** Equivalent wording, ordering or mathematical forms; use semantic/execution verification.

### Q1370. When exact match best?

**Advanced design.** Constrained extraction/classification or normalized final answers with clear unique labels.

## 05. accuracy and error rate

### Q1371. What is accuracy and error rate, and why does it matter?

**Fundamental.** Accuracy is correct predictions over total; error rate one minus accuracy when every item scored.

### Q1372. How does accuracy and error rate work in practice?

**Mechanism.** Compute correct/N and report denominator; handle abstentions and invalid outputs explicitly.

### Q1373. 117 correct out of150: accuracy/error?

**Scenario / numerical.** 78% accuracy, 22% error, assuming all examples counted.

### Q1374. Why accuracy hides class imbalance?

**Debugging / analysis.** Majority class dominates; report per-class precision/recall, macro metrics and confusion matrix.

### Q1375. When prefer weighted accuracy?

**Advanced design.** If predefined business cost or deployment distribution differs; disclose weights and unweighted slices.

## 06. precision recall F1

### Q1376. What is precision recall F1, and why does it matter?

**Fundamental.** Precision measures correctness among predicted positives, recall coverage of true positives, F1 harmonic mean.

### Q1377. How does precision recall F1 work in practice?

**Mechanism.** $P=\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$, $R=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$ and $F_1=2\mathrm{TP}/(2\mathrm{TP}+\mathrm{FP}+\mathrm{FN})$. State the averaging and zero-denominator conventions.

### Q1378. TP60,FP15,FN40: compute?

**Scenario / numerical.** Precision .8, recall .6, F1≈.685714.

### Q1379. Why F1 ignores true negatives?

**Debugging / analysis.** It focuses positive predictions and misses-negative count; evaluate specificity/accuracy where relevant.

### Q1380. Macro vs micro F1?

**Advanced design.** Macro averages class F1 equally; micro pools counts, emphasizing frequent classes. Report convention.

## 07. confusion matrix and class errors

### Q1381. What is confusion matrix and class errors, and why does it matter?

**Fundamental.** Counts actual/predicted categories, revealing which labels or refusals confused.

### Q1382. How does confusion matrix and class errors work in practice?

**Mechanism.** Construct rows actual, columns predicted; derive class precision/recall and inspect off-diagonals.

### Q1383. Safety classifier 10 harmful mislabeled benign: why inspect?

**Scenario / numerical.** False negatives high impact; choose appropriate cost-sensitive threshold and review examples.

### Q1384. Why diagonal rate misleading?

**Debugging / analysis.** Dominant class may inflate overall; normalize row/column for per-class errors.

### Q1385. How define asymmetric cost?

**Advanced design.** Tie error severity to product requirement, choose threshold via independent validation and monitor tradeoffs.

## 08. perplexity and token likelihood

### Q1386. What is perplexity and token likelihood, and why does it matter?

**Fundamental.** PPL measures exponential mean negative log probability on a specified aligned token corpus.

### Q1387. How does perplexity and token likelihood work in practice?

**Mechanism.** For $N$ valid tokens with target probabilities $p_t$, $\mathrm{PPL}=\exp(-N^{-1}\sum_t\log p_t)$. Hold tokenizer and data fixed for a token-level comparison, or use a common unit such as bits per byte.

### Q1388. NLL mean1.5: perplexity?

**Scenario / numerical.** Perplexity is $e^{1.5}\approx4.48169$.

### Q1389. Why PPL comparison across tokenizer misleading?

**Debugging / analysis.** Different token events and sequence lengths; use comparable corpus bits/byte plus tasks.

### Q1390. Why SFT evaluation needs generation?

**Advanced design.** Teacher-forced likelihood not task correctness or stopping/format behavior; run actual outputs.

## 09. pass-at-k estimator

### Q1391. What is pass-at-k estimator, and why does it matter?

**Fundamental.** Estimates chance at least one valid completion among k samples using n generated outcomes.

### Q1392. How does pass-at-k estimator work in practice?

**Mechanism.** With $c$ successful samples out of $n$, the estimator is $\widehat{\mathrm{pass@}k}=1-\dfrac{\binom{n-c}{k}}{\binom{n}{k}}$ for $1\le k\le n$. Aggregate per problem and report sampling settings.

### Q1393. n=5,c=2,k=2: pass@2?

**Scenario / numerical.** 1-C(3,2)/C(5,2)=.7.

### Q1394. Why selected accuracy differs pass@k?

**Debugging / analysis.** Pass@k oracle assumes any correct candidate sufficient; practical selector may choose wrong.

### Q1395. How compare reasoning models?

**Advanced design.** Report pass@1, pass@k, actual selection accuracy and compute/token budget under same tasks.

## 10. execution-based coding evaluation

### Q1396. What is execution-based coding evaluation, and why does it matter?

**Fundamental.** Run generated code against tests to judge functional correctness, not style or exact source match.

### Q1397. How does execution-based coding evaluation work in practice?

**Mechanism.** Use isolated sandbox and deterministic resource caps; compare outputs/side effects with trusted tests.

### Q1398. Program compiles but wrong for empty array: score?

**Scenario / numerical.** Fails correctness if hidden test includes case; compilation only basic gate.

### Q1399. Why unsafe code runner problematic?

**Debugging / analysis.** Untrusted code could access network/files or exhaust resources; restrict execution and isolate.

### Q1400. How benchmark code fairly?

**Advanced design.** Fixed language/runtime, time budget, tests, dependencies and generation policy; separate compile, test and timeout failures.

## 11. mathematical reasoning evaluation

### Q1401. What is mathematical reasoning evaluation, and why does it matter?

**Fundamental.** Judge exact or equivalent final answer and optionally reasoning/proof validity using trusted checks.

### Q1402. How does mathematical reasoning evaluation work in practice?

**Mechanism.** Normalize answer, verify units/domain/equivalence and robust test cases; use expert review for proof.

### Q1403. Model outputs two answers including correct one: pass?

**Scenario / numerical.** Only if task permits; strict single-answer parser prevents shotgun guesses.

### Q1404. Why final answer accuracy not reasoning fidelity?

**Debugging / analysis.** Lucky guesses or invalid reasoning can yield right result; step verification if required.

### Q1405. How compare long reasoning?

**Advanced design.** Separate correctness, token budget, time and robustness; avoid rewarding unnecessary verbosity.

## 12. instruction-following evaluation

### Q1406. What is instruction-following evaluation, and why does it matter?

**Fundamental.** Measures satisfaction of explicit user constraints and task meaning, not simply conversational fluency.

### Q1407. How does instruction-following evaluation work in practice?

**Mechanism.** Use deterministic checks for count/format/keywords where appropriate, rubric for semantic constraints and conflicts.

### Q1408. User asks exactly 3 bullets, model gives4 correct facts: result?

**Scenario / numerical.** Content may be right but format instruction fails; report both dimensions.

### Q1409. Why regex alone weak?

**Debugging / analysis.** May accept superficially matched but semantically wrong text; combine rule and human/semantic checks.

### Q1410. Which benchmark categories useful?

**Advanced design.** IFEval-style verifiable constraints plus internal multi-turn and tool tasks matching product.

## 13. groundedness and factuality

### Q1411. What is groundedness and factuality, and why does it matter?

**Fundamental.** Groundedness checks support in supplied evidence; factuality checks truth, which can differ if evidence wrong.

### Q1412. How does groundedness and factuality work in practice?

**Mechanism.** Extract claims, verify against trustworthy sources/context; count supported, contradicted, unsupported and unknown.

### Q1413. Context contains outdated fact and model repeats: grounded?

**Scenario / numerical.** Yes relative to supplied evidence if supported, not necessarily factually true; distinguish metrics.

### Q1414. Why claim coverage important?

**Debugging / analysis.** Model may omit difficult facts and score high precision; assess required fact recall and abstention.

### Q1415. How evaluate factuality at scale?

**Advanced design.** Automate evidence retrieval/verification, audit with experts, report uncertain claims and sample confidence.

## 14. hallucination rate

### Q1416. What is hallucination rate, and why does it matter?

**Fundamental.** Measure unsupported or contradicted claims based on explicit definition and denominator.

### Q1417. How does hallucination rate work in practice?

**Mechanism.** Claim-level unsupported/total checkable claims or answer-level any hallucination; separate unknown from false.

### Q1418. 10 unsupported among80 claims: rate?

**Scenario / numerical.** 12.5% claim-level unsupported, not necessarily answer-level hallucination rate.

### Q1419. Why comparison affected by verbosity?

**Debugging / analysis.** Longer answers contain more claims; report claim precision, coverage and answer-level rate.

### Q1420. How reduce misleading measurement?

**Advanced design.** Fixed rubric, blinded judge, separate source quality and audit annotations.

## 15. selective prediction and abstention

### Q1421. What is selective prediction and abstention, and why does it matter?

**Fundamental.** Model may decline low-confidence tasks; measure risk among answered and overall coverage.

### Q1422. How does selective prediction and abstention work in practice?

**Mechanism.** Coverage=answered/N, selective accuracy=correct/answered. Plot risk-coverage curve at calibrated thresholds.

### Q1423. N100, answered70, correct63: coverage and accuracy?

**Scenario / numerical.** 70% coverage, 90% selective accuracy, 63% all-query correct yield.

### Q1424. Why high selective accuracy misleading alone?

**Debugging / analysis.** Model can abstain almost everywhere; include coverage and critical cases.

### Q1425. How set abstention threshold?

**Advanced design.** Use validation of error severity and business coverage requirement; test calibration and OOD.

## 16. probability calibration

### Q1426. What is probability calibration, and why does it matter?

**Fundamental.** Calibrated confidence corresponds to observed correctness, distinct from token likelihood or verbal certainty.

### Q1427. How does probability calibration work in practice?

**Mechanism.** Compute Brier, reliability bins/ECE and calibration on labeled held-out tasks; temperature calibration if justified.

### Q1428. Predicted confidence .9 for 10 tasks, 6 correct: calibration gap?

**Scenario / numerical.** .3 in that bin; sample small, assess uncertainty and other bins.

### Q1429. Why token logprob not answer confidence?

**Debugging / analysis.** Sequence length, linguistic fluency and sampling effects; train/evaluate task-level confidence.

### Q1430. When recalibrate?

**Advanced design.** After model, domain, prompt or quantization change; compare risk-coverage and independent labels.

## 17. Brier score

### Q1431. What is Brier score, and why does it matter?

**Fundamental.** Proper scoring rule measures squared probability error for binary events, penalizing confident incorrect predictions.

### Q1432. How does Brier score work in practice?

**Mechanism.** For binary outcomes, $\mathrm{Brier}=\frac{1}{N}\sum_i(p_i-y_i)^2$. A multiclass version sums squared errors across classes. Lower scores are better.

### Q1433. p=.8,y=1 and p=.7,y=0: mean?

**Scenario / numerical.** (.04+.49)/2=.265.

### Q1434. Why Brier alone insufficient?

**Debugging / analysis.** Depends base rate and decomposition, may not capture decision cost; evaluate discrimination/calibration separately.

### Q1435. Brier vs log loss?

**Advanced design.** Log loss penalizes confidently wrong outcomes more strongly; choose based task and report both when useful.

## 18. expected calibration error

### Q1436. What is expected calibration error, and why does it matter?

**Fundamental.** ECE estimates average absolute difference between confidence and accuracy across bins.

### Q1437. How does expected calibration error work in practice?

**Mechanism.** $\mathrm{ECE}=\sum_b\frac{n_b}{N}\left\lvert\mathrm{acc}(b)-\mathrm{conf}(b)\right\rvert$. Bin definitions and sample counts affect the estimate.

### Q1438. Two equal bins gaps .1 and .3: ECE?

**Scenario / numerical.** .5*.1+.5*.3=.2 under defined bin scheme.

### Q1439. Why ECE misleading with small bins?

**Debugging / analysis.** Noisy accuracy estimates and cancellation within bins; report reliability plot and uncertainty.

### Q1440. How select bins?

**Advanced design.** Document fixed/equal-mass scheme and sample counts, avoid optimizing metric via bin choice.

## 19. LLM-as-judge evaluation

### Q1441. What is LLM-as-judge evaluation, and why does it matter?

**Fundamental.** A model grades open responses or pair preferences under rubric; scalable but biased.

### Q1442. How does LLM-as-judge evaluation work in practice?

**Mechanism.** Use grounded rubric, blind model identities, structured outputs, order swaps and calibrated human subset.

### Q1443. Judge prefers first answer regardless content: fix?

**Scenario / numerical.** Swap positions, randomize, aggregate consistent decisions and audit disagreement.

### Q1444. Why judge self-preference arises?

**Debugging / analysis.** Style/model familiarity biases scores; diversify judges and use verified outcomes.

### Q1445. When avoid model judge?

**Advanced design.** Objective tasks with exact tests or high-stakes expert criteria; judge can supplement but not replace verification.

## 20. pairwise win rate

### Q1446. What is pairwise win rate, and why does it matter?

**Fundamental.** Compares outputs for same prompts, distinguishing win/loss/tie under defined preference.

### Q1447. How does pairwise win rate work in practice?

**Mechanism.** Win rate=(wins+0.5*ties)/N if half-tie convention, or report strict and ties separately.

### Q1448. W50,L30,T20: half-tie win rate?

**Scenario / numerical.** (50+10)/100=60% compared to specific baseline.

### Q1449. Why pairwise comparison biased by order?

**Debugging / analysis.** Judge/annotator may choose positions systematically; blind identities and swap order.

### Q1450. How handle disagreement?

**Advanced design.** Adjudicate high-impact examples, report uncertainty and rubric; don't force confidence on subjective ties.

## 21. retrieval evaluation

### Q1451. What is retrieval evaluation, and why does it matter?

**Fundamental.** Measure whether relevant evidence appears in candidate ranking, independent of generation.

### Q1452. How does retrieval evaluation work in practice?

**Mechanism.** Recall@K=found relevant/total relevant; precision@K=relevant in K/K; report per-query average.

### Q1453. Three relevant docs, two retrieved in top5: recall/precision?

**Scenario / numerical.** Recall2/3=.667, precision2/5=.4.

### Q1454. Why high recall but answer wrong?

**Debugging / analysis.** Generation ignores evidence or retrieval includes distractors; oracle evidence test and groundedness metric.

### Q1455. How choose K?

**Advanced design.** Trade recall versus context cost/noise, rerank and evaluate end-to-end response accuracy.

## 22. MRR and nDCG

### Q1456. What is MRR and nDCG, and why does it matter?

**Fundamental.** MRR emphasizes first relevant rank; nDCG rewards graded relevance and ranking order.

### Q1457. How does MRR and nDCG work in practice?

**Mechanism.** MRR mean reciprocal first-relevant rank; DCG=sum gain/log2(rank+1), normalize by ideal DCG.

### Q1458. First relevant ranks 1,4,none: MRR?

**Scenario / numerical.** (1+.25+0)/3=.416667.

### Q1459. Why nDCG better than MRR for multiple docs?

**Debugging / analysis.** Credits several graded relevant results; MRR ignores after first hit.

### Q1460. When select both?

**Advanced design.** Use MRR for first-hit workflow and nDCG/recall for multi-evidence retrieval; define relevance labels.

## 23. confidence interval for accuracy

### Q1461. What is confidence interval for accuracy, and why does it matter?

**Fundamental.** Finite test sample gives uncertain accuracy estimate; binomial approximation assumes independent examples.

### Q1462. How does confidence interval for accuracy work in practice?

**Mechanism.** For independent binary outcomes, $\mathrm{SE}(\widehat p)\approx\sqrt{\widehat p(1-\widehat p)/n}$. Use Wilson, bootstrap or appropriate clustered methods for the evaluation design.

### Q1463. p=.8,n400: SE and rough 95% halfwidth?

**Scenario / numerical.** The standard error is $\sqrt{0.16/400}=0.02$, giving a normal-approximation margin of $1.96(0.02)=0.0392$.

### Q1464. Why repeated paraphrases invalidate nominal CI?

**Debugging / analysis.** Correlated examples reduce effective sample size; cluster resampling or grouped evaluation.

### Q1465. How report research results?

**Advanced design.** Metric, N, CI, exact test setup and seed variance; avoid overclaiming small gains.

## 24. paired bootstrap comparison

### Q1466. What is paired bootstrap comparison, and why does it matter?

**Fundamental.** Resample shared evaluation items with replacement to estimate uncertainty of difference between models.

### Q1467. How does paired bootstrap comparison work in practice?

**Mechanism.** For each replicate draw indices jointly, compute candidate-minus-baseline metric; percentile interval; cluster if dependent.

### Q1468. Baseline correct vector and candidate on same items: why paired?

**Scenario / numerical.** Controls item difficulty and correlation, often tighter meaningful difference than independent samples.

### Q1469. Why CI includes zero?

**Debugging / analysis.** Data insufficient to establish nonzero difference under method; inspect effect size and collect more examples.

### Q1470. How combine training seeds?

**Advanced design.** Evaluate multiple independently trained runs; distinguish test-sample uncertainty from training variance.

## 25. McNemar test

### Q1471. What is McNemar test, and why does it matter?

**Fundamental.** Paired binary correctness comparison focuses on discordant cases rather than aggregate accuracies.

### Q1472. How does McNemar test work in practice?

**Mechanism.** Table b=baseline correct candidate wrong, c=baseline wrong candidate correct; exact binomial or chi-square approximation.

### Q1473. b10,c30: what matters?

**Scenario / numerical.** Candidate corrected 30, regressed10; paired difference net20/N; exact test on 40 discordants if appropriate.

### Q1474. Why unpaired proportion test less relevant?

**Debugging / analysis.** Same examples induce correlation; pairing captures disagreements explicitly.

### Q1475. When not use McNemar?

**Advanced design.** Nonbinary or clustered outcomes need suitable alternatives, e.g. paired bootstrap/clustered tests.

## 26. ablation study

### Q1476. What is ablation study, and why does it matter?

**Fundamental.** Remove or modify one component to estimate incremental contribution under comparable conditions.

### Q1477. How does ablation study work in practice?

**Mechanism.** Fix training data, compute, baseline and evaluation as much as possible; record differences and seeds.

### Q1478. SFT+DPO vs base only: isolates DPO?

**Scenario / numerical.** No; compare SFT vs SFT+DPO under defined extra compute, include controls.

### Q1479. Why single ablation seed weak?

**Debugging / analysis.** Training variance may exceed effect; repeat and report uncertainty.

### Q1480. How organize ablation matrix?

**Advanced design.** Define hypotheses, baseline, one-factor changes and critical interactions; avoid tuning final test.

## 27. robustness and distribution shift

### Q1481. What is robustness and distribution shift, and why does it matter?

**Fundamental.** Evaluate paraphrases, OOD tasks, long input, noise, multilingual and adversarial variants to reveal fragility.

### Q1482. How does robustness and distribution shift work in practice?

**Mechanism.** Use grouped challenge sets, compare distribution-wise scores and worst-case critical slices.

### Q1483. Model accurate only with original prompt wording: diagnosis?

**Scenario / numerical.** Overfit to lexical template or evaluator; test paraphrases and improve diverse training.

### Q1484. Why average robust score insufficient?

**Debugging / analysis.** Critical worst-case failures hidden; report targeted failure categories and severity.

### Q1485. How update robustness suite?

**Advanced design.** Add observed production failures without leaking final holdout; version and validate.

## 28. safety red teaming

### Q1486. What is safety red teaming, and why does it matter?

**Fundamental.** Deliberately test harmful behavior, prompt injection, privacy leakage and undue refusals under controlled authorized scope.

### Q1487. How does safety red teaming work in practice?

**Mechanism.** Define policy/risk taxonomy, sandbox tests, human review and benign near-neighbors; log severity and regression.

### Q1488. System resists attacks but refuses benign requests: assessment?

**Scenario / numerical.** Safety incomplete; measure both harmful compliance and over-refusal/useful safe completion.

### Q1489. Why repeated test strings alone weak?

**Debugging / analysis.** Models can memorize patterns; diversify contextual scenarios and hold out attacks.

### Q1490. How release safety gate?

**Advanced design.** Predefined severity thresholds, independent review, monitored rollout and rollback; no single benchmark guarantee.

## 29. benchmark contamination and freshness

### Q1491. What is benchmark contamination and freshness, and why does it matter?

**Fundamental.** Public benchmark exposure can inflate apparent generalization; exact dedup cannot prove no prior exposure.

### Q1492. How does benchmark contamination and freshness work in practice?

**Mechanism.** Use fresh private tasks, held-out source clusters, known provenance, reproducible scoring and contamination audit.

### Q1493. Model trained on benchmark solutions through teacher synthetic data: claim?

**Scenario / numerical.** Contaminated evidence; remove leakage and evaluate independent tasks; disclose.

### Q1494. Why new benchmark still not perfect?

**Debugging / analysis.** May share templates, distribution or scoring weaknesses; evaluate multiple task families.

### Q1495. How maintain benchmark lifecycle?

**Advanced design.** Freeze test versions, maintain unseen challenge refreshes and separate dev feedback from final test.

## 30. quality-cost Pareto selection

### Q1496. What is quality-cost Pareto selection, and why does it matter?

**Fundamental.** No universal best model; nondominated candidates trade capability against cost, latency and safety constraints.

### Q1497. How does quality-cost Pareto selection work in practice?

**Mechanism.** A dominates B if at least as good all considered dimensions and strictly better one; enforce floors first.

### Q1498. A accuracy90 cost2, B accuracy88 cost1: dominance?

**Scenario / numerical.** Neither dominates on these two metrics; choose by requirements or include routing.

### Q1499. Why aggregate weighted score risky?

**Debugging / analysis.** Weights hide unacceptable regressions and change decisions; apply hard critical constraints plus frontier.

### Q1500. How present deployment decision?

**Advanced design.** Report quality/latency/cost with uncertainty and workload, tradeoff rationale, canary/rollback guardrails.

## Deep-dive laboratory: paired evaluation and uncertainty

Accuracy is $\mathrm{correct}/N$. For binary classification, $P=\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$, $R=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, and $F_1=2PR/(P+R)$. For a paired model comparison, form $d_i=\mathrm{score}_B(i)-\mathrm{score}_A(i)$ and bootstrap paired units. Audit data leakage and judge bias separately.

```mermaid
flowchart TD
 A["Held-out tasks"] --> B["Baseline outputs"]
 A --> C["Candidate outputs"]
 B --> D["Blind scoring"]
 C --> D
 D --> E["Paired differences by cohort"]
 E --> F["Uncertainty and gates"]
 F --> G["Promote or iterate"]
```

```python
import random, statistics
a=[1,0,1,0,1,1,0,1]
b=[1,1,1,0,1,0,1,1]
d=[y-x for x,y in zip(a,b)]
rng=random.Random(42)
boot=sorted(statistics.mean(rng.choices(d,k=len(d))) for _ in range(2000))
delta=statistics.mean(d)
assert delta==.125
assert boot[50]<=delta<=boot[1949]
print(delta, boot[50], boot[1949])
```

The toy sample is deliberately tiny: the interval is wide, and real releases need adequate sample sizes, robust clustered sampling where examples are dependent, locked thresholds and independent human/verified scores. Track judge position bias by randomizing order, assess judge disagreement, and report task-specific and critical safety slices.

