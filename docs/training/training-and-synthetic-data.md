# Training data and synthetic data — Q426–525

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. dataset provenance

### Q426. What is dataset provenance, and why does it matter?

**Fundamental.** Records source, license, collection time and transformations so training data is auditable and reproducible.

### Q427. How does dataset provenance work in practice?

**Mechanism.** Assign stable IDs and hashes, record version, permissions, redaction and parent/source lineage for each record.

Record the source snapshot, collection date, transformation code version, label origin and allowed use. For synthetic examples, retain the generator model and prompt versions, parent document IDs, validation results and filtering decisions. A hash can detect changed content but does not prove that the data was licensed, correct or free of personal information. Keep a reproducible manifest and access controls appropriate to the source.

### Q428. A source changes later; how reproduce old training?

**Scenario / numerical.** Use immutable authorized snapshot or hash/version and processing manifest; don't rely on mutable links.

For example, if 100 synthetic questions derive from one document, retain their link to that parent. If the document is later withdrawn, identify the descendants and determine the required remediation. Deleting source records from a dataset does not by itself remove their influence from an already trained checkpoint; assess retraining or other remediation against the actual requirement.

### Q429. Why can't you remove a revoked source?

**Debugging / analysis.** Missing lineage prevents targeted deletion; track ancestry including synthetic outputs derived from source.

### Q430. How choose data governance level?

**Advanced design.** Use stricter controls for private/regulated content and production releases; minimize collected data.

## 02. train-validation-test split

### Q431. What is train-validation-test split, and why does it matter?

**Fundamental.** Separate data for fitting, iterative model selection and final unbiased evaluation.

### Q432. How does train-validation-test split work in practice?

**Mechanism.** Split by source, entity or semantic cluster before augmentation; prevent near-duplicate leakage across boundaries.

### Q433. Same SQL schema with paraphrased queries in train/test: risk?

**Scenario / numerical.** Inflated generalization; hold out schema or template clusters depending intended deployment.

### Q434. Why test score drops on unseen customer?

**Debugging / analysis.** Random examples leaked recurring customers/context; use grouped splits and customer-specific holdout.

### Q435. When temporal split preferable?

**Advanced design.** For evolving knowledge and deployment over time, ensure future data unavailable during training.

## 03. exact deduplication

### Q436. What is exact deduplication, and why does it matter?

**Fundamental.** Remove identical records to reduce memorization and effective over-weighting.

### Q437. How does exact deduplication work in practice?

**Mechanism.** Normalize carefully, hash canonicalized text/message schema, keep one or weight duplicate; preserve raw data for audit.

### Q438. 10 copies of answer appear in 100 records; what effect?

**Scenario / numerical.** Tenfold sample weight for same content; reduce duplicates unless deliberate sampling.

### Q439. Why hashes miss paraphrases?

**Debugging / analysis.** Hash equality detects exact normalized content only; use semantic or fuzzy near-duplicate methods.

### Q440. Should normalization erase whitespace in code?

**Advanced design.** Not blindly; indentation and syntax matter. Use modality-aware canonicalization.

## 04. near-duplicate detection

### Q441. What is near-duplicate detection, and why does it matter?

**Fundamental.** Identify highly similar records that may inflate data quality or contaminate evaluation.

### Q442. How does near-duplicate detection work in practice?

**Mechanism.** Use MinHash/LSH on shingles, embeddings or fuzzy similarity; cluster and review threshold false positives.

### Q443. Two questions differ only variable names; how split?

**Scenario / numerical.** Group by structural/template similarity so variants don't cross eval boundary.

### Q444. Why dedup deletes legitimately different math tasks?

**Debugging / analysis.** Similarity ignores crucial numbers/negation; use answer/task-aware checks and manual audit.

### Q445. How select similarity threshold?

**Advanced design.** Measure precision/recall on labeled pairs, compare coverage and contamination risk rather than arbitrary cutoff.

## 05. data contamination audit

### Q446. What is data contamination audit, and why does it matter?

**Fundamental.** Detect evaluation data, answers or near variants in training/prompt/synthetic corpora.

### Q447. How does data contamination audit work in practice?

**Mechanism.** Search exact hashes, n-grams, embeddings and source metadata; keep contaminated items out of test claims.

### Q448. Synthetic teacher saw benchmark question verbatim; what do?

**Scenario / numerical.** Remove derived example from training or use clean alternative benchmark; disclose contamination risk.

### Q449. Why high public benchmark but poor internal task?

**Debugging / analysis.** Possible contamination or distribution difference; independent held-out private eval and error analysis.

### Q450. Can absence of exact match prove no contamination?

**Advanced design.** No. Paraphrases and latent pretraining exposure unknown; report limits and use fresh tasks.

## 06. PII and secrets filtering

### Q451. What is PII and secrets filtering, and why does it matter?

**Fundamental.** Remove or protect personal identifiers, API credentials and company confidential records before training.

### Q452. How does PII and secrets filtering work in practice?

**Mechanism.** Combine regex, secret detection, NER and human review under access controls; use minimized/sanitized datasets.

### Q453. Log includes token that looks like API key; action?

**Scenario / numerical.** Quarantine, rotate if real, redact and trace source; don't train on credential.

### Q454. Why does regex miss private data?

**Debugging / analysis.** Identifiers contextual or obfuscated; use layered detection, sample audits and access controls.

### Q455. When keep private domain data?

**Advanced design.** Only authorized, necessary, governed use with retention and security policy; avoid memorizing unnecessary personal facts.

## 07. label correctness and expert review

### Q456. What is label correctness and expert review, and why does it matter?

**Fundamental.** Training targets must represent correct desired outputs, not fluent unverified content.

### Q457. How does label correctness and expert review work in practice?

**Mechanism.** Use executable tests, reference evidence, annotation rubric and calibrated reviewers; track confidence.

### Q458. Teacher answer passes formatting but wrong numerical result: use?

**Scenario / numerical.** Reject or correct; syntax score alone insufficient for semantic training.

### Q459. Why disagreement between experts?

**Debugging / analysis.** Ambiguous task or rubric; adjudicate and update guideline, mark uncertain cases.

### Q460. How allocate review budget?

**Advanced design.** Target high-impact/uncertain examples and random audits; verify automated checker accuracy.

## 08. annotation guidelines

### Q461. What is annotation guidelines, and why does it matter?

**Fundamental.** Clear rubric makes labels consistent, actionable and less biased across annotators.

### Q462. How does annotation guidelines work in practice?

**Mechanism.** Define criteria, examples, edge cases, tie/abstain policy and conflict resolution; version guideline.

### Q463. Annotators prioritize different answer length; fix?

**Scenario / numerical.** Specify completeness and concision criteria, blind length where possible and adjudicate.

### Q464. Why agreement falls on complex prompts?

**Debugging / analysis.** Ambiguity or evaluator expertise mismatch; analyze per-task agreement and train annotators.

### Q465. When retain disagreement instead of majority?

**Advanced design.** If preferences genuinely heterogeneous, capture distributions or user context; don't force false single truth.

## 09. inter-annotator agreement

### Q466. What is inter-annotator agreement, and why does it matter?

**Fundamental.** Quantifies label consistency; not proof of ground-truth correctness.

### Q467. How does inter-annotator agreement work in practice?

**Mechanism.** Cohen's kappa is $\kappa=(p_o-p_e)/(1-p_e)$ for two categorical raters. Here $p_o$ is observed agreement and $p_e$ is expected agreement from the raters' marginal frequencies. Choose an appropriate metric for more raters.

### Q468. Observed .8, expected .5, kappa?

**Scenario / numerical.** (.8-.5)/(.5)=.6; inspect class imbalance and confusion.

### Q469. Why kappa low despite high accuracy?

**Debugging / analysis.** Prevalence skew or chance agreement high; report raw agreement and class breakdown.

### Q470. How improve agreement?

**Advanced design.** Refine rubric, examples, reviewer training and adjudication; check actual correctness independently.

## 10. synthetic prompt generation

### Q471. What is synthetic prompt generation, and why does it matter?

**Fundamental.** Use teachers/templates to expand instruction coverage without simply copying source examples.

### Q472. How does synthetic prompt generation work in practice?

**Mechanism.** Condition on target task taxonomy, difficulty, language and constraints; dedup and validate answerability.

### Q473. Need 500 schema tasks distinct; how generate?

**Scenario / numerical.** Vary joins, grouping, nullable filters and intent across authorized schemas; verify expected result.

### Q474. Why prompts repetitive despite random temperature?

**Debugging / analysis.** Teacher template/style dominates; diversify seeds, generation constraints and semantic clustering.

### Q475. When human-authored prompts preferred?

**Advanced design.** High-stakes nuance, realistic language and rare edge cases; synthetic data useful when verifiable coverage.

## 11. teacher response verification

### Q476. What is teacher response verification, and why does it matter?

**Fundamental.** Teacher-generated answers can contain mistakes and contamination; validate independently before SFT/KD.

### Q477. How does teacher response verification work in practice?

**Mechanism.** Run code/math/SQL verifiers or evidence checks, filter and review hard cases; store checker version and outcome.

### Q478. Teacher produces 95% parseable Python, 60% tests pass; target selection?

**Scenario / numerical.** Select correct verified responses, improve hidden tests; parse rate not semantic correctness.

### Q479. Why do apparently correct traces fail unseen cases?

**Debugging / analysis.** Weak tests, shortcut explanations or teacher overfit; strengthen checker and sample review.

### Q480. How trade data quantity vs correctness?

**Advanced design.** Compare verified high-quality corpus to noisy scale under fixed tokens; measure marginal improvement and cost.

## 12. hard-negative construction

### Q481. What is hard-negative construction, and why does it matter?

**Fundamental.** Provide plausible but incorrect alternatives to sharpen models or preference learning.

### Q482. How does hard-negative construction work in practice?

**Mechanism.** Use near-miss errors, teacher critiques, test failures and adversarial variants; keep prompt and style comparable.

### Q483. SQL chosen correct join, rejected wrong grouping: why useful?

**Scenario / numerical.** Distinguishes semantic correctness among plausible syntax; less trivial than unrelated text.

### Q484. Why model learns to prefer verbose answer?

**Debugging / analysis.** Chosen/rejected differ style systematically; match length and vary attributes independently.

### Q485. How avoid false negatives?

**Advanced design.** Verify both answers and allow ties, multiple correct solutions and ambiguous tasks.

## 13. data weighting by quality

### Q486. What is data weighting by quality, and why does it matter?

**Fundamental.** Sampling or weighting can emphasize high-quality evidence while retaining coverage.

### Q487. How does data weighting by quality work in practice?

**Mechanism.** Choose sample/token weights from validated quality and target distribution; monitor effective counts and gradients.

### Q488. Quality weights 2 and1 on independent example losses .5 and1.5; weighted mean?

**Scenario / numerical.** (2*.5+1*1.5)/3=.8333; define sample versus token units.

### Q489. Why high-quality upweighting reduces diversity?

**Debugging / analysis.** Small curated subset repeated; track duplication, task coverage and overfit.

### Q490. How choose weights without test tuning?

**Advanced design.** Tune on independent validation and predefined requirements; hold final test untouched.

## 14. dataset sharding and streaming

### Q491. What is dataset sharding and streaming, and why does it matter?

**Fundamental.** Large datasets processed in chunks across workers without loading all records in RAM.

### Q492. How does dataset sharding and streaming work in practice?

**Mechanism.** Deterministic shard assignment and seeded shuffle; track consumed offsets and epoch; inspect worker duplicates.

### Q493. Four workers read same shard without split; consequence?

**Scenario / numerical.** Duplicate samples and reduced effective batch diversity; assign disjoint shard or verified sampler.

### Q494. Why resume streaming different sequence?

**Debugging / analysis.** Lost offsets/shuffle buffer/RNG; persist sampler state or document non-exact restart.

### Q495. When use streaming vs cached tokenized data?

**Advanced design.** Streaming saves disk/starts fast but complicates reproducibility; cached tokenization speeds repeated epochs.

## 15. data quality scorecards

### Q496. What is data quality scorecards, and why does it matter?

**Fundamental.** Summarize dataset correctness, coverage, duplication, length, privacy and source risk prior to training.

### Q497. How does data quality scorecards work in practice?

**Mechanism.** Build stratified metrics and sample audits; define blocking thresholds and provenance checks.

### Q498. Only 1% samples have empty assistant text; accept?

**Scenario / numerical.** Reject or filter those and measure affected task slices; even small fraction can create empty supervision batches.

### Q499. Why average quality masks bad sources?

**Debugging / analysis.** Largest clean source dominates; inspect per-source/language/task breakdown and tails.

### Q500. How promote dataset version?

**Advanced design.** Require schema, dedup, leakage, security and quality gates; compare training outcome under controlled budget.

## 16. dataset imbalance and rare tasks

### Q501. What is dataset imbalance and rare tasks, and why does it matter?

**Fundamental.** Dominant task types can drown useful gradient for rare important cases.

### Q502. How does dataset imbalance and rare tasks work in practice?

**Mechanism.** Measure counts and supervised token share; stratify sample and upweight rare cases carefully.

### Q503. Task A 99%, critical task B 1%; strategy?

**Scenario / numerical.** Set minimum coverage and evaluate B separately, maybe targeted oversampling with diverse B examples.

### Q504. Why oversampled rare data memorizes?

**Debugging / analysis.** Repeated same limited examples; generate verified variants and regularize; monitor held-out rare instances.

### Q505. How balance fairness vs overall accuracy?

**Advanced design.** Use explicit per-slice minimum performance and deployment weighting, rather than one aggregate.

## 17. conversation data schema

### Q506. What is conversation data schema, and why does it matter?

**Fundamental.** Each turn has role/content plus tool metadata where supported; schema enforces valid dialogue structure.

### Q507. How does conversation data schema work in practice?

**Mechanism.** Validate allowed roles, ordering, tool-call/result associations, nonempty text and IDs before serialization.

### Q508. Tool result lacks matching call ID; what fix?

**Scenario / numerical.** Repair from authorized source or drop invalid example; avoid ambiguous supervision.

### Q509. Why chat template crashes on some examples?

**Debugging / analysis.** Unsupported roles/empty content or malformed conversation; validate and isolate failing records.

### Q510. When extend schema?

**Advanced design.** Only versioned changes compatible with model serialization and downstream collator/evaluator.

## 18. data licensing and model-use rights

### Q511. What is data licensing and model-use rights, and why does it matter?

**Fundamental.** Training permission differs from public availability; source, teacher and base model terms affect deployment.

### Q512. How does data licensing and model-use rights work in practice?

**Mechanism.** Review licenses, usage restrictions and redistribution rights with relevant stakeholders; maintain allowlist.

### Q513. Public code lacks explicit license; can assume commercial training rights?

**Scenario / numerical.** No; public access doesn't settle rights; obtain appropriate permission or use permitted alternatives.

### Q514. Why product release blocked despite good metrics?

**Debugging / analysis.** Unclear data/model rights or private data lineage; resolve governance before deployment.

### Q515. How select alternative data?

**Advanced design.** Use authorized datasets or generated/owned material with documented terms, quality and provenance.

## 19. augmentation invariants

### Q516. What is augmentation invariants, and why does it matter?

**Fundamental.** Transform examples while preserving correct semantic label, e.g. paraphrases or equivalent code transformations.

### Q517. How does augmentation invariants work in practice?

**Mechanism.** Define invariants, verify outputs after augmentation, split original family together; track parent IDs.

### Q518. Change math operand 3→5 in prompt; what must change?

**Scenario / numerical.** Recompute answer and reasoning, not copy old label; verify deterministically.

### Q519. Why augmentation damages task?

**Debugging / analysis.** Transformation alters meaning, negation or schema; strengthen tests and only apply valid operations.

### Q520. When augment vs collect new data?

**Advanced design.** Augment useful representation diversity; new data needed for missing task families and true coverage.

## 20. data version comparison

### Q521. What is data version comparison, and why does it matter?

**Fundamental.** Compare dataset revisions using differences in content, distribution and downstream effect.

### Q522. How does data version comparison work in practice?

**Mechanism.** Hash manifests, report added/removed clusters, token distribution, quality checks; controlled A/B training.

### Q523. New corpus doubles tokens and accuracy rises; what isolate?

**Scenario / numerical.** Compare equal token budgets and source mixture to distinguish quality from volume.

### Q524. Why metric improvement not reproducible?

**Debugging / analysis.** Unrecorded dataset versions, nondeterministic processing or seed; persist exact manifests and pipeline.

### Q525. How decide rollback data revision?

**Advanced design.** Use predefined regression thresholds, provenance/security issues and independent eval; keep safe previous version.

## Deep-dive laboratory: training-data quality and leakage

Define a data record with stable id, source/provenance, permitted use, prompt, completion, verification state, language, task family, difficulty and split. Group by underlying document or problem family before splitting so variants cannot cross train/test. A simple normalized hash detects exact matches, but semantic near-duplicates require additional methods and human review.

```mermaid
flowchart TD
 A["Authorized source"] --> B["Normalize and redact"]
 B --> C["Verify answers"]
 C --> D["Group and deduplicate"]
 D --> E["Train and held-out splits"]
 E --> F["Versioned manifest"]
 F --> G["Train"]
 E --> H["Independent eval"]
```

**Data math:** if domain A has sampling weight 0.3, expected samples from A in 10,000 independently sampled draws are 3,000. With 1% independently wrong labels that is about 30 wrong labels in A; correlations and nonuniform severity can make real risk larger.

```python
import hashlib, unicodedata
def key(s):
    normalized = " ".join(unicodedata.normalize("NFKC",s).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()
train = ["Compute the sum of 2 and 3.", "Explain entropy."]
test = [" Compute  THE sum of 2 and 3. ", "Define KL divergence."]
overlap = {key(x) for x in train} & {key(x) for x in test}
assert len(overlap) == 1
```

Do not apply normalization blindly to technical code or case-sensitive identifiers. A synthetic data flywheel should separate generation, verification and test; use independent verifiers for tasks with objective answers. Include hard negatives and ambiguous prompts, retain rejection reasons, and track language/domain balance.

