# Research, troubleshooting and system design — Q1876–2000

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. Zero-to-one post-training research program

### Q1876. What is Zero-to-one post-training research program, and why does it matter?

**Fundamental.** A research program converts model capability gaps into hypotheses, data, training experiments, reproducible evaluation and deployment decisions.

### Q1877. How does Zero-to-one post-training research program work in practice?

**Mechanism.** Start with a baseline and failure taxonomy; rank hypotheses by impact, uncertainty and cost, then iterate through controlled experiments.

Choose a representative use case and establish an independent benchmark, operational constraints and release gates. Compare an incumbent or base model with a retrieval baseline; inspect failures before choosing SFT, preference optimization or RL. Track dataset lineage, model revision, hyperparameters, evaluation settings and compute. Change one hypothesis at a time where feasible, and compare target gains against general and safety regressions.

### Q1878. You join HCLTech and have no existing post-training infrastructure. What are your first deliverables?

**Scenario / numerical.** Establish a reproducible baseline, evaluation harness, versioned datasets, training recipe, resource budget and a short prioritized experiment backlog.

For an enterprise assistant, the first deliverable could be a de-identified held-out set with expert-verified answers, retrieval citations, correctness and abstention labels. Next measure a licensed baseline with and without retrieval; estimate latency and accelerator memory under the expected workload. Use those errors to select a small LoRA SFT experiment, then consider preference or RL data only when a clear gap and reliable feedback justify them. Report confidence intervals, limitations and the next decision.

### Q1879. Why is running RL immediately a poor first experiment?

**Debugging / analysis.** Without identifying failure modes or verifying baseline and reward quality, RL results are hard to interpret and expensive to debug.

### Q1880. How would you communicate a 90-day research plan?

**Advanced design.** Specify initial capabilities and gates, baseline milestones, SFT/PEFT ablations, preference/RL experiments where justified, distillation and deployment qualification.

## 02. Base model selection for adaptation

### Q1881. What is Base model selection for adaptation, and why does it matter?

**Fundamental.** Model selection compares architecture, tokenizer, license, baseline capabilities, context, compute requirements and serving constraints.

### Q1882. How does Base model selection for adaptation work in practice?

**Mechanism.** Benchmark candidates on target tasks before training and record compatibility with adapters, distributed runtimes and available hardware.

### Q1883. A 7B base model beats a 13B model in your domain despite lower general benchmarks. Which would you choose?

**Scenario / numerical.** Prefer measured target utility and cost; run matched adaptation experiments if uncertainty justifies them rather than assuming larger always wins.

### Q1884. Why is instruction-tuned versus base checkpoint selection consequential?

**Debugging / analysis.** Existing alignment and chat format affect data needs, initial capabilities and which behaviors are preserved or changed.

### Q1885. How would you score candidate models?

**Advanced design.** Build a utility matrix with target quality, license, privacy, memory, latency, training cost and robustness; resolve hard constraints before ranking.

## 03. SFT versus preference optimization decision

### Q1886. What is SFT versus preference optimization decision, and why does it matter?

**Fundamental.** SFT teaches desired outputs from demonstrations; preference optimization reshapes relative response likelihoods using comparative signals.

### Q1887. How does SFT versus preference optimization decision work in practice?

**Mechanism.** Select the intervention based on failure type and supervision: missing task behavior favors demonstrations, nuanced preferences favor ranked comparisons.

### Q1888. A model understands tasks but produces verbose and mildly unhelpful answers. What would you try?

**Scenario / numerical.** First clarify prompts and evals; curated concise SFT or preference pairs can target verbosity, chosen using matched experiments.

### Q1889. Why might DPO fail when the model has never learned the output format?

**Debugging / analysis.** Preferences alone may not supply enough positive examples or exploration support; foundational SFT can establish the desired behavior.

### Q1890. How do you decide if an RL phase is justified?

**Advanced design.** Compare SFT and offline preference baselines, establish reliable rewards and measurable potential improvement, estimate rollout/training cost.

## 04. Domain model using private documents

### Q1891. What is Domain model using private documents, and why does it matter?

**Fundamental.** Domain adaptation combines authorized data, retrieval or supervised instruction tuning to improve task behavior while protecting sensitive information.

### Q1892. How does Domain model using private documents work in practice?

**Mechanism.** Separate trainable stable skills from private changing records, restrict access, deduplicate and scrub data, and evaluate on held-out document families.

### Q1893. A client asks to train on all confidential employee files. What is your architecture?

**Scenario / numerical.** Clarify permissions and data purpose, minimize sensitive content; choose access-controlled retrieval for private records and authorized training samples for skills.

### Q1894. Why can a model trained on private documents leak examples?

**Debugging / analysis.** Memorization and extraction risks remain; access controls, dataset review and privacy-oriented tests are needed.

### Q1895. How do you evaluate a private-domain assistant without exposing data?

**Advanced design.** Use approved redacted fixtures, controlled evaluator access and aggregated cohort metrics; do not export raw confidential prompts.

## 05. Minimal reproducible training experiment

### Q1896. What is Minimal reproducible training experiment, and why does it matter?

**Fundamental.** A minimal reproducible experiment isolates one suspected cause in a small, deterministic configuration.

### Q1897. How does Minimal reproducible training experiment work in practice?

**Mechanism.** Reduce model, data and steps while keeping the failing path; log parameter groups, token masks, gradients, configs and seeds.

### Q1898. Validation loss suddenly jumps at step 5000. What do you reproduce first?

**Scenario / numerical.** Inspect the last good checkpoint and batch transition, replay relevant batches and LR/state, compare deterministic short runs before broad changes.

### Q1899. Why is changing optimizer, data and rank simultaneously unhelpful?

**Debugging / analysis.** The intervention is confounded; a successful run cannot attribute its improvement to a specific cause.

### Q1900. How do you package reproducibility?

**Advanced design.** Save code/data versions, exact config, seeds, checkpoint, environment manifest, sample batch and command with expected behavior.

## 06. Zero gradient after adapter injection

### Q1901. What is Zero gradient after adapter injection, and why does it matter?

**Fundamental.** Adapters need trainable paths connected to loss; frozen base alone should not prevent adapter gradients.

### Q1902. How does Zero gradient after adapter injection work in practice?

**Mechanism.** Inspect requires_grad, optimizer membership, module target matches, computational graph and mask; verify gradients after backward.

### Q1903. All LoRA gradients are None. What do you inspect?

**Scenario / numerical.** Ensure adapters are active, not excluded by no_grad or detach, target layers matched, logits connect to nonignored labels and optimizer has intended tensors.

### Q1904. One LoRA factor has zero gradient on first step. Is it always a bug?

**Debugging / analysis.** No; zero initialization of one factor can yield zero gradient for the other initially, while the initialized-zero factor receives an update.

### Q1905. How do you automate a PEFT smoke test?

**Advanced design.** Run one batch, assert finite nonzero aggregate trainable gradient and parameter delta, frozen weights unchanged, then reload adapter and compare logits.

## 07. Training loss drops but instruction quality drops

### Q1906. What is Training loss drops but instruction quality drops, and why does it matter?

**Fundamental.** Token likelihood and helpful response behavior are related but not interchangeable; train loss can improve through memorization or wrong objective regions.

### Q1907. How does Training loss drops but instruction quality drops work in practice?

**Mechanism.** Inspect completion masks, data distributions, held-out tasks, learning rates, prompts and generation settings; compare base to checkpoints.

### Q1908. Loss improves from 2.2 to 0.8 but task accuracy drops. What is your first hypothesis?

**Scenario / numerical.** Training set or objective mismatch, leakage, overfitting or forgetting; inspect labels and evaluate on the same prompts/decoding across checkpoints.

### Q1909. Why can teacher-forced evaluation disagree with free generation?

**Debugging / analysis.** It conditions on ground-truth prefixes instead of generated mistakes; exposure and decoding behavior differ.

### Q1910. How would you restore general capability?

**Advanced design.** Choose an earlier checkpoint, mix broader representative data, reduce LR/steps and regression-test core skills before promotion.

## 08. Reward rises while independent quality falls

### Q1911. What is Reward rises while independent quality falls, and why does it matter?

**Fundamental.** Reward overoptimization occurs when optimizing an imperfect proxy leads to worse true task utility.

### Q1912. How does Reward rises while independent quality falls work in practice?

**Mechanism.** Monitor independent outcomes, reward distributions, KL, length and failure categories rather than just training reward.

### Q1913. Reward increases 30% but human win rate drops. What do you do?

**Scenario / numerical.** Stop promotion, audit high-reward bad outputs, identify reward shortcuts, revise reward or constrain optimization and rerun held-out evaluation.

### Q1914. Why is simply increasing reward-model size not a complete solution?

**Debugging / analysis.** A larger model can still learn biased preferences or miss adversarial behaviors; coverage and objective validity matter.

### Q1915. How would you prevent a repeat?

**Advanced design.** Use independent verification, conservative policy updates, disagreement audits, red-team reward examples and predefined early-stop gates.

## 09. Reward sparsity in reasoning experiments

### Q1916. What is Reward sparsity in reasoning experiments, and why does it matter?

**Fundamental.** Sparse rewards provide feedback only after rare success or at episode end; this can make exploration and credit assignment difficult.

### Q1917. How does Reward sparsity in reasoning experiments work in practice?

**Mechanism.** Seed with capable SFT, sample diverse attempts, use robust partial signals when justified, and evaluate final outcome separately.

### Q1918. All sampled reasoning solutions get zero correctness. Which step should precede RL?

**Scenario / numerical.** Check verifier and task feasibility, improve initialization with valid demonstrations or adjust task curriculum, then measure nonzero reward groups.

### Q1919. Why can adding partial handcrafted rules backfire?

**Debugging / analysis.** The policy may exploit proxies instead of solving tasks; each shaping term requires validation and ablation.

### Q1920. How do you design an RL reasoning curriculum?

**Advanced design.** Choose solvable difficulty ranges, advance by verified success, preserve diversity and evaluate held-out hard tasks under fixed token budgets.

## 10. Preference disagreement in human annotation

### Q1921. What is Preference disagreement in human annotation, and why does it matter?

**Fundamental.** Annotators may disagree due to ambiguity, cultural differences, factual uncertainty or instruction underspecification.

### Q1922. How does Preference disagreement in human annotation work in practice?

**Mechanism.** Use explicit rubrics, adjudication, multiple raters and disagreement tracking; allow ties or separate criteria when supported by objective.

### Q1923. Two experts prefer opposite answers. Should you force a single label?

**Scenario / numerical.** Inspect rubric and ambiguity; use adjudication, record tie or criterion-specific labels rather than inventing certainty.

### Q1924. Why can majority vote hide important minority needs?

**Debugging / analysis.** The majority may favor one style or locale; slice by genuine user requirements and target populations.

### Q1925. How do you design preference data quality gates?

**Advanced design.** Track agreement, rationale validity, label consistency, coverage and annotator drift; review high-impact disagreements.

## 11. Distilling reasoning under output constraints

### Q1926. What is Distilling reasoning under output constraints, and why does it matter?

**Fundamental.** Reasoning distillation trains a smaller student using verified teacher solutions, outcomes or distributions, subject to deployment token budgets.

### Q1927. How does Distilling reasoning under output constraints work in practice?

**Mechanism.** Filter incorrect or unsupported teacher outputs, vary difficulty, evaluate answer quality and length rather than copying verbosity.

### Q1928. A teacher generates 2k tokens for each proof but edge budget is 256 tokens. How do you adapt?

**Scenario / numerical.** Generate verified concise solutions or separate reasoning-support training from short user outputs, then compare correctness at matched budgets.

### Q1929. Why can simply truncating teacher solutions be harmful?

**Debugging / analysis.** It may omit crucial inference or final answers, producing inconsistent supervision.

### Q1930. How do you compare distillation recipes?

**Advanced design.** Use equal student architecture and data budget, ablate raw versus verified versus concise targets and measure held-out success per generated token.

## 12. Online feedback under distribution shift

### Q1931. What is Online feedback under distribution shift, and why does it matter?

**Fundamental.** Production feedback can reveal new failure distributions but is often biased toward users who report problems or use specific tasks.

### Q1932. How does Online feedback under distribution shift work in practice?

**Mechanism.** Sample ethically permitted traffic, stratify, adjudicate and compare against frozen evaluation; new feedback and old regression sets serve different purposes.

### Q1933. Only one user cohort reports many errors. Is the whole model broken?

**Scenario / numerical.** Not necessarily; evaluate prevalence, severity and that cohort's distribution while checking other cohorts independently.

### Q1934. Why can click-based feedback harm factual accuracy?

**Debugging / analysis.** Engaging or persuasive outputs may attract clicks without being correct; use validated outcome measures.

### Q1935. How would you build a feedback-to-training pipeline?

**Advanced design.** Use consent and retention controls, label failures, deduplicate and version examples, verify corrections, evaluate before deployment.

## 13. Ablation design with unequal compute

### Q1936. What is Ablation design with unequal compute, and why does it matter?

**Fundamental.** An ablation isolates a treatment while holding meaningful confounders fixed; compute and token budgets can differ across algorithms.

### Q1937. How does Ablation design with unequal compute work in practice?

**Mechanism.** Compare both matched training-token/compute conditions and best performance at realistic budgets, explicitly naming the estimand.

### Q1938. One method trains twice as long and beats baseline by 1%. Can you attribute the gain to the algorithm?

**Scenario / numerical.** Not without a matched-budget or learning-curve comparison; extra compute could explain the gain.

### Q1939. Why is using one random seed a weak claim?

**Debugging / analysis.** Run variance and data sampling can produce spurious differences; report variation or uncertainty for important comparisons.

### Q1940. How do you document a fair ablation?

**Advanced design.** State baseline, intervention, frozen settings, compute/token counts, seeds, eval protocol and paired differences with intervals.

## 14. Experiment tracking and lineage

### Q1941. What is Experiment tracking and lineage, and why does it matter?

**Fundamental.** Experiment lineage links a model artifact to exact parent weights, code, datasets, hyperparameters, evaluation and environment.

### Q1942. How does Experiment tracking and lineage work in practice?

**Mechanism.** Store immutable identifiers, hashes, configs, checkpoints, metrics and logs in a registry; use stable run naming and provenance.

### Q1943. You cannot identify which dataset produced a winning checkpoint. Can you promote it?

**Scenario / numerical.** Not for a controlled production release; reconstruct and verify provenance or reproduce the run with documented inputs.

### Q1944. Why is saving only dashboard metrics inadequate?

**Debugging / analysis.** They cannot reconstruct data versions, exact training commands or checkpoint integrity.

### Q1945. How do you implement reproducible experiment comparison?

**Advanced design.** Use machine-readable manifests, version control, consistent metric definitions and immutable artifact references.

## 15. Statistical decision for small improvements

### Q1946. What is Statistical decision for small improvements, and why does it matter?

**Fundamental.** Small metric changes need uncertainty assessment and practical significance, particularly on shared held-out examples.

### Q1947. How does Statistical decision for small improvements work in practice?

**Mechanism.** Use paired tests or paired bootstrap where appropriate, inspect confidence intervals and distinguish a statistically detectable effect from valuable impact.

### Q1948. Model A solves 501 of 1000 and B solves 510. Is B proven better?

**Scenario / numerical.** No; inspect paired disagreements and uncertainty, task importance and predefined thresholds before claiming improvement.

### Q1949. Why would independent confidence intervals be inefficient for matched prompts?

**Debugging / analysis.** Paired analysis captures correlated outcomes on the same examples and can reduce variance.

### Q1950. How do you decide whether to run more experiments?

**Advanced design.** Estimate required effect and sample size, define stopping criteria and cost; avoid repeatedly peeking without accounting for selection.

## 16. Model capability regression gating

### Q1951. What is Model capability regression gating, and why does it matter?

**Fundamental.** A capability gate prevents release when target improvements degrade critical existing performance beyond acceptable bounds.

### Q1952. How does Model capability regression gating work in practice?

**Mechanism.** Define thresholds before training across primary tasks, general abilities, safety, robustness and serving constraints.

### Q1953. New model improves domain accuracy 5 points but doubles critical refusal errors. Ship?

**Scenario / numerical.** Not if it breaches the preagreed gate; mitigate or reject and report the tradeoff.

### Q1954. Why should aggregate averages not override critical safety slices?

**Debugging / analysis.** A rare severe failure may be masked by common low-risk examples, so critical cohorts need separate gates.

### Q1955. How do you define launch criteria?

**Advanced design.** Combine absolute floors, baseline-relative tolerances, statistical uncertainty, cost/SLO checks and human review for high-severity cases.

## 17. Research-to-serving handoff

### Q1956. What is Research-to-serving handoff, and why does it matter?

**Fundamental.** A deployment artifact includes compatible tokenizer, model config, adapter or merged weights, runtime requirements and eval results.

### Q1957. How does Research-to-serving handoff work in practice?

**Mechanism.** Package exact versions, test inference parity and validate licenses, resource budgets and rollback procedures before traffic exposure.

### Q1958. Offline checkpoint wins but production returns gibberish. What do you inspect?

**Scenario / numerical.** Tokenizer/chat template mismatch, wrong checkpoint or merge, special tokens, dtype/kernel mismatch and decoding configuration; compare first logits.

### Q1959. Why is merging adapters without parity tests risky?

**Debugging / analysis.** Scale, dtype and target-module differences can change outputs; verify against unmerged inference.

### Q1960. What goes into a release manifest?

**Advanced design.** Artifact hashes, model and tokenizer identity, adapter state, quantization, runtime/device constraints, known limitations, evaluation and rollback version.

## 18. Serving canary with quality monitoring

### Q1961. What is Serving canary with quality monitoring, and why does it matter?

**Fundamental.** A canary sends limited traffic to the candidate version while recording comparable quality, latency and failure metrics.

### Q1962. How does Serving canary with quality monitoring work in practice?

**Mechanism.** Route a controlled sample, apply redaction and stable cohorts, watch alerts and enable a rapid rollback on threshold violations.

### Q1963. Canary p95 TTFT doubles but task quality improves. What is your decision?

**Scenario / numerical.** Check whether SLO and cost gates are breached; isolate queue/kernel/cache causes, then hold or rollback if unacceptable.

### Q1964. Why can offline load tests miss a canary regression?

**Debugging / analysis.** Real arrival bursts, prompt cache reuse, tenant skew and client behavior differ from synthetic traces.

### Q1965. How would you structure rollout phases?

**Advanced design.** Start offline parity, shadow or safe replay, small canary, staged expansion and full promotion conditional on gates and rollback readiness.

## 19. Cost-performance design for enterprise LLMs

### Q1966. What is Cost-performance design for enterprise LLMs, and why does it matter?

**Fundamental.** Cost per successful task includes model compute, failures, retries, retrieval, network and human handoff, not merely token price.

### Q1967. How does Cost-performance design for enterprise LLMs work in practice?

**Mechanism.** Compare candidate systems under consistent quality/SLO constraints, account for prompt/output lengths and utilization.

### Q1968. Small model answers 80% correctly at $0.01, large 95% at $0.02. Which is cheaper per correct independent attempt?

**Scenario / numerical.** Small: $0.0125; large: about $0.0211. Risk, retries and minimum quality may change the decision.

### Q1969. Why can optimizing cost per token increase cost per task?

**Debugging / analysis.** Verbose output or repeated low-quality attempts increase total tokens and user time.

### Q1970. How do you design a two-tier model router?

**Advanced design.** Calibrate easy-task confidence, route uncertain tasks to stronger models, measure combined accuracy, fallback cost, latency and fairness.

## 20. Edge deployment NPU versus cloud GPU

### Q1971. What is Edge deployment NPU versus cloud GPU, and why does it matter?

**Fundamental.** Edge NPUs can reduce network and privacy exposure and deliver efficient supported operations; cloud accelerators offer capacity and larger-model flexibility.

### Q1972. How does Edge deployment NPU versus cloud GPU work in practice?

**Mechanism.** Measure target operator coverage, data movement, memory limits, quantized quality, thermal behavior and end-to-end latency.

### Q1973. An NPU kernel is 4× faster but graph falls back to CPU every layer. What matters?

**Scenario / numerical.** Measure transfer, synchronization and fallback overhead; isolated kernel speed may not yield an end-to-end gain.

### Q1974. Why can a mobile benchmark at cold start misrepresent sustained use?

**Debugging / analysis.** Thermal throttling, compilation and cache warming change steady performance; report both cold and sustained modes.

### Q1975. How would you pitch Intel NPU experience to this interview?

**Advanced design.** Explain transferable profiling, numerical validation, memory bandwidth and kernel support skills, and relate them to post-training deployment without claiming unperformed experiments.

## 21. End-to-end fact hallucination incident

### Q1976. What is End-to-end fact hallucination incident, and why does it matter?

**Fundamental.** A hallucination incident demands traceable diagnosis of model, retrieval, data, tool and validation behavior, followed by prevention and verification.

### Q1977. How does End-to-end fact hallucination incident work in practice?

**Mechanism.** Preserve privacy-safe request traces, exact model version and evidence; reproduce and classify unsupported claims before selecting a fix.

### Q1978. A deployed assistant invents a warranty condition from no retrieved evidence. What should you do?

**Scenario / numerical.** Mitigate with grounding/abstention, inspect retrieval and prompt assembly, add the failure to held-out eval and only tune if a persistent behavior gap remains.

### Q1979. Why might fine-tuning on one corrected answer not fix the incident class?

**Debugging / analysis.** The model may memorize that wording but still hallucinate under paraphrases or unseen policies.

### Q1980. How do you verify remediation?

**Advanced design.** Run representative paraphrases, missing-evidence and conflicting-evidence cases, regression tests and staged monitoring under versioned release.

## 22. Data contamination investigation

### Q1981. What is Data contamination investigation, and why does it matter?

**Fundamental.** Contamination arises when evaluation examples or near-equivalent solutions leak into training or tuning, inflating measured capability.

### Q1982. How does Data contamination investigation work in practice?

**Mechanism.** Track provenance, deduplicate near matches and split by semantic families or chronology when appropriate; preserve truly unseen tasks.

### Q1983. An evaluator finds 30% exact matches between train and benchmark. What do you report?

**Scenario / numerical.** Flag the original metric as contaminated; evaluate on verified clean subsets or fresh tasks, report filtering method and revised scores.

### Q1984. Why can hashing raw strings miss contamination?

**Debugging / analysis.** Paraphrases, formatting changes, translated variants and derived solutions can share the same underlying task.

### Q1985. How would you audit a synthetic-data pipeline?

**Advanced design.** Check source permissions, teacher prompt sources, near-duplicate task structures and benchmark-derived examples; keep evaluation inaccessible to generation.

## 23. Multi-objective model selection under constraints

### Q1986. What is Multi-objective model selection under constraints, and why does it matter?

**Fundamental.** Model selection may involve conflicting quality, safety, latency, cost and resource objectives; no single model dominates all criteria.

### Q1987. How does Multi-objective model selection under constraints work in practice?

**Mechanism.** Filter hard constraints first and identify nondominated candidates; apply agreed utility or choose per workload.

### Q1988. Model X is most accurate but violates GPU budget, Y meets budget and quality. Which should advance?

**Scenario / numerical.** Y is feasible under fixed hard constraints; X may remain a research candidate if compression or new resources can close the gap.

### Q1989. Why is averaging all metrics into one score risky?

**Debugging / analysis.** Unit scales and weights can mask severe failures or hard constraints; report each dimension.

### Q1990. How do you present Pareto tradeoffs to leadership?

**Advanced design.** Show measured candidate points, thresholds and uncertainty, explain each tradeoff and recommend based on deployment goals.

## 24. Research claim about a new algorithm

### Q1991. What is Research claim about a new algorithm, and why does it matter?

**Fundamental.** A credible algorithm claim requires a clear hypothesis, relevant baselines, controlled experiments, failure cases and reproducibility.

### Q1992. How does Research claim about a new algorithm work in practice?

**Mechanism.** Define the novelty and expected mechanism; compare against strong alternatives with fixed data, compute and evaluation, then test sensitivity.

### Q1993. Your new preference loss wins on one dataset. Can you claim state of the art?

**Scenario / numerical.** Not from a single dataset without relevant baselines and clear scope; report the specific result and further tests needed.

### Q1994. Why can improvement vanish under another model family?

**Debugging / analysis.** Architecture, tokenization, starting capability and preference distribution may interact with the method.

### Q1995. How would you prepare a paper-quality result?

**Advanced design.** Document objective derivation, implementation, data provenance, ablations, uncertainty, compute, limitations and artifacts for replication.

## 25. Final HCLTech interview architecture case

### Q1996. What is Final HCLTech interview architecture case, and why does it matter?

**Fundamental.** An end-to-end answer connects baseline selection, data, SFT, preference/RL, distillation, evaluation, inference optimization and operational safeguards.

### Q1997. How does Final HCLTech interview architecture case work in practice?

**Mechanism.** Treat each stage as optional based on evidence; design metrics and deployment constraints first, then train and validate progressively.

### Q1998. Design a domain assistant with 7B target, 24 GB inference budget and strict factual accuracy. What is your approach?

**Scenario / numerical.** Benchmark licensed base models, use authorized RAG for changing facts, SFT behavior with verified examples, test preference/RL only if needed, measure quantization/KV capacity and gate grounded quality.

### Q1999. How do you respond when asked for a technology you have never implemented?

**Debugging / analysis.** State what you know accurately, describe the objective, expected failure modes and a concrete validation experiment, and distinguish study from firsthand experience.

### Q2000. How would you summarize your value to a new research team?

**Advanced design.** Connect Intel NPU and backend engineering experience to numerical correctness, reproducible training, debugging, benchmarking and cost-aware serving; propose measurable hypotheses rather than unsupported performance claims.

## Capstone: design a zero-to-one post-training program

**Interview brief.** Build an enterprise domain assistant constrained to 24 GB device memory, with a strong factual accuracy requirement. These are hypothetical constraints, not an actual HCLTech mandate.

1. Specify target tasks, permitted data, quality floors, latency SLOs and failure categories before choosing the base model.
2. Benchmark licensed candidate weights with exact tokenizers and prompts; define baseline resource and quality profiles.
3. Use RAG or approved tools for volatile facts, verified SFT for stable behavior, LoRA when full training is not required. Establish one-batch gradient parity and generalization.
4. When comparative judgments matter, try DPO; use RL/RLVR only where valid rewards and exploration justify the complexity. Compare against compute-matched baselines.
5. Distill into a smaller student if needed, then qualify quantization and KV cache capacity. Validate inference parity and performance on the actual target.
6. Release only after independent eval, contamination checks, robustness and latency gates. Canary, monitor and retain rollback.

```mermaid
flowchart TD
 A["User need and constraints"] --> B["Baseline and error taxonomy"]
 B --> C["Data and SFT"]
 C --> D{"Preference or verified RL needed?"}
 D -->|"Yes"| E["Controlled preference or RL run"]
 D -->|"No"| F["Candidate evaluation"]
 E --> F
 F --> G["Distill or compress if needed"]
 G --> H["Serving benchmark"]
 H --> I{"All release gates met?"}
 I -->|"Yes"| J["Canary and monitor"]
 I -->|"No"| B
```

**Numerical budget.** 7B weights at 4 bits use a theoretical 3.5 GB decimal before scales and unquantized layers. KV for a hypothetical 32-layer, 8-KV-head, 128-dimensional BF16 model is 128 KiB/token. Reserve actual weight allocation, workspace, buffers and headroom; derive concurrency from the remaining cache budget and workload distribution.

```python
def cost_per_correct(cost,accuracy):
    if not 0<accuracy<=1:
        raise ValueError("accuracy must be positive")
    return cost/accuracy
assert cost_per_correct(.01,.8) < cost_per_correct(.02,.95)
candidate={"accuracy":.91,"safety":.995,"ttft_p95_ms":430}
gates={"accuracy":.90,"safety":.99,"ttft_p95_ms":500}
assert (candidate["accuracy"]>=gates["accuracy"]
        and candidate["safety"]>=gates["safety"]
        and candidate["ttft_p95_ms"]<=gates["ttft_p95_ms"])
```

**How to answer like a research engineer:** clarify constraints; give the objective and equations; describe data, implementation and likely failure modes; propose a decisive experiment; quantify memory, latency and quality; discuss uncertainty, safety and rollback. Connect your concrete Intel NPU/backend work to the relevant measurement or debugging discipline, while clearly distinguishing conceptual familiarity from what you have actually implemented.

