# Recruiter-specific masterclass — Knowledge distillation, evaluation and production research

The recruiter explicitly mentioned depth in SFT, RLHF/DPO, distillation and model evaluation, plus ownership of the research direction. The first three course guides cover SFT/PEFT and alignment; this file prioritizes additional knowledge distillation, rigorous evaluation, systems design and expert interview scenarios.

## Part A — Knowledge distillation

### A1. Concept and variants
Distillation transfers useful behavior or representations from a teacher to a student, often smaller/cheaper. It is a training process, not simply weight quantization. Student may have different architecture/tokenizer. Teacher may be larger, an ensemble or stronger checkpoint.

```mermaid
flowchart TD
 X["Input and context"] --> T["Teacher frozen"]
 X --> S["Student trainable"]
 T --> A["Soft targets or verified responses"]
 S --> B["Student predictions"]
 A --> L["Distillation objective"]
 B --> L
 L -->|"gradient"| S
```

| Type | Supervision | Constraint |
|---|---|---|
| Logit/response-based | Teacher conditional distribution | Compatible vocabulary/events needed |
| Sequence-level / black-box | Teacher generated text | No teacher internals required |
| Feature-based | Hidden representations/attention | Align widths/layers/token positions |
| Relation-based | Similarity and representation relationships | Compatible comparison space |
| Reasoning distillation | Verified worked solutions | Filter inaccurate/overlong traces |
| Self-distillation | Prior/better checkpoint or same model family | Teacher quality and consistency |
| On-policy KD | Teacher scores student-generated prefixes | Teacher compute and cross-tokenizer support |

A student can exceed teacher on target tasks with specialized ground truth, different data or stronger training, but this must be measured.

### A2. Dark knowledge, softmax and temperature
Teacher logits z_T encode relative plausibility across tokens. Temperature T softens:

$$
p_i^{(T)}=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.
$$

For example teacher z=[5,3,1,0]:

| Temperature | Approximate token probabilities |
|---|---|
| 1 | .8618, .1166, .0158, .0058 |
| 2 | .6308, .2321, .0854, .0518 |
| 10 | .3230, .2645, .2165, .1959 |

Higher T exposes alternatives (dark knowledge); too high makes distribution nearly uniform. Student and teacher use same chosen T during logit matching. Generation temperature at inference is a separate decision.

### A3. Distillation loss and T²

$$
L=(1-\alpha)L_{CE}(y,p_S)+\alpha T^2 \operatorname{KL}(p_T^{(T)}\Vert p_S^{(T)}).
$$

The cross-entropy uses hard targets at ordinary temperature. For student logit $z_{S,i}$, the unscaled soft KL gradient is $(p_{S,i}^{(T)}-p_{T,i}^{(T)})/T$. At high temperature the softened probability difference can shrink approximately as $1/T$, giving a gradient of order $1/T^2$. The conventional multiplier $T^2$ compensates for that effect.

Example teacher distribution [0.7,0.2,0.1], student [0.5,.3,.2]:
The forward KL is $0.7\ln(1.4)+0.2\ln(2/3)+0.1\ln(0.5)\approx0.08512$ nats. The first token's hard-label cross-entropy is $-\ln(0.5)\approx0.6931$. At $T=1$ and $\alpha=0.6$, the combined loss is approximately $0.3283$.

```python
import torch
import torch.nn.functional as F

def kd_loss(student_logits,teacher_logits,labels,T=2.,alpha=.5):
    # aligned same vocab and input sequence; unshifted labels
    s=student_logits[:,:-1].float()
    t=teacher_logits[:,:-1].detach().float()
    y=labels[:,1:]
    mask=y!=-100
    if not mask.any(): raise ValueError("empty targets")
    hard=F.cross_entropy(s[mask],y[mask])
    soft=F.kl_div(F.log_softmax(s[mask]/T,dim=-1),
                  F.softmax(t[mask]/T,dim=-1),reduction="batchmean")
    return (1-alpha)*hard+alpha*T*T*soft
```
PyTorch's kl_div takes student log probabilities as input and teacher probabilities as target, giving $D_{\mathrm{KL}}(p_{\mathrm{teacher}}\Vert p_{\mathrm{student}})$. Keep the teacher frozen or detach its outputs. Check shifted labels, masks, dtype, device and reduction. Full vocabulary logits can be expensive. Chunking or approximate top-k distillation requires a deliberate choice about the discarded tail.

### A4. Forward vs reverse KL and exposure bias
Forward KL = E_{teacher}[log p_T−log p_S], encourages covering teacher modes under restricted approximations. Reverse KL = E_{student}[log p_S−log p_T], tends to avoid student mass in teacher-low regions, can be mode seeking. These are tendencies, not guarantees. On-policy student prefixes can reduce train/inference mismatch. Teacher needs probability support for student samples; RL-style estimators or specialized objectives may be required. See MiniLLM.

Different tokenizers: never compare equal index IDs unless vocabulary semantics align. Same text can have different boundaries; valid distribution matching requires common probability events, e.g. byte/span methods with appropriate marginalization. A simpler baseline is verified teacher-generated sequences retokenized by student and standard SFT.

### A5. Teacher logits unavailable?
With permission/licensing, query teacher for responses, generate diverse task examples, validate outcomes against trusted references or executable tests. Train student on text via SFT, optionally DPO pairs from teacher/experts or verifier. Treat teacher confidence and explanation as unverified. Respect data confidentiality, use rights and privacy. Do not assume proprietary model internals or extraction permission.

### A6. Design a 70B→7B domain distillation pipeline
1. Baseline teacher and candidate student vs independent test tasks, latency and cost.
2. Select licensed compatible checkpoints and tokenizer path.
3. Curate domain, instruction, reasoning and hard-negative prompts; remove leakage/duplicates.
4. Generate multiple teacher responses; validate by exact answers, executors, evidence and expert rubrics.
5. Train student with sequence SFT, optionally soft-logit KL if compatible; compare hard-only and combined.
6. Include general tasks to reduce forgetting and calibrate data mixture.
7. Align preferences if necessary; use verified online reward for reasoning exploration.
8. Evaluate teacher, base student and distilled student under identical tasks, seeds/settings.
9. Quantize student only after quality gate; benchmark deployment.
10. Measure quality retained by task, p95 latency, throughput, cost per accepted task, safety and OOD robustness.

```mermaid
flowchart TD
 A["70B teacher"] --> B["Generate or score"]
 C["Curated prompts"] --> B
 B --> D["Verify and filter"]
 D --> E["7B student SFT or KD"]
 E --> F["Capability and safety eval"]
 F --> G["Efficiency benchmark"]
 G --> H{"Quality-cost gate"}
 H -->|"Pass"| I["Promote"]
 H -->|"Fail"| D
```
Do not promise exact teacher parity or fixed speedup. Quality-cost trade-off depends on task and hardware.

### A7. Expert distillation interview Q&A
**Why soft targets vs one-hot?** Teacher distribution encodes relative plausibility and alternative predictions; regularizes student by conveying richer supervision.

**Why sequence distillation may be better baseline across tokenizers?** It transfers text behavior without invalid per-token probability matching, and works when logits unavailable.

**What is feature distillation?** Match teacher/student hidden states via mapping/projection and aligned positions; teacher and student widths/depth can differ. Use MSE/cosine/relational objective; avoid incompatible raw states.

**What if teacher hallucinates?** Verify and filter outputs using ground truth/retrieval/execution; audit teacher failure modes; mix high-quality human labels; evaluate student independently.

**Distillation vs SFT vs compression?** SFT learns demonstrations; distillation specifically transfers teacher signals (sequence KD is a form of SFT); quantization reduces precision, pruning removes structure. They complement.

**Why top-k teacher logits may be biased?** Missing tail probability alters target normalization; renormalizing selected tokens changes objective. Retain or estimate residual mass and report approximation.

**How reduce student exposure bias?** Score student-generated prefixes via teacher where possible, use on-policy distillation or verified corrective training; evaluate generated sequences.

**What if student capacity too low?** Narrow scope, stronger student architecture, better data/longer training, adaptive examples or model routing; cannot force exact matching beyond capacity.

**Can distillation transfer safety problems?** Yes. Filter data, test refusals and benign helpfulness, adversarial test and human review.

**Compare hard-label and soft-label training fairly.** Fixed student checkpoint, data prompts, token budget and evaluation; vary only objective with reasonable tuning; report quality/cost and uncertainty.

## Part B — Model evaluation and experimentation

### B1. Evaluation hierarchy

```mermaid
flowchart TD
 A["Capability goals"] --> B["Independent dataset and rubric"]
 B --> C["Baseline"]
 C --> D["Candidate training"]
 D --> E["Offline task scores"]
 E --> F["Error slices and red team"]
 F --> G["Latency, memory and cost"]
 G --> H{"Release criteria"}
 H -->|"Pass"| I["Canary"]
 H -->|"Fail"| J["Revise data/objective"]
 J --> D
 I --> K["Monitor and rollback"]
```

| Capability | Examples of benchmarks or methods |
|---|---|
| General knowledge | MMLU, MMLU-Pro |
| Math/reasoning | GSM8K, MATH/MATH-500, AIME, GPQA |
| Coding | HumanEval, MBPP, LiveCodeBench |
| Software engineering | SWE-bench with fixed environment |
| Instruction | IFEval, rubric-based task checks |
| Truthfulness | TruthfulQA, evidence/claim audit |
| Conversational | MT-Bench, Arena-Hard, human preferences |
| Retrieval | Recall@K, MRR, nDCG, answer evidence |
| Safety | Red-team, policy compliance and over-refusal |
| Long context | Needle retrieval, multi-hop with varied evidence placement |
| Efficiency | TTFT, TPOT, p95, throughput, memory, goodput |

Public benchmark versions, contamination and scoring protocols matter. Never claim leaderboard scores here; these are examples of evaluation categories.

### B2. Metrics/math and numericals
- Accuracy = correct/N; exact match compares normalized references, often too restrictive.
- Precision is $P=\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$, recall is $R=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, and their harmonic mean is $F_1=2PR/(P+R)$. With $80$ true positives, $20$ false positives and $10$ false negatives, these are $0.8$, $0.8889$ and $0.8421$.
- ROUGE overlaps n-grams/longest common subsequence; BLEU uses clipped precision and brevity penalty; BERTScore uses contextual similarities. Surface metrics do not establish correctness.
- Perplexity is $\operatorname{PPL}=\exp(\overline{\mathcal L}_{\mathrm{NLL}})$. Use a direct task metric for generated answers.
- Win rate = wins/(comparisons) or wins + .5 ties divided by total, state convention.
- pass@k unbiased estimator from n generated samples with c successes: $1-\binom{n-c}{k}/\binom{n}{k}$, k≤n. For n=10,c=3,k=2, 1−21/45=.53333. Report sampling budget and decoding settings.
- Mean reciprocal rank is $\operatorname{MRR}=N^{-1}\sum_i 1/r_i$, where $r_i$ is the first relevant rank and missing results contribute zero. Recall at $K$ measures the fraction of relevant items retrieved within the first $K$ results. nDCG uses discounted, graded relevance.
- Brier score=mean squared probability error; ECE weighted bin calibration gap.
- Reliability: track hallucination/unsupported claim rate, groundedness, refusal precision and task-level successful completion. Specify denominator and human rubric.

### B3. LLM-as-a-judge
Judge can grade open outputs or compare candidates using rubric, examples and structured scores. Biases: position/order, verbosity, style, model self-preference, prompt injection and instability. Mitigate blinded model identities, answer order swaps, length controls, calibrated human subset, multiple judges, verifiable scoring and disagreement review. Do not rely solely on judge for math/code when execution is possible.

Score each dimension separately (correctness, groundedness, completeness, format, safety). Require evidence and reference when feasible. Evaluate judge agreement and reliability by task; not universal ground truth.

### B4. Experimental design and statistical inference
- Establish baseline and hypotheses before tuning. Freeze final test; validation guides model selection.
- Deduplicate source/template/near-duplicates across splits; monitor benchmark contamination.
- Keep decoding parameters, prompt template, task parsing and compute/token budgets comparable.
- Compare same examples (paired estimates); report per-domain slices, errors, sample sizes.
- The approximate binomial standard error is $\sqrt{\widehat p(1-\widehat p)/n}$. At $\widehat p=0.8$ and $n=100$, it is $0.04$ and the approximate normal 95% interval is $[0.722,0.878]$. Use Wilson or bootstrap intervals as appropriate for the sample and comparison.
- Paired bootstrap resamples examples with replacement and recomputes score difference; report percentile confidence interval. Compare scalar reward versus verifiable quality.
- Multiple seeds/ablation controls account for training variance. Avoid cherry-picking best seed and test tuning.
- A Pareto frontier contains non-dominated candidates: no alternative both better in quality and lower cost under defined metrics.

### B5. Code: paired bootstrap (standard Python)
```python
import random
def paired_bootstrap(a,b,reps=2000,seed=42):
    if len(a)!=len(b) or not a: raise ValueError("paired nonempty data")
    rng=random.Random(seed); n=len(a)
    d=[y-x for x,y in zip(a,b)]
    sims=sorted(sum(d[rng.randrange(n)] for _ in range(n))/n
                for _ in range(reps))
    return sum(d)/n,sims[int(.025*reps)],sims[min(reps-1,int(.975*reps))]
```
Illustrates sample uncertainty conditional on paired examples; correlated groups may need clustered bootstrap, and training variance requires multiple runs.

## Part C — Research leadership interview scenarios
### C1. Build a domain LLM from zero using existing base checkpoint.
Define use cases and target metrics, license and hardware. Establish baseline. Build data provenance and evaluator first. Run PEFT-SFT early; choose DPO for preference pairs, RLVR for objective tasks, not all by default. Distill to production capacity. Run side-by-side ablations and regression gates. Serve on supported runtime, monitor errors and cost, with versioned model and rollback.

### C2. Your fine-tuned model improves domain accuracy but loses coding.
Disaggregate evaluation by domain, length and checkpoint. Audit train mix/duplication and LR; compare PEFT rank and full FT, mix verified coding/general examples, early stop or regularize. Deploy only if trade-off meets acceptance threshold; possibly use separate adapter/routing. Do not hide regression in aggregate.

### C3. DPO model wins judged preference but factual quality falls.
Check judge verbosity/position biases and preference labels. Re-score using verifiable facts and independent human rubric. Inspect length and chosen/rejected absolute scores, template, masks and β. Build factual hard negatives with matched length. Roll back and rerun controlled comparison.

### C4. GRPO reward rises but pass@1 drops.
Inspect verifier loopholes, format reward vs correctness and answer lengths, all-equal groups, KL/entropy and rollout version. Test unseen hidden cases; strengthen checks, tune reward scale and use evaluation not reward as release criterion. Verify training and inference sampling settings.

### C5. Train 7B with limited device memory.
Calculate base weights, trainable params, optimizer states, KV for RL generation and activation memory separately. Begin QLoRA and BF16 compute if supported, microbatch1/2, accumulation, checkpointing, max sequence controls. Use efficient attention and packing; profile. Shard/offload if needed. Validate that new tokens and adapter targets receive gradients.

### C6. Scale online RL training across nodes.
Separate rollouts, reward/verifier workers and learner, with versioned weights and prompt IDs. Track rollout lag, old log probabilities and masks, reward latency, data transfer and queueing. Use supported parallelism, async only if staleness controlled, save checkpoints and reproducible evaluations. Protect verifier sandbox and resources.

### C7. Design a release policy.
Specify independent mandatory metrics and confidence/uncertainty, critical failure tests, latency/cost budgets, compatibility/security review. Compare candidate to incumbent. Canary limited traffic, monitor real quality with consent and privacy, drift and operational SLOs, rollback automatically on severe degradation.

### C8. Discuss your Intel AI software background honestly.
A useful answer is: explain hardware-aware inference, profiling, memory bandwidth, accelerator/runtime constraints and production debugging you actually worked on. Connect these to post-training rollout efficiency and model deployment. Describe any SFT/RL/KD experiment only if you performed it; distinguish conceptual expertise from hands-on results.

### C9. Explain a teacher–student loss numerically.

For teacher distribution $q=[0.8,0.2]$ and student distribution $p=[0.5,0.5]$ at temperature 1, forward KL is $0.8\ln(0.8/0.5)+0.2\ln(0.2/0.5)\approx0.1927$ nats. Minimizing this loss encourages the student to match the teacher's distribution; the teacher can still be wrong. With temperature $T>1$, logits are divided by $T$ before softmax, and a common objective multiplies KL by $T^2$ to approximately compensate gradient scaling. Direct vocabulary-wise KL requires aligned events; for different tokenizers, verified sequence-level teacher answers are one practical alternative.

### C10. What makes a model comparison credible?

Use the same held-out examples, prompt template, decoding, tool access, scoring and model revisions for both candidates. Analyze paired outcomes and report uncertainty as well as error slices, cost and safety regressions. If multiple questions come from one document or customer, account for that dependence in sampling. Separate validation used for tuning from the final test and do not claim a measured improvement from illustrative numbers.

## Sources and recommended papers
[Hinton distillation](https://arxiv.org/abs/1503.02531) · [MiniLLM](https://arxiv.org/abs/2306.08543) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [HumanEval and pass@k](https://arxiv.org/abs/2107.03374) · [MMLU](https://arxiv.org/abs/2009.03300) · [IFEval](https://arxiv.org/abs/2311.07911) · [MT-Bench](https://arxiv.org/abs/2306.05685) · [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness)
