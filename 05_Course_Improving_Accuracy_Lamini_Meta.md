# Course 1 — Improving Accuracy of LLM Applications (Lamini + Meta)
## Interview-focused independent master notes

**Purpose:** improve reliability through measurement, error analysis, prompt engineering, reflection, fine-tuning and memory tuning. The public course describes an SQL agent and uses evaluation, prompt/reflection techniques and LoRA/memory tuning. These notes extend the concepts for engineering interviews; they are not a transcript or official course notebook.

## 1. How to diagnose a weak LLM application
Never start with indiscriminate fine-tuning. Define the task, desired output, rubric, baseline and failure taxonomy.

```mermaid
flowchart TD
 A["Baseline on held-out examples"] --> B["Classify failures"]
 B --> C{"What fails?"}
 C -->|"Unknown or changing facts"| D["Retrieval or tools"]
 C -->|"Output format or instruction"| E["Prompt or SFT"]
 C -->|"Preference or style"| F["DPO"]
 C -->|"Verifiable reasoning"| G["SFT or RLVR"]
 C -->|"Stable specialized facts"| H["Memory tuning or domain adaptation"]
 D --> I["Evaluate"]
 E --> I
 F --> I
 G --> I
 H --> I
 I --> B
```

| Failure | Evidence | Intervention |
|---|---|---|
| Retrieval miss | Gold evidence absent from retrieved context | Chunking, hybrid search, reranking, query rewriting |
| Grounding failure | Correct context present but unsupported output | Better instructions, citations, constrained task examples |
| Tool selection | Wrong function or invalid arguments | Tool schema, tool-use SFT, executable reward |
| Reasoning | Correct facts but wrong conclusion | Verified worked examples or RLVR |
| Formatting | JSON invalid or wrong task schema | Constrained decoding, SFT, schema checks |
| Knowledge | Repeated stable factual error across phrasings | Retrieval, selective memory training, continued pretraining |
| Preference | Correct but undesirable style/behavior | DPO or reward-based alignment |
| Capacity | Persistent failures even with ideal context | Stronger model or teacher distillation |

## 2. Accuracy, hallucination and calibration
Hallucination = unsupported/fabricated information relative to task evidence or facts. It may be intrinsic (contradicts source) or extrinsic (introduces unsupported facts). An unsupported claim is not automatically false; verify with evidence.

- **Exact match:** exact normalized output agreement; too strict for equivalent answers.
- **Execution accuracy:** outputs produce equivalent correct execution results.
- **Claim-level factual precision:** supported claims / checkable claims.
- **Faithfulness:** answers supported by source context (source itself may be wrong).
- **Coverage/recall:** supported required facts / required facts.
- **Abstention:** evaluate correctness among answered queries and coverage overall.
- **Calibration:** predicted confidence versus observed correctness; model's verbal confidence alone is unreliable.

For 100 queries with 85 correct, accuracy is 85%. If 80 are answered with 72 correct, selective accuracy is 90% and coverage 80%. Report both; otherwise abstaining on all hard cases may appear excellent.

For confidence $p_i$ and binary correctness $y_i$, the Brier score is $\frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)^2$. Expected calibration error weights the absolute gap between observed accuracy and mean confidence in each bin. Calibrate on independent labeled answers because token likelihood and answer correctness measure different events.

## 3. Prompt engineering and in-context learning
System instruction specifies role and rules, user input specifies task, retrieved material is data. Use clear format, counterexamples, few-shot patterns and explicit constraints. Separate trusted instructions from untrusted retrieved text; validate tool inputs. In-context learning changes activations, not weights.

**Example prompt:** You are a SQL translator. Given the schema and question, return exactly one read-only query with required columns. If schema lacks necessary data, return an explicit unsupported result. Do not invent columns.

A few demonstrations should cover ambiguous joins, date filters, grouping, nullable fields and cases where the requested result is impossible.

### Self-reflection and verification
Generate candidate → programmatically validate → feed structured error feedback → revise → revalidate. Self-critique with same LLM can repeat its mistakes; prefer executable checks or independent evidence. Limit iterations and report failure rather than looping indefinitely. Best-of-N samples can improve quality with a reliable verifier, at higher latency.

```mermaid
flowchart LR
 A["Question + schema"] --> B["Generate candidate"]
 B --> C["Parser and verifier"]
 C -->|"Pass"| D["Return"]
 C -->|"Fail"| E["Structured feedback"]
 E --> B
 C -->|"Budget exhausted"| F["Abstain"]
```

## 4. Text-to-SQL system design
Inputs: question, table schema, relationships, column semantics, permissible query templates, examples and optional sanitized metadata. Output: a syntactically and semantically valid read-only query.

1. Retrieve relevant schema (including foreign keys) and business definitions.
2. Generate SQL with the target dialect and explicit assumptions.
3. Parse AST; reject multiple statements and unsafe write operations.
4. Execute only in isolated, read-only environment with time/resource limits and least privilege.
5. Compare result to ground truth on varied database snapshots.
6. Analyze failures by schema linking, joins, aggregations, filters, grouping and null semantics.
7. Convert validated corrections into training examples.
8. Version benchmark, dataset, prompt, model, tokenizer and SQL engine.

**Example schema:** orders(order_id,customer_id,amount,status); customers(customer_id,region). Question: total completed order amount by region.

```sql
SELECT c.region, SUM(o.amount) AS total_amount
FROM orders AS o
JOIN customers AS c ON o.customer_id=c.customer_id
WHERE o.status='completed'
GROUP BY c.region;
```

Why execution accuracy rather than string equality? Different SQL formulations may return equivalent results. However, accidentally equivalent answers on one database snapshot can be wrong on another. Test adversarial data, duplicates, NULLs, numeric precision and ordering semantics.

| Metric | Use |
|---|---|
| Valid SQL rate | parser success |
| Execution success | runs without error |
| Execution accuracy | correct results (multiset/order as task requires) |
| Schema hallucination | nonexistent or forbidden columns/tables |
| Query efficiency | resource consumption and latency |
| Abstention | unsupported question handling |

## 5. Synthetic data and correction loop
Collect failed queries and expert corrections; generate variants from verified schemas and known answers. Filter duplicates, low-quality questions, wrong results and ambiguous requests. Do not treat teacher answers as facts without validation. Include difficult negatives and paraphrases without leaking test examples.

Use training schema names distinct from held-out schemas to measure generalization. Random example splits can leak near-duplicates; split by source, entity, schema or template where appropriate.

```mermaid
flowchart TD
 A["Split source documents and schemas"] --> S["Training seed examples"]
 S --> B["Synthetic questions from training sources"]
 B --> C["Teacher answers"]
 C --> D["Execution or expert verification"]
 D --> E["Deduplication and leakage checks"]
 E --> F["SFT"]
 F --> G["Validation evaluation"]
 G -->|"Error analysis on validation only"| S
 F --> H["Untouched final test"]
```

## 6. Retrieval versus parametric memory

| RAG | SFT | Continued pre-training | Memory tuning / knowledge editing |
|---|---|---|---|
| Lookup external facts at runtime | Learn task patterns from demos | Adapt language/domain distribution | Target specific durable facts/associations |
| Easy updates and provenance | Learned behavior, not reliable facts DB | High training tokens | Parameter adaptation specialized to knowledge |
| Retrieval/grounding errors | Forgetting, overfit | Compute/data and drift | Conflicts, generalization and forgetting |

Use RAG when facts change or provenance matters; use SFT for behavior/format; use selected memory mechanisms when repeated stable knowledge errors justify it. They can complement each other.

**Memory tuning:** selectively encode associations in trainable parameter structures instead of relying solely on external retrieval. The Lamini course discusses memory tuning with parameter-efficient approaches including Mixture of Memory Experts (MoME). Treat MoME as a specialized product/research approach, distinct from ordinary sparse MoE capacity scaling. Do not assume one universal router, architecture or guarantee of perfect recall. Test direct factual recall, paraphrases, multi-hop reasoning, unrelated knowledge interference and conflicts.

### LoRA for accuracy
Frozen W with trainable low-rank update $W'=W+(\alpha/r)BA$. Train on vetted corrections; compare prompts-only, reflection, retrieval, SFT/LoRA and combined systems. Remember that lower training loss may not improve factuality. Detailed math in Course 3.

## 7. Practical evaluation example
Suppose baseline 62/100, prompt+schema 70/100, verifier/reflection 81/100, LoRA 86/100. These are fictional teaching values. Use paired bootstrap or McNemar analysis on same examples, confidence intervals, latency and error taxonomy. A 5-point improvement may be noisy; assess sample sizes. No real measured results claimed.

## 8. Interview Q&A
**Why does an LLM hallucinate?** Next-token optimization rewards plausible continuations, not truth. Missing information, conflicting training evidence, inadequate grounding and decoding uncertainty contribute. Use evidence and task evaluation.

**Can SFT eliminate all hallucinations?** No. It tunes behavior and knowledge associations but cannot guarantee reliable facts or complete coverage. Use retrieval/verifiers, abstention and regression tests.

**How would you distinguish missing retrieval from poor synthesis?** Run oracle retrieval: supply gold evidence. If accuracy recovers, retrieval dominates; if not, generation/reasoning is weak. Evaluate retrieval recall and evidence-grounded accuracy separately.

**What is self-reflection's weakness?** A model can confidently reaffirm errors. Independent executable checks are stronger; constrain iterations and monitor latency.

**Why does high confidence not guarantee correctness?** Likelihood of tokens is not calibrated probability of factual correctness. Validate calibration on labeled answers and report risk-coverage.

**Is memory tuning identical to RAG?** No. RAG injects external evidence at inference, whereas memory tuning modifies parameters/learned associations. Compare update latency, provenance, generalization and interference.

**When should you use prompt improvements instead of SFT?** When errors stem from underspecified instructions, formatting or missing context, try cheap reversible prompt changes before expensive training.

**How do you generate trustworthy synthetic SQL data?** Generate from schemas, validate by execution and expert constraints, verify result on varied data, dedup and hold out schemas.

**How do you detect data leakage?** Hash/near-duplicate checks; split by source and schema; prevent evaluation prompts/answers entering synthetic data or prompt tuning.

**How do you debug SQL execution succeeds but answers wrong?** Examine semantic joins, many-to-many duplication, date range, filtering/NULLs, aggregation level and data types. Test multiple database snapshots.

**How to prevent prompt injection in a SQL assistant?** Separate instructions/data, restrict query grammar and database permissions, validate structured outputs, enforce resource limits. Never rely solely on a safety prompt.

**How to justify model promotion?** Predefined accuracy and regression thresholds, independent evaluation, confidence intervals, p95 latency/cost limits, human review and rollback.

## 9. Detailed interview questions and worked cases

### How would you identify whether retrieval or the language model is responsible for a wrong answer?

Start with the exact failed query and record the retrieved passages, their ranks, the generated answer and the reference evidence. Measure retrieval recall: did the evidence needed to answer appear in the top-k retrieved passages? Then perform an **oracle-context** experiment by replacing the retrieved passages with the correct evidence while holding the rest of the prompt and decoding fixed. A large improvement suggests retrieval is a major constraint. If the answer still fails, inspect whether the supplied evidence is understandable, whether the prompt asks the right question, and whether reasoning or answer formatting fails. Oracle context is a diagnostic, not proof: supplying shorter or cleaner context can change more than retrieval quality.

**Example:** on the same 100 questions, suppose the actual retrieval pipeline gets 60 correct and gold evidence yields 85. These are illustrative paired outcomes. Improve chunking, query rewriting or reranking, then rerun the same evaluation and measure latency. Do not claim a 25-point production gain solely from the oracle result.

### What is the difference between factuality, faithfulness and calibration?

Factuality asks whether a claim is true against an appropriate source of truth. Faithfulness asks whether it is supported by the supplied context: a faithful answer can repeat a false retrieved document. Calibration asks whether estimated confidence matches observed correctness over many predictions; it is a property of a set of predictions, not a proof that one answer is correct. A system can be confident, well formatted and faithful to a document while still being factually wrong.

Suppose 80 of 100 queries are answered and 72 of those are correct. Coverage is 80%, and selective accuracy is 72/80 = 90%. The system must also report what happened to the remaining 20 queries: abstention is useful only when its coverage–risk tradeoff meets the application's needs.

### How would you generate and validate synthetic Text-to-SQL examples?

Split source schemas or database families into training, validation and final test **before** generating examples. For training schemas, generate natural-language questions with candidate SQL, then check identifiers, read-only policy and execution against the intended SQL dialect. Have an expert or a reliable independent oracle verify that the question and result have the intended meaning. Test multiple database fixtures containing duplicate rows, missing joins and NULLs; SQL that happens to return the same result on one snapshot can still be wrong. Deduplicate synthetic variants against held-out data, keep parent provenance and inspect accepted and rejected examples for filtering bias.

### How should you evaluate memory tuning versus RAG?

Evaluate exact recall and paraphrased questions for the same facts, then test conflicting and updated facts, nearby unrelated knowledge, multi-hop use, and questions whose answers are absent. A memory-adapted model may answer without retrieval latency, but updating or attributing facts can be difficult and parameter changes can interfere with other behavior. RAG provides an inspectable source and potentially faster content updates, but adds retrieval and grounding failure modes. Compare both under the same evidence freshness, latency, cost and test-set conditions; a hybrid can use retrieval for current facts and tuning for task behavior.

### SQL is syntactically valid and executes successfully. Why might it still be wrong?

Execution success only proves that the database accepted the query. A many-to-many join can duplicate amounts; a filter on the right table of a left join can unintentionally drop unmatched rows; an inclusive end date may include an extra day; and `COUNT(column)` excludes NULLs while `COUNT(*)` counts rows. Construct adversarial fixtures for each issue and compare result multisets, ordering and tolerance where the task requires them. Use read-only credentials, execution timeouts and resource limits even when generated SQL appears harmless.

## Source
[DeepLearning.AI public course announcement](https://community.deeplearning.ai/t/new-course-enroll-in-improving-accuracy-of-llm-applications/677842)
