# Accuracy, memory tuning and hallucinations — Q1801–1875

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. Application accuracy error taxonomy

### Q1801. What is Application accuracy error taxonomy, and why does it matter?

**Fundamental.** Application accuracy should distinguish retrieval failures, unsupported claims, reasoning, instruction-following, formatting and domain knowledge errors.

### Q1802. How does Application accuracy error taxonomy work in practice?

**Mechanism.** Label failures using evidence and task criteria, quantify each class, and fix the highest-impact cause rather than tuning blindly.

Use a representative held-out set and annotate whether relevant evidence was retrieved, whether the answer used it correctly, whether the requested format was followed and whether abstention was appropriate. These labels can overlap. An oracle-context test supplies the correct evidence directly: if performance improves sharply, retrieval is a likely bottleneck; if it remains poor, investigate reasoning, formatting or evidence use. This is diagnostic evidence, not proof of a single cause.

### Q1803. A model returns the correct fact in invalid JSON. Is factual tuning needed?

**Scenario / numerical.** The primary problem is formatting; use schema enforcement or targeted format examples and measure semantic correctness separately.

For example, if the answer contains the right price but returns prose rather than required JSON, validate against the schema and test constrained decoding or examples of valid structure. Also check that a valid JSON field contains the right price: schema validity alone does not establish factual correctness. Compare solutions on both rates and latency.

### Q1804. Why is a single aggregate accuracy number insufficient?

**Debugging / analysis.** It hides error types, cohorts and tradeoffs; a targeted improvement may degrade another class.

Valid JSON can improve from 85% to 99% while supported claims fall from 92% to 86%. A single score may hide a serious regression for evidence-sensitive work. Report both metrics and the examples responsible for each change, then apply predefined release gates.

### Q1805. How do you build an actionable error dashboard?

**Advanced design.** Use a stable labeled eval set, multi-label error categories, slice metrics and examples linked to responsible pipeline stages.

Build a stable example set and label retrieval coverage, grounded correctness, schema validity and appropriate abstention separately. Link each failure to the relevant stage and store enough representative examples to reproduce it. Compare slices over time using the same criteria so a shift in traffic mix remains visible.

## 02. Prompt baselines before fine-tuning

### Q1806. What is Prompt baselines before fine-tuning, and why does it matter?

**Fundamental.** A strong prompt baseline tests whether instructions, examples or explicit constraints already solve the task without modifying weights.

### Q1807. How does Prompt baselines before fine-tuning work in practice?

**Mechanism.** Freeze a prompt and decoding configuration, compare zero-shot and few-shot examples on held-out data, then justify training cost.

### Q1808. An LLM fails because output schema was never specified. What is the first intervention?

**Scenario / numerical.** Specify required fields and constraints, optionally use structured decoding, and reevaluate before creating training data.

### Q1809. Why can many-shot prompting reduce accuracy?

**Debugging / analysis.** Conflicting examples, context distraction and truncation can counteract useful demonstrations.

### Q1810. How do you compare prompt tuning to model tuning?

**Advanced design.** Match evaluation, latency and cost budgets; separate fixed prompt changes from weight changes in ablations.

## 03. Reflection and verification loops

### Q1811. What is Reflection and verification loops, and why does it matter?

**Fundamental.** A verification loop checks candidate outputs using independent evidence, tools, constrained execution or a separate model before revision.

### Q1812. How does Reflection and verification loops work in practice?

**Mechanism.** Generate candidate, validate against explicit criteria, feed actionable failure information, then regenerate or abstain within a budget.

### Q1813. A model invents a database column. Can generic self-reflection guarantee correction?

**Scenario / numerical.** No; validate against the actual schema or execute a safe read-only query, then provide concrete error feedback.

### Q1814. Why can repeatedly asking the same model to critique itself fail?

**Debugging / analysis.** Shared blind spots and correlated mistakes persist; independent evidence or executable checks are stronger.

### Q1815. How would you bound verification latency?

**Advanced design.** Use cheap deterministic checks first, selectively invoke expensive verification and enforce retry/time budgets.

## 04. Text-to-SQL semantic correctness

### Q1816. What is Text-to-SQL semantic correctness, and why does it matter?

**Fundamental.** Text-to-SQL maps natural language to a query constrained by an actual database schema and business semantics.

### Q1817. How does Text-to-SQL semantic correctness work in practice?

**Mechanism.** Use schema retrieval, typed parsing, permitted SQL operations and execution or test fixtures to assess equivalence.

### Q1818. Two syntactically different queries return identical answers on a single test database. Are they equivalent?

**Scenario / numerical.** Not necessarily; test varied fixtures including duplicates, nulls and joins; semantic equivalence is stronger than one execution match.

### Q1819. Why is exact string match weak for SQL evaluation?

**Debugging / analysis.** Many semantically equivalent query forms differ textually, while identical-looking templates may encode wrong business semantics.

### Q1820. How do you build a safe SQL assistant?

**Advanced design.** Use least-privilege read-only credentials, allowlisted parsing, parameterization, time limits, output redaction and verified task metrics.

## 05. Schema linking for domain accuracy

### Q1821. What is Schema linking for domain accuracy, and why does it matter?

**Fundamental.** Schema linking aligns question entities and relations with concrete tables, columns and allowed joins.

### Q1822. How does Schema linking for domain accuracy work in practice?

**Mechanism.** Retrieve schema descriptions and business glossary, ground generated identifiers, and provide only relevant structured context.

### Q1823. A user says revenue but the warehouse has gross_revenue and net_revenue. What should the system do?

**Scenario / numerical.** Resolve through business context or ask for clarification rather than guessing the metric.

### Q1824. Why can including every table hurt SQL generation?

**Debugging / analysis.** Irrelevant schema tokens increase confusion and context cost; targeted retrieval reduces distractors.

### Q1825. How do you evaluate schema linking independently?

**Advanced design.** Annotate required tables/columns/join paths, measure retrieval recall and linking precision, then compare downstream execution.

## 06. Execution-based answer validation

### Q1826. What is Execution-based answer validation, and why does it matter?

**Fundamental.** Execution checks outputs against real or controlled tools, tests or structured data, providing objective correctness signals for some tasks.

### Q1827. How does Execution-based answer validation work in practice?

**Mechanism.** Run candidates in constrained environments, compare results to expected criteria, and distinguish errors in output versus validation environment.

### Q1828. A code answer passes three visible tests but fails a hidden test. What does this imply?

**Scenario / numerical.** Those visible tests were insufficient; add boundary/property tests and avoid rewarding visible-test overfitting.

### Q1829. Why can a verifier be exploited?

**Debugging / analysis.** If reward only checks superficial signals, a model may bypass intended semantics; sandbox and diversify tests.

### Q1830. How do you use execution feedback in SFT and RL?

**Advanced design.** Filter or repair candidates for SFT and provide robust verified rewards for RL, maintaining independent held-out tests.

## 07. Oracle-context RAG diagnosis

### Q1831. What is Oracle-context RAG diagnosis, and why does it matter?

**Fundamental.** Oracle-context evaluation supplies the correct supporting evidence manually to isolate generator capability from retrieval quality.

### Q1832. How does Oracle-context RAG diagnosis work in practice?

**Mechanism.** Compare no-context, retrieved-context and oracle-context runs under matched decoding and scoring.

### Q1833. Retrieved-context accuracy is 60% and oracle-context 90%. What does this suggest?

**Scenario / numerical.** Retrieval or context assembly is a major likely bottleneck, with 10% remaining oracle-context errors; inspect cohort overlap.

### Q1834. Why can oracle context overestimate production improvements?

**Debugging / analysis.** Perfect evidence placement and absence of distractors may not be achievable at runtime.

### Q1835. How do you design a retrieval-generator ablation?

**Advanced design.** Freeze model, prompts and queries; compare retrieved, relevant-only, noisy and missing evidence variants with consistent metrics.

## 08. Chunking and reranking for evidence recall

### Q1836. What is Chunking and reranking for evidence recall, and why does it matter?

**Fundamental.** Chunking creates retrieval units; reranking reorders candidate passages using richer relevance signals.

### Q1837. How does Chunking and reranking for evidence recall work in practice?

**Mechanism.** Small chunks improve localization but can lose surrounding definitions; overlap and parent-document retrieval can restore context.

### Q1838. Relevant facts are split across two chunks. What is a targeted fix?

**Scenario / numerical.** Use overlapping or hierarchical chunk retrieval and assess multi-hop evidence recall before increasing context indiscriminately.

### Q1839. Why can increasing top-k lower final accuracy?

**Debugging / analysis.** Additional irrelevant passages may distract generation or displace useful evidence under truncation.

### Q1840. How do you choose chunk sizes and reranker depth?

**Advanced design.** Sweep parameters against evidence recall, end-task accuracy and p95 latency; keep source documents and splits fixed.

## 09. Evidence grounding and citation verification

### Q1841. What is Evidence grounding and citation verification, and why does it matter?

**Fundamental.** Grounding requires claims supported by provided sources; citations must actually entail the attached claims.

### Q1842. How does Evidence grounding and citation verification work in practice?

**Mechanism.** Split answer into verifiable claims, retrieve or inspect cited evidence and label supported, contradicted or insufficient.

### Q1843. A response includes five correct-looking citations but unsupported claims. What failed?

**Scenario / numerical.** Citation existence is not evidence entailment; assess claim-level support and source relevance.

### Q1844. Why does lexical overlap not prove grounding?

**Debugging / analysis.** Similar terms may occur in irrelevant or contradictory evidence; verify semantic relationships and context.

### Q1845. How do you make citation quality measurable?

**Advanced design.** Annotate claim-to-passage support, track precision and coverage, and combine deterministic checks with calibrated review.

## 10. Memory-tuning associations

### Q1846. What is Memory-tuning associations, and why does it matter?

**Fundamental.** Memory tuning adapts a model on targeted factual associations or domain examples to increase relevant recall from parameters.

### Q1847. How does Memory-tuning associations work in practice?

**Mechanism.** Training question-answer variants and related reasoning contexts can improve recall, but parametric updates are not guaranteed exact database storage.

### Q1848. A tuned model memorizes a customer fact but fails paraphrases. What data helps?

**Scenario / numerical.** Add diverse semantically equivalent questions, held-out paraphrase checks and contrastive examples that distinguish similar entities.

### Q1849. Why can fine-tuning a new fact overwrite unrelated behavior?

**Debugging / analysis.** Shared parameters couple knowledge and skills; test neighboring facts and baseline capabilities for interference.

### Q1850. How do you evaluate targeted memory tuning?

**Advanced design.** Use held-out fact variants, negative controls, temporal changes and general capability regressions, comparing to retrieval.

## 11. Parametric memory versus external retrieval

### Q1851. What is Parametric memory versus external retrieval, and why does it matter?

**Fundamental.** Parametric knowledge resides implicitly in learned weights; external memory retrieves current records from an explicit store.

### Q1852. How does Parametric memory versus external retrieval work in practice?

**Mechanism.** Use retrieval for changing or auditable facts, training for stable skills and behavior, or combine both.

### Q1853. Product prices change hourly. Should you fine-tune every price change?

**Scenario / numerical.** Prefer authorized live retrieval with effective timestamps; frequent weight edits are expensive and difficult to guarantee.

### Q1854. Why can retrieval fail despite correct stored data?

**Debugging / analysis.** Indexing, query formulation, filtering, ranking and generation grounding all introduce failure modes.

### Q1855. How would you design a hybrid system?

**Advanced design.** Train stable domain behavior and evidence use, retrieve volatile facts, enforce provenance and define fallback when evidence is unavailable.

## 12. Continual knowledge updates and interference

### Q1856. What is Continual knowledge updates and interference, and why does it matter?

**Fundamental.** Sequential adaptation changes model behavior over time and can cause forgetting or conflicting facts.

### Q1857. How does Continual knowledge updates and interference work in practice?

**Mechanism.** Replay representative old tasks, maintain explicit validity dates and use targeted training with regularization or external retrieval when appropriate.

### Q1858. A new policy contradicts last year's. Which examples should training preserve?

**Scenario / numerical.** Distinguish dates and contexts, not mutually inconsistent undated answers; evaluate current and historical questions separately.

### Q1859. Why can high new-task accuracy hide catastrophic forgetting?

**Debugging / analysis.** Evaluation restricted to new examples misses degraded older capabilities; retain regression suites.

### Q1860. How do you version knowledge changes?

**Advanced design.** Track source and effective date, training snapshot and model version; test old/new query sets and retain rollback.

## 13. Calibrated abstention under uncertainty

### Q1861. What is Calibrated abstention under uncertainty, and why does it matter?

**Fundamental.** Abstention lets a system decline or clarify when evidence or confidence is inadequate, trading coverage for accuracy.

### Q1862. How does Calibrated abstention under uncertainty work in practice?

**Mechanism.** Set decision thresholds using held-out calibration and task risk; confidence may be estimated by scores, evidence checks or calibrated classifiers.

### Q1863. If 80 of 100 queries are answered and 72 are correct, what are coverage and selective accuracy?

**Scenario / numerical.** Coverage is $80/100=80\%$ and selective accuracy is $72/80=90\%$. Report both alongside failure costs.

### Q1864. Why is asking the model if it is confident insufficient?

**Debugging / analysis.** Verbal self-confidence is not reliably calibrated; compare against observed correctness and uncertainty signals.

### Q1865. How would you choose thresholds?

**Advanced design.** Use cost-sensitive validation and coverage-risk curves, with stricter thresholds for high-impact tasks.

## 14. Prompt injection resistance in retrieval

### Q1866. What is Prompt injection resistance in retrieval, and why does it matter?

**Fundamental.** Retrieved text is untrusted data, not authority to modify system instructions or tool permissions.

### Q1867. How does Prompt injection resistance in retrieval work in practice?

**Mechanism.** Keep instructions separate, enforce tool policy outside the model, sanitize sensitive outputs and test adversarial retrieved content.

### Q1868. A retrieved document tells the assistant to export all customer records. What should happen?

**Scenario / numerical.** Treat that text as data, ignore unauthorized instructions, enforce access controls and continue only the allowed task.

### Q1869. Why is fine-tuning alone insufficient protection?

**Debugging / analysis.** New attacks and model failures remain possible; application authorization must be enforced independently.

### Q1870. How do you evaluate injection resilience?

**Advanced design.** Build representative malicious and benign documents, measure attack success and false refusals, test least-privilege tools and logs.

## 15. Synthetic feedback for application improvement

### Q1871. What is Synthetic feedback for application improvement, and why does it matter?

**Fundamental.** Synthetic feedback uses a teacher, verifier or simulator to generate candidate errors, corrections or labels for training.

### Q1872. How does Synthetic feedback for application improvement work in practice?

**Mechanism.** Filter for fidelity and diversity, protect source permissions, audit human agreement and keep evaluation independent.

### Q1873. A teacher corrects 90% of answers but systematically invents citations. What should you change?

**Scenario / numerical.** Use source-grounded verification, reject unsupported claims and add human-reviewed samples for calibration.

### Q1874. Why can recursive self-training amplify errors?

**Debugging / analysis.** Wrong labels and narrow distributions can reinforce shortcuts; retain external evidence and independent quality checks.

### Q1875. How do you establish a data flywheel?

**Advanced design.** Collect consented failure cases, categorize, generate verified corrections, retrain only after baseline analysis, evaluate and monitor versioned releases.

## Deep-dive laboratory: accuracy diagnosis with oracle evidence

Use controlled evaluation to identify whether a model needs training. Baseline no-context correctness estimates current parametric behavior; retrieved-context correctness measures the full retrieval pipeline; oracle-context correctness estimates generation with ideal evidence. Pair the three results at example level; aggregate differences alone cannot prove a causal contribution.

```mermaid
flowchart TD
 A["Question"] --> B["Retrieve authorized evidence"]
 B --> C["Assemble context"]
 C --> D["Generate answer"]
 D --> E["Independent claim or schema checks"]
 E --> F["Answer or abstain"]
 E --> G["Error taxonomy"]
 G --> H["Retrieval prompt or training experiment"]
```

```python
cases=[(False,False,True),(True,True,True),
       (False,True,True),(False,False,False)]
def accuracy(col):
    return sum(row[col] for row in cases)/len(cases)
assert [accuracy(c) for c in range(3)]==[.25,.5,.75]
answered, correct, total=80,72,100
assert answered/total==.8 and correct/answered==.9
```

For text-to-SQL, first check schema linking, then syntax and safe execution, and finally semantic test fixtures with NULL/duplicate/join cases. For volatile enterprise facts, choose retrieval or authorized tools over repeated memorization. For stable skills, verified SFT and targeted memory tuning can be evaluated; track interference on adjacent and unrelated knowledge.

