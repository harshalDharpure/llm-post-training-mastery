# RAG failure analysis

Retrieval-augmented generation supplies the model with relevant evidence at request time. Diagnose it in stages. A wrong answer can mean that the relevant evidence never reached the model, that the model misread good evidence, or that the answer cited a source that did not support its claim.

## Worked case

A user asks how long they have to return a clearance item. The collection contains a general 30-day policy and a clearance addendum that says 14 days.

| Observation | First experiment |
|---|---|
| Search never retrieves the clearance addendum | Inspect document freshness, query terms, chunk boundaries and metadata. Compare hybrid retrieval or a reranker. |
| Both documents are retrieved and the model says 30 days | Try the question with the clearance addendum alone. If that fixes the result, test source precedence and context ordering. |
| The answer says 14 days but cites the general policy | Score citation support against the exact claim. Check whether generation can see the source IDs and whether citation mapping survives post-processing. |
| No document specifies clearance rules | Test abstention and a next step such as asking for more details. Track how often the system answers unsupported requests. |

An **oracle context** is a small packet of evidence that a reviewer knows is sufficient to answer the question. Run the same model and prompt twice, once with retrieved context and once with oracle context. If the oracle sharply improves results, inspect retrieval and context assembly first. If both runs fail, inspect generation instructions, context use or scoring.

## Measure a change

Create labels for required evidence and an independently reviewed answer. Then record three metrics by question type and document source:

1. Evidence recall at the size of the context you actually send to the model.
2. Answer correctness on answerable questions, along with unsupported-answer and abstention rates.
3. Citation support per claim and end-to-end latency.

Split by document family or policy revision so near-duplicate passages do not appear on both sides of the evaluation. Test on examples with conflicting versions, missing evidence and multiple passages required for one answer. Verify that users only retrieve documents they are authorized to see. Compare baseline and candidate on the same questions. [Paired evaluation lab](reproducible-experiments.md#run-the-local-lab)
