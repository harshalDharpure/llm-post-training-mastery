# Reproducible LLM experiments and release gates

A good experiment answers a question someone else could test. Instead of “is this checkpoint better?”, ask “does the new retrieval policy improve answer correctness on policy questions while keeping unsupported answers and p95 latency within our limits?”

## Write the comparison before running it

1. Record the baseline model, tokenizer, prompt, retrieval settings, decoding configuration and evaluator version. Record what changes for the candidate.
2. Freeze the evaluation examples, references and decision thresholds. Keep near-duplicates and examples from the same source together when splitting data.
3. Run both systems on the same cases. Save per-example decisions so you can see where one system improves or regresses.
4. If many questions come from one document, estimate uncertainty by resampling documents rather than pretending every question is independent.
5. Inspect failure cohorts and operating cost before deciding whether to run a limited rollout.

Example release criteria might require at least five percentage points of improvement on answerable questions, no unacceptable rise in unsupported claims and p95 latency under one second at the expected arrival rate. Define them before seeing candidate results. For high-risk slices, set a separate gate and use enough representative cases to make it meaningful.

## Run the local lab

From the repository root, run:

~~~bash
python examples/paired_evaluation.py
~~~

The synthetic fixture compares both systems on eight questions from four sources. The baseline is correct on four and the candidate on six. The paired gain is **25 percentage points**. Three questions improve and one regresses, so the gain is two net wins divided by eight questions. The lab resamples whole source groups to illustrate clustered uncertainty. Four groups are too few for a production release claim. [Runnable Python example](../../examples/paired_evaluation.py)

Inspect the invoices slice, which contains the regression. A reviewer can increase evaluation coverage for that slice before rolling out even when the overall metric improves. During a limited rollout, compare the same key metrics against the incumbent and define who can stop or roll back the deployment. [Evaluation chapter](../evaluation/evaluation-benchmarks-and-safety.md)
