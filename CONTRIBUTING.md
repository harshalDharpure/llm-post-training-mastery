# Contributing to LLM Post-Training Mastery

Corrections, clearer explanations, runnable examples and new engineering guides are welcome. You can edit a Markdown file from GitHub and open a pull request from a fork. A small, focused fix is a good first contribution. [Browse the issues](https://github.com/harshalDharpure/llm-post-training-mastery/issues)

## Find a useful contribution

| Contribution | What to include |
|---|---|
| Improve an interview answer | Name the question ID. Explain the concept in plain words, show the mechanism, then add a worked example or diagnostic where useful. |
| Correct notation or a diagram | Define unfamiliar variables. Check the result in GitHub preview. Use standalone math blocks for displayed equations. |
| Add an engineering guide | Identify the decision it helps readers make. Include one concrete workload, a failure case and a measurable way to verify the result. |
| Share a benchmark or experiment | Record checkpoint and data versions, hardware, commands, workload, metrics and limitations. Distinguish measured results from illustrative figures. |

Write original explanations and examples. Cite primary papers or official documentation for methods, definitions and claims. Include only material you have permission to contribute under the project license. Keep private company information, credentials and restricted datasets out of the repository. [MIT License](LICENSE)

## Open a pull request

1. Use a short, lowercase, hyphenated file name and place the file beside related material in the study guide.
2. Preserve existing question IDs. Add engineering guides or examples outside the numbered bank unless the change explicitly coordinates new IDs.
3. Keep equations and diagrams readable for first-time learners. Define notation in the surrounding prose and show why the calculation matters.
4. Run the documentation check with Python 3. If you changed a runnable example, run it too and include the result in the pull request.

```bash
python scripts/check_docs.py
python examples/paired_evaluation.py
```

Start with a topic proposal when an addition spans several chapters. Bring a suggested outline, a worked example and the intended audience so maintainers can help find a home for it. [Study guide](docs/start-here.md) · [Community guidelines](CODE_OF_CONDUCT.md)

## Pick a starting task

- Expand one short answer in the [question bank](docs/interview/question-bank.md) and add a numerical check or a practical failure case.
- Add independently verified evidence and expected outcomes to the [RAG case study](docs/engineering/rag-failure-analysis.md).
- Extend the [evaluation example](examples/paired_evaluation.py) with a second check such as stratification by difficulty. Include a toy fixture where the expected answer can be calculated by hand.
- Propose a playbook on checkpoint lineage, long-context evaluation, model routing, multilingual evaluation, or serving on resource-constrained devices. Use a small workload that other readers can reproduce.
