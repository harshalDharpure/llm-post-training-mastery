# Human feedback and annotation quality

Preference data tells a post-training pipeline which response a reviewer would choose for a prompt. A usable pair shares the same prompt and available evidence. A usable rubric gives reviewers a consistent reason to choose one response, mark a tie or flag insufficient information.

## Worked case

Two answers describe a software release policy. The first is concise and cites the correct policy. The second sounds more polished but includes an unsupported guarantee. A rubric that puts evidence first should lead reviewers toward the first answer. If reviewers select the polished answer, inspect whether the rubric asks about factual support before tone or whether they received the source material needed to judge it.

## Build the review loop

1. Define the primary criterion with examples of wins, ties and unjudgeable cases.
2. Hide model names and randomize answer order where practical. Show reviewers the same relevant evidence for both responses.
3. Double-review a calibrated subset. Track agreement alongside class balance and collect reasons for disagreements.
4. Resolve disagreements by improving the rubric or reviewing missing evidence. Keep ties separate from clear preferences when the objective expects chosen and rejected answers.
5. Freeze an independently reviewed evaluation set grouped by source or customer. Compare a new checkpoint on task success, evidence support and style, including cases beyond the preference pairs.

For a small calibration batch of 50 items, suppose reviewers agree on 40. Raw agreement is 80%. Check what they disagreed on and whether one label dominates before interpreting the figure. If all ten disagreements concern unsupported claims, revisit the factuality instructions and examples. This produces a concrete change you can test in the next calibration batch. [Reward modeling](../alignment/reward-modeling-and-rlhf.md) · [Direct preference optimization](../alignment/direct-preference-optimization.md)
