# LLM engineering interview question bank

Browse 2,000 numbered interview questions on model fundamentals, post-training, evaluation, and serving. Use the stable question ID when sharing feedback or contributing a clearer answer.

## How to use this pack in one day

For a short study session, prioritize explaining the mechanism, deriving the objective, debugging a failure, and defending a design choice.

| Time | Priority | Read |
|---|---|---|
| 75 min | SFT, data masks, adapters | 12, 14; Labs |
| 90 min | RLHF, reward modeling, PPO | 16, 17; Labs |
| 60 min | DPO, preference variants | 18; Lab |
| 45 min | GRPO, RLVR, reasoning | 19; Lab |
| 60 min | Distillation, teacher/student tradeoffs | 20; Lab |
| 60 min | Evaluation, uncertainty, safety | 21; Lab |
| 45 min | vLLM, KV cache, quantization | 22, 23; Labs |
| 45 min | Accuracy, grounding, research design | 25, 26; Capstone |
| 30 min | Training math and distributed concepts | 11, 24; Labs |
| 30 min | Mock interview and weak areas | 09, 10, 26 |

For every topic, give a definition, equation or mechanism, numerical illustration, failure diagnosis, and experiment or design decision. The new modules are organized in 360 blocks of five questions: 360 fundamental, 360 mechanism, 360 scenario/numerical, 360 debugging/analysis and 360 advanced design questions. The original 200 keep their own formatting and difficulty cues.

## Complete numbered bank

| Questions | Count | Module |
|---|---:|---|
| 1–50 | 50 | [LLM fundamentals](../foundations/llm-fundamentals.md) |
| 51–100 | 50 | [Advanced Transformer internals](../foundations/transformer-internals.md) |
| 101–150 | 50 | [Tokenization and embeddings](../foundations/tokenization-and-embeddings.md) |
| 151–200 | 50 | [Advanced embeddings and training math](../foundations/embeddings-and-training-math.md) |
| 201–275 | 75 | [Training mathematics and optimization](../training/optimization-and-training-math.md) |
| 276–425 | 150 | [Supervised fine-tuning](../training/supervised-fine-tuning.md) |
| 426–525 | 100 | [Training data and synthetic data](../training/training-and-synthetic-data.md) |
| 526–675 | 150 | [LoRA, QLoRA and PEFT](../training/parameter-efficient-fine-tuning.md) |
| 676–750 | 75 | [Reinforcement learning foundations](../alignment/reinforcement-learning-fundamentals.md) |
| 751–875 | 125 | [RLHF and reward modeling](../alignment/reward-modeling-and-rlhf.md) |
| 876–975 | 100 | [PPO, policy gradients and actor-critic](../alignment/ppo-and-policy-gradients.md) |
| 976–1100 | 125 | [DPO and preference optimization](../alignment/direct-preference-optimization.md) |
| 1101–1200 | 100 | [GRPO, RLVR and reasoning](../alignment/grpo-and-verifiable-rewards.md) |
| 1201–1350 | 150 | [Knowledge distillation](../training/knowledge-distillation.md) |
| 1351–1500 | 150 | [Evaluation, benchmarks and safety](../evaluation/evaluation-benchmarks-and-safety.md) |
| 1501–1625 | 125 | [vLLM and efficient inference](../serving/vllm-inference.md) |
| 1626–1700 | 75 | [Quantization and compression](../serving/quantization-and-compression.md) |
| 1701–1800 | 100 | [Distributed training and GPU optimization](../training/distributed-training.md) |
| 1801–1875 | 75 | [Accuracy, memory tuning and hallucinations](../evaluation/accuracy-and-memory-tuning.md) |
| 1876–2000 | 125 | [Research, troubleshooting and system design](../engineering/research-and-system-design.md) |
| **Total** | **2,000** | |

## Four certification study guides and additional supplements

- [Improving Accuracy of LLM Applications — Lamini / Meta](../courses/improving-llm-accuracy.md): accuracy, hallucination, memory tuning, reflection and SQL; pair with 25.
- [Fast & Efficient LLM Inference with vLLM — Red Hat](../courses/efficient-llm-inference.md): serving and optimization; pair with 22–24.
- [Post-training of LLMs — Nexusflow / UW](../courses/llm-post-training.md): SFT, DPO, online RL; pair with 12–19.
- [Fine-tuning & RL for LLMs — AMD](../courses/fine-tuning-and-reinforcement-learning.md): RLHF, eval-driven development, deployment; pair with 11–26.
- [Distillation, evaluation and research](distillation-evaluation-and-research.md).
- [One-day revision, formula sheet and practice](formula-sheet-and-practice.md).
- [Original course masterclass orientation](../start-here.md).

## Core papers and technical reading

Read for the mathematical objective, assumptions, comparison baseline, experimental results, and limitations. These are reference pointers; the answers are independent interview-preparation material.
- [InstructGPT: training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [LoRA: low-rank adaptation](https://arxiv.org/abs/2106.09685)
- [QLoRA: quantized base + trainable low-rank adapters](https://arxiv.org/abs/2305.14314)
- [PPO: clipped surrogate policy optimization](https://arxiv.org/abs/1707.06347)
- [DPO: direct preference optimization](https://arxiv.org/abs/2305.18290)
- [DeepSeekMath: introduction of GRPO](https://arxiv.org/abs/2402.03300)
- [Knowledge distillation](https://arxiv.org/abs/1503.02531)
- [PagedAttention and vLLM](https://arxiv.org/abs/2309.06180)
- [vLLM documentation](https://docs.vllm.ai/) — use documentation for the installed release.

## Scope and validation

- Individual answers are deliberately compact and interview-oriented, with direct calculations and concrete debugging actions. Read the entire five-question group plus its laboratory for deeper context. Related concepts recur in distinct training, evaluation and deployment scenarios.
- All 2,000 numbered entries were structurally checked. The new 16 modules each include a Mermaid diagram and executable standard-library Python example; five also include PyTorch implementation sketches. The CPU examples were executed; PyTorch sketches were syntax-checked only. No full LLM training run or GPU/NPU benchmark was performed.
- Question IDs are stable across file renames and content revisions. The validation history records the scope of older checks.
- These are independent study questions. Examples and numbers are illustrative unless a chapter reports a measured result.
- GitHub and other capable viewers render Mermaid and math. A plain-text editor shows their source, plus runnable Python snippets.
- See [verification report](../project/validation-history.md) for counts and checks.
