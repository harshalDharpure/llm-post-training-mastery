# Start learning LLM engineering

Choose a path based on what you want to do. Study the fundamentals for a first pass through LLMs, take the interview path for focused review, or use the engineering playbooks to practice production decisions.

## What is included
- Foundations questions Q1–200 on language modeling, Transformer internals, tokenization, and training math.
- Four independent course guides, a distillation and evaluation supplement, and a one-day formula sheet.
- Mermaid flowcharts, text diagrams, tables, worked calculations, PyTorch and Hugging Face examples, interview traps, paper links and practical debugging.
- The question bank contains 2,000 numbered questions. Some answers are quick revision notes while others include detailed worked explanations. [Question bank](interview/question-bank.md)

## Choose a study path

- For fundamentals, start with Q1–50 and work through training mathematics before supervised fine-tuning. [Question bank](interview/question-bank.md)
- For one day of interview review, prioritize supervised fine-tuning, preference optimization, distillation, and evaluation. [Study plan and formula sheet](interview/formula-sheet-and-practice.md)
- For production work, pick one engineering playbook and run the worked exercise. [Engineering playbooks](engineering/README.md)
- For a visual first pass, watch softmax temperature, token-average loss, and PPO clipping in motion. [Math animations](animations.md)

| File | Content |
|---|---|
| [01 — Q1–50](foundations/llm-fundamentals.md) | LLM fundamentals, transformer, training and decoding |
| [02 — Q51–100](foundations/transformer-internals.md) | RoPE, long context, KV, FlashAttention, MoE, stability |
| [03 — Q101–150](foundations/tokenization-and-embeddings.md) | Tokenizers, embedding rows, chat templates, masking, alignment |
| [04 — Q151–200](foundations/embeddings-and-training-math.md) | Advanced tokenization, contrastive learning, calculus, KL, AdamW |
| [05 — Lamini/Meta](courses/improving-llm-accuracy.md) | Accuracy, hallucination, self-reflection, SQL, memory tuning |
| [06 — Red Hat](courses/efficient-llm-inference.md) | Efficient inference, vLLM, benchmarking, compression |
| [07 — Nexusflow/UW](courses/llm-post-training.md) | SFT, data, PEFT, LoRA/QLoRA, DPO, online RL |
| [08 — AMD](courses/fine-tuning-and-reinforcement-learning.md) | RLHF, RM, PPO, GRPO, optimization and release |
| [Distillation and evaluation supplement](interview/distillation-evaluation-and-research.md) | KD, evaluations, research ownership and scenarios |
| [10 — Rapid revision](interview/formula-sheet-and-practice.md) | 12-hour study schedule, formulas, solved numericals, traps, roadmap |

## GitHub-ready reading
GitHub renders the repository's Mermaid diagrams and mathematical notation. Some local viewers show the source unless their extensions are enabled. Model-specific snippets require compatible libraries and checkpoints. Numbers in worked examples are illustrative unless the chapter identifies a measured experiment.

## Course scope / sources
The companion guides contain original explanations and exercises. The course links below point to public announcements for further reading.

- [Improving Accuracy of LLM Applications — public announcement](https://community.deeplearning.ai/t/new-course-enroll-in-improving-accuracy-of-llm-applications/677842)
- [Fast & Efficient LLM Inference with vLLM — public announcement](https://community.deeplearning.ai/t/new-course-enroll-in-fast-efficient-llm-inference-with-vllm/892601)
- [Post-training of LLMs — public announcement](https://community.deeplearning.ai/t/new-course-enroll-in-post-training-of-llms/848544)
- [Fine-tuning & Reinforcement Learning for LLMs — public announcement](https://community.deeplearning.ai/t/enroll-in-fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training/882302)

## How to study
1. Read a chapter; close the file and answer out loud.
2. Derive the objective and solve a numerical example without looking.
3. Explain implementation and failure modes.
4. Compare alternatives and propose an independent experiment.
5. Mark gaps and revisit through retrieval practice rather than only rereading.

Do not claim hands-on training or benchmark results you did not actually produce.
