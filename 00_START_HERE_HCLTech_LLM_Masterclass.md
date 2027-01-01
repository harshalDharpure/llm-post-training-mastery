# HCLTech LLM Post-training Interview Masterclass

Prepared for Harshal, an NPU AI engineer preparing for a research-oriented LLM fine-tuning and post-training opportunity.

## What is included
- All **200 numbered questions and answers already taught** (Q1–200), consolidated and rewritten in portable Markdown. The essential explanations, examples, equations, and key visual concepts are retained. They are not verbatim copies of the long chat responses.
- Four independent certification study guides, plus recruiter-specific distillation/evaluation/research notes and a one-day formula and numerical revision sheet.
- Mermaid flowcharts, text diagrams, tables, worked calculations, PyTorch and Hugging Face examples, interview traps, paper links and practical debugging.
- The bank contains all 2,000 numbered questions. Many answers are still concise and need further expansion; numbering completeness does not mean the requested detailed revision is complete. [Open the master index](00_HCLTech_2000_Question_Bank_Index.md) for Q201–2000. Course notes include additional oral Q&A without changing the numbered sequence.

## Reading order (one day)
**Read 07 → 08 → 09 → 06 → 05 → 10 first.** The recruiter explicitly named SFT, RLHF/DPO, distillation and model evaluation. Review the foundation question files selectively (especially starred). Read Q127–150 for data bugs and Q189–200 for mathematical foundations.

| File | Content |
|---|---|
| [01 — Q1–50](01_Questions_001-050_LLM_Fundamentals.md) | LLM fundamentals, transformer, training and decoding |
| [02 — Q51–100](02_Questions_051-100_Advanced_Transformer.md) | RoPE, long context, KV, FlashAttention, MoE, stability |
| [03 — Q101–150](03_Questions_101-150_Tokenization_and_Embeddings.md) | Tokenizers, embedding rows, chat templates, masking, alignment |
| [04 — Q151–200](04_Questions_151-200_Embeddings_and_Training_Math.md) | Advanced tokenization, contrastive learning, calculus, KL, AdamW |
| [05 — Lamini/Meta](05_Course_Improving_Accuracy_Lamini_Meta.md) | Accuracy, hallucination, self-reflection, SQL, memory tuning |
| [06 — Red Hat](06_Course_Fast_Efficient_vLLM_RedHat.md) | Efficient inference, vLLM, benchmarking, compression |
| [07 — Nexusflow/UW](07_Course_Post_Training_Nexusflow_UW.md) | SFT, data, PEFT, LoRA/QLoRA, DPO, online RL |
| [08 — AMD](08_Course_Fine_Tuning_RL_AMD.md) | RLHF, RM, PPO, GRPO, optimization and release |
| [09 — Recruiter supplement](09_Recruiter_Knowledge_Distillation_Evaluation_and_Research.md) | KD, evaluations, research ownership and scenarios |
| [10 — Rapid revision](10_One_Day_Revision_Formula_Sheet_and_Practice.md) | 12-hour study schedule, formulas, solved numericals, traps, roadmap |

## GitHub-ready reading
All files are UTF-8 Markdown with relative navigation links. GitHub renders fenced Mermaid diagrams and mathematical notation. Some local viewers display raw Mermaid/LaTeX unless extensions are enabled. The chat's interactive sliders and charts are represented by static examples, diagrams and tables; interactive controls are not included. Code is primarily instructional. Model-specific snippets require a checkpoint and compatible installed libraries, and are not end-to-end tested on accelerators. Numerical values are worked examples, not reported experiments.

## Course scope / sources
These are original study notes based on the discussion, public certification descriptions, and relevant engineering foundations, not copies of private course videos, quizzes, notebooks or slides. The four course names were provided in the conversation; no complete course transcripts were supplied. Exact certification exam scope and confidential HCLTech interview questions are not available. No document can guarantee mastery in one day or that every possible interview question will be answered.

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
