# HCLTech LLM Post-training — 2,000-question interview bank

Prepared for Harshal, Intel NPU AI Engineer. This pack contains 2,000 numbered interview questions with answers plus four independent course guides and additional revision material. Many answers remain brief; complete numbering does not imply that every answer has received the requested detailed expansion.

## How to use this pack in one day

Do not attempt to memorize 2,000 items in one day. Prioritize speaking coherent answers, deriving objectives, debugging, and defending design choices. This is a preparation bank, not an official course transcript or a list of known HCLTech interview questions.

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
| 1–50 | 50 | [LLM fundamentals](01_Questions_001-050_LLM_Fundamentals.md) |
| 51–100 | 50 | [Advanced Transformer internals](02_Questions_051-100_Advanced_Transformer.md) |
| 101–150 | 50 | [Tokenization and embeddings](03_Questions_101-150_Tokenization_and_Embeddings.md) |
| 151–200 | 50 | [Advanced embeddings and training math](04_Questions_151-200_Embeddings_and_Training_Math.md) |
| 201–275 | 75 | [Training mathematics and optimization](11_Training_Math_Optimization.md) |
| 276–425 | 150 | [Supervised fine-tuning](12_Supervised_Fine_Tuning.md) |
| 426–525 | 100 | [Training data and synthetic data](13_Data_and_Synthetic_Data.md) |
| 526–675 | 150 | [LoRA, QLoRA and PEFT](14_LoRA_QLoRA_PEFT.md) |
| 676–750 | 75 | [Reinforcement learning foundations](15_RL_Fundamentals.md) |
| 751–875 | 125 | [RLHF and reward modeling](16_RLHF_Reward_Modeling.md) |
| 876–975 | 100 | [PPO, policy gradients and actor-critic](17_PPO_Policy_Gradients.md) |
| 976–1100 | 125 | [DPO and preference optimization](18_DPO_Preference_Optimization.md) |
| 1101–1200 | 100 | [GRPO, RLVR and reasoning](19_GRPO_RLVR_Reasoning.md) |
| 1201–1350 | 150 | [Knowledge distillation](20_Knowledge_Distillation.md) |
| 1351–1500 | 150 | [Evaluation, benchmarks and safety](21_Evaluation_Benchmarks_Safety.md) |
| 1501–1625 | 125 | [vLLM and efficient inference](22_vLLM_Inference.md) |
| 1626–1700 | 75 | [Quantization and compression](23_Quantization_Compression.md) |
| 1701–1800 | 100 | [Distributed training and GPU optimization](24_Distributed_Training_GPU.md) |
| 1801–1875 | 75 | [Accuracy, memory tuning and hallucinations](25_Accuracy_Memory_Tuning.md) |
| 1876–2000 | 125 | [Research, troubleshooting and system design](26_Research_System_Design.md) |
| **Total** | **2,000** | |

## Four certification study guides and additional supplements

- [Improving Accuracy of LLM Applications — Lamini / Meta](05_Course_Improving_Accuracy_Lamini_Meta.md): accuracy, hallucination, memory tuning, reflection and SQL; pair with 25.
- [Fast & Efficient LLM Inference with vLLM — Red Hat](06_Course_Fast_Efficient_vLLM_RedHat.md): serving and optimization; pair with 22–24.
- [Post-training of LLMs — Nexusflow / UW](07_Course_Post_Training_Nexusflow_UW.md): SFT, DPO, online RL; pair with 12–19.
- [Fine-tuning & RL for LLMs — AMD](08_Course_Fine_Tuning_RL_AMD.md): RLHF, eval-driven development, deployment; pair with 11–26.
- [Recruiter-specific distillation, evaluation and research](09_Recruiter_Knowledge_Distillation_Evaluation_and_Research.md): pair with 20, 21 and 26.
- [One-day revision, formula sheet and practice](10_One_Day_Revision_Formula_Sheet_and_Practice.md).
- [Original course masterclass orientation](00_START_HERE_HCLTech_LLM_Masterclass.md).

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
- All four original numbered files are byte-for-byte preserved, as are the four course guides and recruiter supplement. Two navigation/roadmap copies were updated inside this archive to reflect completion; earlier Library files are not changed.
- No complete private certification transcripts or confidential interview question list were available. Exact course/exam coverage is not guaranteed; examples and numbers are illustrative unless stated.
- GitHub and other capable viewers render Mermaid and math. A plain-text editor shows their source, plus runnable Python snippets.
- See [verification report](27_Question_Bank_Validation.md) for counts and checks.
