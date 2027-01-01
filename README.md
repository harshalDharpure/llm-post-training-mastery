# LLM Post-Training Mastery

**2,000 interview questions · Transformer internals · Fine-tuning · RLHF · Preference optimization · Distillation · Evaluation · Efficient inference**

A structured, engineering-first study resource for anyone preparing for LLM research, AI engineering, NLP, model alignment, inference optimization, or machine learning systems interviews. Learn to explain the mathematics, implement the core ideas, diagnose failures, and defend technical decisions in production.

[Start learning](#start-here) · [Question bank](#complete-question-bank) · [Course guides](#course-guides) · [Study roadmap](#study-roadmap) · [Research papers](#research-papers)

---

## What is inside?

| Resource | Coverage |
|---|---:|
| Numbered interview questions with answers | **2,000** |
| Question modules | **20** |
| Independent certification study guides | **4** |
| Newly authored five-angle topic groups | **360** |
| Mermaid diagrams in the study pack | **42** |
| Executed standalone Python labs | **16** |
| PyTorch implementation sketches | **5** (syntax-checked only) |

The resource starts with language modeling and Transformers, progresses through training objectives and alignment algorithms, and finishes with model deployment, benchmarking, and research engineering. It is designed for understanding rather than memorization. Answers are compact enough for interview revision; worked calculations and laboratory sections build deeper understanding.

## Start here

- [Detailed one-day interview deep dive](28_Interview_Deep_Dive.md) — worked explanations, calculations, diagnostics and mock questions across the four course themes and recruiter requirements.
- [Master index — all 2,000 questions](00_HCLTech_2000_Question_Bank_Index.md)
- [Learning orientation and course overview](00_START_HERE_HCLTech_LLM_Masterclass.md)
- [Formula sheet and one-day revision plan](10_One_Day_Revision_Formula_Sheet_and_Practice.md)
- [Distillation, evaluation and research engineering supplement](09_Recruiter_Knowledge_Distillation_Evaluation_and_Research.md)
- [Question bank verification report](27_Question_Bank_Validation.md)

**New to LLMs?** Begin with questions 1–275, then learn supervised fine-tuning, PEFT, and the foundations of reinforcement learning.

**Preparing for post-training interviews?** Prioritize Q276–425, Q526–675, Q751–1200, and Q1201–1500.

**Working in inference or model deployment?** Prioritize Q51–100, Q1501–1800, and Q1876–2000.

## The LLM engineering lifecycle

The following is a conceptual workflow, not a claim that every model must pass through every method. Choose an alignment strategy using the identified capability gap, available supervision, compute, and independent evaluation.

```mermaid
flowchart TD
    A["Pretrained Transformer"] --> B["Baseline evaluation"]
    B --> C["Curated data and error analysis"]
    C --> D["SFT: full tuning or PEFT"]
    D --> E{"Additional alignment needed?"}
    E -->|"Comparative feedback"| F["DPO and preference variants"]
    E -->|"Learned reward"| G["Reward model + PPO"]
    E -->|"Verifiable reward"| H["GRPO / RLVR"]
    E -->|"No"| I["Independent evaluation"]
    F --> I
    G --> I
    H --> I
    I --> J{"Release gates passed?"}
    J -->|"No"| C
    J -->|"Yes"| K["Optional distillation / compression"]
    K --> L["Serving and inference benchmarks"]
    L --> M["Canary rollout and monitoring"]
    M -->|"Failure analysis"| B
```

## Complete question bank

Every range is inclusive. The first four modules contain the foundational 200 questions; the remaining sixteen contain the 1,800-question extension.

| Range | Questions | Chapter | Core subjects |
|---|---:|---|---|
| 001–050 | 50 | [LLM fundamentals](01_Questions_001-050_LLM_Fundamentals.md) | Language modeling, attention, generation |
| 051–100 | 50 | [Advanced Transformer internals](02_Questions_051-100_Advanced_Transformer.md) | RoPE, ALiBi, KV cache, FlashAttention, MoE |
| 101–150 | 50 | [Tokenization and embeddings](03_Questions_101-150_Tokenization_and_Embeddings.md) | BPE, WordPiece, Unigram, padding, chat templates |
| 151–200 | 50 | [Embeddings and training mathematics](04_Questions_151-200_Embeddings_and_Training_Math.md) | Contrastive learning, InfoNCE, gradients, KL, Adam |
| 201–275 | 75 | [Training math and optimization](11_Training_Math_Optimization.md) | Stability, schedulers, clipping, optimization |
| 276–425 | 150 | [Supervised fine-tuning](12_Supervised_Fine_Tuning.md) | Assistant masking, loss, packing, generalization |
| 426–525 | 100 | [Training and synthetic data](13_Data_and_Synthetic_Data.md) | Curation, deduplication, leakage, verification |
| 526–675 | 150 | [LoRA, QLoRA and PEFT](14_LoRA_QLoRA_PEFT.md) | Low-rank adaptation, memory and debugging |
| 676–750 | 75 | [RL fundamentals](15_RL_Fundamentals.md) | MDPs, returns, advantages, policy gradients |
| 751–875 | 125 | [RLHF and reward modeling](16_RLHF_Reward_Modeling.md) | Preference labels, reward objectives, KL, reward hacking |
| 876–975 | 100 | [PPO and actor-critic](17_PPO_Policy_Gradients.md) | Clipped objective, GAE, rollout policy, critic |
| 976–1100 | 125 | [DPO and preference optimization](18_DPO_Preference_Optimization.md) | Direct preference loss, reference policy, variants |
| 1101–1200 | 100 | [GRPO, RLVR and reasoning](19_GRPO_RLVR_Reasoning.md) | Group-relative advantages, verifiers, exploration |
| 1201–1350 | 150 | [Knowledge distillation](20_Knowledge_Distillation.md) | Soft targets, temperature, teacher–student learning |
| 1351–1500 | 150 | [Evaluation, benchmarks and safety](21_Evaluation_Benchmarks_Safety.md) | Metrics, statistical comparisons, judge bias, gates |
| 1501–1625 | 125 | [vLLM inference](22_vLLM_Inference.md) | Paged KV, batching, scheduling, speculative decoding |
| 1626–1700 | 75 | [Quantization and compression](23_Quantization_Compression.md) | INT4/INT8, NF4, FP8, GPTQ, AWQ, sparsity |
| 1701–1800 | 100 | [Distributed training and GPU optimization](24_Distributed_Training_GPU.md) | DDP, FSDP, ZeRO, TP, PP, profiling |
| 1801–1875 | 75 | [Accuracy and memory tuning](25_Accuracy_Memory_Tuning.md) | Hallucination, grounding, SQL, retrieval, abstention |
| 1876–2000 | 125 | [Research and system design](26_Research_System_Design.md) | Architecture, ablations, debugging, release decisions |
| **Total** | **2,000** | | |

## Course guides

Independent study notes supplementing the question bank. These guides are not official course transcripts, exam dumps, or endorsements by the course providers.

| Study guide | Key areas |
|---|---|
| [Improving Accuracy of LLM Applications — Lamini / Meta](05_Course_Improving_Accuracy_Lamini_Meta.md) | Accuracy, memory tuning, hallucinations, reflection and structured tasks |
| [Fast & Efficient LLM Inference with vLLM — Red Hat](06_Course_Fast_Efficient_vLLM_RedHat.md) | KV memory, batching, inference throughput and latency |
| [Post-training of LLMs — Nexusflow / University of Washington](07_Course_Post_Training_Nexusflow_UW.md) | SFT, preference optimization and online RL |
| [Fine-tuning & RL for LLMs — AMD](08_Course_Fine_Tuning_RL_AMD.md) | Fine-tuning, alignment, reward modeling, evaluation and deployment |

## Essential equations to know

### Supervised fine-tuning

The objective is masked next-token cross-entropy over the intended supervised labels.

$$
\mathcal{L}_{\mathrm{SFT}}=-\frac{\sum_t m_t \log p_\theta(y_t\mid x,y_{<t})}{\sum_t m_t}
$$

### Low-rank adaptation

Freeze the original weight matrix and train low-rank factors:

$$
W_{\mathrm{eff}}=W_0+\frac{\alpha}{r}BA
$$

### Direct preference optimization

For chosen and rejected responses and a frozen reference, define the policy log-probability gap as the chosen log-probability minus the rejected log-probability.

$$
\mathcal L_{\mathrm{DPO}}=-\log\sigma\left(\beta(\Delta_\theta-\Delta_{\mathrm{ref}})\right)
$$

### Proximal policy optimization

With policy ratio $\rho_t$, advantage $A_t$, and clipping threshold $\epsilon$, the actor maximizes:

$$
\mathbb E_t\left[\min\left(\rho_t A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\right)\right]
$$

### Knowledge distillation

A conventional temperature-scaled objective combines soft teacher distributions and supervised targets:

$$
\mathcal L_{\mathrm{KD}} = \alpha T^2 D_{\mathrm{KL}}(q_T\Vert p_T)
 +(1-\alpha)\mathcal L_{\mathrm{SFT}}
$$

### KV cache memory

For a decoder with $L$ layers, $H_{kv}$ key-value heads, head dimension $d_h$, $N$ active cached tokens, and $b$ bytes per scalar:

$$
M_{\mathrm{KV}} = 2 L H_{kv} d_h N b
$$

This excludes allocator overhead, scales, padding, weights, and workspaces. As an example, a 32-layer GQA model with eight KV heads, head size 128, BF16 KV, and 4,096 cached tokens uses **512 MiB** of theoretical cache per sequence.

## Inference engine architecture

```mermaid
flowchart TD
    A["Client requests"] --> B["Tokenizer and admission"]
    B --> C["Continuous batching scheduler"]
    C --> D["Prefill / decode execution"]
    D <--> E["Paged KV cache"]
    D --> F["Logits and sampler"]
    F --> G["Streaming response"]
    F --> C
    H["Metrics: TTFT, TPOT, throughput, memory"] -.-> C
    H -.-> D
```

Inference and post-training are closely related. Model architecture, tokenizer identity, fine-tuning choices, adapter merging, quantization, and evaluation all affect deployability. Benchmark end-to-end performance under realistic context lengths, concurrency, and quality requirements.

## Study roadmap

### One-day interview sprint

Approximately eight hours of focused revision, excluding breaks. Spend less time reading and more time explaining trade-offs aloud.

| Time | Topic | Action |
|---|---|---|
| 60 min | Transformers, tokenization, training math | Review 01–04 and 11; derive attention and CE |
| 60 min | SFT and training data | Review 12–13; inspect causal masks |
| 45 min | LoRA / QLoRA | Review 14; calculate parameters and memory |
| 90 min | RLHF, reward modeling, PPO | Review 15–17; derive returns and clipped loss |
| 60 min | DPO, GRPO and RLVR | Review 18–19; explain preference and group advantages |
| 60 min | Distillation and evaluation | Review 20–21; explain KL and evaluation gates |
| 45 min | vLLM and compression | Review 22–24; calculate KV capacity |
| 60 min | Accuracy and system design | Review 25–26; answer mock scenarios |

### Four-week mastery plan

| Week | Objective | Reading and practice |
|---|---|---|
| 1 | Foundations and SFT | Q1–525; derive objectives, inspect tokenization and labels |
| 2 | Efficient tuning and alignment | Q526–1100; compare LoRA, QLoRA, RLHF, PPO and DPO |
| 3 | Reasoning, distillation and evaluation | Q1101–1500; design a verifier and a clean eval suite |
| 4 | Serving and research engineering | Q1501–2000; size memory, benchmark, design a release |

For each concept, practise five angles:

1. State the concept in one sentence.
2. Explain the underlying mechanism and derive the objective where useful.
3. Solve a numerical example or apply it to a scenario.
4. Identify a likely failure mode and diagnose it systematically.
5. Propose a measurable engineering experiment or design decision.

## Practical laboratories

The question modules numbered 11–26 contain standalone Python examples with assertions. The following are suggested exercises to implement or extend those examples; they are not a separate tested production codebase.

| Exercise | Study chapter |
|---|---|
| Stable log-softmax and gradient clipping | 11 |
| Causal LM loss with completion masks and variable token counts | 12 |
| Training/evaluation leakage detection | 13 |
| LoRA parameter count and merged vs. unmerged parity | 14 |
| Discounted returns and policy gradients | 15 |
| Bradley–Terry preference likelihood | 16 |
| PPO clipping for positive and negative advantages | 17 |
| DPO loss and chosen/rejected sign checks | 18 |
| Group-relative advantage normalization | 19 |
| Temperature-scaled knowledge distillation | 20 |
| Paired bootstrap and model comparison | 21 |
| KV cache capacity and block allocation calculations | 22 |
| Symmetric quantization and effective bit width | 23 |
| DDP token weighting and memory accounting | 24 |
| Oracle-context RAG and selective accuracy | 25 |
| Research capstone and deployment release gates | 26 |

**Run the examples:** copy an individual standard-library Python code block into a local file such as `lab.py` and execute:

```bash
python3 lab.py
```

The additional PyTorch sketches require a compatible PyTorch installation, and full model training requires suitable model weights, datasets and hardware. Review the code and understand its assumptions before adapting it to real systems.

## Interview scenarios to practise

- SFT loss decreases, but held-out instruction-following accuracy deteriorates. How do you isolate the cause?
- Your LoRA adapters have no apparent gradient. What do you inspect before changing rank or learning rate?
- RLHF reward increases while independent human preference falls. How do you diagnose reward overoptimization?
- DPO starts at a loss of approximately $\log 2$. When is that expected, and how can you confirm that gradients are correct?
- GRPO produces groups with identical rewards. What learning signal remains, and what should you investigate?
- You need to distill a stronger teacher into a smaller deployment model. How do verified training targets, temperature, tokenizer compatibility and evaluation interact?
- A 4-bit model still runs out of memory during inference. How do you account for KV cache, concurrency and workspaces?
- A serving system experiences high time to first token and poor tail latency. Which scheduler and cache metrics should you instrument?
- An enterprise assistant must answer with verified evidence, remain within a fixed accelerator memory budget, and meet latency SLOs. Design the complete research-to-production workflow.

The goal is to demonstrate a defensible technical thought process: **clarify → derive → implement → measure → debug → decide**.

## Research papers

Read primary papers for objective definitions, assumptions, ablations and limitations. Use current documentation for the exact software version you install.

| Area | Recommended paper |
|---|---|
| Transformer | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Instruction following / RLHF | [InstructGPT](https://arxiv.org/abs/2203.02155) |
| Parameter-efficient fine-tuning | [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314) |
| Policy optimization | [PPO](https://arxiv.org/abs/1707.06347) |
| Direct preference learning | [DPO](https://arxiv.org/abs/2305.18290) |
| Group-relative optimization | [DeepSeekMath](https://arxiv.org/abs/2402.03300) |
| Knowledge distillation | [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) |
| Attention kernels | [FlashAttention](https://arxiv.org/abs/2205.14135) |
| Efficient serving | [PagedAttention](https://arxiv.org/abs/2309.06180), [vLLM documentation](https://docs.vllm.ai/) |
| Speculative decoding | [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) |

## Repository organization

Place all Markdown files from the study pack at the same level as this README so that relative chapter links work.

```text
llm-post-training-mastery/
├── README.md
├── 00_HCLTech_2000_Question_Bank_Index.md
├── 00_START_HERE_HCLTech_LLM_Masterclass.md
├── 01_Questions_001-050_LLM_Fundamentals.md
├── 02_Questions_051-100_Advanced_Transformer.md
├── 03_Questions_101-150_Tokenization_and_Embeddings.md
├── 04_Questions_151-200_Embeddings_and_Training_Math.md
├── 05_Course_Improving_Accuracy_Lamini_Meta.md
├── 06_Course_Fast_Efficient_vLLM_RedHat.md
├── 07_Course_Post_Training_Nexusflow_UW.md
├── 08_Course_Fine_Tuning_RL_AMD.md
├── 09_Recruiter_Knowledge_Distillation_Evaluation_and_Research.md
├── 10_One_Day_Revision_Formula_Sheet_and_Practice.md
├── 11_Training_Math_Optimization.md
├── ...
├── 26_Research_System_Design.md
└── 27_Question_Bank_Validation.md
```

## Quality and limitations

- Numbering from Q1 to Q2000 was structurally verified, with each integer present exactly once.
- Exact normalized question duplicates were not found. Related concepts intentionally recur in distinct scenarios.
- Sixteen standard-library examples were executed; five PyTorch implementation sketches were syntax-checked. Existing course code was preserved, not rerun.
- No full GPU/NPU model-training run, independent semantic-duplicate audit, or complete production benchmark was performed.
- All illustrative calculations and engineering scenarios should be validated against the actual model, framework, data and hardware before production use.
- This is an independent educational resource, not proprietary interview material, official certification content, or an employment guarantee. Company and course names identify study context only.

For validation details, see the [verification report](27_Question_Bank_Validation.md).

## Contributing

Contributions that improve technical correctness, derivations, examples, tests, accessibility and research references are welcome if the repository owner enables contributions.

For a proposed correction or addition:

1. Reference a chapter and question number.
2. Explain the issue and the corrected reasoning.
3. Include a minimal reproducible example, numerical check, or primary reference when appropriate.
4. Keep question numbers stable, avoid duplicated content, and preserve readable Markdown.
5. Clearly label untested code and illustrative benchmark figures.

Do not submit confidential employer material, private course transcripts, leaked interview questions, API keys, datasets without permission, or fabricated benchmark results.

## License

No license is included by default. The repository owner should choose and add an appropriate license before granting reuse or redistribution rights, after checking the rights and permissions for all included materials.

---

If this resource helps you understand LLM engineering, consider starring the repository, sharing a useful chapter with a colleague, or contributing a technically accurate correction.
