# LLM Post-Training Mastery

An open-source study and engineering guide for training, evaluating, and serving language models. It combines 2,000 numbered interview questions with worked examples, diagrams, and engineering playbooks.

[Start here](docs/start-here.md) · [Math animations](docs/animations.md) · [Engineering playbooks](docs/engineering/README.md) · [Question bank](docs/interview/question-bank.md) · [How to contribute](CONTRIBUTING.md) · [MIT License](LICENSE)

[![Animated softmax example showing how temperature changes the next-token probabilities for three fixed scores](assets/animations/softmax-temperature.gif)](docs/animations.md#1-softmax-and-temperature)

Watch temperature sharpen or flatten a next-token distribution, then explore why token counts change average loss and how PPO clips a policy update. [Math animation gallery](docs/animations.md)

**Try the paired evaluation lab.** Run a small Python example that compares two systems on the same questions and explains why questions from one source should stay together when estimating uncertainty. [Run the lab](docs/engineering/reproducible-experiments.md#run-the-local-lab)

---

## What is inside?

| Resource | Coverage |
|---|---:|
| Numbered interview questions with answers | **2,000** |
| Question modules | **20** |
| Independent certification study guides | **4** |
| Engineering playbooks | RAG, tool calling, experiments, serving, human feedback |
| Runnable examples | Standalone Python examples and chapter labs |
| Math animations | Softmax temperature, token-average loss, PPO clipping |

The question bank starts with language modeling and Transformers, then covers training, alignment, evaluation, and deployment. Answer depth varies by chapter. The worked examples and labs help you practice explaining, calculating, and debugging the concepts.

## Start here

- [Detailed one-day interview deep dive](docs/interview/interview-deep-dive.md) — worked explanations, calculations, diagnostics and mock questions.
- [Master index — all 2,000 questions](docs/interview/question-bank.md)
- [Learning orientation and course overview](docs/start-here.md)
- [Formula sheet and one-day revision plan](docs/interview/formula-sheet-and-practice.md)
- [Distillation, evaluation and research engineering supplement](docs/interview/distillation-evaluation-and-research.md)
- [Question bank verification report](docs/project/validation-history.md)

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
| 001–050 | 50 | [LLM fundamentals](docs/foundations/llm-fundamentals.md) | Language modeling, attention, generation |
| 051–100 | 50 | [Advanced Transformer internals](docs/foundations/transformer-internals.md) | RoPE, ALiBi, KV cache, FlashAttention, MoE |
| 101–150 | 50 | [Tokenization and embeddings](docs/foundations/tokenization-and-embeddings.md) | BPE, WordPiece, Unigram, padding, chat templates |
| 151–200 | 50 | [Embeddings and training mathematics](docs/foundations/embeddings-and-training-math.md) | Contrastive learning, InfoNCE, gradients, KL, Adam |
| 201–275 | 75 | [Training math and optimization](docs/training/optimization-and-training-math.md) | Stability, schedulers, clipping, optimization |
| 276–425 | 150 | [Supervised fine-tuning](docs/training/supervised-fine-tuning.md) | Assistant masking, loss, packing, generalization |
| 426–525 | 100 | [Training and synthetic data](docs/training/training-and-synthetic-data.md) | Curation, deduplication, leakage, verification |
| 526–675 | 150 | [LoRA, QLoRA and PEFT](docs/training/parameter-efficient-fine-tuning.md) | Low-rank adaptation, memory and debugging |
| 676–750 | 75 | [RL fundamentals](docs/alignment/reinforcement-learning-fundamentals.md) | MDPs, returns, advantages, policy gradients |
| 751–875 | 125 | [RLHF and reward modeling](docs/alignment/reward-modeling-and-rlhf.md) | Preference labels, reward objectives, KL, reward hacking |
| 876–975 | 100 | [PPO and actor-critic](docs/alignment/ppo-and-policy-gradients.md) | Clipped objective, GAE, rollout policy, critic |
| 976–1100 | 125 | [DPO and preference optimization](docs/alignment/direct-preference-optimization.md) | Direct preference loss, reference policy, variants |
| 1101–1200 | 100 | [GRPO, RLVR and reasoning](docs/alignment/grpo-and-verifiable-rewards.md) | Group-relative advantages, verifiers, exploration |
| 1201–1350 | 150 | [Knowledge distillation](docs/training/knowledge-distillation.md) | Soft targets, temperature, teacher–student learning |
| 1351–1500 | 150 | [Evaluation, benchmarks and safety](docs/evaluation/evaluation-benchmarks-and-safety.md) | Metrics, statistical comparisons, judge bias, gates |
| 1501–1625 | 125 | [vLLM inference](docs/serving/vllm-inference.md) | Paged KV, batching, scheduling, speculative decoding |
| 1626–1700 | 75 | [Quantization and compression](docs/serving/quantization-and-compression.md) | INT4/INT8, NF4, FP8, GPTQ, AWQ, sparsity |
| 1701–1800 | 100 | [Distributed training and GPU optimization](docs/training/distributed-training.md) | DDP, FSDP, ZeRO, TP, PP, profiling |
| 1801–1875 | 75 | [Accuracy and memory tuning](docs/evaluation/accuracy-and-memory-tuning.md) | Hallucination, grounding, SQL, retrieval, abstention |
| 1876–2000 | 125 | [Research and system design](docs/engineering/research-and-system-design.md) | Architecture, ablations, debugging, release decisions |
| **Total** | **2,000** | | |

## Course guides

Independent study notes supplementing the question bank. These guides are not official course transcripts, exam dumps, or endorsements by the course providers.

| Study guide | Key areas |
|---|---|
| [Improving Accuracy of LLM Applications — Lamini / Meta](docs/courses/improving-llm-accuracy.md) | Accuracy, memory tuning, hallucinations, reflection and structured tasks |
| [Fast & Efficient LLM Inference with vLLM — Red Hat](docs/courses/efficient-llm-inference.md) | KV memory, batching, inference throughput and latency |
| [Post-training of LLMs — Nexusflow / University of Washington](docs/courses/llm-post-training.md) | SFT, preference optimization and online RL |
| [Fine-tuning & RL for LLMs — AMD](docs/courses/fine-tuning-and-reinforcement-learning.md) | Fine-tuning, alignment, reward modeling, evaluation and deployment |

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
\mathbb E_t\left[\min\left(\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\right)\right]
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
| 60 min | Transformers, tokenization, training math | Derive causal attention and cross-entropy using the [foundations chapters](docs/foundations) |
| 60 min | SFT and training data | Inspect the loss mask in the [SFT lab](docs/training/supervised-fine-tuning.md) |
| 45 min | LoRA / QLoRA | Calculate parameters and memory with the [PEFT chapter](docs/training/parameter-efficient-fine-tuning.md) |
| 90 min | RLHF, reward modeling, PPO | Derive returns and clipped loss using the [alignment chapters](docs/alignment) |
| 60 min | DPO, GRPO and RLVR | Explain [preference optimization](docs/alignment/direct-preference-optimization.md) and [group advantages](docs/alignment/grpo-and-verifiable-rewards.md) |
| 60 min | Distillation and evaluation | Explain KL and design [evaluation gates](docs/engineering/reproducible-experiments.md) |
| 45 min | vLLM and compression | Calculate KV capacity with the [serving chapters](docs/serving) |
| 60 min | Accuracy and system design | Answer the [system design scenarios](docs/engineering/research-and-system-design.md) |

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

The chapters below contain standalone Python exercises with assertions. Use them to check how the math behaves on small examples.

| Exercise | Study chapter |
|---|---|
| Stable log-softmax and gradient clipping | [Training math](docs/training/optimization-and-training-math.md) |
| Causal LM loss with completion masks and variable token counts | [SFT](docs/training/supervised-fine-tuning.md) |
| Training/evaluation leakage detection | [Training data](docs/training/training-and-synthetic-data.md) |
| LoRA parameter count and merged vs. unmerged parity | [PEFT](docs/training/parameter-efficient-fine-tuning.md) |
| Discounted returns and policy gradients | [RL fundamentals](docs/alignment/reinforcement-learning-fundamentals.md) |
| Bradley–Terry preference likelihood | [Reward modeling](docs/alignment/reward-modeling-and-rlhf.md) |
| PPO clipping for positive and negative advantages | [PPO](docs/alignment/ppo-and-policy-gradients.md) |
| DPO loss and chosen/rejected sign checks | [DPO](docs/alignment/direct-preference-optimization.md) |
| Group-relative advantage normalization | [GRPO](docs/alignment/grpo-and-verifiable-rewards.md) |
| Temperature-scaled knowledge distillation | [Distillation](docs/training/knowledge-distillation.md) |
| Paired bootstrap and model comparison | [Evaluation](docs/evaluation/evaluation-benchmarks-and-safety.md) |
| KV cache capacity and block allocation calculations | [vLLM](docs/serving/vllm-inference.md) |
| Symmetric quantization and effective bit width | [Quantization](docs/serving/quantization-and-compression.md) |
| DDP token weighting and memory accounting | [Distributed training](docs/training/distributed-training.md) |
| Oracle-context RAG and selective accuracy | [Accuracy](docs/evaluation/accuracy-and-memory-tuning.md) |
| Research capstone and deployment release gates | [System design](docs/engineering/research-and-system-design.md) |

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

| Path | Material |
|---|---|
| [Foundations](docs/foundations) | Transformers, tokenization, embeddings, and training math |
| [Training](docs/training) | SFT, PEFT, data, distillation, and distributed optimization |
| [Alignment](docs/alignment) | RL fundamentals, reward modeling, PPO, DPO, and GRPO |
| [Evaluation](docs/evaluation) | Benchmarks, safety, accuracy, and memory tuning |
| [Serving](docs/serving) | vLLM, quantization, and inference performance |
| [Engineering](docs/engineering) | Production playbooks and research system design |
| [Courses](docs/courses) and [Interview](docs/interview) | Independent learning guides, formula sheet, and the question index |
| [Examples](examples) | Runnable exercises |
| [Animations](animations) | Manim sources and renderer |

## Quality and limitations

- Numbering from Q1 to Q2000 was structurally verified, with each integer present exactly once.
- Exact normalized question duplicates were not found. Related concepts intentionally recur in distinct scenarios.
- Sixteen standard-library examples were executed; five PyTorch implementation sketches were syntax-checked. Existing course code was preserved, not rerun.
- No full GPU/NPU model-training run, independent semantic-duplicate audit, or complete production benchmark was performed.
- All illustrative calculations and engineering scenarios should be validated against the actual model, framework, data and hardware before production use.
- This is an independent educational resource, not proprietary interview material, official certification content, or an employment guarantee. Company and course names identify study context only.

For validation details, see the [verification report](docs/project/validation-history.md).

## Contributing

Start with a correction, a clearer explanation, a checked numerical example, or a new topic proposal. Fork the repository and open a pull request, or use an issue if the change needs discussion. [Contribution guide](CONTRIBUTING.md) · [Open an issue](https://github.com/harshalDharpure/llm-post-training-mastery/issues/new/choose)

## License

The repository's original notes and example code are available under the MIT License. Linked external resources have their own terms. [MIT License](LICENSE)
