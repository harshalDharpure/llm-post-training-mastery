# Course 3 — Post-training of LLMs (Nexusflow / University of Washington)
## Independent interview master notes: SFT, DPO, online RL

This is a central course for the role. Its public description emphasizes the distinction between pretraining and post-training, with SFT, DPO and online RL to learn instruction following, tools and reasoning. The following is an original review and extension, not an official transcript.

## 1. Learn a complete experiment, not merely a trainer call
```mermaid
flowchart TD
 A[Base checkpoint and baseline eval] --> B[Curate demonstrations]
 B --> C[SFT]
 C --> D[Reference checkpoint]
 D --> E[Preference pairs]
 E --> F[DPO]
 C --> G[Prompts and online rollout]
 G --> H[Verifier or reward]
 H --> I[Online RL]
 I --> G
 F --> J[Held-out evaluation]
 I --> J
 J --> K[Deploy only passing checkpoints]
```

Continued pretraining updates language modeling on domain corpora. SFT teaches desired task behavior, DPO learns relative preferences, online RL samples current behavior and uses reward signals. None automatically improves all capabilities. Keep independent evaluation before collecting/tuning data.

## 2. Supervised fine-tuning (SFT)

### Objective and derivation
Given prompt x and target response y, $\pi_\theta(y|x)=\prod_{t=1}^T\pi_\theta(y_t|x,y_{<t})$. Maximum likelihood maximizes response probability, or minimizes:
$$
L_{SFT}=-\frac{\sum_{b,t}m_{b,t}\log\pi_\theta(y_{b,t}|x_b,y_{b,<t})}{\sum_{b,t}m_{b,t}}.
$$
Teacher forcing conditions on correct prefixes. Causal attention forbids future information; assistant-only loss mask excludes prompt labels but retains context. Some objectives supervise the whole sequence deliberately. Ensure intended EOS/EOT tokens are trained.

For token probabilities .8, .4, .5, mean NLL = -(ln .8 + ln .4 + ln .5)/3≈.61086 nats; PPL≈1.842.
Cross-entropy gradient w.r.t. logits: predicted probability minus one-hot target. A single correct token at probability .1 has loss 2.303.

### Data schema and validation
```json
{"messages":[{"role":"system","content":"Answer concisely."},{"role":"user","content":"What is GQA?"},{"role":"assistant","content":"Grouped-query attention shares key and value heads among groups of query heads."}]}
```
For tool-use SFT, use the checkpoint's tool-call serialization, validate JSON/schema and include tool results and final response. Include multi-turn, multi-domain, refusal/abstention and hard cases. Remove secrets, duplicates, unsupported conclusions and leakage. Split by provenance and near-duplicate cluster. Synthetic data should be verified, not blindly copied.

```text
sequence: [system] [user] [assistant-prefix] [target] [EOT] [PAD]
attention:   1        1          1              1      1     0
labels:    -100     -100        -100          ID     ID   -100
```
Role marker policy depends on template. Right padding common for training; left for padded decoder-only generation. If PAD=EOS use attention mask to ignore padding, not equality to EOS ID. Inspect fully rendered sequences; prompt/completion tokenization may not concatenate additively. Packing requires attention and loss boundaries.

### Core token-level implementation
```python
import torch
import torch.nn.functional as F

def completion_logps(logits,labels):
    # labels unshifted; masked labels = -100
    z=logits[:,:-1,:].float()
    y=labels[:,1:]
    valid=y!=-100
    if not valid.any(dim=1).all():
        raise ValueError("empty supervised completion")
    safe_y=y.masked_fill(~valid,0)
    lp=F.log_softmax(z,dim=-1).gather(-1,safe_y[...,None]).squeeze(-1)
    lp=lp.masked_fill(~valid,0.)
    return lp.sum(-1),valid.sum(-1)

def sft_loss(logits,labels):
    lp,n=completion_logps(logits,labels)
    return -lp.sum()/n.sum()
```
This is conceptual reference code, not memory-optimized: full vocab log-softmax can be expensive. Do not manually shift labels before a causal LM API that shifts internally.

### SFT hyperparameters and experiments
Illustrative starting ranges: full FT LR 1e-6–5e-5, LoRA LR 1e-4–2e-4; 1–3 epochs; warmup .03–.1; rank 8–64; clip norm1; length based on corpus/task; BF16 if supported. These are not prescriptions. Tune LR and training token budget before broad sweeps. Gradient accumulation: effective sequences = microbatch × accumulation × data-parallel workers; actual supervised token counts vary.

| Symptom | Investigation |
|---|---|
| Training/validation loss down, task score down | Wrong objective or eval, target quality, forgetting |
| Outputs echo prompt | Inspect template/mask/shift/empty responses |
| Never stops | EOT/EOS masking/config/truncation |
| Overfitting | Validation divergence, narrow duplicate data |
| OOM | Activation/sequence lengths, optimizer states, padding, sharding |
| No learning | Trainable parameters, gradient norms, LR schedule, adapter targets |
| High variance across runs | Larger budget, seeds, data mix and controlled comparison |

### Fine-tuning approaches
Full FT changes all weights. PEFT adapts fewer parameters and states. Soft prompt tuning learns virtual input embeddings; prefix tuning learns attention prefixes; adapters add lightweight modules; IA3 learns scaling vectors. LoRA is efficient and often mergeable. QLoRA quantizes frozen base weights; training remains higher-precision in key compute paths.

## 3. LoRA and QLoRA mathematics
For W∈R^(d_out×d_in), A∈R^(r×d_in), B∈R^(d_out×r):
$$W'=W+\frac{\alpha}{r}BA,qquad h=Wx+\frac{\alpha}{r}B(Ax).$$
r is rank, alpha scales update, dropout regularizes adapter input. Train A/B, freeze W. Standard random A, zero B starts with ΔW=0 and nonzero possible B gradient. For G=∂L/∂W', ∂L/∂A=cBᵀG and ∂L/∂B=cGAᵀ.

```mermaid
flowchart LR
 X[Input x] --> W[Frozen W]
 X --> A[Trainable A down-project]
 A --> B[Trainable B up-project]
 W --> S[Sum]
 B -->|alpha/r| S
 S --> Y[Output]
```

Trainable parameters r(d_in+d_out). A 4096×4096 matrix with rank16 has 131072 adapter params vs 16777216 full, 0.78125% of original. Rank increases adaptation capacity and cost, not necessarily quality. Q/K/V/O and MLP gate/up/down are candidate targets; inspect model named modules. Tune target sets with fixed training data.

**LoRA versus QLoRA:** QLoRA stores frozen weights in 4-bit NF4 (nonuniform codebook designed for approximately normal weights), may double-quantize quantization constants, and uses paged optimizers to address memory spikes. Dequantization allows computation in BF16/FP16 or other appropriate dtype. LoRA gradients/optimizer states only for adapters; activation memory still significant. Merging requires suitable higher-precision weight reconstruction or supported workflow; re-quantization can cause regression.

Variants: DoRA decomposes direction/magnitude; rsLoRA changes scaling (typically α/√r); AdaLoRA allocates rank adaptively; adapters/prefix/prompt tuning have other parameter paths. Compare measured quality, memory, portability and serving. Multiple adapters on a frozen base may be served separately; include adapter identity in KV cache keys.

### Illustrative HF workflow
APIs, module names, precision and quantization backend are version/hardware dependent; no GPU run claimed.
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
name="YOUR_CHECKPOINT"
tok=AutoTokenizer.from_pretrained(name)
base=AutoModelForCausalLM.from_pretrained(name)
cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    task_type="CAUSAL_LM")
model=get_peft_model(base,cfg)
model.print_trainable_parameters()
# Build validated collator with chat template and labels.
# Use training loop or compatible TRL SFTTrainer.
# Save adapter, tokenizer and base checkpoint revision.
```
For QLoRA configure compatible low-bit loading (e.g. BitsAndBytesConfig load_in_4bit and NF4), prepare model for k-bit training with PEFT and verify trainable count/gradients. Not all hardware supports every quantization library; test backend.

## 4. Preference data
```json
{"prompt":"Explain why KV cache is needed.","chosen":"It stores past keys and values, avoiding repeated projection and attention computation for previous positions.","rejected":"It stores every past query so the model never performs attention again."}
```
Both responses must answer same context. Label correctness, helpfulness, safety and format with clear rubric. Avoid answer-length or source artifacts correlating with preference; include hard negatives and ties handled explicitly. Split by prompt clusters. Human, AI (RLAIF), rule-generated and hybrid preferences have different biases. Measure annotator agreement and disagreement by domain.

## 5. DPO: derivation and numerical example
KL-regularized RL seeks $\max_\pi E_{y\sim\pi}[r(x,y)]-\beta KL(\pi||\pi_{ref})$. For fixed x and support, use Lagrange multiplier for sum π=1:
$r(y)-\beta(\log(\pi(y)/\pi_{ref}(y))+1)-\lambda=0$.
Rearrange:
$$\pi^*(y|x)=\frac{\pi_{ref}(y|x)e^{r(x,y)/\beta}}{Z(x)}.$$
So $r(x,y)=\beta\log(\pi^*/\pi_{ref})+\beta\log Z(x)$.
Bradley–Terry preference $P(y_w\succ y_l|x)=\sigma(r_w-r_l)$. Prompt-dependent log Z cancels. Replace π* with trainable π:
$$
L_{DPO}=-E\log\sigma(\beta[(\log\pi_w-\log\pi_l)-(\log\pi_{ref,w}-\log\pi_{ref,l})]).
$$

No separate learned reward/critic or online rollouts in standard offline DPO; reference still needed, but fixed log probabilities can be precomputed. The chosen/rejected sequence log probability is the sum over response tokens. Reference typically frozen SFT checkpoint.

Worked example: policy logp chosen=-2, rejected=-4; reference both=-3. Margin=2, β=.1; loss=softplus(-.2)=.598139. At initial identical policy/ref margin=0, loss=ln2=.693147. Gradient w.r.t margin = -βσ(-β margin). Larger β affects logit scaling and implicit KL trade-off; don't assume empirical behavior monotonic.

```python
import torch.nn.functional as F
def dpo_loss(policy_chosen,policy_rejected,ref_chosen,ref_rejected,beta=.1):
    margin=(policy_chosen-policy_rejected)-(ref_chosen-ref_rejected)
    return -F.logsigmoid(beta*margin).mean()
```
Logprobs must be aligned, same prompts/templates, properly masked, no grads through reference. DPO may lower BOTH chosen and rejected absolute log probabilities, provided relative margin rises. Track absolute likelihoods, preference accuracy, reference drift, response length, generation quality and regressions.

### Variants
| Method | Distinguishing idea |
|---|---|
| DPO | Offline paired implicit reward and reference |
| IPO | Alternative preference objective (squared target margin in common form) |
| KTO | Desirable/undesirable examples, not necessarily paired |
| ORPO | SFT plus odds-ratio preference term, no separate reference in standard form |
| SimPO | Reference-free length-normalized preference scoring with margin |
| Online DPO | Refresh pairs sampled from evolving policy |
| RLAIF | AI feedback (can feed RL or preference objectives) |
| Rejection sampling | Select good sampled responses; SFT on accepted responses |

Choose method by available feedback, reference burden, diversity, exploration and cost. Do not conflate DPO with reward-model training: DPO updates language policy directly; RM predicts preference.

## 6. Online reinforcement learning
Sample responses from current/behavior policy, compute verifier or learned reward, estimate advantages, optimize policy, refresh samples. This can address distribution mismatch/exposure bias of offline datasets.
```mermaid
flowchart LR
 A[Policy checkpoint] --> B[Generate rollouts]
 B --> C[Reward/verifier]
 C --> D[Advantage and log-prob]
 D --> E[Policy update]
 E --> A
```
For mathematics, code (sandboxed tests), SQL or structured formats, verifiable reward can remove need for a learned RM. Reward feedback is only as reliable as verifier. For subjective preference, human/model judgments may be needed. PPO/GRPO formulas, GAE and RL failure modes are covered in Course 4.

## 7. Interview rapid questions
**Why SFT before DPO?** Establish instruction behavior and quality reference; DPO comparisons then refine preferences. Not always mandatory if checkpoint already instruction-tuned.
**Why is DPO often cheaper than PPO?** No separately trained critic/RM or fresh online rollouts for standard method. Reference score computation still costly.
**What if DPO loss improves but actual accuracy worsens?** Check pairs, masks, length bias, reference mismatch, overfit and absolute logp. Evaluate generated outputs not only pair loss.
**Does general preference optimization teach missing knowledge?** It can influence behavior/capability through examples but not guarantee factual knowledge; use targeted data/retrieval.
**Why reference policy?** Regularizes deviations through the reference-relative formulation and defines baseline behavior.
**When prefer RLVR?** Reliable objective verifier and exploration needed, e.g. unit-tested code. Sparse rewards require enough useful rollouts.
**When prefer DPO?** Curated comparisons, limited compute, subjective preferences, no dependable online reward.
**Why is sequence length important?** Summed log probabilities scale with token count; pair construction and normalization affect objective and bias.
**What does catastrophic forgetting mean?** New adaptation degrades previous abilities. Use restrained LR, data mix/replay, PEFT, reference constraints and multi-domain eval.

## Sources and papers
[Course announcement](https://community.deeplearning.ai/t/new-course-enroll-in-post-training-of-llms/848544)
[LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [DPO](https://arxiv.org/abs/2305.18290) · [IPO](https://arxiv.org/abs/2310.12036) · [KTO](https://arxiv.org/abs/2402.01306) · [ORPO](https://arxiv.org/abs/2403.07691) · [SimPO](https://arxiv.org/abs/2405.14734) · [TRL](https://huggingface.co/docs/trl/)
