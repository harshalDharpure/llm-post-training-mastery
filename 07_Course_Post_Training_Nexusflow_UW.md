# Course 3 — Post-training of LLMs (Nexusflow / University of Washington)
## Independent interview master notes: SFT, DPO, online RL

This is a central course for the role. Its public description emphasizes the distinction between pretraining and post-training, with SFT, DPO and online RL to learn instruction following, tools and reasoning. The following is an original review and extension, not an official transcript.

## 1. Learn a complete experiment, not merely a trainer call

```mermaid
flowchart TD
 A["Base checkpoint and baseline eval"] --> B["Curate demonstrations"]
 B --> C["SFT"]
 C --> D["Reference checkpoint"]
 D --> E["Preference pairs"]
 E --> F["DPO"]
 C --> G["Prompts and online rollout"]
 G --> H["Verifier or reward"]
 H --> I["Online RL"]
 I --> G
 F --> J["Held-out evaluation"]
 I --> J
 J --> K["Deploy only passing checkpoints"]
```

Continued pretraining updates language modeling on domain corpora. SFT teaches desired task behavior, DPO learns relative preferences, online RL samples current behavior and uses reward signals. None automatically improves all capabilities. Keep independent evaluation before collecting/tuning data.

## 2. Supervised fine-tuning (SFT)

### Objective and derivation
Given prompt x and target response y, $\pi_\theta(y\mid x)=\prod_{t=1}^T\pi_\theta(y_t\mid x,y_{<t})$. Maximum likelihood maximizes response probability, or minimizes:

$$
L_{SFT}=-\frac{\sum_{b,t}m_{b,t}\log\pi_\theta(y_{b,t}\mid x_b,y_{b,<t})}{\sum_{b,t}m_{b,t}}.
$$

Teacher forcing conditions on correct prefixes. Causal attention forbids future information; assistant-only loss mask excludes prompt labels but retains context. Some objectives supervise the whole sequence deliberately. Ensure intended EOS/EOT tokens are trained.

For completion token probabilities $(0.8,0.4,0.5)$, the mean negative log-likelihood is $-\tfrac13(\ln0.8+\ln0.4+\ln0.5)\approx0.61086$ nats, and perplexity is $e^{0.61086}\approx1.842$.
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
Let $W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$, $A\in\mathbb R^{r\times d_{\mathrm{in}}}$ and $B\in\mathbb R^{d_{\mathrm{out}}\times r}$.

$$
W'=W+\frac{\alpha}{r}BA,qquad h=Wx+\frac{\alpha}{r}B(Ax).
$$

Rank $r$ controls adapter capacity and $\alpha$ sets the update scale. The base weights are frozen while $A$ and $B$ are trained. Random $A$ with zero $B$ gives $\Delta W=0$ initially. With $G=\partial\mathcal L/\partial W'$ and $c=\alpha/r$, the gradients are $\partial\mathcal L/\partial A=cB^\top G$ and $\partial\mathcal L/\partial B=cGA^\top$.

```mermaid
flowchart LR
 X["Input x"] --> W["Frozen W"]
 X --> A["Trainable A down-project"]
 A --> B["Trainable B up-project"]
 W --> S["Sum"]
 B -->|"alpha/r"| S
 S --> Y["Output"]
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
At fixed $x$, KL-regularized RL maximizes $\mathbb E_{y\sim\pi}[r(x,y)]-\beta D_{\mathrm{KL}}(\pi(\cdot\mid x)\Vert\pi_{\mathrm{ref}}(\cdot\mid x))$. A Lagrange multiplier enforces $\sum_y\pi(y\mid x)=1$.
$r(y)-\beta(\log(\pi(y)/\pi_{ref}(y))+1)-\lambda=0$.
Rearrange:

$$
\pi^*(y\mid x)=\frac{\pi_{ref}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
$$

So $r(x,y)=\beta\log(\pi^*/\pi_{ref})+\beta\log Z(x)$.
For prompt $x$ and responses $y_w$ (chosen) and $y_l$ (rejected), Bradley–Terry gives the probability of preferring the chosen response as $P(\mathrm{choose}\ y_w\mid x,y_w,y_l)=\sigma(r_w-r_l)$. Prompt-dependent log Z cancels. Replace π* with trainable π:

$$
L_{DPO}=-E\log\sigma(\beta[(\log\pi_w-\log\pi_l)-(\log\pi_{ref,w}-\log\pi_{ref,l})]).
$$

No separate learned reward/critic or online rollouts in standard offline DPO; reference still needed, but fixed log probabilities can be precomputed. The chosen/rejected sequence log probability is the sum over response tokens. Reference typically frozen SFT checkpoint.

For policy log probabilities $(-2,-4)$ and reference log probabilities $(-3,-3)$, the unscaled preference margin is $2$. With $\beta=0.1$, the loss is $\log(1+e^{-0.2})\approx0.598139$. Identical policy and reference scores give margin zero and loss $\ln2\approx0.693147$.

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
 A["Policy checkpoint"] --> B["Generate rollouts"]
 B --> C["Reward/verifier"]
 C --> D["Advantage and log-prob"]
 D --> E["Policy update"]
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

## 8. Detailed interview questions and worked cases

### What exactly happens to a conversation during SFT?

Apply the checkpoint's chat template to the structured system, user and assistant messages; tokenize the resulting text and special tokens; and construct labels for the assistant tokens intended for supervision. The model sees the prompt and previous response tokens under a causal attention mask. The loss mask can ignore system/user and padding labels while leaving those prompt tokens visible to attention. Include the intended assistant end marker if the checkpoint and task require it. Verify the framework's built-in next-token shift before implementing one yourself.

For response token probabilities 0.8, 0.5 and 0.25, sequence NLL is $-\ln(0.8\cdot0.5\cdot0.25)=2.3026$ nats; mean NLL is 0.7675 nats per supervised token. Compare the model on held-out task outputs as well as loss, because improving likelihood of the training data does not establish real-world task success.

### How do you decide between full tuning, LoRA and QLoRA?

Full fine-tuning updates all parameters and gives maximum flexibility, but gradients, optimizer states and activations can be expensive. LoRA freezes the base and learns low-rank updates, reducing trainable parameter and optimizer-state storage; activations and base weights remain. QLoRA typically stores the frozen base in 4-bit form and trains higher-precision adapters, with implementation-specific compute and metadata. Compare validation quality, wall-clock time, memory, deployment support and regressions rather than assuming a fixed winner. Low-rank adaptation is not guaranteed to preserve every original capability.

For a 4096×4096 projection and rank 16, LoRA adds $16(4096+4096)=131{,}072$ parameters versus $16{,}777{,}216$ in the full matrix. This is a per-projection comparison, not a whole-model GPU-memory estimate.

### Explain DPO's reference and initial loss.

DPO compares the trainable policy's chosen-versus-rejected response log-probability gap with the same gap under a frozen reference. Its loss is $-\log\sigma(\beta[(\log\pi_w-\log\pi_l)-(\log\pi_{ref,w}-\log\pi_{ref,l})])$. If policy and reference are identical and preprocessing matches, the relative margin is zero and the loss is $\ln2\approx0.6931$. This can be a healthy starting point: the loss gradient is generally nonzero. A falling DPO loss measures fit to pairwise labels, not necessarily improved factuality. Check independent generation metrics and both absolute response likelihoods.

### When does online RL add value beyond offline preference optimization?

Offline DPO can be attractive when there are reliable chosen/rejected pairs and limited infrastructure. Online RL generates responses from the evolving policy and can discover solutions outside the fixed comparison set, especially with reliable math or code verification. Its costs include generation, scoring, policy updates and potential reward exploitation. Run a small controlled experiment against SFT and DPO using the same final task evaluation and report compute, validation performance, reward-hacking cases and general regressions.

### What should you inspect before trusting a preference dataset?

Ensure chosen and rejected answers share the same full prompt, system instruction, tools and context. Verify rubric consistency, label disagreement, source rights, length bias, harmful or incorrect chosen answers, duplicates and split leakage. Include challenging but meaningful comparisons instead of trivially recognizable formatting differences. If a preference is subjective or annotators disagree, retain that information rather than treating every label as certain truth.

### How would you check a TRL run before launching it on accelerators?

Pick three cases from the dataset. Include a single-turn instruction, a multi-turn conversation and a long example near the truncation limit. Render each with the checkpoint's chat template and inspect the trainer's collated batch. Decode the input IDs and mark where the labels are supervised. Check that the intended assistant tokens and stop marker survive truncation and that padding positions have ignored labels.

For SFT, manually calculate loss for a few shifted labels and compare it with the trainer output under the same reduction. For DPO, give policy and reference the same initial checkpoint and use deterministic scoring. Expect a near-zero margin and loss near $\ln 2$ under the standard sigmoid objective. Check that gradients reach the intended trainable parameters, then run a tiny overfit experiment and confirm that the saved adapter reloads against the same base revision. Use an untouched generation set to decide whether the behavior improved.

| Stage | Input | Check before a full run |
|---|---|---|
| SFTTrainer | Prompt and demonstrated completion, or structured conversation | Template, shifted labels, valid-token count, intended assistant loss |
| DPOTrainer | Common prompt with chosen and rejected responses | Boundaries, reference revision, response-only log-probability sums |
| GRPOTrainer | Prompts plus reward function and rollout configuration | Reward on known examples, group diversity, rollout model revision |

Trainer options and supported dataset types vary by TRL version. Inspect the installed version's documentation and collator output before using example settings.

## Sources and papers
[Course announcement](https://community.deeplearning.ai/t/new-course-enroll-in-post-training-of-llms/848544)
[LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [DPO](https://arxiv.org/abs/2305.18290) · [IPO](https://arxiv.org/abs/2310.12036) · [KTO](https://arxiv.org/abs/2402.01306) · [ORPO](https://arxiv.org/abs/2403.07691) · [SimPO](https://arxiv.org/abs/2405.14734) · [TRL](https://huggingface.co/docs/trl/)
