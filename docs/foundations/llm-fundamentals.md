# LLM fundamentals — Q1–50

Watch fixed token scores turn into a sharper or flatter distribution as temperature changes. [Softmax animation](../animations.md#1-softmax-and-temperature)
★ = high priority. All calculations are illustrative, not hardware benchmarks.

## Q1. ★ What is an LLM?
A large language model learns a probability distribution over token sequences using a neural network. Modern generative models commonly use decoder-only Transformers. Pre-training learns general representations; post-training adapts instruction following, reasoning, domain behavior and alignment. A model is not a deterministic database, so fluent generation does not establish factual correctness.

**How it works:** text is tokenized into integer IDs, embedded as vectors, processed by Transformer layers and mapped to vocabulary logits. Softmax converts these scores to conditional probabilities. Generation repeatedly selects a token and appends it to the context. Parameters encode statistical regularities, but there is no guarantee that a generated claim is supported by a source.

**Example:** if asked for an internal policy updated yesterday, fluent output may be obsolete. Retrieve the current authorized document and check whether it supports the answer. Measure factual correctness separately from fluency.

## Q2. AI vs ML vs deep learning vs GenAI vs LLM?
AI is the broad field; ML learns patterns from data; deep learning uses multilayer neural networks; generative AI produces new content; LLMs specialize in language/token sequences. An LLM application may also contain retrieval, tools, databases and validation without changing model weights.

These are overlapping categories rather than a strict chain: generative models can generate images or audio and are often, but not necessarily, deep neural networks. An application combining an LLM with a SQL database does not automatically fine-tune the LLM; a weight update is needed for model fine-tuning.

## Q3. ★ Define language modeling mathematically.
$P(x_{1:T})=\prod_t P(x_t\mid x_{<t})$. Conditional probabilities 0.2, 0.4, 0.5 give joint probability 0.04. Sequence log probability is the sum of token log probabilities, which avoids underflow. This is foundational to SFT, DPO and distillation.

The chain rule makes this factorization valid for any joint distribution; the model approximates each conditional with a neural network. The negative log-likelihood is $-\sum_t\log P(x_t\mid x_{<t})$. In this example it is $-\ln(0.04)=3.2189$ nats, or 1.0730 nats per token. For instruction tuning, condition on the prompt and sum over intended response tokens. Sequence totals tend to become more negative for longer answers, so compare lengths carefully.

## Q4. ★ What is autoregressive modeling?
Each token is predicted from its preceding prefix. During teacher-forced training the prefixes are available and computed in parallel; during ordinary inference a sampled token must be appended before predicting the next.

The training input and targets are shifted: given input `[BOS, A, B]`, the targets are `[A, B, EOS]`. A causal mask prevents the prediction at each position from observing later input positions. At inference an early wrong token becomes part of the context for later decisions, whereas training typically sees the correct prefix. This train–generation mismatch is called exposure bias.

```mermaid
flowchart LR
 A["The"] --> B["The sky"] --> C["The sky is"] --> D["The sky is blue"]
```

## Q5. Base vs instruction vs reasoning models?
Base: text continuation. Instruction: trained for user requests. Reasoning: may additionally use verified reasoning demonstrations, RLVR, distillation or test-time search. Long reasoning traces do not guarantee correctness, and architectures can be identical.

**Example:** given “Explain LoRA”, a base model may continue the text as part of a document; an instruction model is more likely to produce an answer. A reasoning model may use more inference tokens or training geared toward verifiable tasks. Evaluate the final answer and task success, not the mere presence of a long explanation. These are behavioral categories, not mutually exclusive architectures.

## Q6. ★ Complete LLM lifecycle?

```mermaid
flowchart TD
 A["Data and tokenizer"] --> B["Pretraining"]
 B --> C["Optional domain pretraining"]
 C --> D["SFT"]
 D --> E["Preference alignment"]
 E --> F["Optional reasoning RL"]
 F --> G["Optional distillation and compression"]
 G --> H["Evaluation and serving"]
 H --> I["Monitoring and feedback"]
 I --> D
```
Evaluate each checkpoint against target tasks and general regressions. Not every stage is necessary or always in this order.

## Q7. ★ Pre-training vs post-training?
Pre-training learns broad capabilities from vast text/code using next-token prediction. Post-training uses curated demonstrations, preferences or rewards to improve task performance and behavior. It usually requires less compute, although online RL systems can be expensive. Post-training can improve capabilities, not just politeness.

Pretraining targets are generally derived from the corpus itself. In SFT the desired assistant completion supplies the supervised target; DPO instead uses relative preferences between two completions, and RL may use reward on sampled outputs. Evaluate after each stage because improved instruction following can coexist with regressions in coding, safety or domain knowledge.

## Q8. Continued pre-training?
Continue the base objective on additional domain corpora (e.g. semiconductor documentation). No instruction-answer pairs required. Use appropriate learning rate, quality data and possibly general replay to control forgetting. Compare held-out domain and general performance.

First establish whether the failure is domain vocabulary/knowledge or a task-format problem. Continued pretraining may help with broad domain distributions; SFT can teach a format using labeled examples; retrieval is attractive for frequently changing facts and citations. These choices can be combined. Deduplicate and separate documents by source before splitting so that a held-out passage is not merely a paraphrase of training data.

## Q9. ★ Fine-tuning vs instruction tuning?
Fine-tuning is broad adaptation of a pretrained model. Instruction tuning is supervised adaptation with natural-language requests and desired responses. A classifier fine-tune need not be instruction tuning; DPO is preference-based fine-tuning, not ordinary SFT.

## Q10. Parameters, hyperparameters, activations, gradients, optimizer states?
Parameters are learned weights, hyperparameters configure training, activations are intermediate input-dependent tensors, gradients are derivatives, and optimizer states are statistics such as Adam moments. Freezing parameters removes their weight gradients/states, but intermediate activations may remain needed.

For example, learning rate and LoRA rank are hyperparameters, while the learned adapter matrices are parameters. A forward pass produces activations; backpropagation computes gradients with respect to trainable parameters; Adam maintains moving estimates of first and second gradient moments. Model weights alone therefore understate training memory, especially for full fine-tuning with long sequences.

## Q11. ★ Explain a decoder Transformer.

```mermaid
flowchart TD
 A["Token embeddings"] --> B["RMSNorm"]
 B --> C["Causal attention and RoPE"]
 A --> D["Residual add"]
 C --> D
 D --> E["RMSNorm"]
 E --> F["SwiGLU MLP"]
 D --> G["Residual add"]
 F --> G
 G --> H["Repeat layers and final norm"]
 H --> I["LM head: vocabulary logits"]
```
Attention mixes token information; the MLP transforms individual positions; residual paths aid optimization. This is a common pre-norm architecture, not universal.

## Q12. Why Transformers over RNN/LSTM?
Recurrent networks process time steps serially and can struggle with long-range gradients. Attention offers direct interactions and training-time position parallelism. Dense attention has quadratic sequence arithmetic, unlike recurrent processing, making long contexts challenging.

## Q13. ★ Self-attention?
$O=\mathrm{softmax}(QK^T/\sqrt{d_k}+M)V$. Each query scores permitted keys, then aggregates associated values. M is zero for allowed positions and negative infinity for forbidden ones. Attention weights are not necessarily faithful explanations.

For $T$ tokens and head size $d_k$, $Q$ and $K$ have shape $T\times d_k$, so $QK^T$ has shape $T\times T$. Each row is normalized across permitted keys; its output is a weighted combination of value vectors. An attention score expresses compatibility in a learned space, not necessarily a causal explanation for the final model output. In causal language modeling the mask removes future keys before softmax.

## Q14. ★ Query, key and value?
$Q=XW_Q$, $K=XW_K$, $V=XW_V$. Q seeks information; K provides matching features; V carries content. Projection matrices are learned. In GQA/MQA K/V are shared by query heads.

The query at the current position is compared with keys at visible positions; the resulting weights decide how much of each value contributes to the output. For example, a query corresponding to a pronoun might place weight on a preceding noun, although individual heads cannot be assumed to have a fixed human-interpretable role. All three are computed from the hidden states through different learned projections.

## Q15. ★ Why scale by square root of head dimension?
With independent, zero-mean, unit-variance components, $\mathrm{Var}(q^\top k)=d_k$. Dividing by $\sqrt{d_k}$ stabilizes the variance and reduces softmax saturation. For $d_k=128$, the divisor is approximately $11.31$.

Without scaling, increasing head dimension can make logits large in magnitude, producing nearly one-hot probabilities and small softmax gradients for many inputs. The variance argument is an initialization intuition, not a guarantee that trained query and key components remain independent or unit variance.

## Q16. Numerical attention example.
Scores [2,1,0] yield weights [0.6652,0.2447,0.0900]. Values [10,20,30] give weighted output approximately 14.25. Real values are vectors. Mask before softmax.

Explicitly, the denominator is $e^2+e^1+1\approx11.1073$; the output is $0.6652(10)+0.2447(20)+0.0900(30)\approx14.25$. If the third key is masked, its weight becomes zero and the remaining two weights renormalize to approximately [0.7311, 0.2689], giving 12.69. Stable implementations subtract the row maximum before exponentiating.

## Q17. ★ Causal masking?
```text
        key1 key2 key3 key4
query1    0   -∞   -∞   -∞
query2    0    0   -∞   -∞
query3    0    0    0   -∞
query4    0    0    0    0
```
Prevents leakage from future tokens. A position's logit predicts the next token.

## Q18. Causal, padding and loss masks?
Causal masks forbid future attention, padding masks exclude artificial positions, loss masks exclude target labels. Prompt tokens remain visible in assistant-only SFT; -100 is a loss label, never a valid input token ID.

For `[user tokens, assistant tokens, PAD]`, the causal and padding masks define what each position may read. The loss mask can ignore user and PAD labels while supervising the assistant answer and its intended terminator. If user tokens are removed from attention instead of only from the loss, the model cannot condition on the question. Inspect both masks on a tokenized batch before a costly run.

## Q19. ★ Multi-head attention?
Each head has its own projected subspace. $MHA=\mathrm{Concat}(h_1,…,h_H)W_O$. For d=4096, H=32, head dimension=128. Outputs are combined by a learned projection.

## Q20. ★ MHA vs GQA vs MQA?

```mermaid
flowchart LR
 subgraph MHA
 Q1 --> K1["KV1"]
 Q2 --> K2["KV2"]
 end
 subgraph GQA
 Q3 --> K3["KV3"]
 Q4 --> K3
 Q5 --> K4["KV4"]
 Q6 --> K4
 end
 subgraph MQA
 Q7 --> K5["Shared KV"]
 Q8 --> K5
 Q9 --> K5
 end
```
For 32 query heads, 8 KV heads reduce cache 4× versus MHA; one KV head reduces it 32×. Latency/quality do not necessarily improve proportionally.

## Q21. ★ FFN?
$FFN(x)=W_2\phi(W_1x+b_1)+b_2$. Expands and projects back, independently per token. Often accounts for much of dense model parameters.

## Q22. SwiGLU?
$W_d[\mathrm{SiLU}(W_gx)\odot W_ux]$, with $\mathrm{SiLU}(z)=z\sigma(z)$. Gate and up projections are multiplied elementwise before down projection. Three matrices, not two.

## Q23. ReLU, GELU, SiLU, SwiGLU?
The scalar activations are $\mathrm{ReLU}(x)=\max(0,x)$, $\mathrm{GELU}(x)=x\Phi(x)$ and $\mathrm{SiLU}(x)=x\sigma(x)$. SwiGLU uses a gated feed-forward network with separate projections. The choice affects gradient flow and parameter budget.

## Q24. ★ Residual connections?
$y=x+F(x)$, Jacobian $I+J_F$. Identity provides a direct gradient path. Deep models can still become unstable if residual branches or optimization are poorly controlled.

## Q25. ★ LayerNorm?
$y_i=\gamma_i(x_i-\mu)/\sqrt{\sigma^2+\epsilon}+b_i$. Mean and variance over hidden features per token, unlike batch normalization.

## Q26. ★ RMSNorm?
$y=\gamma\odot x/\sqrt{\mathrm{mean}(x^2)+\epsilon}$. Does not subtract mean; usually no bias. Simpler reductions, commonly used in decoder LLMs. LayerNorm and RMSNorm are not interchangeable without adaptation.

## Q27. Pre-norm versus post-norm?
Pre-norm: x+F(N(x)); post-norm: N(x+F(x)). Pre-norm offers a more direct residual gradient path, often helping very deep training. Respect checkpoint architecture.

## Q28. LM head?
Maps each final hidden state into V vocabulary logits. With d=4096 and V=128000, output is 128000 scores per token. Cross-entropy takes logits directly; don't apply softmax first.

## Q29. Weight tying?
Input embeddings and output head share weights. V=128000, d=4096 saves 524,288,000 parameters. Tied rows receive both input lookup and output gradients.

## Q30. ★ Estimate parameter counts.
Per layer, standard MHA has about $4d^2$ weights, a conventional feed-forward network has $2d\,d_{\mathrm{ff}}$, and SwiGLU has $3d\,d_{\mathrm{ff}}$. With $d=4096$, $d_{\mathrm{ff}}=11008$, $L=32$ and tied embeddings for $V=32000$, the total is approximately $6.607\times10^9$ parameters, excluding biases and norms. GQA attention uses approximately $2d^2+2dH_{\mathrm{KV}}d_h$ weights per layer when the query and output projections are square.

## Q31. ★ Logits vs probabilities vs log probabilities?
$p_i=e^{z_i}/\sum_j e^{z_j}$; $\log p_i=z_i-\mathrm{LSE}(z)$. Logits are unnormalized; log probabilities are crucial for stable SFT/DPO/PPO/KD. Summing per-token log probabilities gives sequence likelihood.

## Q32. ★ Cross-entropy?
Cross-entropy is $H(p,q)=-\sum_i p_i\log q_i$. For a one-hot target $y$, it reduces to $-\log q_y$. If $q_y=0.7$, the loss is approximately $0.3567$ nats. If $q_y=0.1$, it is approximately $2.3026$ nats. Average over supervised tokens when using a token mean.

## Q33. Softmax CE gradient?
For one-hot target $y$, the loss is $\mathcal L=-z_{\mathrm{target}}+\log\sum_j e^{z_j}$ and $\partial\mathcal L/\partial z_i=p_i-y_i$. With $p=(0.7,0.2,0.1)$ and $y=(1,0,0)$, the gradient is $(-0.3,0.2,0.1)$.

## Q34. ★ Perplexity?
Perplexity is $\mathrm{PPL}=\exp(\overline{\mathcal L}_{\mathrm{NLL}})$. Average NLL values of $2$ and $1$ give perplexities of approximately $7.389$ and $2.718$. Interpret comparisons in light of tokenizer and corpus differences. Measure reasoning and safety separately.

## Q35. ★ Teacher forcing?
True previous tokens are inputs during training. BOS,I,love,AI predict I,love,AI,EOS. Training uses causal masks and parallel computation. Most causal LM classes shift labels internally.

## Q36. Exposure bias?
Teacher-forced prefixes differ from inference-generated prefixes; errors can accumulate. Corrective data, on-policy distillation and online RL may reduce mismatch. Measure full generation quality.

## Q37. ★ Temperature?
$\mathrm{softmax}(z/T)$, T<1 sharpens, T>1 flattens. T=0 is typically implemented as greedy decoding. It doesn't alter weights or guarantee factuality.

## Q38. Top-k?
Retain k highest-scoring candidates and renormalize. [.4,.25,.15,.12,.08] at k=3 gives [.5,.3125,.1875].

## Q39. ★ Top-p?
Retain smallest sorted prefix covering at least p probability, then renormalize. From above p=.8 retains first three. Size adapts to probability concentration.

## Q40. Greedy, beam and sampling?
Greedy chooses argmax per step (not global sequence optimum). Beam keeps multiple hypotheses. Sampling draws from a distribution with optional filters. Choose based on reproducibility, exact tasks or diverse rollouts.

## Q41. ★ Parallel training, sequential inference?
Ground truth prefixes available during training; causal mask prevents future leakage. Prefill is parallel over known prompt tokens; decode is sequential per request. Continuous batching parallelizes across requests; speculative decoding verifies proposed tokens jointly.

## Q42. ★ Quadratic attention?
The matrix $QK^\top$ contains $T\times T$ scores. Dense attention needs $O(T^2d)$ arithmetic for head size $d$. Doubling $T$ quadruples the score count. A length of $4096$ gives about $16.8$ million scores per head before counting causal masking. FlashAttention reduces memory traffic while retaining the dense computation.

## Q43. ★ Loss down, benchmark down?
Verify evaluation, chat template, labels and masking. Audit truncation, data quality, overfit, leakage and learning rate. Compare base and intermediate checkpoints on identical tasks; measure forgetting. Change one factor at a time.

## Q44. ★ Base knows concepts but ignores instructions?
Use instruction SFT on high-quality demonstrations. Start with PEFT, evaluate adherence and general capability; use DPO if preference mismatch persists. Do not assume knowledge acquisition is needed.

## Q45. ★ Domain terms missing?
Try continued pretraining for broad domain familiarity, SFT for task behavior, RAG for changing facts and citations. Compare base+RAG, SFT+RAG and domain adapted+SFT+RAG on held-out tasks.

## Q46. ★ 7B on 24 GB GPU?
BF16 weights ≈14 decimal GB (13.04 GiB). Cache/temporary buffers need extra memory. Full Adam mixed precision can require ~112 GB model states before activations. QLoRA or sharding may be suitable for training.

## Q47. Smaller model outperform larger?
Data quality, specialization, architecture, distillation, alignment and inference compute matter. A tuned 7B may beat a general 70B on one domain; not necessarily globally.

## Q48. ★ Scaling laws?
$L(N,D)\approx L_\infty+A/N^\alpha+B/D^\beta$. Empirical diminishing returns; compute-optimal training balances model size and tokens. Not a universal formula for post-training tasks.

## Q49. ★ Estimate FLOPs?
Dense pretraining typically costs approximately $C=6ND$ FLOPs for $N$ parameters and $D$ training tokens. With $N=7\times10^9$ and $D=10^{12}$, this gives $4.2\times10^{22}$ FLOPs. Long-context attention, sparsity and recomputation affect actual work. LoRA still performs the frozen forward pass and propagates gradients through necessary activations.

## Q50. ★ Select enterprise base model?
Define capabilities, license, language/tokenization, training/serving hardware, cost and latency. Compare candidates on independent evaluation, then small controlled SFT runs. Pick based on quality-cost Pareto frontier rather than leaderboard rank. Record exact checkpoint, seed, dataset, hardware and evaluation settings.

## Papers
[Transformer](https://arxiv.org/abs/1706.03762) · [RMSNorm](https://arxiv.org/abs/1910.07467) · [SwiGLU](https://arxiv.org/abs/2002.05202) · [GQA](https://arxiv.org/abs/2305.13245) · [Chinchilla](https://arxiv.org/abs/2203.15556)
