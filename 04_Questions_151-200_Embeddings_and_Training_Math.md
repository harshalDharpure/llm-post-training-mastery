# Advanced embeddings and training mathematics — Q151–200
★ = high priority. Natural logs throughout, except bits explicitly noted.

## Q151. ★ Token healing?
A prompt ending in a partial token may constrain future segmentation poorly. Remove a final token and constrain generated prefix to reconstruct original text while allowing natural continuation; e.g. 'inter' plus 'national' might be resegmented as one token. Inference technique, no weight changes; method depends on engine.

## Q152. ★ Subword regularization?
Sample among valid segmentations during training rather than always deterministic best segmentation. $L=E_{s\sim q(s\mid x)}[-\log p_\theta(s)]$. Improves robustness to boundaries/rare forms potentially. Changes distribution from pretraining; evaluate.

## Q153. BPE dropout?
Randomly skip eligible merge operations, resulting in smaller subwords. At p=0 ordinary BPE; positive p creates stochastic segmentations, useful augmentation. Actual eligibility depends on preceding merges.

## Q154. ★ Tokenize separately vs concatenation?
$T(a+b)\ne T(a)+T(b)$ generally. 'inter' + 'national' may merge across boundary, as may spaces. For DPO/SFT use fully rendered sequence, inspect response boundary and avoid naive concatenation assumptions.

This matters because a completion loss or DPO score should apply to precisely the intended assistant continuation. Tokenizing the prompt and answer independently and concatenating their IDs may not reproduce the tokenizer's encoding of the complete rendered conversation. Use the checkpoint's template and its supported assistant-token masks or reliable offset mappings, and test edge cases involving whitespace, normalization, special tokens and truncation. Some tokenizers or template APIs have model-specific boundary behavior.

## Q155. ★ Offset mapping?
Token offsets map to source character spans. Fast tokenizer call: tokenizer(text,return_offsets_mapping=True,add_special_tokens=False). For 'Deep learning', spans [0,4),[5,13) possible. Useful for span annotations and completion masking. Special tokens and normalization require care.

Offsets are typically half-open spans in the tokenizer's reported coordinate convention; verify whether the actual implementation reports character or byte indices and how normalization is mapped back. A special token may have a sentinel or empty span and must be handled separately. Inspect both decoded tokens and assigned labels on examples containing Unicode, leading spaces and role delimiters before training.

## Q156. Align character annotation?
Entity span $[a,b)$ and token span $[s,e)$ overlap when $\max(a,s)<\min(b,e)$. For example, Bengaluru split into Ben, gal and uru can use BIO tags B-LOC, I-LOC and I-LOC if all subwords are supervised. Match your evaluation to the first-subword or every-subword convention used in training.

## Q157. ★ vocab_size vs len(tokenizer)?
Base vocabulary size often excludes added tokens; len includes additions. After adding one to 32000, len=32001. Resize embeddings based on total tokenizer length and actual ID range; implementation differences possible.

## Q158. ★ Replace tokenizer completely?
Not drop-in: model learns specific embedding rows and output semantics. Map overlapping IDs, initialize new rows, adapt head and continue substantial training. Justify by measured language/domain efficiency; evaluate quality and compatibility.

## Q159. Byte alignment for cross-tokenizer KD?
```text
Teacher: [ABC][DE]
Bytes:    A B C D E
Student: [AB][CDE]
```
Matching byte text doesn't mean next-token events align. Span alignment and specialized marginalization can help; exact per-token KL generally invalid without common probability space.

## Q160. ★ Embedding index out-of-range?
Inspect min/max IDs vs model.get_input_embeddings().num_embeddings; output labels must be valid too. Causes wrong tokenizer, unresized embeddings, corrupt data or -100 in input. Fix root cause, not clamp IDs.

## Q161. ★ Pooling?
Convert T×d contextual token states into d-dimensional representation for retrieval/classification/rewards. Mean, max, CLS, last-valid-token or learned attention. Match training/inference pooling.

## Q162. ★ Masked mean pooling?
$z=\sum_i m_ih_i/\sum_i m_i$. [1,2],[3,4],[10,20] with mask [1,1,0] →[2,3].
```python
def mean_pool(h,mask):
    if not mask.any(dim=1).all(): raise ValueError("empty input")
    m=mask.unsqueeze(-1)
    return (h*m).sum(1)/m.sum(1)
```

## Q163. Mean, max, CLS, last-token?
Mean averages valid states; max selects feature-wise max; CLS uses special designated state; last uses final valid token; learned pooling weights tokens. No universal best; training objective matters.

## Q164. ★ Why last-token decoder pooling?
Causal final token can attend to full prefix (subject to attention architecture), unlike early tokens. Common for decoder representation/reward head. Access doesn't guarantee good semantic compression; task-specific training helps.

## Q165. Last token with either padding?
```python
import torch
def last_pool(h,mask):
    b,t,_=h.shape
    pos=torch.arange(t,device=h.device).expand(b,-1)
    i=pos.masked_fill(mask==0,-1).max(1).values
    if (i<0).any(): raise ValueError("empty")
    return h[torch.arange(b,device=h.device),i]
```
mask.sum()-1 works for standard right padding, not left padding.

## Q166. ★ L2 normalization?
For a nonzero embedding $z$, use $\widehat z=z/\lVert z\rVert_2$. A dot product between unit vectors equals cosine similarity. Their squared Euclidean distance is $\lVert\widehat a-\widehat b\rVert_2^2=2-2\cos(a,b)$, so both metrics induce equivalent rankings after normalization.

## Q167. ★ Contrastive learning?
Pull relevant pairs together and distinguish unrelated examples. Learn representations for retrieval/reranking/classification. Example LoRA question and correct LoRA explanation form positive; unrelated web server document negative.

```mermaid
flowchart LR
 Q["Query"] -->|"high similarity"| P["Relevant document"]
 Q -->|"low similarity"| N["Irrelevant document"]
```

## Q168. ★ Positives, negatives, hard/false negatives?
Positive relevant; easy negative unrelated; hard negative similar topic but wrong answer; false negative actually relevant. Hard examples improve discrimination, false negatives penalize desired behaviors. Mine with retrieval/rerankers and review.

## Q169. ★ Triplet loss?
The triplet loss is $\mathcal L=\max(0,d(a,p)-d(a,n)+m)$. With $d(a,p)=0.4$, $d(a,n)=0.7$ and $m=0.5$, the loss is $0.2$. It vanishes when the negative is farther away than the positive by at least the margin $m$.

## Q170. ★ InfoNCE?
For similarity $s$ and temperature $\tau$, InfoNCE for query $q$ and positive $p_+$ is $\mathcal L=-\log\dfrac{e^{s(q,p_+)/\tau}}{\sum_j e^{s(q,p_j)/\tau}}$. The denominator includes the positive. An in-batch scheme with one match per query gives a $B\times B$ similarity matrix.

## Q171. ★ InfoNCE numerical example.
Scores $(0.9,0.4,0.1)$ with $\tau=0.1$ become logits $(9,4,1)$. If the first score is positive, its softmax probability is $p_+=1/(1+e^{-5}+e^{-8})\approx0.99298$, giving loss $-\ln p_+\approx0.00705$. Lower temperature sharpens scores and may emphasize hard or mislabeled negatives.

## Q172. ★ PyTorch contrastive.
```python
import torch
import torch.nn.functional as F
def info_nce(q,d,temp=.05):
    logits=F.normalize(q,dim=-1)@F.normalize(d,dim=-1).T/temp
    targets=torch.arange(q.size(0),device=q.device)
    return (F.cross_entropy(logits,targets)+
            F.cross_entropy(logits.T,targets))/2
```
Symmetric, equal batch one-to-one positives. Adjust for duplicates and multi-positive cases.

## Q173. ★ In-batch/cross-device negatives?
B matched pairs provide up to B−1 negatives per query. 8 GPUs×32=256 candidate documents, 255 negatives. Distributed gather may increase quality but adds communication and false negatives; ensure global target offsets and gradient behavior.

## Q174. ★ Representation collapse?
Distinct inputs become identical/nearly identical. Diagnose pairwise similarity, per-feature variance, covariance/effective rank and retrieval. Use suitable negatives, variance/covariance regularization or stable teacher-student objectives.

## Q175. ★ Embedding loss improves, retrieval declines?
Compare identical exact search vs ANN; pooling/normalization/template, false negatives, training overlap, domain overfit and collapse. Measure Recall@K, MRR, nDCG on independent queries and inspect hard examples; compare base and intermediate checkpoints.

## Q176. ★ Objective function?
Scalar criterion optimized: SFT NLL, RM pair loss, DPO reference-relative preference, PPO clipped reward objective, GRPO relative advantages, KD distribution loss. Learning objective is proxy; verify actual downstream behavior.

## Q177. ★ Gradient descent?
Gradient descent moves the parameters in the direction opposite the loss gradient. Multiply that gradient by the learning rate to set the size of the move. For the loss $L(w)=w^2$, the gradient is $2w$, so each update multiplies $w$ by $1-2\eta$, where $\eta$ is the learning rate. Starting from 4 with a learning rate of 0.2, eight updates give $4(0.6)^8\approx0.0672$. A rate of 1 makes the weight alternate between its original value and its negative. A rate above 1 increases its magnitude each step for a nonzero start.

## Q178. Numerical GD.
For $\mathcal L=(w-3)^2$ and learning rate $\eta=0.1$, the gradient is $2(w-3)$. Starting from $w_0=0$ gives $w_1=0.6$, $w_2=1.08$, $w_3=1.464$, $w_4=1.7712$ and $w_5=2.01696$. The loss falls from $9$ to approximately $0.9664$.

## Q179. ★ Batch GD, SGD, mini-batch?
Full dataset gradient costly; single sample noisy; mini-batch balances throughput/variance. Uniform sample average unbiased for example-averaged objective, but variable-length token normalization changes weighting. Modern LLMs use mini-batches and adaptive optimizers.

## Q180. ★ Partial derivatives?
For $f(x,y)=3x^2+2xy+y^2$, the partial derivatives are $\partial f/\partial x=6x+2y$ and $\partial f/\partial y=2x+2y$. The gradient at $(1,2)$ is $(10,6)$. Hold the other coordinate fixed when taking each partial derivative.

## Q181. ★ Chain rule?
For $y=f(g(x))$, the chain rule gives $\dfrac{\mathrm d y}{\mathrm d x}=\dfrac{\mathrm d y}{\mathrm d g}\dfrac{\mathrm d g}{\mathrm d x}$. For $z=wx+b$ and $y=z^2$, it gives $\partial y/\partial w=2zx$. Backpropagation applies these local derivatives in reverse order.

```mermaid
flowchart LR
 W["w and x"] --> Z["z = wx+b"]
 Z --> L["Loss = z squared"]
 L -. 2z .-> Z
 Z -. multiply x .-> W
```

## Q182. ★ Derive neuron backprop.
Let $z=wx+b$, $a=\sigma(z)$ and $\mathcal L=\tfrac12(a-y)^2$. The local derivatives are $\partial\mathcal L/\partial a=a-y$, $\partial a/\partial z=a(1-a)$ and $\partial z/\partial w=x$. Multiplying them gives $\partial\mathcal L/\partial w=(a-y)a(1-a)x$. For the bias, replace the factor $x$ with $1$.

## Q183. ★ Computational graph?
Directed dependencies among tensors/operations. Forward evaluates, backward uses saved activations and local derivatives, accumulates contributions over branches. Saved intermediates consume memory; checkpointing trades recompute for memory.

## Q184. ★ Autodiff?
Applies chain rule to executed elementary ops, unlike symbolic manipulation or finite-difference approximation.
```python
import torch
w=torch.tensor(2.,requires_grad=True)
loss=(3*w+1)**2
loss.backward()
assert loss.item()==49 and w.grad.item()==42
```

## Q185. ★ Forward vs reverse mode?
For $f:\mathbb R^n\to\mathbb R^m$ with Jacobian $J$, forward-mode autodiff efficiently computes $Jv$ and reverse mode computes $u^\top J$. Forming the full Jacobian is cheaper by forward mode for relatively few inputs and by reverse mode for relatively few outputs. An LLM's scalar loss over billions of parameters is a natural fit for reverse mode.

## Q186. ★ Jacobian?
The Jacobian stores $J_{ij}=\partial f_i/\partial x_j$. For $f(x,y)=(x^2+y,xy)$, $J=\begin{bmatrix}2x&1\\y&x\end{bmatrix}$. At $(2,3)$ this becomes $\begin{bmatrix}4&1\\3&2\end{bmatrix}$. Large models generally compute products with the Jacobian without forming it explicitly.

## Q187. ★ JVP/VJP?
The JVP is $Jv$ and the VJP is $u^\top J$. For $J=\begin{bmatrix}4&1\\3&2\end{bmatrix}$, direction $v=(1,2)^\top$ gives $Jv=(6,7)^\top$. Upstream sensitivity $u=(1,2)^\top$ gives $u^\top J=(10,5)$. Reverse-mode backpropagation repeatedly uses VJPs.

## Q188. ★ Hessian?
The Hessian contains $H_{ij}=\partial^2\mathcal L/(\partial x_i\,\partial x_j)$. For $3x^2+2xy+y^2$ it is $H=\begin{bmatrix}6&2\\2&2\end{bmatrix}$. A positive-definite Hessian at a smooth stationary point implies a strict local minimum. An FP32 dense Hessian for $7\times10^9$ parameters would take $4(7\times10^9)^2=196\times10^{18}$ bytes, motivating Hessian–vector products or approximations.

## Q189. ★ Vanishing/exploding gradients?
Repeated Jacobian products can shrink/grow. Scalar factor .9 across 50 layers gives .00515; 1.1 gives 117.39. Residuals, normalization, initialization and clipping improve stability. Clip doesn't fix underflow or root-cause instability.

## Q190. ★ Gradient clipping?
$g'=g\min(1,c/\lVert g\rVert_2)$. g=[3,4], norm5, threshold1→[.6,.8]. Clip after accumulation and unscale. Persistent clipping is a diagnostic signal. Use distributed global norm when sharded.

## Q191. ★ Entropy?
$H(P)=-\sum p_i\log p_i$. Binary fair coin 1 bit=ln2 nats; deterministic entropy0. Fixed finite vocabulary uniform maximizes entropy. RL monitors entropy for exploration and overconcentration.

## Q192. ★ Cross-entropy decomposition?
$H(P,Q)=H(P)+\mathrm{KL}(P\Vert Q)$. Since P fixed, minimizing CE equals minimizing forward KL. One-hot P has zero entropy, so NLL of correct outcome. Fundamental to SFT and KD.

## Q193. ★ KL divergence?
$\mathrm{KL}(P\Vert Q)=\sum_i p_i\log(p_i/q_i)$, nonnegative, zero iff distributions equal (a.e.), asymmetric, not a metric. Infinite if positive P where Q=0. Used in KL-regularized RL, KD and policy drift.

## Q194. ★ Numerical KL.
For $P=(0.8,0.2)$ and $Q=(0.5,0.5)$, forward KL is $D_{\mathrm{KL}}(P\Vert Q)=0.8\ln(1.6)+0.2\ln(0.4)\approx0.192745$ nats. The reverse is $D_{\mathrm{KL}}(Q\Vert P)=0.5\ln(0.625)+0.5\ln(2.5)\approx0.223144$ nats.

## Q195. ★ Forward vs reverse KL?
Forward teacher→student expectation under teacher tends to cover modes; reverse under student tends to avoid low teacher mass and can select modes for restricted student family. Not universal. Standard KD often forward; MiniLLM researches reverse. Need appropriate sampling and support.

## Q196. ★ Maximum likelihood?
$\theta^*=\arg\max_\theta\prod_i p_\theta(x_i)$; maximize sum log probabilities or minimize NLL. For autoregressive text sum over conditional token log probabilities. Mask only intended targets in SFT.

## Q197. ★ MLE vs MAP?
MAP maximizes posterior proportional likelihood×prior; objective log p(D|θ)+log p(θ). Gaussian prior implies L2 penalty with appropriate scaling. MLE no explicit prior; AdamW decoupled decay isn't simply the same as MAP under adaptive optimizer.

## Q198. ★ Momentum?
A momentum convention uses $v_t=\beta v_{t-1}+(1-\beta)g_t$ and $\theta_{t+1}=\theta_t-\eta v_t$. It smooths noise and accumulates consistent gradient directions. Momentum can still overshoot. Adam's first moment uses a related moving average.

## Q199. ★ Adam equations?
Adam tracks $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. Its bias-corrected moments are $\widehat m_t=m_t/(1-\beta_1^t)$ and $\widehat v_t=v_t/(1-\beta_2^t)$. The update is $\theta_{t+1}=\theta_t-\eta\dfrac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}$. For a first gradient of $0.2$ with zero-initialized moments, the corrected moments are $0.2$ and $0.04$.

## Q200. ★ AdamW?
AdamW applies decoupled decay using $\theta_{t+1}=(1-\eta\lambda)\theta_t-\eta\dfrac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}$. Coupled L2 regularization adds $\lambda\theta_t$ to the gradient and changes the adaptive moments. Configure any separate weight-decay exclusions deliberately.
```python
import torch
decay=[]; no_decay=[]
for name,p in model.named_parameters():
    if not p.requires_grad: continue
    (no_decay if p.ndim<2 or name.endswith(".bias") else decay).append(p)
optimizer=torch.optim.AdamW([
    {"params":decay,"weight_decay":.01},
    {"params":no_decay,"weight_decay":0.}],lr=2e-5,betas=(.9,.95))
```
Grouping heuristic depends on architecture. LR/betas are illustrative.

## Papers
[BPE dropout](https://arxiv.org/abs/1910.13267) · [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [SimCSE](https://arxiv.org/abs/2104.08821) · [CPC/InfoNCE](https://arxiv.org/abs/1807.03748) · [VICReg](https://arxiv.org/abs/2105.04906) · [Autodiff](https://arxiv.org/abs/1502.05767) · [Adam](https://arxiv.org/abs/1412.6980) · [AdamW](https://arxiv.org/abs/1711.05101)
