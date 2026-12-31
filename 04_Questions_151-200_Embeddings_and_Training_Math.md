# Advanced embeddings and training mathematics — Q151–200
★ = high priority. Natural logs throughout, except bits explicitly noted.

## Q151. ★ Token healing?
A prompt ending in a partial token may constrain future segmentation poorly. Remove a final token and constrain generated prefix to reconstruct original text while allowing natural continuation; e.g. 'inter' plus 'national' might be resegmented as one token. Inference technique, no weight changes; method depends on engine.

## Q152. ★ Subword regularization?
Sample among valid segmentations during training rather than always deterministic best segmentation. $L=E_{s\sim q(s|x)}[-\log p_\theta(s)]$. Improves robustness to boundaries/rare forms potentially. Changes distribution from pretraining; evaluate.

## Q153. BPE dropout?
Randomly skip eligible merge operations, resulting in smaller subwords. At p=0 ordinary BPE; positive p creates stochastic segmentations, useful augmentation. Actual eligibility depends on preceding merges.

## Q154. ★ Tokenize separately vs concatenation?
$T(a+b)\ne T(a)+T(b)$ generally. 'inter' + 'national' may merge across boundary, as may spaces. For DPO/SFT use fully rendered sequence, inspect response boundary and avoid naive concatenation assumptions.

## Q155. ★ Offset mapping?
Token offsets map to source character spans. Fast tokenizer call: tokenizer(text,return_offsets_mapping=True,add_special_tokens=False). For 'Deep learning', spans [0,4),[5,13) possible. Useful for span annotations and completion masking. Special tokens and normalization require care.

## Q156. Align character annotation?
Entity [a,b), token [s,e) overlap if max(a,s)<min(b,e). Bengaluru→Ben,gal,uru: BIO B-LOC,I-LOC,I-LOC if supervising all subwords. Alternative first-subword only or pooling; ensure evaluation convention matches.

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
$\hat z=z/||z||$; normalized dot equals cosine, squared Euclidean distance=2−2cos. Equivalent rankings for unit vectors. Use F.normalize(x,dim=-1); magnitude may matter for some objectives.

## Q167. ★ Contrastive learning?
Pull relevant pairs together and distinguish unrelated examples. Learn representations for retrieval/reranking/classification. Example LoRA question and correct LoRA explanation form positive; unrelated web server document negative.
```mermaid
flowchart LR
 Q[Query] -->|high similarity| P[Relevant document]
 Q -->|low similarity| N[Irrelevant document]
```

## Q168. ★ Positives, negatives, hard/false negatives?
Positive relevant; easy negative unrelated; hard negative similar topic but wrong answer; false negative actually relevant. Hard examples improve discrimination, false negatives penalize desired behaviors. Mine with retrieval/rerankers and review.

## Q169. ★ Triplet loss?
$L=max(0,d(a,p)-d(a,n)+m)$. d_ap=.4,d_an=.7,m=.5→.2. Once negative exceeds positive by margin loss zero. Choose informative triplets; random ones often already satisfy margin.

## Q170. ★ InfoNCE?
$L=-\log[e^{s(q,p)/\tau}/\sum_j e^{s(q,p_j)/\tau}]$. Similarities in a batch make B×B matrix, diagonal positive. CE over candidate document IDs, not vocabulary tokens. Multi-positive data needs modified labels.

## Q171. ★ InfoNCE numerical example.
Scores [.9,.4,.1], τ=.1 →[9,4,1]. p+=1/(1+e^-5+e^-8)≈.99298, loss≈.00705. Low τ sharpens, can emphasize hard/false negatives. Compare τ against held-out recall.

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
$\theta_{t+1}=\theta_t-\eta\nabla L$. For w², update w←(1−2η)w. From w=4 with η=.2, 8 steps→4×.6^8≈.0672. 0<η<1 converges for this quadratic, η=1 oscillates, η>1 diverges. Neural objectives nonconvex.

## Q178. Numerical GD.
L=(w−3)², start0, η=.1. Gradient=2(w−3); w1=.6,w2=1.08,w3=1.464,w4=1.7712,w5=2.01696. Loss drops 9→5.76→3.6864→2.3593→1.5099→.9664.

## Q179. ★ Batch GD, SGD, mini-batch?
Full dataset gradient costly; single sample noisy; mini-batch balances throughput/variance. Uniform sample average unbiased for example-averaged objective, but variable-length token normalization changes weighting. Modern LLMs use mini-batches and adaptive optimizers.

## Q180. ★ Partial derivatives?
For f=3x²+2xy+y², ∂f/∂x=6x+2y, ∂f/∂y=2x+2y. At (1,2), gradient (10,6). Partial derivative holds other variables fixed.

## Q181. ★ Chain rule?
y=f(g(x)), dy/dx=(dy/dg)(dg/dx). z=wx+b,y=z² →∂y/∂w=2zx. Backprop applies local derivatives backward.
```mermaid
flowchart LR
 W[w and x] --> Z[z = wx+b]
 Z --> L[Loss = z squared]
 L -.2z.-> Z
 Z -.multiply x.-> W
```

## Q182. ★ Derive neuron backprop.
z=wx+b,a=σ(z),L=.5(a−y)². ∂L/∂a=a−y, ∂a/∂z=a(1−a), ∂z/∂w=x. Thus ∂L/∂w=(a−y)a(1−a)x; bias gradient omits x.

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
For f:R^n→R^m, forward computes Jv efficiently, reverse computes uᵀJ efficiently. Full Jacobian by forward preferable few inputs, reverse few outputs. Scalar LLM loss over billions of parameters makes reverse-mode natural.

## Q186. ★ Jacobian?
$J_{ij}=\partial f_i/\partial x_j$. For f=(x²+y,xy), J=[[2x,1],[y,x]], at (2,3)=[[4,1],[3,2]]. Explicit Jacobians costly; products suffice.

## Q187. ★ JVP/VJP?
JVP=Jv (output perturbation from input direction), VJP=uᵀJ (reverse gradient). For J=[[4,1],[3,2]], v=[1,2]→[6,7]; u=[1,2]→[10,5]. Backprop mainly VJPs; JVP useful sensitivities.

## Q188. ★ Hessian?
Second derivatives H_ij. For 3x²+2xy+y², H=[[6,2],[2,2]]. Positive definite at stationary point implies strict local minimum under smoothness. 7B squared entries×4 bytes≈196 exabytes; use Hessian-vector products/approximations.

## Q189. ★ Vanishing/exploding gradients?
Repeated Jacobian products can shrink/grow. Scalar factor .9 across 50 layers gives .00515; 1.1 gives 117.39. Residuals, normalization, initialization and clipping improve stability. Clip doesn't fix underflow or root-cause instability.

## Q190. ★ Gradient clipping?
$g'=g\min(1,c/||g||_2)$. g=[3,4], norm5, threshold1→[.6,.8]. Clip after accumulation and unscale. Persistent clipping is a diagnostic signal. Use distributed global norm when sharded.

## Q191. ★ Entropy?
$H(P)=-\sum p_i\log p_i$. Binary fair coin 1 bit=ln2 nats; deterministic entropy0. Fixed finite vocabulary uniform maximizes entropy. RL monitors entropy for exploration and overconcentration.

## Q192. ★ Cross-entropy decomposition?
$H(P,Q)=H(P)+KL(P||Q)$. Since P fixed, minimizing CE equals minimizing forward KL. One-hot P has zero entropy, so NLL of correct outcome. Fundamental to SFT and KD.

## Q193. ★ KL divergence?
$KL(P||Q)=\sum_i p_i\log(p_i/q_i)$, nonnegative, zero iff distributions equal (a.e.), asymmetric, not a metric. Infinite if positive P where Q=0. Used in KL-regularized RL, KD and policy drift.

## Q194. ★ Numerical KL.
P=[.8,.2], Q=[.5,.5]. KL(P||Q)=.8 ln1.6+.2 ln.4≈.192745 nats; reverse=.5 ln.625+.5 ln2.5≈.223144. Direction matters.

## Q195. ★ Forward vs reverse KL?
Forward teacher→student expectation under teacher tends to cover modes; reverse under student tends to avoid low teacher mass and can select modes for restricted student family. Not universal. Standard KD often forward; MiniLLM researches reverse. Need appropriate sampling and support.

## Q196. ★ Maximum likelihood?
$\theta^*=\arg\max_\theta\prod_i p_\theta(x_i)$; maximize sum log probabilities or minimize NLL. For autoregressive text sum over conditional token log probabilities. Mask only intended targets in SFT.

## Q197. ★ MLE vs MAP?
MAP maximizes posterior proportional likelihood×prior; objective log p(D|θ)+log p(θ). Gaussian prior implies L2 penalty with appropriate scaling. MLE no explicit prior; AdamW decoupled decay isn't simply the same as MAP under adaptive optimizer.

## Q198. ★ Momentum?
EMA v_t=βv_{t−1}+(1−β)g_t; update θ−ηv_t (one convention). Smooths noise and accelerates consistent directions, can overshoot. Adam first moment related.

## Q199. ★ Adam equations?
m_t=β1m_prev+(1−β1)g; v_t=β2v_prev+(1−β2)g²; bias correct mhat=m/(1−β1^t), vhat=v/(1−β2^t); update −ηmhat/(sqrt(vhat)+ε). At first gradient .2, β1=.9,β2=.999, m=.02,v=.00004, corrected .2,.04; η=.001→−.001 approximately. v estimates uncentered second moment, not variance.

## Q200. ★ AdamW?
Decoupled weight decay: θ_new=(1−ηλ)θ−ηmhat/(sqrt(vhat)+ε). Coupled L2 adds λθ to gradients and changes adaptive moments. Exclude biases/norms as appropriate; only trainable parameters in optimizer.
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
