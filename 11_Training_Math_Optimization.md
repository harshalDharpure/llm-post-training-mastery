# Training mathematics and optimization — Q201–275

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. linear learning-rate warmup

### Q201. What is linear learning-rate warmup, and why does it matter?

**Fundamental.** A ramp from small to target step size reduces early unstable parameter updates while optimizer moments and activations settle.

### Q202. How does linear learning-rate warmup work in practice?

**Mechanism.** Linear warmup uses $\eta(t)=\eta_{\max}t/W$ for $0\le t\le W$. Advance the scheduler on optimizer updates, after the accumulated microbatches.

Warmup controls the step size during the first updates; it does not change the objective. For peak learning rate $2\times10^{-4}$ and 400 warmup updates, update 120 uses $2\times10^{-4}\cdot120/400=6\times10^{-5}$. With gradient accumulation, count optimizer updates, not individual microbatches. On resume, restore optimizer and scheduler state to avoid accidentally repeating warmup or changing the decay schedule.

### Q203. At step 120 of 400 warmup steps with target 0.0002, what is LR?

**Scenario / numerical.** 0.0002*120/400=0.00006; count actual updates including skipped overflow handling consistently.

### Q204. Why does loss spike immediately after warmup?

**Debugging / analysis.** Inspect gradient norm, peak LR, data shift and scheduler continuity; compare a lower peak or longer warmup under identical seed.

### Q205. When is long warmup wasteful?

**Advanced design.** Short fine-tuning budgets may spend too many updates at tiny LR; tune in proportion to optimizer steps and observe early stability.

## 02. cosine learning-rate decay

### Q206. What is cosine learning-rate decay, and why does it matter?

**Fundamental.** Smooth schedule reducing step size toward a floor as optimization progresses; useful after warmup.

### Q207. How does cosine learning-rate decay work in practice?

**Mechanism.** Use $\eta(u)=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi u))$ for normalized progress $u\in[0,1]$.

### Q208. What is halfway LR for peak 2e-4 and floor 2e-5?

**Scenario / numerical.** At u=.5 cosine zero; average endpoints=1.1e-4.

### Q209. Why can resuming a run unexpectedly reset LR?

**Debugging / analysis.** Scheduler state or total-step config not restored. Persist optimizer, scheduler, global step and token budget.

### Q210. Cosine versus constant schedule for adapter tuning?

**Advanced design.** Cosine favors late refinement; constant is convenient for uncertain duration and comparisons; tune on validation rather than assuming one schedule is best.

## 03. gradient accumulation normalization

### Q211. What is gradient accumulation normalization, and why does it matter?

**Fundamental.** Accumulate gradients across microbatches before one optimizer step to simulate larger effective batches without proportional activation storage.

### Q212. How does gradient accumulation normalization work in practice?

**Mechanism.** For equal microbatch weights, divide loss by K; for variable target lengths accumulate token-summed loss and normalize by total supervised tokens.

### Q213. Two microbatches have 10 targets with mean loss2 and 90 with mean loss1; correct mean?

**Scenario / numerical.** (10*2+90*1)/100=1.1; averaging means gives biased 1.5.

The target objective decides the weighting: token-average training gives each of the 100 valid tokens equal weight, while sequence-average training may deliberately give each sequence equal weight. For a token average, combine token-summed losses or gradients and divide by the total valid-token count. In distributed training, additionally account for whether the framework sums or averages gradients across workers.

### Q214. Why does changing accumulation change loss curves?

**Debugging / analysis.** Check denominator, optimizer-step schedule, gradient clipping placement and dropout/data order; compare effective supervised tokens.

### Q215. How should DDP accumulation use synchronization?

**Advanced design.** Use no_sync for earlier microsteps if supported; synchronize last gradient, account for rank averaging and global token denominator.

## 04. global batch size and data parallelism

### Q216. What is global batch size and data parallelism, and why does it matter?

**Fundamental.** Effective sequences per update equal microbatch times accumulation times independent data-parallel replicas; TP shards one example, not extra examples.

### Q217. How does global batch size and data parallelism work in practice?

**Mechanism.** The effective batch in sequences is $B=mKD$, where $m$ is sequences per microbatch, $K$ is accumulation steps, and $D$ is data-parallel replicas. Track processed and supervised tokens separately.

### Q218. Eight GPUs with TP2 and DP4, microbatch2, accumulation8: batch size?

**Scenario / numerical.** 2*8*4=64 sequences; TP workers share examples, so multiplying by eight overcounts.

### Q219. Why does a larger batch with same LR degrade convergence?

**Debugging / analysis.** Noise, number of optimizer steps, token mix and schedule changed; compare token budgets and retune LR.

### Q220. When is linear LR scaling unsafe?

**Advanced design.** Adaptive optimizers, high curvature or very large batches may need smaller scaling; run stability sweeps and measure task quality.

## 05. token-weighted objective

### Q221. What is token-weighted objective, and why does it matter?

**Fundamental.** A token mean gives each valid target equal contribution; sequence mean instead gives each response equal contribution.

### Q222. How does token-weighted objective work in practice?

**Mechanism.** Token mean=sum loss/sum valid tokens; sequence mean=mean(per-sequence mean), both legitimate but distinct.

### Q223. A two-token response losses 1,1 and eight-token response losses all 3: compare?

**Scenario / numerical.** Token mean=(2+24)/10=2.6; sequence mean=(1+3)/2=2.

### Q224. Why does long-answer data dominate training?

**Debugging / analysis.** Token-averaged CE assigns more total weight to longer responses; inspect token share by domain and length.

### Q225. When use sequence-level weighting?

**Advanced design.** For tasks where each example should count equally or length bias is harmful; report objective and monitor short/long slices.

## 06. gradient noise scale

### Q226. What is gradient noise scale, and why does it matter?

**Fundamental.** Stochastic gradients fluctuate across batches; signal-to-noise affects useful batch size and learning-rate choice.

### Q227. How does gradient noise scale work in practice?

**Mechanism.** Estimate mean g and covariance across independent batches; variance of batch average often shrinks roughly as 1/B assuming independence.

### Q228. If independent per-example gradient variance is 64, variance of average of 16?

**Scenario / numerical.** 64/16=4; correlated or nonuniform examples invalidate simple rule.

### Q229. Why do duplicated examples reduce effective diversity?

**Debugging / analysis.** Correlated gradients lower independent information; deduplicate and inspect batch composition across ranks.

### Q230. How choose batch size under compute budget?

**Advanced design.** Sweep tokens/update and LR; larger batch can improve hardware utilization but fewer updates and diminishing optimization benefit.

## 07. AdaFactor

### Q231. What is AdaFactor, and why does it matter?

**Fundamental.** Adaptive optimizer using factored second-moment statistics for matrix parameters, reducing optimizer memory.

### Q232. How does AdaFactor work in practice?

**Mechanism.** Approximate matrix v via row and column statistics; state O(m+n) instead of O(mn) for factored second moments.

### Q233. For 4096-square matrix, compare number of second-moment entries?

**Scenario / numerical.** Full 16,777,216; factored about 8192, ignoring other state and implementation details.

### Q234. Why does switching AdamW to Adafactor change training?

**Debugging / analysis.** Different scaling, epsilon, clipping, momentum and LR conventions. Do not reuse Adam hyperparameters blindly.

### Q235. Should you choose factorized optimizer for every parameter?

**Advanced design.** Matrices benefit; vectors/small tensors less so. Evaluate quality and kernel support, not memory savings alone.

## 08. Lion optimizer

### Q236. What is Lion optimizer, and why does it matter?

**Fundamental.** A momentum/sign-based optimizer variant with smaller state than two-moment Adam; update magnitude generally less adaptive per coordinate.

### Q237. How does Lion optimizer work in practice?

**Mechanism.** Typical Lion computes sign of a momentum/gradient mixture and separately updates momentum; decoupled decay is implementation-specific.

### Q238. If sign update is [+1,-1] and LR=.001, parameter changes?

**Scenario / numerical.** Ignoring decay, subtract .001 times sign: [-.001,+.001].

### Q239. Why can Lion degrade when using AdamW LR?

**Debugging / analysis.** Sign steps differ in magnitude; tune LR/decay and compare gradient/value trajectories, not same numeric LR assumption.

### Q240. When compare Lion to AdamW?

**Advanced design.** When state memory or throughput matters; hold token budget and eval constant and tune each fairly.

## 09. Muon-style matrix optimization

### Q241. What is Muon-style matrix optimization, and why does it matter?

**Fundamental.** Matrix-update optimizer family that orthogonalizes or approximately whitens momentum updates, typically targeting 2-D weight matrices.

### Q242. How does Muon-style matrix optimization work in practice?

**Mechanism.** Apply approximate polar-factor or Newton-Schulz-style transforms to matrix updates; other parameter types often use AdamW.

### Q243. Why not use matrix orthogonalization on bias vectors directly?

**Scenario / numerical.** They lack meaningful matrix axes; use an optimizer appropriate to vectors and normalization parameters.

### Q244. What if orthogonalization incurs high overhead?

**Debugging / analysis.** Profile update kernels, communication, precision and matrix shape; compare wall-clock and final quality to simpler optimizer.

### Q245. Should Muon replace all optimization indiscriminately?

**Advanced design.** No. Consider shape, distributed implementation, baseline and stability; implementation variants differ.

## 10. Hessian-vector product

### Q246. What is Hessian-vector product, and why does it matter?

**Fundamental.** Computes directional curvature without materializing the enormous Hessian of a scalar loss.

### Q247. How does Hessian-vector product work in practice?

**Mechanism.** For a fixed vector $v$, the Hessian–vector product is $H v=
abla_\theta[(
abla_\theta\mathcal L)^\top v]$. Retain the gradient graph if the autodiff library requires it for higher derivatives.

### Q248. For L=x²+3y² and v=(1,2), what is Hv?

**Scenario / numerical.** H=diag(2,6); product=(2,12).

### Q249. Why do HVPs exhaust memory?

**Debugging / analysis.** Higher-order graph and saved activations are expensive; compute on subsets, use checkpointing or approximation.

### Q250. How useful is curvature in LLM training?

**Advanced design.** It diagnoses conditioning and motivates preconditioners, but exact Hessian storage infeasible; use scalable approximations.

## 11. Fisher information

### Q251. What is Fisher information, and why does it matter?

**Fundamental.** Expected outer product of score gradients, describing local sensitivity of a probabilistic model distribution.

### Q252. How does Fisher information work in practice?

**Mechanism.** With score $s=
abla_\theta\log p_\theta$, the Fisher information is $F=\mathbb E[ss^\top]$. Under regularity conditions, local KL is approximately $\tfrac12\delta^\top F\delta$ for a small parameter displacement $\delta$.

### Q253. If scalar F=4 and delta=.1, approximate KL?

**Scenario / numerical.** 0.5*4*.01=.02 nats near reference; larger steps violate local approximation.

### Q254. Why is empirical Fisher not exactly Hessian?

**Debugging / analysis.** Empirical outer products use observed labels, while model expectation and Hessian equivalence require assumptions.

### Q255. How use Fisher for continual adaptation?

**Advanced design.** EWC-like penalties weight changes along important coordinates; diagonal approximations lose correlations and require validation.

## 12. trust region and natural gradient

### Q256. What is trust region and natural gradient, and why does it matter?

**Fundamental.** Constrain distribution change rather than raw Euclidean parameter movement; natural gradients use information geometry.

### Q257. How does trust region and natural gradient work in practice?

**Mechanism.** Maximize $g^\top\delta$ subject to $\tfrac12\delta^\top F\delta\le c$. For positive-definite $F$, the direction is proportional to $F^{-1}g$.

### Q258. With scalar g=2,F=4, unconstrained natural direction?

**Scenario / numerical.** The natural-gradient direction in the scalar example is $F^{-1}g=0.5$. Its step scale is constrained by the KL budget.

### Q259. Why is PPO clipping not a strict trust region?

**Debugging / analysis.** Clips sampled surrogate incentive rather than constraining all actions/sequences; measured KL can still exceed target.

### Q260. Why avoid full natural-gradient inverse for billions of weights?

**Advanced design.** Quadratic storage/inversion prohibitive; approximate via blocks, low rank, HVPs or first-order clipped objectives.

## 13. regularization and weight decay

### Q261. What is regularization and weight decay, and why does it matter?

**Fundamental.** Controls overfitting by discouraging undesirable complexity; decoupled decay shrinks parameters independently from adaptive gradient moments.

### Q262. How does regularization and weight decay work in practice?

**Mechanism.** AdamW multiplies weights by (1-eta*lambda) then applies adaptive loss gradient; dropout randomly removes activations during training.

### Q263. With theta=2, eta=.01, decay=.1 and zero gradient, new theta?

**Scenario / numerical.** (1-.001)*2=1.998 assuming no nonzero momentum.

### Q264. Why does high weight decay hurt LoRA?

**Debugging / analysis.** It may suppress small adapter updates; inspect adapter norms and held-out loss, tune decay with alpha/rank.

### Q265. When prefer dropout versus data replay?

**Advanced design.** Dropout regularizes learned features; replay preserves specific old capabilities. They solve different problems.

## 14. catastrophic forgetting and retention

### Q266. What is catastrophic forgetting and retention, and why does it matter?

**Fundamental.** Adapting to new distributions may damage pretrained or previously fine-tuned capabilities.

### Q267. How does catastrophic forgetting and retention work in practice?

**Mechanism.** Measure fixed general and domain eval before/after; mitigate with smaller step, replay, PEFT, regularization or task-specific adapters.

### Q268. Domain improves 60→80 but general drops 85→70: what report?

**Scenario / numerical.** +20 and -15 percentage points separately; don't conceal regression in a single average.

### Q269. Why might perplexity improve while old task accuracy falls?

**Debugging / analysis.** New corpus likelihood can improve at expense of behavior on old distribution; evaluate slices and actual generations.

### Q270. When isolate tasks with adapters rather than mixed FT?

**Advanced design.** When tasks conflict or require independent updates; serving complexity grows and shared learning may be reduced.

## 15. importance sampling for training estimates

### Q271. What is importance sampling for training estimates, and why does it matter?

**Fundamental.** Reweights observations drawn from another distribution to estimate expectation under target distribution.

### Q272. How does importance sampling for training estimates work in practice?

**Mechanism.** E_p[f]=E_q[(p/q)f] when q covers p support; ratios can be high variance.

### Q273. If p(a)=.6 and q(a)=.2, importance weight?

**Scenario / numerical.** 3; sample contribution is multiplied by three, assuming distributions describe same event.

### Q274. Why are sequence-level importance weights unstable?

**Debugging / analysis.** Products of token ratios grow or shrink exponentially; use log space, clipping/variance control with understood bias.

### Q275. When is clipping importance ratios reasonable?

**Advanced design.** When variance dominates practicality; acknowledge estimator bias and monitor distribution mismatch.

## Deep-dive laboratory: stable optimization

**Derivation.** For supervised positions $S$ and logits $z$, let $p=\operatorname{softmax}(z)$. At a position with class label $y$, $\mathcal L=\operatorname{LSE}(z)-z_y$ and $\partial\mathcal L/\partial z_j=p_j-\mathbf{1}_{j=y}$. Sum contributions and divide by $\lvert S\rvert$ for a token mean. Global norm clipping uses $g'=g\min(1,c/\lVert g\rVert_2)$. Adam's first and second moments follow

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t, & \widehat m_t&=\frac{m_t}{1-\beta_1^t},\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2, & \widehat v_t&=\frac{v_t}{1-\beta_2^t}.
\end{aligned}
$$

AdamW decouples weight decay using $\theta_{t+1}=(1-\eta\lambda)\theta_t-\eta\,\widehat m_t/(\sqrt{\widehat v_t}+\epsilon)$. Adding $\lambda\theta_t$ to the adaptive gradient generally gives a different update.

```mermaid
flowchart TD
 A["Examples and masks"] --> B["Stable log-softmax"]
 B --> C["Token-weighted loss"]
 C --> D["Backward"]
 D --> E["Unscale and reduce"]
 E --> F["Clip"]
 F --> G["AdamW update"]
 G --> H["LR schedule"]
```

**Worked example.** For logits (1000,999), subtract the maximum to get (0,−1), so probabilities are approximately (0.7311,0.2689). The loss for class 0 is 0.3133, and its logit gradient is (−0.2689,+0.2689). Never exponentiate the original 1000 directly. A gradient (3,4) has norm 5; clipping to 1 yields (0.6,0.8).

```python
import math
z = [1000., 999.]
m = max(z)
logsumexp = m + math.log(sum(math.exp(t-m) for t in z))
p = [math.exp(t-logsumexp) for t in z]
assert abs((logsumexp-z[0])-0.3132616875) < 1e-8
g = [3., 4.]
norm = math.sqrt(sum(x*x for x in g))
clipped = [x*min(1.,1./norm) for x in g]
assert clipped == [0.6000000000000001, 0.8]
```

**Interview debugging pattern:** if loss becomes NaN, capture the first nonfinite tensor (not just the final loss); check invalid labels, all-masked softmax rows, overflow, LR, optimizer state, clipping order and activation statistics. Reproduce on a small fixed batch in higher precision before altering several hyperparameters.

