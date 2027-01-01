# Training mathematics and optimization — Q201–275

See why two microbatches with different label counts contribute different amounts to the average loss. [Token-average loss animation](../animations.md#2-token-average-loss)

Work through the topics in order if this is your first pass. Each set starts with the idea and how it works, then asks you to calculate a result, debug a failure, and make an engineering decision. The examples use small numbers you can work through by hand.

## 01. linear learning-rate warmup

### Q201. What is linear learning-rate warmup, and why does it matter?

Linear warmup gradually raises the learning rate during the first few optimizer updates. The learning rate controls how far weights move in response to a gradient. Early updates can be unusually large because gradient scales and the optimizer's moving averages are still changing. A gradual increase can keep the first batches from moving the model too far before you have evidence the target rate is stable. For a LoRA run, compare early gradient norms, loss spikes and validation quality with and without warmup at the same peak rate.

### Q202. How does linear learning-rate warmup work in practice?

Choose a target learning rate and a warmup length measured in optimizer updates. At each update, multiply the target rate by the fraction of warmup completed. For a target of 0.0002 over 100 updates, the rate at update 25 is 0.00005 and reaches 0.0002 at update 100 under this indexing. If you accumulate eight microbatches, the scheduler normally advances once after the optimizer update, so 100 warmup updates require 800 microbatches. Check how your scheduler handles its first step and skipped mixed-precision updates.

### Q203. At step 120 of 400 warmup steps with target 0.0002, what is LR?

The learning rate is **0.00006**. At update 120, you have completed $120/400=0.30$ of the ramp. Multiply $0.0002$ by $0.30$ to get $0.00006$. If the log calls microbatch 120 a “step” and you accumulate four microbatches per optimizer update, you are only at optimizer update 30. Check what the run logs count before applying the formula.

### Q204. Why does loss spike immediately after warmup?

First plot the actual learning rate and gradient norm around the spike. If the scheduler jumps at the transition, inspect update counting and the warmup-to-decay boundary. If the curve is continuous, replay the same batches with a lower peak rate. Also inspect whether the first bad batch is unusually long, heavily masked or from a different domain. A spike that follows the same batch points toward data or numerical behavior. A spike that follows peak learning rate across runs points toward the update size.

### Q205. When is long warmup wasteful?

Long warmup can use a large fraction of a short fine-tuning run at very small rates. For example, with 100 total updates and 80 warmup updates, the model spends 40 updates below half the peak. That may leave too little time near a useful step size. Compare shorter and longer ramps at the same token budget, peak rate and validation checkpoints. Choose enough warmup to control early failures while preserving useful training time.

## 02. cosine learning-rate decay

### Q206. What is cosine learning-rate decay, and why does it matter?

Cosine decay lowers the learning rate from a peak toward a floor along a smooth curve. The schedule changes slowly near its endpoints and faster near the middle. After warmup, early updates can make larger adjustments and later updates make smaller refinements. A useful comparison is a constant learning rate at the same token budget. Pick by held-out task quality and stability, since a smooth schedule alone does not guarantee better results.

### Q207. How does cosine learning-rate decay work in practice?

Measure progress through the decay phase after warmup. Progress is zero at the start, one half at the midpoint and one at the end. The cosine term maps these points to one, zero and minus one, so the rate moves through the peak, the average of the endpoints and the floor. If a run has 20 warmup updates and 80 decay updates, it reaches the midpoint of decay at update 60. Count optimizer updates and define the schedule endpoints up front.

### Q208. What is halfway LR for peak 2e-4 and floor 2e-5?

The halfway rate is **0.00011**. A cosine schedule is halfway between the endpoints when progress through the decay phase is 50%. The average of 0.00020 and 0.00002 is 0.00011. If a 100-update run reserves its first 20 updates for warmup, the halfway point of decay is update 60, even though update 50 is halfway through the overall run.

### Q209. Why can resuming a run unexpectedly reset LR?

The schedule needs to know how many optimizer updates have already happened and how much of the original schedule remains. Loading only model weights leaves these values fresh, so training may repeat warmup. A changed total-step setting can also change the curve even if the global step is restored. Save and restore the optimizer and scheduler state, step count and training configuration. Compare the learning rate immediately before and after resuming against an uninterrupted run.

### Q210. Cosine versus constant schedule for adapter tuning?

Use a constant rate as an easy-to-interpret baseline when a short adapter run might end early. Consider cosine decay when the update budget is known and the last part of the run benefits from smaller steps. For a fair comparison, use the same model, data order, token budget and evaluation checkpoints. Tune the peak and floor rather than assuming the same numeric rate gives the same overall amount of adaptation. Check the best validation checkpoint and general-task regressions.

## 03. gradient accumulation normalization

```mermaid
flowchart TD
    A["Start an optimizer update with empty gradients"] --> B["Read the next microbatch"]
    B --> C["Add its supervised-token loss contribution"]
    C --> D{"Last microbatch for this update?"}
    D -->|"No"| B
    D -->|"Yes"| E["Finish gradient reduction and normalization"]
    E --> F["Clip the gradient if needed"]
    F --> G["Update weights and advance the learning-rate schedule"]
```

### Q211. What is gradient accumulation normalization, and why does it matter?

Gradient accumulation splits a larger batch into smaller forwards and backwards. Each microbatch contributes a gradient, but the optimizer applies the combined result only after the accumulation window. This reduces peak activation storage because one microbatch can finish before the next starts. Normalization determines how strongly each microbatch contributes. For a token-average loss, a microbatch with 90 valid labels should contribute nine times the total weight of one with 10, at the same average gradient per token.

### Q212. How does gradient accumulation normalization work in practice?

For equally weighted microbatches, divide each mean loss by the number of accumulated microbatches before backpropagating. If valid-token counts differ and you want a global token average, sum the valid-token losses and normalize by the total number of valid labels. Clear gradients before the accumulation window and step once after the last microbatch. Check the training library's averaging, because dividing again inside a helper can make the effective update too small.

### Q213. Two microbatches have 10 targets with mean loss2 and 90 with mean loss1; correct mean?

The token-average loss is **1.1**. The first microbatch contributes $10\times2=20$ units of loss and the second contributes $90\times1=90$. There are 100 supervised targets, so the result is $(20+90)/100=1.1$. Averaging the two means produces 1.5 and gives each microbatch equal weight. Apply the same principle to gradients if the intended training objective weights each supervised token equally.

### Q214. Why does changing accumulation change loss curves?

Changing the accumulation count can also change the global batch size, the number of optimizer updates per epoch and the points where warmup or decay occur. To isolate an implementation issue, keep the global batch fixed and compare a single update using the same examples. Check the token denominator, when gradients are cleared, when clipping occurs and whether distributed reduction averages gradients. Disable stochastic operations where practical for this one-step comparison.

### Q215. How should DDP accumulation use synchronization?

Distributed data parallel training usually averages gradients across replicas. With PyTorch DDP, you can use the documented no_sync context during earlier microbatches, then synchronize at the last one. This saves communication while preserving the accumulated gradient. If ranks have different valid-token counts, make sure rank averaging and the global token denominator give each token its intended weight. Compare gradients against an equivalent one-device batch before scaling up, including a final accumulation window with fewer microbatches.

## 04. global batch size and data parallelism

### Q216. What is global batch size and data parallelism, and why does it matter?

Global batch size is the number of distinct training examples consumed for one optimizer update. Each data-parallel replica gets its own examples, so those counts add together. Tensor-parallel devices divide the work of processing the same examples, so they do not add independent examples. Two sequences per replica across four replicas and eight accumulation steps gives 64 sequences per update. Also log supervised tokens, because two 64-sequence batches can differ greatly in label count.

### Q217. How does global batch size and data parallelism work in practice?

Multiply the number of sequences in a microbatch by the number of accumulation steps and then by the number of data-parallel replicas. This calculation assumes full microbatches and different examples across replicas. With 3 sequences, 4 accumulation steps and 2 replicas, the full update contains 24 sequences. If you pack multiple conversations into one row, track original examples and valid tokens separately from the packed-row count.

### Q218. Eight GPUs with TP2 and DP4, microbatch2, accumulation8: batch size?

The batch contains **64 sequences per optimizer update**. The eight GPUs form four data-parallel replicas of two tensor-parallel GPUs each. Each replica processes two sequences per microbatch, and each update accumulates eight microbatches. Multiply $4\times2\times8=64$. Multiplying by all eight GPUs would count each example twice because the two devices in each tensor-parallel replica cooperate on the same batch.

### Q219. Why does a larger batch with same LR degrade convergence?

A bigger batch averages away more gradient noise and yields fewer optimizer updates when you keep the token budget fixed. It can also change the number of tokens that fall in the warmup phase if the schedule is configured in updates. Compare validation quality at matched tokens and wall-clock time, and inspect the actual schedule at each batch size. Sweep learning rate with the new batch size. The old rate may have been tuned for a different update frequency and gradient variance.

### Q220. When is linear LR scaling unsafe?

Linear scaling doubles the learning rate when batch size doubles. Treat it as a starting hypothesis because a larger step can overshoot in high-curvature regions, and adaptive optimizers can respond differently to changes in gradient statistics. An eightfold jump is especially worth testing in steps. Compare the original rate, a moderate increase and linear scaling on a short pilot. Check loss stability, gradient norms, clipping frequency and held-out task quality.

## 05. token-weighted objective

### Q221. What is token-weighted objective, and why does it matter?

A token-weighted objective gives each supervised token the same weight in the final loss. This means a response with 100 valid labels has ten times the aggregate weight of a response with 10 labels. A sequence-average objective first averages losses within each response and then gives each response equal weight. This choice matters when long reasoning traces and short factual answers appear in the same dataset. It changes which errors the optimizer spends more effort reducing.

### Q222. How does token-weighted objective work in practice?

For a token mean, add all supervised token losses across the batch and divide by the total valid-token count. For a sequence mean, divide each response's loss sum by its own valid-token count, then average responses. Exclude padding and any prompt tokens masked out by the task. Define how to handle rows with no valid targets and confirm that accumulation and distributed reduction preserve the same weighting.

### Q223. A two-token response losses 1,1 and eight-token response losses all 3: compare?

The token mean is **2.6** and the sequence mean is **2.0**. The short response adds $1+1=2$ loss units and the longer response adds $8\times3=24$. The token mean divides $26$ by the 10 valid targets. The two response means are 1 and 3, so their unweighted average is 2.0. This shows how a long response with high loss affects a token-averaged run more strongly.

### Q224. Why does long-answer data dominate training?

A dataset may contain equal numbers of long and short examples and still be dominated by long responses in token-average training. For instance, ten 100-token responses contribute 1,000 labels, while ten 10-token responses contribute 100. Measure valid labels by domain and length after tokenization and truncation. If long responses outweigh more important examples, test a data mix or loss weighting that matches the target task, then verify short and long evaluation slices separately.

### Q225. When use sequence-level weighting?

Use sequence weighting when success is counted per request and you want one long example to have the same aggregate influence as one short example. For example, an assistant that must return a brief structured label should not have that task drowned out by a few long explanation traces. Supervise the right tokens first, then compare equal-per-token and equal-per-response training using a held-out set. Check whether noisy very short responses become disproportionately influential under the latter choice.

## 06. gradient noise scale

### Q226. What is gradient noise scale, and why does it matter?

A batch gradient estimates the direction the loss would change on the full data. Different random batches give different estimates. Gradient noise scale describes how large that variation is relative to the shared learning signal. If noise is large, a bigger batch can make updates more consistent. Once the gradient estimate is already stable, a larger batch may mainly improve throughput or reduce the number of updates available at a fixed token budget. Treat the scale as a diagnostic that can change during training.

### Q227. How does gradient noise scale work in practice?

At the same checkpoint, measure gradients on several independently sampled batches under the same loss normalization. Their average estimates the shared direction, and the variation around it estimates the noise. For independent, identically distributed examples, multiplying batch size by four reduces variance of the mean gradient by a factor of four. In a large model, use sampled layers or gradient norms when full gradient statistics are too expensive, and note the limitations of the proxy.

### Q228. If independent per-example gradient variance is 64, variance of average of 16?

The variance is **4**, assuming the gradients are independent draws with the same variance. The variance of the sum is $16\times64=1024$. An average divides the sum by 16, so its variance is divided by $16^2$, giving 4. The standard deviation is therefore 2. If all 16 gradients were exact copies of the same random gradient, averaging would leave the variance at 64.

### Q229. Why do duplicated examples reduce effective diversity?

Two paraphrases of the same example may push the model in almost the same direction. They count as two rows for throughput but can provide less independent evidence than two different examples. Positive covariance means averaging the gradients removes less noise than the independence formula predicts. Check duplicate and near-duplicate clusters across data-parallel replicas and follow the effective distribution of topics. Deduplicate repeated material when broad coverage matters, or give deliberate repeats an explicit sampling weight.

### Q230. How choose batch size under compute budget?

Choose a few feasible numbers of supervised tokens per update and compare learning rates for each. Measure quality at the same token budget, then compare time and memory to reach the same validation score. A larger batch can keep accelerator kernels busy while producing fewer updates for the same tokens. A smaller batch may be noisier but update more often. Report both tokens per second and quality so the hardware and optimization tradeoffs are visible.

## 07. AdaFactor

### Q231. What is AdaFactor, and why does it matter?

Adafactor is an adaptive optimizer that can store approximate second-moment information using separate row and column statistics. A second moment tracks the scale of squared gradients, which helps adjust updates. A large matrix can therefore avoid allocating a second-moment value for every individual weight. This is most useful when optimizer state consumes substantial memory during full fine-tuning. Measure total memory including weights, gradients and activations to see whether that saving addresses the bottleneck.

### Q232. How does AdaFactor work in practice?

For a matrix of gradients, track the average squared gradient for each row and each column. Reconstruct a per-entry scale from their combination rather than storing the full squared-gradient history. For a matrix with $m$ rows and $n$ columns, the two factors contain $m+n$ values, compared with $mn$ for a full second-moment tensor. The reconstructed scale approximates the full statistic. Vector parameters may use an unfactored state depending on the implementation.

### Q233. For 4096-square matrix, compare number of second-moment entries?

A $4096\times4096$ matrix has **16,777,216** entries. A full second moment stores one for each entry. A factored second moment stores 4,096 row statistics plus 4,096 column statistics, or **8,192**. That is a 2,048-fold reduction for this particular state tensor. The total training memory saving is smaller because the weights, gradients, activations and optional additional optimizer state still consume memory.

### Q234. Why does switching AdamW to Adafactor change training?

The optimizer change affects more than storage. Adafactor implementations may use factored moments, update clipping, parameter-scale adjustments and a relative learning-rate schedule. An AdamW learning-rate setting may therefore produce a different effective update size or even be ignored by a relative-step configuration. Start by reading the implementation settings, measure the ratio of update norm to parameter norm, and compare validation quality at matched tokens after tuning each optimizer.

### Q235. Should you choose factorized optimizer for every parameter?

Factorization helps most for large two-dimensional weights such as attention or MLP projections. A bias vector has a single axis, so it does not offer a useful row-column decomposition. Small tensors may save too little memory to justify specialized kernels or approximation. Check which tensors are factored in the implementation, then measure peak memory, step time and task quality. If activation storage dominates, reducing optimizer state alone may buy little extra context length.

## 08. Lion optimizer

### Q236. What is Lion optimizer, and why does it matter?

Lion uses momentum and the sign of a gradient–momentum mixture to choose update directions. Whereas Adam typically stores both a first and a second moment per parameter, Lion typically stores one momentum tensor. The sign gives a positive, negative or zero direction for each coordinate, so the raw coordinate update uses the same absolute learning-rate scale for every nonzero sign. This can help with optimizer memory, but the different update dynamics require separate tuning.

### Q237. How does Lion optimizer work in practice?

Combine the stored momentum and the current gradient to choose a sign for each coordinate, then subtract the learning rate times that sign. Update the stored momentum using the configured moving-average coefficient. Many Lion implementations use one coefficient for choosing the sign and another for updating the momentum. For a positive sign, the parameter moves downward under minimization. Decoupled weight decay is a separate term, so check its settings when comparing update magnitudes.

### Q238. If sign update is [+1,-1] and LR=.001, parameter changes?

The changes are **minus 0.001** for the first parameter and **plus 0.001** for the second, ignoring decay. The optimizer subtracts the sign times the learning rate. If the starting pair is $(0.5,0.5)$, it becomes $(0.499,0.501)$. The signs describe the directions to subtract, so the negative sign on the second coordinate causes an increase.

### Q239. Why can Lion degrade when using AdamW LR?

Lion and AdamW use different rules to transform gradients into updates. Copying the same numeric learning rate can cause systematically larger or smaller weight movements, especially across coordinates with very different gradient magnitudes. Check update norms and weight decay strength, and sweep learning rates for Lion rather than reusing the best AdamW value. Keep data, tokens and validation fixed to distinguish optimizer effects from run-to-run noise.

### Q240. When compare Lion to AdamW?

Compare Lion and AdamW if optimizer state or wall-clock step time is limiting a real training run. Hold checkpoint, dataset and token budget fixed, tune each separately, and repeat promising results across seeds where budget allows. Measure peak memory, useful tokens per second and the quality of the best validation checkpoint. In a LoRA run, optimizer state is already small, so changing the optimizer may have limited system impact compared with reducing activations.

## 09. Muon-style matrix optimization

### Q241. What is Muon-style matrix optimization, and why does it matter?

Muon-style optimizers change the shape of updates to large weight matrices. They build a momentum update and transform it toward an orthogonal matrix update. In plain terms, the transform reduces the extent to which a few matrix directions dominate the step. The transform acts on the update to the weight matrix, leaving the existing stored weights free to keep their learned structure. Biases and normalization parameters often use a separate optimizer.

### Q242. How does Muon-style matrix optimization work in practice?

Take the momentum update for a supported matrix and approximate its polar factor, commonly with a few Newton–Schulz-style iterations. An exact polar transform would keep the singular directions while normalizing supported singular values. Practical approximations and shape scaling vary by implementation. Apply the transformed update with the configured learning rate, and choose a conventional optimizer for groups such as biases if your implementation requires it.

### Q243. Why not use matrix orthogonalization on bias vectors directly?

A bias vector adds a separate value to each output coordinate. It does not mix input coordinates across two meaningful matrix axes as a projection does. Reshaping it to a one-row matrix would produce a normalization-like rule with different behavior from the intended use on a large projection. Put biases and normalization parameters in a separately configured optimizer group, then compare quality and stability before extending any specialized update rule.

### Q244. What if orthogonalization incurs high overhead?

Profile the optimizer step separately from forward, backward and communication. Check which matrix shapes consume time, what precision the transformation uses and whether sharding forces extra cross-device traffic. If the transform adds 20% to step time, compare whether the model reaches the same validation score with enough fewer steps to justify it. A method that is better per update can still lose on wall-clock time or accelerator cost.

### Q245. Should Muon replace all optimization indiscriminately?

Start with the large matrix groups the implementation is designed to handle. Keep the existing optimizer for vectors or unsupported shapes, then compare a hybrid setup against your tuned baseline at the same data and token budget. Verify distributed support, checkpoint compatibility and stability before adopting it. Faster convergence for one checkpoint or task is evidence for that configuration and should be tested again for the intended workload.

## 10. Hessian-vector product

### Q246. What is Hessian-vector product, and why does it matter?

A Hessian is a matrix of second derivatives that describes how the gradient changes when you move the parameters. A Hessian–vector product gives that change along one chosen direction without storing the entire matrix. For a scalar loss over billions of weights, this is far more tractable than materializing all parameter pairs. Practical uses include checking whether the loss bends sharply along an update direction and constructing approximate curvature methods.

### Q247. How does Hessian-vector product work in practice?

First compute the gradient of the loss while retaining the graph needed to differentiate it. Take the dot product of that gradient with a fixed vector, then differentiate that scalar with respect to the parameters. The resulting vector is the Hessian applied to the chosen direction. Another diagnostic is to compare gradients at the original weights and at a tiny displacement along the direction. Divide their difference by the displacement size to get a finite-difference approximation.

In the compact formula below, $H$ is the matrix of second derivatives, $v$ is the direction you choose, and $\nabla_\theta L$ means the gradient of the loss $L$ with respect to the model parameters $\theta$.

```math
Hv=\nabla_\theta\!\left((\nabla_\theta L)^\top v\right)
```

### Q248. For L=x²+3y² and v=(1,2), what is Hv?

The product is **$(2,12)$**. The loss is $x^2+3y^2$, so taking two derivatives with respect to $x$ gives 2 and with respect to $y$ gives 6. The mixed derivatives are zero because there is no term involving both variables. Acting on direction $(1,2)$ therefore gives $(2\times1,6\times2)$. The second coordinate experiences more curvature per unit movement.

### Q249. Why do HVPs exhaust memory?

An ordinary backward pass can free activations as it runs. Differentiating the backward computation again can retain more of the original activations and gradient graph. That makes a single directional curvature calculation memory intensive even without storing a full Hessian. Try a smaller batch or parameter subset and use checkpointing if supported for higher derivatives. A finite-difference check can trade extra forward and backward passes for lower graph retention, though the result depends on step size and precision.

### Q250. How useful is curvature in LLM training?

Curvature helps explain why an apparently reasonable learning rate can be stable in one direction and overshoot in another. For a quadratic with curvature 2 along one coordinate and 60 along another, the same displacement raises loss more along the second. In an LLM, inspect selected directions or layers with Hessian–vector products or use a scalable approximation. Use this as evidence for tuning learning rate or preconditioning and verify the change on held-out tasks.

## 11. Fisher information

### Q251. What is Fisher information, and why does it matter?

Fisher information measures how sensitive a probabilistic model's predictions are to a small change in its parameters. The score is the gradient of the log probability assigned to a sampled outcome. Fisher averages products of those score components, so directions with larger score changes have larger local effects on the distribution. This gives a way to compare parameter moves by their effect on predictions. For a policy model, it helps motivate limiting changes in token probabilities during training.

### Q252. How does Fisher information work in practice?

At a fixed input, draw an outcome from the current model and differentiate its log probability with respect to the weights. Repeat across outcomes and inputs, and average the outer products of these score vectors. For a small parameter step, the resulting Fisher matrix approximates the curvature of KL divergence around the current distribution under regularity conditions. In a large model, compute only a matrix product or use a diagonal or block approximation, since the full matrix is too large.

### Q253. If scalar F=4 and delta=.1, approximate KL?

The approximate KL is **0.02 nats**. The one-dimensional approximation is one half times the Fisher value times the square of the parameter step. The square of 0.1 is 0.01, so $0.5\times4\times0.01=0.02$. Doubling the step would quadruple this local estimate. If the step is large enough that the probability distribution changes substantially, measure the actual KL and check how good the approximation remains.

### Q254. Why is empirical Fisher not exactly Hessian?

The usual model Fisher averages score products over labels sampled from the model. The empirical Fisher often averages score products for labels found in the observed dataset. These expectations differ when the model assigns a different distribution from the data. Under suitable assumptions, the model Fisher also equals the expected negative log-likelihood Hessian, but an empirical outer product can still differ from the actual loss Hessian. Name precisely which quantity you used when reporting curvature.

### Q255. How use Fisher for continual adaptation?

Elastic weight consolidation is one example. It estimates which weights are important to an older task and penalizes moving them far from a saved checkpoint during new training. A coordinate with a high Fisher estimate receives a stronger penalty. A diagonal approximation is easy to store but misses interactions among parameters. Sweep the penalty on validation, recording both new-task improvement and old-task retention, and compare with a baseline that mixes representative old examples into training.

## 12. trust region and natural gradient

### Q256. What is trust region and natural gradient, and why does it matter?

A trust region limits how much a new policy may differ from its current behavior during an update. Two parameter moves of equal size can have very different effects on token probabilities. A natural gradient uses the Fisher information to account for this geometry, reducing updates in directions that cause large local changes in the distribution. This is useful when raw parameter distance gives a poor guide to the size of a policy change.

### Q257. How does trust region and natural gradient work in practice?

Approximate expected reward improvement by the current gradient dotted with a proposed parameter step. Approximate the policy's change in KL with a quadratic form built from the Fisher matrix. Optimizing the first expression within a fixed KL budget points in the natural-gradient direction, which you obtain by solving a linear system involving the Fisher matrix. Then scale the step to fit the budget. For large models, iterative solves can use matrix-vector products instead of explicitly inverting a full matrix.

### Q258. With scalar g=2,F=4, unconstrained natural direction?

The natural-gradient direction is **0.5**. In one dimension, solving the Fisher system means dividing the reward gradient by the Fisher value, so $2/4=0.5$. This identifies a direction and its scale under the Fisher metric. The step actually applied can be smaller or larger depending on the learning rate or trust-region budget. In a constrained run, check the predicted and measured KL separately.

### Q259. Why is PPO clipping not a strict trust region?

PPO clipping caps the benefit of moving a sampled action's probability ratio past a boundary in the favorable direction. It does not impose a hard constraint on every token probability. Shared model weights can change other actions, and several optimizer steps can enlarge total drift across the batch. Track realized KL and the fraction of clipped samples. If the policy moves farther than intended, inspect rollout freshness and reduce the learning rate or number of updates per rollout.

### Q260. Why avoid full natural-gradient inverse for billions of weights?

A dense Fisher matrix for a model with one billion trainable parameters would contain one billion squared entries. Even at four bytes per entry that is about four exabytes before solving the system. Practical alternatives include diagonal or block approximations and iterative solves that require only matrix-vector products. If the goal is stable policy updates, a cheaper first-order baseline with KL monitoring is useful for comparison. Evaluate the added cost against actual quality or stability gains.

## 13. regularization and weight decay

### Q261. What is regularization and weight decay, and why does it matter?

Regularization helps control how strongly a model adapts to its training data. Weight decay shrinks selected parameters a little at each update and can reduce overfitting in some settings. AdamW applies that shrinkage separately from the gradient used to update Adam's moment estimates. In practice, compare validation quality and weight or adapter norms across a small decay sweep. Very strong decay can also suppress useful adaptation, particularly when training only a small adapter.

### Q262. How does regularization and weight decay work in practice?

In AdamW, a step has two contributions. First, the current weight is shrunk by a factor that depends on learning rate and weight decay. Second, the optimizer applies the update based on the loss gradient and Adam's moment estimates. Dropout is a separate form of regularization that randomly masks activations during training. Log which parameter groups receive weight decay and distinguish adapter dropout, base-model dropout and generation-time evaluation mode.

### Q263. With theta=2, eta=.01, decay=.1 and zero gradient, new theta?

The new parameter is **1.998**, assuming the adaptive gradient contribution is zero. The product of learning rate 0.01 and decay 0.1 is 0.001, so the multiplier is $1-0.001=0.999$. Apply that multiplier to 2 to get 1.998. A current gradient of zero is not by itself enough if the optimizer still has nonzero momentum from earlier updates. The example assumes no such contribution.

### Q264. Why does high weight decay hurt LoRA?

LoRA learns an update from the product of two trainable factors. Heavy decay can shrink both factors, making the combined change too small to learn the new behavior. Frozen base parameters should not be updated by the adapter optimizer. Inspect which parameters receive decay and how the effective adapter weight change evolves. Sweep decay with rank and scaling fixed first, then compare target validation quality, output behavior and general regressions.

### Q265. When prefer dropout versus data replay?

Dropout makes a model less reliant on individual activations while learning from its current dataset. Replay mixes in representative examples from earlier tasks, providing direct training signals for behaviors that you want to preserve. If training accuracy rises while new-task validation stalls, test regularization or early stopping. If a learned formatting or reasoning skill disappears during domain adaptation, test replay and check that skill on held-out old-task examples. Both approaches can be combined when the failure analysis supports it.

## 14. catastrophic forgetting and retention

### Q266. What is catastrophic forgetting and retention, and why does it matter?

Catastrophic forgetting is a drop in a previously learned skill after training on a new task or distribution. The new task can improve while performance on general reasoning, old formats or another domain falls. This matters in production when one checkpoint serves several workloads. Keep a stable set of earlier tasks, measure before and after adaptation, and check their results separately from the metrics for the new task.

### Q267. How does catastrophic forgetting and retention work in practice?

Evaluate the starting checkpoint on both the new task and a fixed set of old tasks. Run adaptation, then repeat both evaluations with the same decoding, prompts and scoring. If old tasks regress, compare a lower learning rate, a shorter run or target training mixed with representative old examples. Adapters can isolate new behavior when different tasks can use different serving configurations. A frozen base alone does not guarantee that outputs with the adapter active retain all old skills.

### Q268. Domain improves 60→80 but general drops 85→70: what report?

Report the domain gain of **20 percentage points**, from 60% to 80%, and the general-task loss of **15 points**, from 85% to 70%. Include sample counts and uncertainty where possible. An equal-weight average would move from 72.5% to 75%, obscuring the general regression. Apply each release threshold separately. If general performance has a hard floor of 80%, this candidate fails that gate even though the domain result improved.

### Q269. Why might perplexity improve while old task accuracy falls?

Perplexity measures how much probability the model assigns to reference tokens in a specific dataset. A domain-adapted model can better predict technical text and still produce worse answers on an older task. It can also fit teacher-forced examples while making mistakes when generating from its own previous tokens. Compare perplexity on both old and new data, and run generation-based task tests with unchanged scoring. Identify whether the drop is about knowledge, formatting, reasoning or general alignment.

### Q270. When isolate tasks with adapters rather than mixed FT?

Separate adapters make sense when different tasks need conflicting formats or must be updated independently. One product might require terse JSON while another needs long explanatory text. Test each adapter on its own workload and add a routing check that confirms the right one loads. A shared model can be easier to serve and can transfer useful skills across tasks, so also compare a mixed-training baseline when those behaviors are compatible.

## 15. importance sampling for training estimates

### Q271. What is importance sampling for training estimates, and why does it matter?

Importance sampling lets you estimate an average for one distribution using data collected from another. It gives more weight to observations that the target distribution would produce more often. In language-model RL, this idea appears when evaluating actions sampled by an older policy under a newer policy. The estimate needs coverage: if the old policy never samples an action that the new policy can sample, those observations cannot supply evidence about that action.

### Q272. How does importance sampling for training estimates work in practice?

For each observed event, divide its target probability by its sampling probability. Multiply the observed quantity by that ratio, then average the weighted observations. For example, if the target would produce an event twice as often as the sampler, each observation of that event counts twice in the estimate. This relies on the sampling distribution covering events with positive target probability. Very small sampling probabilities can produce huge weights and make the result noisy.

### Q273. If p(a)=.6 and q(a)=.2, importance weight?

The importance weight is **3**. Divide the target probability 0.6 by the sampling probability 0.2. If the observed value for this event is 5, its contribution to the weighted average is $3\times5=15$. The final estimate still averages weighted contributions across all samples. The numerator and denominator must refer to the same event under the same conditioning context.

### Q274. Why are sequence-level importance weights unstable?

The ratio for a whole completion multiplies the ratio at every token. Modest per-token differences can therefore accumulate into an enormous sequence weight. For example, a ratio of 1.05 at each of 100 tokens gives a product of about 131.5. Log space helps avoid numerical overflow and underflow, but it does not solve high estimator variance. Monitor weight concentration and policy drift, and consider fresh rollouts or a policy objective that limits their effect.

### Q275. When is clipping importance ratios reasonable?

Clipping can be useful when a very small set of observations dominates the estimate and makes updates unreliable. A weight capped at 10 contributes less than a true weight of 100, so the resulting estimate generally differs from ordinary importance sampling. Track how often weights are clipped, how far the sampling and target policies diverge, and whether the result changes under reasonable caps. Collect fresher samples if clipping hides a large coverage or rollout-staleness problem.

## Deep-dive laboratory: stable optimization

**Derivation.** For supervised positions $S$ and logits $z$, let $p=\mathrm{softmax}(z)$. At a position with class label $y$, $\mathcal L=\mathrm{LSE}(z)-z_y$ and $\partial\mathcal L/\partial z_j=p_j-\mathbf{1}_{j=y}$. Sum contributions and divide by $\lvert S\rvert$ for a token mean. Global norm clipping uses $g'=g\min(1,c/\lVert g\rVert_2)$. Adam's first and second moments follow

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

