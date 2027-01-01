# Knowledge distillation — Q1201–1350

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. teacher-student distillation

### Q1201. What is teacher-student distillation, and why does it matter?

**Fundamental.** Transfers teacher predictions, behavior or representations to train typically smaller student, not merely reducing weight precision.

The teacher supplies supervision; the student learns its own parameters. Sequence-level distillation uses teacher-generated answers as supervised targets, while logit distillation matches distributions and feature distillation compares representations. Quantization instead changes numerical representation and can be applied independently. Distillation may lower deployment cost, but teacher errors can also be transferred.

### Q1202. How does teacher-student distillation work in practice?

**Mechanism.** Freeze teacher, choose data and supervision, optimize student on logits/text/features, compare independent accuracy and deployment cost.

For aligned vocabularies, a typical soft-target loss is $T^2D_{KL}(q_T\Vert p_T)$, optionally combined with hard-label cross-entropy, where teacher and student probabilities are computed with temperature $T$. Higher temperature exposes relative probabilities of alternative tokens; $T^2$ approximately compensates for gradient scaling. If tokenizers differ, direct index-by-index token KL is generally invalid; verified teacher text retokenized by the student is a practical alternative.

### Q1203. 70B teacher and 7B student: model-size ratio?

**Scenario / numerical.** 10× parameters; inference speed/quality not guaranteed 10× because hardware and architecture matter.

Raw BF16 weights would be about 140 GB for the teacher and 14 GB for the student in decimal units. Serving speed also depends on output length, cache architecture, batching and parallelism. Measure the distilled checkpoint against the teacher and a directly trained 7B baseline under the same demand.

### Q1204. Why student imitates hallucinations?

**Debugging / analysis.** Teacher outputs unverified and errors copied; filter using facts, tests and expert review.

For code, run generated solutions against independent tests; for factual tasks, check authoritative evidence and retain provenance. A filter may itself miss errors or bias the training set, so audit both accepted and rejected examples and preserve an untouched test set. Measure student correctness, not only agreement with the teacher: faithfully copying an incorrect teacher is still an error.

### Q1205. When distillation beneficial?

Distillation is useful when a strong teacher performs well but is too expensive or slow to serve and a smaller student can recover enough quality. Start with a direct SFT baseline for that student. Compare it with a distilled version on unseen tasks and evaluate both under the same target traffic, including quality, latency and throughput. A smaller parameter count helps the memory budget, but the change is worthwhile only if the deployed model meets its quality and serving requirements.

## 02. hard-label distillation

### Q1206. What is hard-label distillation, and why does it matter?

Hard-label distillation treats a teacher's selected answer as the student's training target. The student receives the text of the answer and learns to predict its tokens, much like ordinary supervised fine-tuning. This works when the teacher is accessible only through a chat API. It does not reveal how the teacher scored alternative tokens, so question selection and answer verification matter. For example, test teacher-generated SQL against trusted results before using it as a target.

### Q1207. How does hard-label distillation work in practice?

**Mechanism.** Generate candidate answers, validate and retokenize using student, optimize standard masked CE.

### Q1208. Teacher provides text only; how train?

Generate teacher completions on training prompts, verify them with task-specific checks and keep the accepted questions and answers. Train the student using its own tokenizer and chat template with a loss on the intended answer tokens. Hold out prompt sources before generation to reduce duplicate leakage. Compare the student with a directly fine-tuned baseline and the teacher using independent labels or verified execution. Agreement with the teacher is secondary to actual correctness.

### Q1209. Why student overfits teacher style?

**Debugging / analysis.** Narrow generation prompts and repeated boilerplate; diversify teachers/styles, filter and measure.

Teacher outputs can carry stable surface habits such as a long preamble or repeated phrasing. Those features are rewarded by token imitation even when they add little task value. Compare verified examples with varied concise formulations, preserve meaningful reasoning and assess correctness and answer length independently.

### Q1210. When choose black-box vs logits KD?

**Advanced design.** Black-box if probabilities unavailable or tokenizer mismatch; logits KD gives richer signals when compatible.

## 03. soft-label logit distillation

### Q1211. What is soft-label logit distillation, and why does it matter?

**Fundamental.** Match teacher conditional token distribution so non-target alternatives convey information.

### Q1212. How does soft-label logit distillation work in practice?

**Mechanism.** Obtain detached teacher probabilities $p_T=\mathrm{softmax}(z_T/T)$ and student log probabilities $\log p_S=\mathrm{logsoftmax}(z_S/T)$. Compute forward KL on aligned valid target positions.

### Q1213. Teacher [.8,.2], student [.6,.4]: KL?

**Scenario / numerical.** The forward KL is $0.8\ln(4/3)+0.2\ln(0.5)\approx0.09152$ nats.

Forward KL is $0.8\ln(0.8/0.6)+0.2\ln(0.2/0.4)\approx0.0915$ nats. The teacher probability weights each term. If the student assigns zero probability to a positive-mass teacher event, the mathematical KL diverges. Use stable log-softmax with finite logits.

### Q1214. Why identical shapes insufficient?

**Debugging / analysis.** Token IDs may represent different pieces or contexts; verify vocabulary and positions.

Equal tensor shapes do not establish vocabulary or prefix alignment. Each probability component must refer to the same outcome under the same conditioning context. For incompatible tokenizers, verified answer text can supervise the student under its own tokenization.

### Q1215. When prefer combined hard/soft targets?

**Advanced design.** Ground truth anchors correctness while teacher conveys alternatives; tune alpha and validate.

Trusted human or executable hard labels keep the student tied to task correctness. Soft teacher targets convey relative probability across plausible alternatives. If teacher and student distributions are compatible, test hard-only, soft-only and the mixture at a fixed budget. Fit the mixture on validation because a poorly calibrated teacher can make soft targets counterproductive.

## 04. distillation temperature

### Q1216. What is distillation temperature, and why does it matter?

**Fundamental.** Temperature rescales logits, exposing teacher distribution over plausible alternatives.

### Q1217. How does distillation temperature work in practice?

**Mechanism.** At temperature $T$, token probability is $p_i(T)=\dfrac{e^{z_i/T}}{\sum_j e^{z_j/T}}$. A higher $T$ gives a flatter distribution. The teacher and student use the same temperature for this distillation loss.

### Q1218. Binary logits [2,0], T2: first probability?

**Scenario / numerical.** $\sigma(1)\approx0.731059$ at $T=2$. The first probability at $T=1$ is $\sigma(2)\approx0.880797$.

Dividing logits [2,0] by 2 gives [1,0], with first probability $e/(e+1)\approx0.7311$. At $T=1$ the probability is 0.8808. The highest-ranked token stays the same while the alternative gains more mass.

### Q1219. Why very high T loses information?

**Debugging / analysis.** Approaches uniform distribution and may weaken useful distinctions; tune with data/model capacity.

As $T$ grows, fixed finite logit differences become small after dividing by $T$, and softmax approaches uniform. Some relative order can remain mathematically, but useful contrasts become harder to learn from without proper scaling and precision. Sweep temperature using held-out student performance and check calibration and quality together.

### Q1220. Generation temperature vs KD temperature?

**Advanced design.** Generation changes sampling; KD temperature changes training target match. Separate hyperparameters.

## 05. temperature-squared scaling

### Q1221. What is temperature-squared scaling, and why does it matter?

**Fundamental.** Classical soft-target distillation multiplies the soft KL term by $T^2$ to approximately compensate for gradient shrinkage at high temperature.

### Q1222. How does temperature-squared scaling work in practice?

**Mechanism.** The gradient of unscaled forward KL with respect to student logit $z_{S,i}$ is $(p_{S,i}-p_{T,i})/T$. For fixed logits at large $T$, the difference between these probabilities is approximately $O(1/T)$.

### Q1223. T=4, raw soft KL .02: scaled term?

**Scenario / numerical.** 16*.02=.32 before alpha; same units as chosen hard loss weighting.

### Q1224. Why T² not universally mandatory?

**Debugging / analysis.** Approximation relies on high-T behavior; gradient balance depends objectives and distributions.

### Q1225. How tune T and alpha jointly?

**Advanced design.** Sweep and inspect hard/soft loss scales and independent generation quality; report convention.

## 06. forward KL teacher to student

### Q1226. What is forward KL teacher to student, and why does it matter?

**Fundamental.** Minimize expectation under teacher, penalizing student undercoverage of teacher probability mass.

### Q1227. How does forward KL teacher to student work in practice?

**Mechanism.** Forward KL is $D_{\mathrm{KL}}(p_T\Vert p_S)=\sum_i p_{T,i}\log(p_{T,i}/p_{S,i})$. Compute student log probabilities with stable log-softmax.

### Q1228. Teacher [.5,.5], student [.9,.1]: KL?

**Scenario / numerical.** The reverse KL in this example is $0.5\ln(0.5/0.9)+0.5\ln(0.5/0.1)\approx0.510826$ nats.

### Q1229. Why zero student mass bad?

**Debugging / analysis.** Teacher positive with student zero gives infinite forward KL; finite logits/support and numerical stability needed.

### Q1230. Mode-covering intuition limitation?

**Advanced design.** Depends on restricted model family/modes; not universal property of every fit.

## 07. reverse KL student to teacher

### Q1231. What is reverse KL student to teacher, and why does it matter?

**Fundamental.** Matches using expectation under student, often discouraging student mass in teacher-low regions.

### Q1232. How does reverse KL student to teacher work in practice?

**Mechanism.** Reverse KL is $D_{\mathrm{KL}}(p_S\Vert p_T)=\mathbb E_{i\sim p_S}[\log p_{S,i}-\log p_{T,i}]$. An on-policy implementation with sampled student outputs may need a gradient estimator.

### Q1233. Student [.9,.1], teacher [.5,.5]: reverse KL?

**Scenario / numerical.** .9 ln1.8+.1 ln.2≈.368064 nats.

### Q1234. Why reverse KL can miss teacher modes?

**Debugging / analysis.** Student can concentrate on one compatible mode under capacity restrictions; evaluate diversity/coverage.

### Q1235. When test reverse KL?

**Advanced design.** Exposure mismatch or teacher mode quality matters; requires appropriate sampler and teacher likelihood support.

## 08. sequence-level distillation

### Q1236. What is sequence-level distillation, and why does it matter?

**Fundamental.** Transfer complete teacher sequences rather than one-to-one probabilities, allowing different tokenizers/architectures.

### Q1237. How does sequence-level distillation work in practice?

**Mechanism.** Collect verified teacher responses and train student's autoregressive NLL with its own serialization.

### Q1238. Teacher uses 4 tokens for word and student 2: can do sequence KD?

**Scenario / numerical.** Yes, same response text retokenized; never align IDs by index just because text same.

### Q1239. Why sequence KD loses dark knowledge?

**Debugging / analysis.** Only sampled/selected responses retained, not probabilities of alternatives; compensate with diverse verified candidates.

### Q1240. When choose sequence vs feature/logit KD?

**Advanced design.** Cross-tokenizer compatibility and API constraints favor sequence; compatible internal outputs can add richer objectives.

## 09. cross-tokenizer distillation alignment

### Q1241. What is cross-tokenizer distillation alignment, and why does it matter?

**Fundamental.** Teacher and student may induce different discrete events and prefix boundaries; direct KL invalid without shared distribution space.

### Q1242. How does cross-tokenizer distillation alignment work in practice?

**Mechanism.** Use verified sequence KD or specialized byte/span probability alignment with proper marginalization; map compatible tokens only when justified.

### Q1243. Teacher token AB versus student A,B: compare raw token probability?

**Scenario / numerical.** No, event probability differs; student sequence P(A)P(B∣A), teacher may have multiple textual segmentations.

### Q1244. Why same vocab size meaningless?

**Debugging / analysis.** Token identities/order/normalization differ; hash vocabulary/template and inspect semantic mapping.

### Q1245. What baseline to establish?

**Advanced design.** Sequence KD with same prompts and verified text, then evaluate specialized alignment improvement.

## 10. feature distillation

### Q1246. What is feature distillation, and why does it matter?

**Fundamental.** Student learns teacher internal representations using aligned layers, positions and projection when widths differ.

### Q1247. How does feature distillation work in practice?

**Mechanism.** Map student features with trainable projection or compare normalized features via MSE/cosine; detach teacher.

### Q1248. Teacher width4096, student2048: direct MSE?

**Scenario / numerical.** Shapes incompatible; project to common space, match positions and decide layer mapping.

### Q1249. Why hidden states not uniquely aligned?

**Debugging / analysis.** Equivalent network representations can differ by rotations/scales; raw matching may constrain unnecessarily.

### Q1250. When use feature KD?

**Advanced design.** Access internals, compatible tasks and evidence of representation benefits; balance compute/capacity.

## 11. attention map distillation

### Q1251. What is attention map distillation, and why does it matter?

**Fundamental.** Match teacher attention patterns or relations where architecture and tokens align, emphasizing information routing.

### Q1252. How does attention map distillation work in practice?

**Mechanism.** Compare normalized attention maps across selected layers/heads or aggregate mappings; causal masks consistent.

### Q1253. Teacher32 heads student8: naive map MSE?

**Scenario / numerical.** Not directly compatible; define aggregation/mapping and validate, not arbitrary head pairing.

### Q1254. Why attention equality not guarantee same output?

**Debugging / analysis.** Values and downstream transformations differ; combine outcome evaluation with attention objectives.

### Q1255. When avoid attention matching?

**Advanced design.** Architectural and tokenizer differences complicate alignment. Attention maps have $T^2$ entries per head at length $T$, so measure cost and quality before adding the loss.

## 12. relation-based distillation

### Q1256. What is relation-based distillation, and why does it matter?

**Fundamental.** Transfers pairwise geometric relationships rather than exact raw features, allowing differing hidden widths.

### Q1257. How does relation-based distillation work in practice?

**Mechanism.** Compute normalized similarity matrix or distances over aligned examples/tokens; minimize discrepancy.

### Q1258. Teacher similarity .8, student .5 with squared loss: value?

**Scenario / numerical.** (.8-.5)^2=.09 for one relation, reduction depends batch.

### Q1259. Why batch composition matters?

**Debugging / analysis.** Pair relationships depend negatives/diversity; biased batches distort representational geometry.

### Q1260. When useful vs raw feature KD?

**Advanced design.** Different dimensional spaces or learned orthogonal basis; compare task retrieval and reasoning quality.

## 13. self-distillation

### Q1261. What is self-distillation, and why does it matter?

**Fundamental.** A stronger checkpoint, ensemble or previous teacher from same family supervises student; sometimes same architecture.

### Q1262. How does self-distillation work in practice?

**Mechanism.** Freeze teacher revision, generate soft or hard targets, optimize student; distinguish iterative self-training.

### Q1263. Same-size model teacher?

**Scenario / numerical.** Still distillation if transferring learned signals; compression not required.

### Q1264. Why iterative self-distillation can degrade?

**Debugging / analysis.** Errors compound and diversity contracts; verified labels and independent eval needed.

### Q1265. When useful?

**Advanced design.** Teacher ensemble/checkpoint stronger than student or regularization benefit; compare supervised baseline.

## 14. online/on-policy distillation

### Q1266. What is online/on-policy distillation, and why does it matter?

**Fundamental.** Teacher provides feedback on prefixes generated by student rather than only teacher-forced demonstrations.

### Q1267. How does online/on-policy distillation work in practice?

**Mechanism.** Sample student continuations, query teacher distribution or corrective output at those states, optimize supported loss.

### Q1268. Student takes wrong first step: benefit?

**Scenario / numerical.** Teacher sees error prefix and can guide recovery, reducing exposure mismatch versus only gold prefixes.

### Q1269. Why generation expensive?

**Debugging / analysis.** Student rollouts plus teacher scoring and training, potentially large logits storage; profile pipeline.

### Q1270. When prefer offline?

**Advanced design.** Verified teacher data gives strong baseline and teacher expensive; test on-policy only when needed.

## 15. offline knowledge distillation

### Q1271. What is offline knowledge distillation, and why does it matter?

**Fundamental.** Prepare teacher responses/logits once for training, making reproducible static corpus and reducing runtime teacher compute.

### Q1272. How does offline knowledge distillation work in practice?

**Mechanism.** Version prompt/data, teacher revision, sampling/temperature, verification and stored target format.

### Q1273. Teacher API changes next week; why snapshot?

**Scenario / numerical.** Static verified data preserves reproducibility; don't silently regenerate with changed teacher.

### Q1274. Why stored logits huge?

**Debugging / analysis.** B*T*V elements per batch/sample; use approved compression/top-k with tail convention or sequence KD.

### Q1275. When offline fails?

**Advanced design.** Student-generated prefix distribution differs or teacher errors in static data; compare on-policy correction.

## 16. top-k teacher probability storage

### Q1276. What is top-k teacher probability storage, and why does it matter?

**Fundamental.** Store highest-probability teacher candidates to reduce storage, but omitted tail changes distribution.

### Q1277. How does top-k teacher probability storage work in practice?

**Mechanism.** Preserve indices, log probabilities and residual mass if objective supports; clearly define renormalization approximation.

### Q1278. Top-k probability sum .85: missing mass?

**Scenario / numerical.** .15, important for exact target distribution; renormalizing top-k changes objective.

### Q1279. Why approximation biases rare tokens?

**Debugging / analysis.** Tail probabilities removed from targets; student may underlearn rare alternatives.

### Q1280. How pick k?

**Advanced design.** Measure cumulative mass and storage/quality tradeoff per domain; audit exact vs approximate subset.

## 17. teacher logits precision

### Q1281. What is teacher logits precision, and why does it matter?

**Fundamental.** Teacher distributions generated at lower precision may differ subtly; storage/compute tradeoffs require stability.

### Q1282. How does teacher logits precision work in practice?

**Mechanism.** Preserve adequate logits precision, compute softmax/logsoftmax FP32 where appropriate, validate actual KL.

### Q1283. Teacher and student output logits [1000,1001]: naive exp risk?

**Scenario / numerical.** Overflow; subtract maximum or use stable log_softmax to compute distribution.

### Q1284. Why cached KD targets shift after conversion?

**Debugging / analysis.** Quantization/rounding or dtype and temperature differences; compare calibration on fixed sequences.

### Q1285. When compress teacher logits?

**Advanced design.** If storage bandwidth limiting and accuracy verified; use supported quantization with metadata.

## 18. teacher selection and competence

### Q1286. What is teacher selection and competence, and why does it matter?

**Fundamental.** Teacher should outperform student on target tasks and provide trustworthy supervision, not merely higher parameter count.

### Q1287. How does teacher selection and competence work in practice?

**Mechanism.** Evaluate licensed teachers on independent task slices, error types, language and cost before collecting data.

### Q1288. Teacher A 90% domain, B 95% generic but 70% domain: pick?

**Scenario / numerical.** A likely better domain supervision, but assess general retention and complementary teachers.

### Q1289. Why strongest leaderboard teacher may fail enterprise?

**Debugging / analysis.** Distribution, private schema/tools and task definition differ; test target workload.

### Q1290. How combine teachers?

**Advanced design.** Route by validated competence, filter disagreements via ground truth, maintain provenance.

## 19. multi-teacher distillation

### Q1291. What is multi-teacher distillation, and why does it matter?

**Fundamental.** Multiple teachers can diversify knowledge or average distributions, while adding consistency and cost challenges.

### Q1292. How does multi-teacher distillation work in practice?

**Mechanism.** Use task routing, ensemble probabilities with compatible token events, or verified response selection.

### Q1293. Teacher predictions [.9,.1] and [.5,.5] equal mixture?

**Scenario / numerical.** [.7,.3] for same event space; not same as averaging logits generally.

### Q1294. Why teachers disagree on facts?

**Debugging / analysis.** Noise, outdated knowledge or uncertainty; verify rather than majority vote blindly.

### Q1295. When multi-teacher worth it?

**Advanced design.** Complementary strengths and diversity improve student; match extraction budget and rights.

## 20. student architecture capacity

### Q1296. What is student architecture capacity, and why does it matter?

**Fundamental.** Student size, depth, width, attention and tokenizer limit transferable representation and compute.

### Q1297. How does student architecture capacity work in practice?

**Mechanism.** Select candidate by baseline, capacity and deployment support; compare distillation under equal budget.

### Q1298. Student fails complex tasks despite perfect teacher data: cause?

**Scenario / numerical.** Capacity, data distribution, optimization or context constraints; ablate to identify, not increase data blindly.

### Q1299. Why bigger teacher-student gap difficult?

**Debugging / analysis.** Student may not represent all modes/features; prioritize task, curriculum or intermediate teacher.

### Q1300. How select intermediate teacher?

**Advanced design.** Use teacher assistant with closer size if measured benefit; compare direct KD baseline under equal budget.

## 21. data mixture in KD

### Q1301. What is data mixture in KD, and why does it matter?

**Fundamental.** Teacher supervision should cover target domain plus general capabilities, not narrow output style alone.

### Q1302. How does data mixture in KD work in practice?

**Mechanism.** Mix verified synthetic and human labels, balance token and task weights; compare actual target/general scores.

### Q1303. 80% domain examples each 4× general length: token effect?

**Scenario / numerical.** Domain tokens=3.2/(3.2+.2)=94.1% under equal example weights; risk forgetting.

### Q1304. Why old capability deteriorates?

**Debugging / analysis.** Narrow prompts, teacher errors, excessive updates; add replay and evaluate retention.

### Q1305. How tune mixture?

**Advanced design.** Validation sweeps with per-task floors, fixed compute and data provenance.

## 22. teacher hallucination filtering

### Q1306. What is teacher hallucination filtering, and why does it matter?

**Fundamental.** Teacher text is not guaranteed truth; reject or correct unsupported or wrong answers before student training.

### Q1307. How does teacher hallucination filtering work in practice?

**Mechanism.** Use trusted evidence, task verifiers, human experts, uncertainty/tie labels; track selection bias.

### Q1308. Teacher confidently gives incorrect SQL result: use?

**Scenario / numerical.** No; correct by executing trusted query and verify, retain error for analysis/preference if useful.

### Q1309. Why filtering only by judge score flawed?

**Debugging / analysis.** Judge shares hallucinations/style biases; use independent verification whenever possible.

### Q1310. How preserve hard examples while filtering?

**Advanced design.** Generate corrected attempts or expert labels; don't discard all difficult categories and create selection bias.

## 23. reasoning trace distillation

### Q1311. What is reasoning trace distillation, and why does it matter?

**Fundamental.** Teach a smaller model to solve tasks using verified intermediate solutions and final answers; traces may contain unnecessary errors.

### Q1312. How does reasoning trace distillation work in practice?

**Mechanism.** Check steps where feasible and final outcome, balance trace lengths and concise answers, guard leakage.

### Q1313. Teacher 2K-token reasoning for simple task: keep?

**Scenario / numerical.** Only if useful and correct; compare concise solution to avoid wasting student tokens/latency.

### Q1314. Why student becomes verbose?

**Debugging / analysis.** Length patterns copied from teacher; curate length-aware targets and evaluate completion budget.

### Q1315. When train only final answers?

**Advanced design.** If verifier goal and short task, compare outcome-only SFT or RLVR; process helpful for multistep tasks.

## 24. distillation and PEFT

### Q1316. What is distillation and PEFT, and why does it matter?

**Fundamental.** Student KD can update full model or PEFT adapters depending budget/capacity; objectives remain teacher transfer.

### Q1317. How does distillation and PEFT work in practice?

**Mechanism.** Compute teacher targets frozen, optimize student adapter via CE/KL; inspect gradient and rank limitations.

### Q1318. Student 7B with rank8 only fails teacher match: next?

**Scenario / numerical.** Try wider targets/rank, better data or full FT if budget; assess actual errors.

### Q1319. Why student adapter merge degrades?

**Debugging / analysis.** Quantization/requantization or base mismatch; evaluate merged checkpoint separately.

### Q1320. When prefer full KD?

**Advanced design.** Capacity and large distribution shift justify compute; PEFT cheaper baseline.

## 25. distillation and preference alignment

### Q1321. What is distillation and preference alignment, and why does it matter?

**Fundamental.** Teacher data transfers skills; preference optimization can refine behavior after or during KD if reliable pairs exist.

### Q1322. How does distillation and preference alignment work in practice?

**Mechanism.** Baseline sequence/logit distillation, then DPO with verified teacher/human comparison; evaluate cumulative effects.

### Q1323. Student accurate but outputs unhelpful format: next stage?

**Scenario / numerical.** SFT format examples or preference pairs if relative style; don't blindly RL.

### Q1324. Why preference stage erases KD gains?

**Debugging / analysis.** Reward/data focuses different behavior and excessive update drift; monitor task retention and regularization.

### Q1325. How design ablation?

**Advanced design.** Base student, KD, KD+DPO and direct SFT/DPO matched data/compute; report quality and cost.

## 26. KD computational cost accounting

### Q1326. What is KD computational cost accounting, and why does it matter?

**Fundamental.** Teacher generation/scoring and student training both consume resources, while deployment savings may justify upfront cost.

### Q1327. How does KD computational cost accounting work in practice?

**Mechanism.** Estimate teacher tokens and FLOPs, student train tokens, storage/memory and cost amortization over requests.

### Q1328. Distillation costs $1000, saves $.01/request: break-even?

**Scenario / numerical.** 100,000 requests ignoring other costs and uncertainty; compare actual usage.

### Q1329. Why raw student size doesn't predict savings?

**Debugging / analysis.** Runtime batching, KV, quantization, hardware, latency and quality/retries matter.

### Q1330. How choose whether distill?

**Advanced design.** Estimate total cost per successful task, volume, quality floors and maintenance; test production traces.

## 27. student compression after KD

### Q1331. What is student compression after KD, and why does it matter?

**Fundamental.** Quantization/pruning can further reduce deployment resources but may damage transferred capabilities.

### Q1332. How does student compression after KD work in practice?

**Mechanism.** Evaluate distilled BF16 baseline, calibrate/quantize, rerun quality and runtime tests; retain rollback.

### Q1333. Quality 85→83 after INT4, latency halves: deploy?

**Scenario / numerical.** Only if task and safety floors allow loss; inspect confidence and error severity, not aggregate alone.

### Q1334. Why compression hurts rare tasks?

**Debugging / analysis.** Sensitive layers/outliers, lower margin logits; stratified eval and mixed precision.

### Q1335. When distill quantization-aware?

**Advanced design.** If post-training quantization regression unacceptable, simulate quant effects during student training and compare.

## 28. distillation evaluation plan

### Q1336. What is distillation evaluation plan, and why does it matter?

**Fundamental.** Measure knowledge transfer relative to base student and teacher across target/general tasks, safety and efficiency.

### Q1337. How does distillation evaluation plan work in practice?

**Mechanism.** Fixed independent datasets, matched prompts and generation settings, report absolute scores and gaps, uncertainty.

### Q1338. Teacher90, base50, student80: recovered improvement?

**Scenario / numerical.** (80-50)/(90-50)=75% of gap on this same metric; teacher parity not claimed.

### Q1339. Why PPL low but task score low?

**Debugging / analysis.** Likelihood on teacher-like text not outcome correctness; evaluate free generation with verifiers.

### Q1340. How define acceptance?

**Advanced design.** Predefined critical metrics and cost/latency floors; include regression/safety, exact model/license revisions.

## 29. teacher data rights and governance

### Q1341. What is teacher data rights and governance, and why does it matter?

**Fundamental.** Distillation must respect teacher service/model terms and source data permissions; privacy and lineage matter.

### Q1342. How does teacher data rights and governance work in practice?

**Mechanism.** Record permitted access, allowed downstream use, provenance and verification; minimize sensitive prompts/outputs.

### Q1343. Teacher license ambiguous on derived model distribution: what do?

**Scenario / numerical.** Seek authorized clarification or choose permitted model; don't assume access grants redistribution.

### Q1344. Why removing teacher source difficult?

**Debugging / analysis.** Synthetic examples lack parent lineage; maintain traceability and immutable manifests.

### Q1345. How choose an open teacher?

**Advanced design.** Verify license, actual model capability, inference cost and intended commercial use with responsible review.

## 30. distillation experiment failure diagnosis

### Q1346. What is distillation experiment failure diagnosis, and why does it matter?

**Fundamental.** When student fails to improve, isolate target quality, objective, alignment, capacity and optimization before adding complexity.

### Q1347. How does distillation experiment failure diagnosis work in practice?

**Mechanism.** Check teacher quality, student baseline, token shift/masks, T/alpha, gradient/delta norms, data coverage and eval.

### Q1348. KD loss reduces but correctness flat: why?

**Scenario / numerical.** Teacher distribution imitation may not target benchmark or student capacity limited; compare hard-only verified SFT.

### Q1349. Why teacher loss nonzero at identical logits?

**Debugging / analysis.** Numerical precision, label shift or different soft temperature/reduction; compare toy tensors.

### Q1350. How prioritize fixes?

**Advanced design.** Validate objective on controlled test, improve data/verifier, tune student capacity and measure incremental benefit.

## Deep-dive laboratory: temperature-scaled knowledge distillation

For teacher logits $z_{\mathrm{teacher}}$ and student logits $z_{\mathrm{student}}$, use $q_T=\mathrm{softmax}(z_{\mathrm{teacher}}/T)$ and $p_T=\mathrm{softmax}(z_{\mathrm{student}}/T)$. A common objective is

$$
\mathcal L_{\mathrm{KD}}=\alpha T^2D_{\mathrm{KL}}(q_T\Vert p_T)+(1-\alpha)\mathcal L_{\mathrm{CE}}(y,p_1).
$$

The $T^2$ factor approximately compensates for the gradient shrinkage at higher temperatures. Detach the teacher distribution and record the KL direction and reduction.

```mermaid
flowchart TD
 A["Shared prompt and aligned labels"] --> B["Frozen teacher"]
 A --> C["Student"]
 B --> D["Teacher distribution or verified response"]
 C --> E["Student log probabilities"]
 D --> F["KL or supervised loss"]
 E --> F
 F --> G["Student update only"]
 G --> H["Independent accuracy and cost eval"]
```

```python
import math
q=[.8,.2]; p=[.6,.4]
kl=sum(qi*math.log(qi/pi) for qi,pi in zip(q,p))
ce=-sum(qi*math.log(pi) for qi,pi in zip(q,p))
entropy=-sum(qi*math.log(qi) for qi in q)
assert abs(kl-0.09151622185)<1e-9
assert abs(ce-entropy-kl)<1e-12
```

**Cross-tokenizer trap:** raw token-wise KL requires compatible outcomes and positions. When teacher and student tokenize differently, distill verified text or align distributions over a defensible shared space; never match token ids by integer equality. Top-k stored logits omit tail mass, so document whether the objective renormalizes or explicitly models that mass. Compare student and teacher at matched prompts and token budgets; quality per dollar matters more than mimicking every teacher error.

### Tensor-level distillation loss (PyTorch)

```python
import torch
import torch.nn.functional as F
def token_kd(student, teacher, labels, temperature=2., alpha=.5):
    # Student/teacher logits have the same aligned vocabulary and positions.
    valid = labels[:, 1:].ne(-100)
    if not valid.any():
        raise ValueError("No supervised tokens")
    s = student[:, :-1].float()[valid]
    t = teacher.detach()[:, :-1].float()[valid]
    y = labels[:, 1:][valid]
    T = temperature
    if T <= 0 or not 0 <= alpha <= 1:
        raise ValueError("Invalid distillation parameters")
    kl = F.kl_div(F.log_softmax(s/T, -1), F.softmax(t/T, -1),
                  reduction="batchmean")
    return alpha*T*T*kl+(1-alpha)*F.cross_entropy(s,y)
```

Here valid tokens are rows, so batchmean is a mean across supervised tokens. The teacher is fixed and top-k approximation is not used. In large vocabularies, consider memory-aware chunking, but verify equality with the full objective before optimizing.

