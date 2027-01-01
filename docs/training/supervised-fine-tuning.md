# Supervised fine-tuning — Q276–425

For more masking examples, loss calculations and debugging guidance, see the [SFT deep dive](../interview/interview-deep-dive.md#1-foundations-and-sft).

Five complementary angles per topic: fundamentals, mechanism, application, diagnosis and design judgment. Formulas use natural logs unless stated. Cases and numbers are illustrative, not measured performance. Code labs at the end are instructional.

## 01. instruction-response SFT

### Q276. What is instruction-response SFT, and why does it matter?

**Fundamental.** Supervised adaptation predicts desired completions conditioned on instructions, improving task behavior with curated examples.

Each example specifies a context and a desired answer. The objective increases the probability of the answer given that context; it can teach format, style and task-specific behavior. It also reproduces systematic errors in the demonstrations, so source quality and held-out task evaluation matter. A base model that knows a fact may still need instruction tuning to answer in the requested format.

### Q277. How does instruction-response SFT work in practice?

**Mechanism.** Teacher-force target tokens and minimize masked average negative log probability; use checkpoint-compatible template.

Serialize roles with the checkpoint's chat template, tokenize, and construct labels marking intended assistant tokens. Given prompt $x$ and answer $y$, the token-mean loss is $-\sum_t m_t\log p_\theta(y_t\mid x,y_{<t})/\sum_t m_t$. During teacher forcing, previous *target* tokens form the prefix; causal masking prevents future-token leakage. Prompt labels can be ignored without preventing attention to the prompt. Inspect the shifted labels and end-of-turn supervision in the actual trainer.

In this toy example, the assistant role marker is part of the prompt. Causal attention also allows each input to read earlier visible tokens. The model's internal shift pairs each logit position with the label one slot to its right.

| Token index | Input token | Label at this index | Next token scored by logits at this index |
|---:|---|---|---|
| 0 | BOS | ignore | user marker, ignored |
| 1 | user marker | ignore | question, ignored |
| 2 | question | ignore | assistant marker, ignored |
| 3 | assistant marker | ignore | answer, supervised |
| 4 | answer | answer | EOS, supervised |
| 5 | EOS | EOS | No next token |

### Q278. Base knows a fact but refuses to follow output schema; what tune?

**Scenario / numerical.** Use instruction demonstrations containing valid schema and negative cases; evaluate format and semantic correctness separately.

Compare a prompt-and-validator baseline, constrained decoding where supported, and SFT on reviewed examples if errors persist. Include required null fields and unsupported requests in the evaluation. Track parse rate separately from field-level correctness: a syntactically valid JSON object may still contain wrong answers.

### Q279. Why can loss improve while instruction following worsens?

**Debugging / analysis.** Check accidental prompt supervision, poor data, truncation and evaluation chat template; compare original checkpoints.

Start by reproducing the baseline with the exact evaluation prompt and decoding configuration. Decode a batch with labels displayed beside tokens; check user/assistant boundaries, padding, shift and truncation. Compare validation loss and task metrics for early and late checkpoints, then slice errors by task and length. If the task data is narrow, test general capability for forgetting. A falling training loss only means better fit to the supervised token distribution.

### Q280. When choose SFT before preference alignment?

Use supervised fine-tuning first when the model has trouble attempting the task, following its format, or giving a complete answer. For example, if both candidates for a loan-status lookup are invalid JSON, a preference label between them teaches less than a correct demonstration. Once the policy reliably produces usable responses, paired preferences can address differences such as unnecessary detail or unsupported wording. An instruction-tuned checkpoint may already be good enough to start from. Establish that with a held-out baseline before adding another training stage.

## 02. conditional maximum likelihood

### Q281. What is conditional maximum likelihood, and why does it matter?

Conditional maximum likelihood teaches a model which answer to produce given a particular prompt. “Maximum likelihood” means increasing the probability it assigns to the demonstrated answer. “Conditional” means the prompt remains part of what the model sees. For two prompts that ask for different output formats, the model can learn different responses even when the subjects are similar. The loss can focus on assistant targets while preserving the user prompt as visible context.

### Q282. How does conditional maximum likelihood work in practice?

**Mechanism.** For prompt $x$ and answer $y$, the summed answer loss is $-\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$. Use the mask to select valid response tokens and apply the intended reduction.

Gather the log probability of each supervised label from the preceding token's logits. Keep prompt tokens visible and exclude their labels from a completion-only objective. Sum individual negative log probabilities and divide by the valid-token count for the token mean. Use the same reduction across packing and distributed accumulation.

### Q283. Response probabilities .8,.5,.25: sequence NLL?

**Scenario / numerical.** The sequence NLL is $-\ln(0.8\cdot0.5\cdot0.25)\approx2.302585$ nats. The token mean is approximately $0.767528$ nats.

The probabilities multiply to 0.1. Taking the negative natural log gives 2.302585 nats, and dividing by three gives 0.767528 nats per supervised token. If one target is masked, omit its individual loss and divide by the remaining two valid targets for a token mean.

### Q284. Why is sequence NLL biased toward shorter completions in comparison?

A completion's sequence probability multiplies one probability for each token. Each added factor is at most 1, so even equally predictable tokens make a longer sequence less likely in total. Two tokens with probability 0.5 each have probability 0.25, while four such tokens have probability 0.0625. The average negative log probability per token is identical in both cases. Use that average when comparing token predictability and a task metric when comparing answer quality.

### Q285. How choose sequence vs token mean for SFT?

**Advanced design.** Define desired weighting: every response equally or every token equally; inspect length/domain distribution.

With answers containing 10 and 100 target tokens, a token average gives the longer answer ten times as much aggregate weight. A sequence average computes the mean within each response, then weights both responses equally. Choose based on whether each valid token or each response is the unit you want to weight evenly.

## 03. assistant role boundaries

### Q286. What is assistant role boundaries, and why does it matter?

Role boundaries tell the model where a system or user message ends and where the assistant response begins. Chat checkpoints see these boundaries through special markers or a specific serialization pattern. The same boundaries help the trainer identify which tokens should receive loss. If the mask begins in the user message or ends before the assistant stop marker, the model can learn the wrong speaker or fail to stop. Inspect one tokenized conversation with roles and labels side by side.

### Q287. How does assistant role boundaries work in practice?

Start with structured messages in which each message has a role. Render the entire conversation using the checkpoint's chat template. If the tokenizer and template can return an assistant-token mask, use it and verify its boundaries. Otherwise map the intended response spans to the actual rendered tokens. Confirm that user and tool-result labels are excluded, the intended assistant text is included, and the correct end-of-turn token is supervised when required.

### Q288. User text contains literal assistant marker, how prevent false supervision?

A user may type the same visible string as a role marker while quoting a prompt or asking about the model. Searching raw text for that string can accidentally mark the quoted text as assistant supervision. Use the structured message role and the span recorded by the template. Create a test case with the literal marker inside the user message, then confirm the only supervised targets are the actual assistant text and the intended end marker.

### Q289. Why is the assistant prefix duplicated?

**Debugging / analysis.** Inference prompt added twice or tokenization adds special markers again; inspect IDs and decoded representation.

For most chat templates, training serializes an existing assistant answer, while inference renders history and optionally appends the next assistant header. If the runtime adds a header to text that already contains it, the token sequence contains two adjacent delimiters. Compare exact token IDs from training, local generation and production, including BOS and tokenizer-added special tokens.

### Q290. How handle custom tool-call roles?

Use the checkpoint's tool serialization when possible. A conversation may contain a user request, an assistant tool call, a tool result, then an assistant answer. The tool result can remain visible as input, while the assistant call and final response can both be supervised if the task needs them. Verify that the serialized arguments parse, recognize the correct role markers, and distinguish execution success from the final answer's factual correctness.

## 04. SFT multi-turn supervision

### Q291. What is SFT multi-turn supervision, and why does it matter?

Multi-turn supervision chooses which assistant responses in a conversation count toward training loss. If every assistant turn is a vetted demonstration, supervise all of them. If earlier turns exist to explain the context for a final correction, supervise the final response only. This choice changes what behavior the model is rewarded for repeating. Keep relevant conversation history visible so the final answer can still depend on facts or constraints from earlier messages.

### Q292. How does SFT multi-turn supervision work in practice?

Render the full conversation once and identify the target spans from structured roles. Keep the user's turns and tool results visible but mask their labels when the model should only learn assistant actions. Then choose all assistant spans or a selected final span. Validate the mask after truncation, since truncation can remove either a required earlier constraint or the final answer. Inspect the actual supervised tokens rather than counting text characters.

### Q293. Two assistant turns of 30 and 70 tokens; final-only supervised count?

There are **70 supervised answer tokens** under final-turn-only supervision. If both assistant turns are supervised, there are $30+70=100$ before adding any required terminators. The earlier 30 tokens can still be visible when predicting the final answer. Count end markers only if your label policy includes them, and use the actual tokenized mask to decide rather than assuming one marker per turn.

### Q294. Why do prior assistant errors become learned?

If earlier assistant mistakes remain in a supervised span, the objective increases their probability just as it does for correct labels. For example, a mistaken old price may be corrected in the last turn, but all-turn supervision still treats the earlier wrong answer as a target. Review which turns represent desired behavior. Correct bad targets or mask them and use the final correction as the supervised answer when prior mistakes are necessary context.

### Q295. How balance multi-turn versus single-turn examples?

Match the conversations your assistant will actually encounter. Keep single-turn examples for task basics and add multi-turn examples where the right answer depends on earlier context, a correction or a tool result. Compare more than raw training records because long conversations can contribute far more supervised tokens. Evaluate standalone requests and tests that require recalling earlier constraints, applying a later correction, or ignoring information that has become obsolete.

## 05. train/serve prompt contract

### Q296. What is train/serve prompt contract, and why does it matter?

The train-and-serve prompt contract is the set of formatting choices shared by training and generation. It includes the chat template, tokenizer revision, system defaults, tool syntax and stop markers. A checkpoint trained to expect one assistant header may behave unpredictably if production inserts another. Keep a few fixed conversations to compare exact rendered token IDs in training and serving. Inspecting raw text alone may hide a duplicate or missing special token.

### Q297. How does train/serve prompt contract work in practice?

Save the checkpoint revision with the tokenizer, chat template and generation configuration used to train it. Document how system messages and tools are serialized. For representative requests, record the token sequence up to the point where the assistant begins generating and compare it with the same prefix produced by the serving stack. Run this check whenever a template or tokenizer changes, since changes can silently alter prompt structure even with identical user text.

### Q298. Training includes a system message but deployment omits it; what test?

Run the same held-out requests with and without the training-time system message. Keep the model, examples and decoding settings fixed. Compare correctness, format adherence and latency if the message materially changes prompt length. Look at individual disagreements to see whether omitting it removes a required instruction or simply changes tokenization. If production must omit that message and results regress, train or validate again with that exact target format.

### Q299. Why does model emit user markers?

Inspect the generated token IDs around the first user marker. It may be a special chat token that should never follow a completed assistant answer, or ordinary text that resembles a role marker. Compare the template's expected end-of-turn token with the server's stopping configuration. Also check whether training labels ever supervised user markers by mistake. Repair the stage supported by the token trace, then test short answers and multi-turn follow-ups.

### Q300. When design a new template?

Use the model's established template when it can represent your roles and task. A new template can be justified when the checkpoint lacks necessary structures and you are prepared to adapt and evaluate the resulting model. Creating a new wrapper is easy, but training examples, generation prefixes, tokenizer settings and stopping behavior must all follow it. Compare against the original template on held-out data, including existing general capabilities and the new workflow.

## 06. prompt-completion boundary alignment

### Q301. What is prompt-completion boundary alignment, and why does it matter?

Tokenizers sometimes combine neighboring characters into a single token. As a result, tokenizing the prompt and completion separately can give different token IDs from tokenizing the joined text. If you use the separately tokenized prompt length to mark the boundary in the joined sequence, the first supervised token can be omitted or a prompt token can be labeled. Prefer a reliable assistant mask from the complete rendering and test representative spaces, delimiters and languages.

### Q302. How does prompt-completion boundary alignment work in practice?

**Mechanism.** Render full sequence and derive response span from template/offsets; ensure ambiguous cross-boundary token handling documented.

Render chosen, rejected and prompt-only sequences with the same template and inspect how the first continuation token is encoded. Prefer template-supported assistant spans when available. If a tokenizer merges across a boundary, counting independently tokenized prompt IDs can shift completion labels. Add representative boundary cases with whitespace, Unicode and special markers.

### Q303. Prompt ends 'micro' and answer begins 'architecture'; what risk?

Suppose one tokenizer has a token for “microarchitecture.” The joined string can use that single token even if the separate strings use tokens for “micro” and “architecture.” The joined token then overlaps the character boundary, so the standalone prompt's token count cannot find a clean split. Inspect the actual rendered text and offsets. If the format allows it, use a stable separator or the model's assistant role marker to establish a boundary that the tokenizer respects.

### Q304. What causes first completion token excluded from loss?

**Debugging / analysis.** Off-by-one mask or concatenation mismatch; inspect shifted logits/labels around boundary.

Inspect the input tokens, label indices and preceding logits that score each target. A common bug is shifting labels manually when the model already does so. Another is an assistant mask that starts one token too late after a delimiter or whitespace merge. Compare a small batch with manually computed next-token loss.

### Q305. How ensure boundary correctness automatically?

Create a small set of fixed examples with known supervised spans. Include leading spaces, Unicode, multi-turn messages, a long prompt near truncation and a response containing the literal role-marker text. Render each example, decode the supervised token sequence, and verify it matches the intended assistant content plus any required stop token. Reject or explicitly handle all-masked rows. Run these checks when changing the tokenizer, template or collation code.

## 07. EOS supervision and stopping

### Q306. What is EOS supervision and stopping, and why does it matter?

End-of-sequence supervision gives the model examples of when a completion is finished. In a chat model, an end-of-turn token may be the appropriate boundary instead of a generic end-of-sequence token. Training should usually make the expected terminator a supervised target, and generation should recognize it as a stop. If one side uses a different ID, the model can emit the learned token and keep generating until it hits the maximum length.

### Q307. How does EOS supervision and stopping work in practice?

Find the checkpoint's actual end-of-turn and end-of-sequence IDs from its template and generation configuration. Check that a complete assistant demonstration ends with an intended token and that token survives truncation and masking. Then verify the serving engine stops when the same token is generated. When padding shares its ID, use valid positions or the attention mask to distinguish a real terminator from an artificial padding token.

### Q308. PAD shares EOS ID; how mask padding safely?

**Scenario / numerical.** Use attention_mask==0, not ID equality, so real termination labels remain.

Construct the padding mask from original sequence lengths or the attention mask. Masking by token ID also hides real end-of-sequence targets when PAD and EOS share an ID. Confirm the real end marker stays supervised when intended.

### Q309. Why never-ending outputs after SFT?

**Debugging / analysis.** Inspect EOS presence, truncation, loss mask and generation_config; compare actual token stream.

Check whether genuine end markers are supervised, survive truncation and match the generation API's stop IDs. Inspect one generated sequence to see whether it emitted a different end-of-turn token that the server ignored. Longer output may also be learned from demonstration style, so measure EOS rates under the same decoding parameters.

### Q310. When use multiple stopping tokens?

Multiple stop tokens are useful when the checkpoint can end a response with more than one valid boundary, such as distinct end-of-turn and end-of-sequence markers. Start from the checkpoint's generation settings, then verify each accepted ID on examples of plain responses and structured tool calls. An overly broad rule can end generation halfway through a valid JSON argument. Track premature termination as well as outputs that continue past their intended boundary.

## 08. loss-mask invariants

### Q311. What is loss-mask invariants, and why does it matter?

Loss-mask invariants are checks that should hold for every tokenized batch. Valid labels identify exactly the next tokens you want the model to learn. Ignored labels should cover padding and any context-only spans. The attention mask is a separate control that decides which input positions can be read. Keeping a user request visible while excluding its labels is normal completion-only training. Inspect one batch to confirm both masks express the intended behavior.

### Q312. How does loss-mask invariants work in practice?

Build one label at each input position, matching the input token ID for supervised targets and using the trainer's ignore value for excluded positions. In many PyTorch causal language models the forward pass applies the next-token shift internally. Shifting both your labels and the model loss would train against the wrong token. Verify on a toy example that the logit at the assistant header predicts the first answer token, then count how many labels remain valid in the actual loss.

### Q313. All tokens are masked in one batch; what loss risk?

A token-average loss divides the summed loss by the number of valid targets. If every label is masked, that denominator is zero and a trainer may return NaN or handle the batch specially. Common causes are truncation that removes the response and missing assistant spans from a template. Count valid supervised labels before training, log rejected examples and confirm every optimizer update has valid global targets. In distributed training, keep skipping and synchronization consistent across ranks.

### Q314. What if -100 appears in input IDs?

The ignore value marks a label that should not contribute to cross-entropy. It is not a vocabulary token. Putting minus 100 into input IDs can cause the embedding lookup to fail because it expects valid token indices. Keep the real prompt and padding IDs in model inputs, apply an appropriate attention mask, and store minus 100 only in labels if your loss uses that convention. Verify both tensor ranges in a collator check.

### Q315. How test a collator before training?

Use a small batch with known prompt, response and padding spans. Verify the input and label shapes, vocabulary range, valid target count and ignored padding. Decode the target tokens and compare them with the expected answer including the intended stop marker. Then run one forward pass and compare the library's loss with a manual calculation for the same targets. This catches a duplicated shift, incorrect reduction or missing mask before an expensive run.

## 09. right padding during training

### Q316. What is right padding during training, and why does it matter?

**Fundamental.** Padding aligns variable batch shapes; attention/loss masks prevent artificial token contributions.

### Q317. How does right padding during training work in practice?

**Mechanism.** Right pad, mask artificial positions; use appropriate position IDs; dynamic padding reduces waste.

### Q318. Lengths 512 and 2048 padded to 2048, utilization?

**Scenario / numerical.** (512+2048)/(2*2048)=62.5%; dynamic bucketing/packing may improve.

### Q319. Why does loss change when adding pad tokens?

**Debugging / analysis.** Padding targets may not be ignored or positions/attention incorrect; compare batched and individual per-token logits/loss.

### Q320. Why pad to a multiple?

**Advanced design.** Kernel alignment can improve speed but wastes tokens; profile useful throughput with actual length distribution.

## 10. supervised sequence packing

### Q321. What is supervised sequence packing, and why does it matter?

**Fundamental.** Combine examples in blocks to raise useful-token fraction and reduce expensive padded processing.

### Q322. How does supervised sequence packing work in practice?

**Mechanism.** Maintain example IDs, causal block mask, reset positions where required, ignore cross-example labels; use engine support.

### Q323. Lengths 1000,1200,1800 fill a 4096 block; ideal utilization?

**Scenario / numerical.** 4000/4096=97.66% ignoring separators; fit boundaries and mask accurately.

### Q324. Why does packed loss appear suspiciously low?

**Debugging / analysis.** Later examples may attend previous answers or cross-boundary target; compare isolation against unpacked examples.

### Q325. When avoid packing?

**Advanced design.** If backend cannot isolate samples or multimodal/tool boundaries unsupported; correctness before throughput.

## 11. response-preserving truncation

### Q326. What is response-preserving truncation, and why does it matter?

**Fundamental.** Truncation should retain useful response and stop tokens rather than silently removing supervision.

### Q327. How does response-preserving truncation work in practice?

**Mechanism.** Measure full lengths; reserve completion budget; trim irrelevant prompt context only if semantics maintained, otherwise filter.

### Q328. Prompt 5000 and answer 300, block4096; naive right truncate?

**Scenario / numerical.** No answer remains, so no assistant-only labels; reject or truncate prompt intentionally.

### Q329. Why are long reasoning examples ineffective?

**Debugging / analysis.** Responses may be cut before solution/termination; track retained supervised fraction and examples by length.

### Q330. How prioritize long contexts?

**Advanced design.** Bucket by length, balance token budget and target task; avoid unconditional max length increase without memory need.

## 12. data collator

### Q331. What is data collator, and why does it matter?

**Fundamental.** Transforms variable serialized samples into model-ready tensor batch, including padding, labels and masks.

### Q332. How does data collator work in practice?

**Mechanism.** Use tokenizer-specific padding, label ignore index, metadata for packing and optional position IDs.

### Q333. Labels shape differs from input shape; what first check?

**Scenario / numerical.** Collator's padding length and alignment; labels must match input for causal LM API.

### Q334. Why does single-example inference work but batch training breaks?

**Debugging / analysis.** Inconsistent types, ragged lengths, padding or device placement; inspect small collated batch.

### Q335. What belongs in preprocessing vs collator?

**Advanced design.** Deterministic tokenization/templates may be cached; dynamic padding/packing often collator-time; version both.

## 13. teacher forcing exposure mismatch

### Q336. What is teacher forcing exposure mismatch, and why does it matter?

**Fundamental.** Training uses correct history while generation conditions on model outputs, accumulating mistakes.

### Q337. How does teacher forcing exposure mismatch work in practice?

**Mechanism.** Measure free-running generation and use corrective examples, on-policy KD or RL where feedback useful.

### Q338. Model classifies first step correctly but long plans drift; why?

**Scenario / numerical.** Teacher-forced loss sees gold prefixes; later generated prefixes shift distribution; evaluate full trajectories.

### Q339. Why can one-token accuracy overstate task quality?

**Debugging / analysis.** Multi-token dependencies amplify errors; verify end outcome and long sequence behavior.

### Q340. When consider online learning after SFT?

**Advanced design.** If observed policy failures not represented in demonstrations and reliable feedback available; account rollout cost.

## 14. label smoothing

### Q341. What is label smoothing, and why does it matter?

**Fundamental.** Replace one-hot supervised distribution with slight mass on alternatives to regularize confidence.

### Q342. How does label smoothing work in practice?

**Mechanism.** A common label-smoothing convention sets $q_i=(1-\epsilon)\mathbf{1}_{i=y}+\epsilon/V$ for class $i$, label $y$ and vocabulary size $V$. Minimize cross-entropy against $q$.

### Q343. V=10, eps=.1: correct-class target?

**Scenario / numerical.** .9+.01=.91; each other class .01 under uniform mixture convention.

### Q344. Why might smoothing worsen exact generation?

**Debugging / analysis.** It reduces target confidence and changes calibration; measure exact output, PPL and task quality.

### Q345. Should SFT use smoothing by default?

**Advanced design.** No. Useful sometimes for classification/overconfidence; generative objectives and masking need careful testing.

## 15. supervised loss reduction

### Q346. What is supervised loss reduction, and why does it matter?

**Fundamental.** Choice of mean denominator changes gradient weighting across tokens, examples and ranks.

### Q347. How does supervised loss reduction work in practice?

**Mechanism.** Sum only valid target NLL; divide by desired global denominator. Maintain float precision and guard zero.

### Q348. Two ranks supervise 100 and 300 tokens with losses 2 and1: global token mean?

**Scenario / numerical.** (200+300)/400=1.25; naive rank average=1.5.

### Q349. Why does training differ between one GPU and two?

**Debugging / analysis.** Rank-wise means weight unequal counts; validate DDP reduction against concatenated global batch.

### Q350. How compare packed and un-packed training fairly?

**Advanced design.** Normalize same valid tokens and control sample order, masks and optimizer steps.

## 16. curriculum by difficulty

### Q351. What is curriculum by difficulty, and why does it matter?

**Fundamental.** Training may start with simple reliable examples then introduce challenging tasks; helps stabilize behavior and coverage.

### Q352. How does curriculum by difficulty work in practice?

**Mechanism.** Define difficulty using measured baseline failure, length or verifier; schedule mixture while preserving diversity.

### Q353. Model fails multi-hop SQL; how stage examples?

**Scenario / numerical.** Start schema linking/simple selects, then joins/grouping and verified complex queries; evaluate all levels regularly.

### Q354. Why does easy-first training hurt final diversity?

**Debugging / analysis.** Too much easy data consumes budget or biases generator; adjust mix and replay hard/general cases.

### Q355. Curriculum versus random shuffling?

**Advanced design.** Curriculum may aid learning; randomized mixture robust and simpler. Compare equal total tokens and final task slices.

## 17. mixed-domain SFT sampling

### Q356. What is mixed-domain SFT sampling, and why does it matter?

**Fundamental.** Data mixture controls distribution of learned behaviors and risk of forgetting.

### Q357. How does mixed-domain SFT sampling work in practice?

**Mechanism.** Set domain weights by target requirements, quality and baseline gaps; balance token counts, not only example counts.

### Q358. Domain A avg 100 tokens, B avg 1000, equal example sampling: which dominates tokens?

**Scenario / numerical.** B contributes ~91% targets (assuming equal counts); adjust sampling or weighting.

### Q359. Why does one domain abruptly degrade?

**Debugging / analysis.** Recent batches skew mixture or duplicates; inspect per-domain loss, token count, validation and time order.

### Q360. How choose mixture?

**Advanced design.** Run controlled mixture sweeps on validation with general/domain floors; preserve fixed test and record provenance.

## 18. synthetic instruction SFT

### Q361. What is synthetic instruction SFT, and why does it matter?

**Fundamental.** Teacher-generated instructions and responses can scale data but introduce correlated errors and stylistic artifacts.

### Q362. How does synthetic instruction SFT work in practice?

**Mechanism.** Generate diverse prompts, validate outputs via rules/execution/expert reviews, dedup and split by source clusters.

### Q363. Teacher solves 1000 tasks but only 700 pass executor; use which?

**Scenario / numerical.** Use verified 700 as clean baseline, analyze rejects for corrections; executor false positives still need audit.

### Q364. Why does student copy teacher boilerplate?

**Debugging / analysis.** Synthetic data dominated by repeated style/templated answers; diversify prompts and filter redundant phrasing.

### Q365. When mix human and synthetic?

**Advanced design.** Human data anchors preferences/edge cases; synthetic expands coverage. Evaluate sources separately and privacy/license constraints.

## 19. rejection-sampling fine-tuning

### Q366. What is rejection-sampling fine-tuning, and why does it matter?

**Fundamental.** Generate multiple candidates, retain high-quality verified responses and perform ordinary SFT.

### Q367. How does rejection-sampling fine-tuning work in practice?

**Mechanism.** Sample K per prompt and choose verified, diverse candidates; loss is CE not policy gradient.

### Q368. With independent success probability .2 and K=5, chance at least one valid?

**Scenario / numerical.** 1-(.8)^5=0.67232; real samples correlated so estimate empirically.

### Q369. Why does selecting longest correct trace harm deployment?

**Debugging / analysis.** Length bias increases cost/repetition; prefer concise verified answers or balanced traces.

### Q370. When use rejection sampling instead of RL?

**Advanced design.** When checker reliable and budget limited; simpler stable SFT but limited exploration of policy over time.

## 20. negative demonstration handling

### Q371. What is negative demonstration handling, and why does it matter?

**Fundamental.** Incorrect responses should not become positive SFT labels unless explicitly encoded as critiques/corrections.

### Q372. How does negative demonstration handling work in practice?

**Mechanism.** Keep invalid samples for DPO, error analysis or supervised corrected outputs; label roles correctly.

### Q373. You possess wrong code plus expert fix; format how?

**Scenario / numerical.** Prompt may include wrong code/error, assistant target correct fix and verified explanation, not failed code as desired output.

### Q374. Why does model repeat errors from dataset?

**Debugging / analysis.** Wrong completions supervised or critique distinctions unclear. Audit labels and examples by error type.

### Q375. When choose DPO instead of SFT on corrections?

**Advanced design.** DPO can leverage explicit comparison pairs; SFT simpler if clean corrected answers suffice.

## 21. overfitting in supervised tuning

### Q376. What is overfitting in supervised tuning, and why does it matter?

**Fundamental.** Model specializes to training examples and loses held-out/general capability, even when train loss falls.

### Q377. How does overfitting in supervised tuning work in practice?

**Mechanism.** Track train/validation NLL plus task metrics by steps, domains and lengths; early stop on predetermined criteria.

### Q378. Training loss 0.4→.2, validation .6→.9; action?

**Scenario / numerical.** Likely overfit; compare earlier checkpoint, reduce LR/epochs, dedup and regularize.

### Q379. Why is low validation loss not enough?

**Debugging / analysis.** Validation distribution may overlap or metric unrelated to generation; test independent tasks.

### Q380. How choose checkpoint?

**Advanced design.** Use validation task and regression gate, not min train loss; freeze final test for final comparison.

## 22. SFT learning-rate selection

### Q381. What is SFT learning-rate selection, and why does it matter?

**Fundamental.** Learning rate controls adaptation magnitude; full FT often needs smaller steps than adapters, but rank/data matter.

### Q382. How does SFT learning-rate selection work in practice?

**Mechanism.** Sweep log-spaced rates at fixed token budget; monitor gradient norm, loss, general retention and task metrics.

### Q383. Compare 1e-5, 5e-5 and 2e-4 for full FT; picking how?

**Scenario / numerical.** Train short comparable runs and choose stable validation performance, not maximum training decrease.

### Q384. Why does tiny LR give no improvement?

**Debugging / analysis.** Updates may too small, scheduler low or parameters frozen; inspect actual parameter delta and trainable gradients.

### Q385. What changes when going from full FT to LoRA?

**Advanced design.** Trainable subspace and scale differ; retune LR, alpha, rank, targets and schedule.

## 23. checkpoint and resume semantics

### Q386. What is checkpoint and resume semantics, and why does it matter?

**Fundamental.** A reproducible resume needs model, optimizer, scheduler, RNG, step, sampler and accumulation state as appropriate.

### Q387. How does checkpoint and resume semantics work in practice?

**Mechanism.** Save atomic checkpoint with metadata and exact tokenizer/data revision; verify next batch/step continuity.

### Q388. What if resume only adapter weights?

**Scenario / numerical.** Weights restore but optimizer moments/LR/sampler reset; not exact continuation; label as warm start.

### Q389. Why did resumed run duplicate data?

**Debugging / analysis.** Sampler position/epoch not restored; track global step, consumed examples and data shard state.

### Q390. When save adapter-only vs full state?

**Advanced design.** Adapter deployment compact; training resume needs optimizer and state. Keep both as warranted.

## 24. validation generation protocol

### Q391. What is validation generation protocol, and why does it matter?

**Fundamental.** Evaluate output under same prompt and decoding settings as deployment to measure real task behavior.

### Q392. How does validation generation protocol work in practice?

**Mechanism.** Fixed template, max tokens, stop IDs, temperature and seeded sampling; run independent train-free scoring.

### Q393. Why compare deterministic baseline against sampled candidate unfairly?

**Scenario / numerical.** Decoding affects scores and variance; use matched policy or transparently compare both operating regimes.

### Q394. Why do validation generations appear too long?

**Debugging / analysis.** EOS/stop bug or max token mismatch; inspect token lengths and termination rate.

### Q395. How choose eval frequency?

**Advanced design.** Balance cost with meaningful checkpoint decisions; use cheap validation probes plus periodic full evaluation.

## 25. SFT observability

### Q396. What is SFT observability, and why does it matter?

**Fundamental.** Training monitoring includes loss, LR, gradients, token counts, step time, memory, checkpoint and task scores.

### Q397. How does SFT observability work in practice?

**Mechanism.** Log trainable parameter count, actual LR, valid targets and per-domain metrics; add nonfinite/empty label guards.

### Q398. Training loss flat but adapter gradients exactly zero; next?

**Scenario / numerical.** Check requires_grad, target modules, detach/no_grad and optimizer groups before tuning LR.

### Q399. Why GPU utilization low?

**Debugging / analysis.** CPU tokenization/data loader or tiny microbatches; profile data wait, padding and kernels.

### Q400. What artifact ensure experiment reproducibility?

**Advanced design.** Record code commit, model/tokenizer, dataset hash, hyperparameters, hardware, seeds and evaluation version.

## 26. SFT on tool calls

### Q401. What is SFT on tool calls, and why does it matter?

**Fundamental.** Train structured calls and final responses using supported tools/arguments, not arbitrary prose conventions.

### Q402. How does SFT on tool calls work in practice?

**Mechanism.** Validate JSON and argument schema, simulate tool observations and supervise appropriate assistant spans.

### Q403. Model outputs right tool but wrong argument type; what data?

**Scenario / numerical.** Include verified examples covering types, required fields and error recovery; schema-constrained decoding if supported.

### Q404. Why does model hallucinate nonexistent tools?

**Debugging / analysis.** Training schema differs serving or data invents tools; enforce authorized tool set and validate calls.

### Q405. How evaluate tool-call SFT?

**Advanced design.** Exact tool selection, schema validity, semantic arguments, successful execution, recovery and latency; avoid string match only.

## 27. structured-output adaptation

### Q406. What is structured-output adaptation, and why does it matter?

**Fundamental.** Fine-tuning can teach consistent JSON/XML or schema output but should not replace runtime validation.

### Q407. How does structured-output adaptation work in practice?

**Mechanism.** Include diverse valid examples with optional/null fields; constrained decoding and parser enforce syntax where supported.

### Q408. Output parses but wrong field value: what metric?

**Scenario / numerical.** Field-level semantic correctness/exact validation; JSON validity is necessary but insufficient.

### Q409. Why model adds prose around JSON?

**Debugging / analysis.** Inconsistent target examples/template or unconstrained decoding; train exact format and enforce output grammar.

### Q410. When prefer constrained decoding over SFT?

**Advanced design.** Syntax guarantee with little data; SFT needed semantic behavior, content and task knowledge.

## 28. multilingual instruction tuning

### Q411. What is multilingual instruction tuning, and why does it matter?

**Fundamental.** Adequate language coverage and tokenizer efficiency preserve instruction behavior across scripts.

### Q412. How does multilingual instruction tuning work in practice?

**Mechanism.** Balance language-specific token budget and quality; native review; evaluate each language and cross-language tasks.

### Q413. Hindi examples tokenize 2× English per semantic passage; sampling equal examples effect?

**Scenario / numerical.** Hindi contributes more tokens/computation, not necessarily proportionate semantic coverage; inspect both.

### Q414. Why translation-only datasets sound unnatural?

**Debugging / analysis.** Literal synthetic translations miss native idioms and cultural/task contexts; incorporate native verified data.

### Q415. When share adapter across languages?

**Advanced design.** Cross-lingual overlap can help; separate adapter if severe interference or special domain requirements.

## 29. long-context supervised tuning

### Q416. What is long-context supervised tuning, and why does it matter?

**Fundamental.** Teach reliable use of evidence across longer windows; mere model context acceptance is not capability.

### Q417. How does long-context supervised tuning work in practice?

**Mechanism.** Use diverse evidence positions, distractors, multi-hop examples and compatible RoPE scaling; evaluate short/long regimes.

### Q418. Accuracy at beginning90%, middle40%, end88%; diagnosis?

**Scenario / numerical.** Lost-in-middle positional sensitivity; add position-varied tasks, retrieval or context adaptation and re-evaluate.

### Q419. Why OOM after raising max context?

**Debugging / analysis.** Attention/activation and batch token memory increase; profile actual lengths, checkpoint, smaller microbatch.

### Q420. How distinguish retrieval vs reasoning failures?

**Advanced design.** Supply oracle evidence at varied positions and compare; isolate evidence retrieval from synthesis.

## 30. preference-ready SFT baseline

### Q421. What is preference-ready SFT baseline, and why does it matter?

**Fundamental.** An instruction-trained model becomes useful reference/candidate generator for preference training.

### Q422. How does preference-ready SFT baseline work in practice?

**Mechanism.** Freeze a well-evaluated checkpoint, maintain tokenizer/template, generate varied candidates and annotate comparisons.

### Q423. DPO reference selected from unfinished SFT: risk?

**Scenario / numerical.** Weak reference may anchor poor behavior; evaluate and choose strong baseline, document revision.

### Q424. Why chosen/rejected samples both low quality?

**Debugging / analysis.** SFT baseline or generation policy weak; improve demos/temperature/diversity and pair filtering.

### Q425. When skip custom SFT?

**Advanced design.** If existing instruction checkpoint already passes essential task behavior and license; run baseline and justify.

## Deep-dive laboratory: SFT supervision and exact token weighting

For a serialized conversation $x_1,\ldots,x_T$, the logit at index $t$ predicts $x_{t+1}$ from positions $1$ through $t$. Let $m_{t+1}$ indicate whether that target contributes to assistant-only loss.

$$
L_{SFT}=-\frac{\sum_{t=1}^{T-1}m_{t+1}\log p_\theta(x_{t+1}\mid x_{\le t})}{\sum_{t=1}^{T-1}m_{t+1}}.
$$

If the denominator is zero, reject or skip that training batch consistently across ranks. EOS may be included in supervised targets when learning to stop; padding and user tokens are excluded for completion-only training.

```mermaid
flowchart LR
 A["Messages"] --> B["Exact chat template"]
 B --> C["Token IDs and role mask"]
 C --> D["Align next-token logits with labels"]
 D --> E["Masked cross entropy"]
 E --> F["Update trainable weights"]
 F --> G["Free-generation evaluation"]
```

**Worked example.** Prompt ids [10,11] and answer ids [20,21,2] yield labels [-100,-100,20,21,2] before the model's usual causal shift. Positions 1,2,3 predict answer 20,21,2; an assistant marker should be included or excluded consistently with the template. If two microbatches have 2 and 6 supervised labels with average NLL 2 and 1, the global NLL is (2×2+6×1)/8=1.25, not 1.5.

```python
ids = [10, 11, 20, 21, 2]
assistant = [False, False, True, True, True]
labels = [t if keep else -100 for t,keep in zip(ids,assistant)]
pairs = [(ids[:i], labels[i]) for i in range(1,len(ids)) if labels[i]!=-100]
assert [y for _,y in pairs] == [20,21,2]
assert (2*2+6*1)/(2+6) == 1.25
```

For a PyTorch causal LM that shifts labels internally, pass the unshifted aligned labels and attention mask. Do not shift a second time. In the debugging interview, show one decoded training sample, the token-by-token labels, and the actual number of supervised tokens. A successful “overfit one example” test establishes that the data/gradient path works; it does not establish generalization.

### Implementation sketch: exact causal cross-entropy (PyTorch)

This version is for logits already produced by a causal LM; do not also ask a model wrapper to compute its internally shifted loss. It returns the numerator and denominator so a distributed trainer can normalize over the whole effective batch.

```python
import torch
import torch.nn.functional as F
def causal_loss_sum(logits, labels):
    # logits: [batch, seq, vocab], labels: [batch, seq]
    pred = logits[:, :-1, :].float().contiguous()
    target = labels[:, 1:].contiguous()
    valid = target.ne(-100)
    numerator = F.cross_entropy(
        pred.reshape(-1, pred.size(-1)), target.reshape(-1),
        ignore_index=-100, reduction="sum")
    return numerator, valid.sum()
```

For DDP with averaged gradients across P ranks, each rank can backpropagate P times its local summed loss divided by the global label count for the entire effective update (account for any automatic accumulation scaling). All ranks must execute compatible backward/collective paths, even if a local batch has no valid labels. Test with uneven masks against a concatenated reference.

