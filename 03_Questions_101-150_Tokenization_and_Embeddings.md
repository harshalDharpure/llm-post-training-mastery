# Tokenization and embedding internals — Q101–150
★ = high priority. Token IDs and boundaries in examples are illustrative; always inspect actual checkpoint tokenizer.

## Q101. ★ What is tokenization?
Converts Unicode text to discrete units then numerical vocabulary IDs; model looks up vectors. It affects sequence length, compute, KV storage, multilingual capability and correct alignment of SFT/DPO labels.

For example, the same domain-specific identifier might become one token under one tokenizer and several under another. More tokens increase context use and usually training/inference work. Token IDs are arbitrary indices: an ID of 100 is not semantically closer to 101 than to 1000. Always use the tokenizer and special-token configuration associated with the checkpoint; an incompatible mapping changes the model's input.

```mermaid
flowchart LR
 A["Raw text"] --> B["Normalization and splitting"]
 B --> C["Subword encoding"]
 C --> D["Token IDs"]
 D --> E["Embedding lookup"]
 E --> F["Transformer"]
```

## Q102. Types?
Word-level: vocabulary explosion/OOV; character-level: long sequences; subwords: balance; byte-level: 256 possible byte values, often long; byte-level BPE: merges frequent bytes. Modern LLMs commonly use subwords with byte coverage.

An out-of-vocabulary word-level tokenizer may need an unknown token for a new product name. Subword systems can construct many new words from pieces, while byte-level coverage can encode arbitrary UTF-8 bytes. Coverage does not mean equal efficiency: a language or notation may still need many tokens per character or word. Measure token counts on representative data rather than assuming one language always tokenizes efficiently.

## Q103. Why not whole words?
New names, code identifiers, complex morphology and domain terms are open-ended. Subwords reuse components instead of requiring a vocabulary entry for every word. Larger vocabulary trades compression for output and embedding cost.

## Q104. ★ Token, ID, vocabulary and embedding?
Token is a text unit, ID is an arbitrary integer, vocabulary maps units to IDs, embedding is a learned real vector. Neighboring IDs need not be semantically similar. Contextual hidden states evolve after the input embedding.

If the embedding matrix has shape vocabulary-size × hidden-size, an input ID selects one row. The same token begins with the same learned embedding, but its final hidden state can differ by surrounding context and position. For 32,000 vocabulary entries and 4,096 dimensions, the input embedding table has 131,072,000 parameters, excluding any separately allocated output head.

## Q105. ★ Fertility?
Average tokens/word. 1500 tokens from 1000 words →1.5. Higher fertility generally consumes more context and computation for same text. For languages without clear whitespace boundaries also use bytes/token, characters/token and task-equivalent examples.

## Q106. Compression ratio?
UTF-8 bytes/tokens. 12000 bytes divided by 3000=4 bytes/token; 4500=2.67, requiring 1.5× more tokens. Compression alone is insufficient; evaluate semantic tasks and normalization.

## Q107. ★ Tokenizer pipeline?
Raw text → optional Unicode normalization → pre-tokenization → BPE/WordPiece/Unigram model → required structural/special tokens → IDs, masks, offsets. Frameworks differ; SentencePiece can train directly on raw text.

## Q108. Unicode normalization?
NFC composes canonically equivalent characters; NFD decomposes; NFKC/NFKD additionally perform compatibility transformations. E.g. U+00E9 and e+U+0301 look alike but differ before normalization. Preserve code, math, whitespace and script distinctions where important; match pretrained normalization.
```python
import unicodedata
assert unicodedata.normalize("NFC","é")==unicodedata.normalize("NFC","e\u0301")
```

## Q109. ★ BPE?
Start with elementary symbols, count adjacent pairs weighted by corpus frequencies, merge most frequent pair, repeat toward vocabulary limit. Example lower → l,o,w,e,r → lo,w,er → low,er. Actual order depends on corpus and learned ranks.

## Q110. ★ Numerical BPE.
Corpus low:5, lower:2, newest:6, widest:3. Pair e,s occurs 9 times; s,t also 9. If e,s merged, es,t may next merge to est. Counts by occurrence rather than number of unique words; ties need deterministic policy.

## Q111. ★ Training vs encoding?
Training constructs vocabulary and ordered merge rules. Encoding applies fixed merge ranks to unseen text. No learning takes place for each new prompt. BPE isn't necessarily greedy longest-match.

## Q112. Simplified BPE trainer.
```python
from collections import Counter
def merge(seq,pair):
    out=[]; i=0
    while i<len(seq):
        if tuple(seq[i:i+2])==pair:
            out.append("".join(pair)); i+=2
        else:
            out.append(seq[i]); i+=1
    return tuple(out)
def train_bpe(words,n):
    corpus=Counter({tuple(w):f for w,f in words.items()})
    rules=[]
    for _ in range(n):
        counts=Counter()
        for seq,f in corpus.items():
            for p in zip(seq,seq[1:]): counts[p]+=f
        if not counts: break
        p=counts.most_common(1)[0][0]; rules.append(p)
        nxt=Counter()
        for seq,f in corpus.items(): nxt[merge(seq,p)]+=f
        corpus=nxt
    return rules,corpus
print(train_bpe({"low":5,"lower":2,"newest":6,"widest":3},5))
```
Educational; omits production pretokenization, boundary handling, special symbols and efficient pair queues.

## Q113. ★ Byte-level BPE?
UTF-8 text represented as byte-based symbols then learned pair merges. AI🚀 bytes are 41 49 F0 9F 9A 80. Starting with all bytes enables broad coverage, though rare scripts may fragment.

## Q114. ★ Byte-level BPE vs byte fallback?
Byte-level BPE starts from byte representation throughout. Byte fallback represents otherwise unknown characters as byte tokens while primary model may use Unicode subwords. Both handle rare text coverage but are distinct designs.

## Q115. ★ WordPiece?
Common in BERT; greedy longest match within pre-tokenized words, continuation marker ##. Likelihood-inspired vocabulary construction is often illustrated by pair score f(a,b)/(f(a)f(b)), unlike BPE's raw frequency. Exact training variants differ.

## Q116. ★ BPE vs WordPiece?
BPE prefers pair count; WordPiece illustrative score favors association. Pair A: count20, marginal100/100→.002; B: count10, marginal12/15→.0556. BPE picks A; example WordPiece picks B. Encoding BPE uses merge rank, WordPiece longest match.

## Q117. ★ Unigram?
Starts with candidate subword vocabulary then prunes less useful entries by likelihood. $P(s)=\prod_{t\in s}P(t)$, $P(x)=\sum_{s\in S(x)}P(s)$. Multiple segmentations available for regularization.

## Q118. Unigram best path?
For ab+cd with .1×.2=.02; a+bcd .08×.12=.0096; abcd .03 wins. Viterbi/dynamic programming minimizes sum of negative log token probabilities. Sampling alternatives can augment training.

## Q119. ★ SentencePiece?
Framework implementing BPE/Unigram, often operating on raw sentences and representing spaces as ▁. Can support scripts lacking conventional word splits. Not a distinct segmentation algorithm by itself.

## Q120. ★ Compare algorithms.

| Model | Build | Encoding |
|---|---|---|
| BPE | merge pairs | learned ranks |
| WordPiece | likelihood-inspired | longest match |
| Unigram | prune candidate vocab | best probabilistic path/sample |
| SentencePiece | framework | algorithm dependent |

Keep pretrained tokenizer in ordinary SFT; replacing it requires significant adaptation.

## Q121. ★ Vocabulary size and model?
Embedding matrix $V\times d$; V=128000,d=4096 gives 524.288M entries (~0.977 GiB BF16), twice if separate input/output. Larger vocabulary may reduce token count but increases head parameters, logits and compute.

## Q122. ★ Embedding lookup?
Token i maps to row E[i], equivalent to one-hot multiplication without materializing one-hot. Input [B,T] becomes [B,T,d].
```python
import torch
emb=torch.nn.Embedding(32000,4096)
assert emb(torch.tensor([[12,45,89]])).shape==(1,3,4096)
```

## Q123. Gradient flow?
Input lookup contributes gradients only to accessed rows, accumulated across occurrences. For IDs [1,1,3], scalar sum of 3-D embeddings gives row1=[2,2,2], row3=[1,1,1], other lookup gradients zero. Tied output head, weight decay and momentum can update other rows.

## Q124. ★ Static vs contextual?
'bank' may have same initial embedding in river and finance contexts; attention and MLPs produce different contextual hidden states. Static lookup alone isn't a sentence-level retrieval embedding.

```mermaid
flowchart LR
 A["Bank token"] --> B["River context"]
 A --> C["Financial context"]
 B --> D["Contextual state A"]
 C --> E["Contextual state B"]
```

## Q125. ★ Cosine similarity?
Cosine similarity is $\dfrac{a^\top b}{\lVert a\rVert_2\lVert b\rVert_2}$ for nonzero vectors. Two vectors separated by $0^\circ$, $90^\circ$ or $180^\circ$ have similarity $1$, $0$ or $-1$, respectively. Use a model and pooling strategy trained for semantic retrieval where possible.

## Q126. Anisotropy?
Embeddings concentrate in preferred directions, producing high pairwise similarity even for unrelated items. Diagnose using covariance spectrum/cosine distribution; consider centering, whitening or contrastive training. Not universally harmful.

## Q127. ★ Add tokens to model?
```python
# tokenizer and model loaded from same checkpoint
old=len(tokenizer)
tokenizer.add_tokens(["<hardware_register>","<verification_result>"])
if len(tokenizer)!=old:
    model.resize_token_embeddings(len(tokenizer))
tokenizer.save_pretrained("adapted")
model.save_pretrained("adapted")
```
Initialize and train new rows and compatible output head; ensure PEFT doesn't freeze required rows. Token meaning is not learned simply by registering it.

## Q128. ★ Initialize new embeddings?
Initialize a new embedding from a suitable random distribution, existing embedding statistics or the mean $\mathbf e_{\mathrm{new}}=k^{-1}\sum_{i=1}^{k}\mathbf e_i$ of its previous $k$ subword embeddings. Record the original segmentation before adding the token. Handle the input and output embeddings according to whether they share weights, then validate on examples using the new token.

## Q129. ★ Why predictions change on expansion?
The original softmax denominator is $Z=\sum_i e^{z_i}$. Adding $K$ tokens changes it to $Z'=Z+\sum_{j=1}^{K}e^{z_{\mathrm{new},j}}$. Old token probabilities change even if their logits stay fixed. Initialize new rows carefully and test for regressions.

## Q130. ★ Add thousands of semiconductor tokens?
Measure current fragmentation, bytes/token, domain cost and error patterns. Compare unchanged tokenizer vs small expansion, especially frequent symbols. Evaluate general accuracy/compatibility. Avoid arbitrary vocabulary growth with sparse supervision.

## Q131. ★ Special tokens?
BOS beginning, EOS end, PAD padding, UNK unknown, SEP separator, MASK masked token; role/tool/end-of-turn markers structure chat. IDs/conventions checkpoint-specific.

## Q132. ★ EOS vs end-of-turn?
EOS signals sequence termination; EOT marks turn boundary, possibly repeated in one conversation. Some share IDs. Configure valid stop IDs and train termination tokens; otherwise generation may continue into wrong role.

## Q133. ★ Chat template?
Serialize structured roles into checkpoint-specific token sequence, e.g. system marker/content/EOT, user marker/content/EOT, assistant marker/content/EOT. Model learned boundary semantics. Incorrect markers cause poor instruction adherence.

## Q134. ★ Apply chat template?
```python
messages=[{"role":"user","content":"What is QLoRA?"}]
encoded=tokenizer.apply_chat_template(messages,tokenize=True,
    add_generation_prompt=True,return_dict=True,return_tensors="pt")
# If rendering text first:
text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
ids=tokenizer(text,add_special_tokens=False)
```
For SFT include assistant target and usually no new generation prompt. Exact API/version/template compatibility must be checked.

## Q135. ★ Training/inference template mismatch?
Different roles, spaces, BOS/EOS or prefixes create distribution shift; model may echo, continue wrong role, emit invalid tools or fail to stop. Compare exact serialized IDs and generation config.

## Q136. ★ Assistant-only masking?
The token-mean loss is $\mathcal L=-\dfrac{\sum_t m_t\log p_\theta(x_t\mid x_{<t})}{\sum_t m_t}$, with at least one valid target. Set $m_t=1$ on intended assistant targets, including an end marker when appropriate. Keep the prompt visible as context.
```text
Input:  [SYS  USER  QUESTION  ASSISTANT  ANSWER  EOT]
Labels: [-100 -100  -100      -100       ANSWER  EOT]
```

## Q137. ★ -100?
PyTorch CE ignore_index; only other labels count. Never place -100 in input_ids. Padding attention_mask and supervision mask serve different purposes. All ignored may yield NaN mean loss.

## Q138. ★ Causal shift?
Logit at t predicts ID at t+1. Most causal-LM model APIs shift labels internally. Manual loss:
```python
import torch.nn.functional as F
loss=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),
                     labels[:,1:].reshape(-1),ignore_index=-100)
```
Avoid shifting twice.

## Q139. ★ SFT repeats user's question?
Inspect role markers, supervised tokens, label shift, response truncation, examples and inference template. Print token-label pairs and decode supervised labels only. Check response and termination targets; prompt-inclusive loss isn't necessarily wrong but can misallocate signal.

## Q140. ★ Model doesn't stop?
Check EOS/EOT IDs in tokenizer, model/generation configuration; confirm targets contain and supervise stop tokens, not truncated or masked. Test raw generated IDs. Max_new_tokens is a safety bound, not a fix for learned termination.

## Q141. ★ Left/right padding?
```text
Right: [a b c PAD PAD]  [d e f g h]
Left:  [PAD PAD a b c]  [d e f g h]
```
Right padding common in training; left common in padded decoder-only generation. Optimized engines may avoid pads. Need attention and position handling.

## Q142. ★ Why right padding affects generation?
Some implementations use logits[:, -1, :]. In right-padded batch, that selects PAD rather than last real token for shorter inputs; mask alone may not fix. Use supported left padding or correctly gather final valid position.

## Q143. ★ PAD=EOS?
Allowed in some decoder models. Mask labels by attention_mask==0, not by token==pad_token_id, because true EOS shares ID and must retain appropriate supervision. Set explicit mask, stopping IDs.

## Q144. ★ Truncation risk?
Prompt3500+response1500, max4096 right truncation retains only596 response tokens (39.73%). If prompt exceeds limit all assistant targets disappear. Measure retained targets; trim low-value context, filter or lengthen. Ensure ending tokens and useful responses survive.

## Q145. ★ Packing?
Combine short examples to reduce padding. Lengths 3,5,4 in separate 12-token rows give 12/36=33.3%; one packed 12-token row=100% ignoring separators. Proper boundary masks, positions and labels needed.
```text
[A A A . . . . . . . . .]
[B B B B B . . . . . . .]
[C C C C . . . . . . . .]
-> [A A A B B B B B C C C C]
```

## Q146. ★ Cross-example leakage?
Use a block-diagonal causal mask with $M_{ij}=0$ for tokens in the same example when $j\le i$, and $M_{ij}=-\infty$ otherwise. Reset position IDs where appropriate. Mask the next-token label at cross-example boundaries. Some pretraining recipes deliberately allow cross-document context.

## Q147. ★ Multilingual token efficiency?
Underrepresented scripts often have higher fertility, consuming more context and compute per semantic passage. Measure same tasks per language, bytes/token and accuracy, not arbitrary counts. Train diverse data; use suitable tokenizer or controlled expansion.

## Q148. ★ Teacher/student token alignment?
If vocabulary and contexts align, match distributions. Different tokenizers change both prediction events and boundaries. Use sequence-level distillation, byte/span alignment or specialized cross-tokenizer objective; direct per-ID KL invalid. See distillation and evaluation file for full framework.

## Q149. ★ DPO loss down but quality worse?
Verify identical underlying prompt, fully serialized boundaries, conditional response log probabilities, reference consistency, EOS and asymmetric truncation. Separate prompt/completion tokenization can change boundary merges. Examine chosen/rejected length and absolute log probabilities; evaluate held-out quality.

## Q150. ★ Production tokenizer/data validation design?

```mermaid
flowchart TD
 A["Raw data"] --> B["Schema, dedup, split"]
 B --> C["Versioned tokenizer and template"]
 C --> D["SFT labels"]
 C --> E["DPO pairs"]
 C --> F["GRPO rollout masks"]
 D --> G["Boundary, truncation, IDs"]
 E --> G
 F --> G
 G --> H["Batch tests and training"]
```
Version model/tokenizer/templates; validate nonempty supervision, range, mask, termination, pair consistency, packed isolation and language coverage.
```python
def validate_sft_batch(batch,vocab_size):
    ids,labels,mask=(batch[k] for k in ("input_ids","labels","attention_mask"))
    assert ids.shape==labels.shape==mask.shape
    assert ((ids>=0)&(ids<vocab_size)).all()
    assert ((labels==-100)|((labels>=0)&(labels<vocab_size))).all()
    assert (labels[mask==0]==-100).all()
    assert (labels[:,1:]!=-100).any(dim=1).all()
    assert (labels[labels!=-100]==ids[labels!=-100]).all()
```
Assumes typical unshifted causal LM labels, conventional padding; packed/custom objectives require more checks.

## Further reading
[BPE](https://arxiv.org/abs/1508.07909) · [Unigram](https://arxiv.org/abs/1804.10959) · [SentencePiece](https://arxiv.org/abs/1808.06226) · [BERT](https://arxiv.org/abs/1810.04805) · [Tokenization fairness](https://arxiv.org/abs/2305.15425) · [HF chat templates](https://huggingface.co/docs/transformers/chat_templating)
