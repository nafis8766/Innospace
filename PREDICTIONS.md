# Pre-Registered Predictions (Part B)

Committed prior to training any student model (`S1`–`S4`).

## Predicted Ranking (Test Macro-F1, Best to Worst)

**`S3 > S4 > S2 >= S1`**

*(Expected relative margins: `S3` slightly ahead of `S4`, `S4` ahead of `S2`, and `S2` equal to or slightly ahead of `S1`.)*

---

## Reasoning

### 1. Why `S2 >= S1` (Gold + Hard Teacher Top Class vs. Gold Only)
- `S1` trains `banglabert_small` (~14M parameters) solely on SentNoB's gold labels. Social media sentiment datasets contain genuine annotation noise (as observed during data auditing: 140 conflicting label groups in Train and 36 label disagreements among exact Train–Test overlaps).
- `S2` uses `0.5 * CE(gold) + 0.5 * CE(teacher_top_class)`. However, because the `banglabert` teacher (~110M parameters) is fine-tuned on the same cleaned training set (rather than via out-of-fold cross-fitting), it is likely to achieve high accuracy on `Train` and agree with the gold label on the vast majority of training examples.
- Wherever `teacher_top_class == gold`, `S2`'s loss collapses identically to `CE(gold)`, making `S2` behave like `S1` on most samples. On the subset where the teacher disagrees with noisy gold labels, `S2` effectively assigns a `[0.5, 0.5]` split hard-class target, mildly dampening label noise—unless the teacher memorized noise or makes systematic mistakes on minority/ambiguous samples. Thus, `S2` should perform very similarly to `S1`, with at most a slight denoising edge.

### 2. Why `S4 > S2` (Adding Sample-Wise Teacher Confidence)
- `S4` softens teacher logits at temperature $T$ and replaces the two non-top class probabilities with their average, retaining the teacher's top-class confidence $p_{\max}(T)$ while erasing the distinction between the two non-top classes.
- Even without inter-class dark knowledge, $p_{\max}(T)$ acts as **instance-dependent label smoothing**: clear comments receive sharp targets, while sarcastic, mixed, or borderline comments (especially involving the minority `Neutral` class, ~24% of clean Train) receive higher-entropy targets that discourage overconfident fitting to ambiguous gold labels.
- **Caveat / risk factor:** Because the teacher runs inference on its own training set, its training logits will be substantially sharper (higher $p_{\max}$) than on validation/test. A larger temperature $T \in \{4, 8\}$ will likely be needed to prevent `S4` (and `S3`) from collapsing toward `S2`, and even then, teacher overconfidence on Train could compress the uncertainty signal.

### 3. Why `S3 > S4` (Adding Full Non-Top "Dark Knowledge")
- `S3` preserves the exact ratio between the two non-top probabilities in $\mathrm{softmax}(t/T)$.
- Sentiment has an inherent ordered/semantic geometry (`Negative` ↔ `Neutral` ↔ `Positive`). For a mildly positive comment, a calibrated teacher should place substantially more probability mass on `Neutral` than on `Negative`; averaging the two non-top probabilities (`S4`) forces the student to treat `Neutral` and `Negative` as equally plausible alternatives. Preserving that asymmetry should improve decision boundaries around the `Neutral` class and boost **macro-F1**.
- **Caveat / uncertainty:** Unlike many-class vision benchmarks (e.g., CIFAR-100 or ImageNet where 99–999 non-top classes carry rich similarity structure), SentNoB has only $C = 3$ classes, leaving just a single extra degree of freedom between `S3` and `S4`. Combined with potential in-sample overconfidence from the teacher on `Train`, the gap between `S3` and `S4` may be modest and possibly comparable to cross-seed variance.
