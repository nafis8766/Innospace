# Does "Dark Knowledge" Really Help? — SentNoB Distillation Report

## 1. Data Audit (Part A)

`datasets.load_dataset("khondoker/SentNoB")` merges all three capitalized CSVs (`Train.csv`, `Val.csv`, `Test.csv`) into one `train` split (**15,728** rows), hiding the official validation and test splits—so evaluating on `train` measures memorization and re-splitting randomly leaks duplicates and official test rows into training. Loading CSVs separately and applying `csebuetnlp/normalizer` + `.strip()` (4,705 / 587 / 615 rows had boundary whitespace) exposes duplicates, label conflicts (118 exact normalized groups in raw Train; 140 canonical post-overlap), 6 Cyrillic rows in raw Train (0.06%, kept), and cross-split leakage (371 Train–Test, 365 Train–Val, 54 Val–Test exact normalized rows; 36 Train–Test label disagreements).

Dropping overlaps, conflict groups, and canonical (punctuation/space-stripped) duplicates from `Train`/`Val` while keeping `Test.csv` **unchanged** produces strictly disjoint splits:

| Split | Raw | Overlaps Dropped | Conflicts | Duplicates | Clean | Labels (`0 / 1 / 2`) |
|---|---:|---:|---:|---:|---:|---|
| Train | 12,575 | 425 (Te) + 418 (Val) | 296 | 1,413 | **10,023** | 2,403 / 4,208 / 3,412 |
| Val | 1,567 | 63 (Te) | 2 | 17 | **1,485** | 338 / 596 / 551 |
| Test | 1,586 | 0 *(unchanged)* | 0 | 0 | **1,586** | 361 / 654 / 571 |

*Pre-registered prediction (`PREDICTIONS.md`, commit `6a7e247`):* `S3 > S4 > S2 >= S1`. **Observed Test ranking:** **`S4 > S3 > S2 > S1`**.

## 2. Setup & Results (Part C)

Run top-to-bottom on a Kaggle T4 GPU in [sentnob_distillation.ipynb](sentnob_distillation.ipynb) (`max_length=128`, `batch_size=32`, AdamW with weight decay `0.01` excluding bias/LayerNorm, warmup `0.1`, best-epoch checkpoint by Val macro-F1). Val-only LR checks selected `teacher_lr = 2e-5` (5 ep: `0.6917` vs `0.6875` at `3e-5`) and `student_lr = 2e-4` on `S1` seed `42` (6 ep: `0.6540` vs `0.6464`/`0.6429` at `5e-5`/`1e-4`), locked across all `S1`–`S4`. Temperature sweep on Val (`S3`, seed `42`) picked **`T* = 4`** (`T=1: 0.6632`, `2: 0.6601`, **`4: 0.6659`**, `8: 0.6505`), reused for `S4`. `Test.csv` was evaluated **once** at the end; all 13 `predictions/*.csv` files match `results.json` to `< 1e-12`.

| Model | Params | CPU ms (med/mean) | Val Macro-F1 | Test Macro-F1 | Test Acc | `Neu / Pos / Neg` F1 |
|---|---:|---:|---:|---:|---:|---|
| Teacher (`banglabert`) | 110,619,651 | 49.72 / 54.97 | 0.6917 | **0.6597** | 0.7005 | 0.448 / 0.759 / 0.773 |
| `S1` (gold only) | 13,738,755 | 14.12 / 14.10 | 0.6543 ± 0.0066 | 0.6439 ± 0.0013 | 0.6755 ± 0.0068 | 0.452 / 0.747 / 0.733 |
| `S2` (+ hard teacher) | 13,738,755 | 14.03 / 14.31 | 0.6562 ± 0.0068 | 0.6478 ± 0.0056 | 0.6875 ± 0.0048 | 0.440 / 0.759 / 0.744 |
| **`S4`** (+ confidence) | 13,738,755 | 13.87 / 14.15 | 0.6518 ± 0.0128 | **0.6537 ± 0.0035** | **0.6927 ± 0.0086** | 0.447 / 0.763 / 0.751 |
| `S3` (+ full soft KL) | 13,738,755 | 14.25 / 14.34 | **0.6574 ± 0.0074** | 0.6499 ± 0.0065 | 0.6833 ± 0.0109 | 0.455 / 0.747 / 0.747 |

The student is **8.05× smaller** and **~3.5× faster** on CPU (4 threads, single sentence); **`S4` recovers 62%** (`+0.0098 / 0.0158`) of the teacher–student macro-F1 gap, finishing `0.0060` below the teacher.

![Test Macro-F1 Comparison](figures/test_macro_f1_comparison.png)

## 3. Analysis (Part D)

**D.1 KL gradient, `T²` scaling, and `T = 8` without `T²`.** With detached $p = \mathrm{softmax}(t/T)$, $q = \mathrm{softmax}(s/T)$, and $z = s/T$, $\mathcal{L}_{\mathrm{KL}} = \sum_{j=1}^C p_j(\log p_j - \log q_j)$. Using $\partial q_j / \partial z_i = q_j(\delta_{ij} - q_i)$ and $\sum_j p_j = 1$:

$$\frac{\partial \mathcal{L}_{\mathrm{KL}}}{\partial s_i} = -\frac{1}{T}\sum_{j=1}^C \frac{p_j}{q_j}\,q_j(\delta_{ij} - q_i) = \frac{1}{T}(q_i - p_i) \;\xrightarrow{T \gg \|s\|,\|t\|}\; \frac{1}{CT^2}(s_i - t_i).$$

One $1/T$ comes from $\partial z_i / \partial s_i$; the second from $q_i - p_i = O(1/T)$ at high $T$ (zero-mean logits). Multiplying by $T^2$ keeps KL gradient scale comparable to $\mathrm{CE}(\text{gold}, s)$ (verified vs. autograd: max diff `3.7e-9`). On 256 train rows at `T = 8` (zero-init student logits), `0.5 · KL`'s gradient norm drops from **`0.0307` (`1.20×` CE)** with `T² = 64` to **`0.000479` (`0.0188×` CE)** without `T²`, collapsing `S3` to `0.5 · CE(gold, s)` (AdamW largely absorbs the constant `0.5×` scale, making it behave like `S1`). On Val, `S3 (T=8, with T²)` falls to `0.6505` (ep 5), whereas `S3 (T=8, no T²)` rebounds to **`0.6564`** (ep 3), matching `S1` (`0.6540` s42 / `0.6543` mean).

**D.2 What each step adds.**
- **`S1 → S2` (hard teacher class):** Teacher agrees with gold on **89.37%** of Train, so `S2` equals `S1` on ~9/10 rows and only splits disagreements `[0.5, 0.5]`. Paired gain: `+0.0039 ± 0.0043` (**2/3** seeds; noisy).
- **`S2 → S4` (confidence only):** Retaining $p_{\max}(T^*)$ while averaging non-top classes acts as instance-dependent label smoothing—**best step**, adding `+0.0059 ± 0.0049` (**3/3** seeds), cutting test std (`0.0056 → 0.0035`), and delaying peak epochs (`2, 2, 4 → 6, 5, 4`).
- **`S4 → S3` (non-top "dark knowledge"):** Keeping the wrong-class ratio **hurt** Test macro-F1 by **`-0.0038 ± 0.0031`** (**0/3** seeds): `S3` gained slightly on `Neutral` (`+0.008`) but lost more on `Positive` (`-0.016`) and `Negative` (`-0.003`). **Confidence regularization—not dark knowledge—drove the gain (`S4 − S1 = +0.0098 ± 0.0029`, 3/3 seeds).**

**D.3 Teacher calibration (Train vs. Val) & fix.**

| Split (`T=1`) | Acc | Avg $p_{\max}$ | Med $p_{\max}$ | Entropy | NLL | ECE | Avg `p₂−p₃` (`T=1` / `T*=4`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.8937 | **0.8652** | 0.9298 | 0.3988 | 0.3324 | 0.0291 | 0.0705 / 0.0670 |
| Val | 0.7259 | **0.8317** | 0.9033 | 0.4550 | 0.7090 | 0.1058 | 0.0880 / 0.0712 |

Confidence barely drops (`−0.0335`) while accuracy plunges **`−16.78` pp**, raising ECE **3.6×** and NLL **2.1×**. (Train `avg p_max = 0.865` sits slightly below Train accuracy `0.894` only because the teacher was early-stopped at epoch 3, before full saturation; yet median $p_{\max}$ is already `0.930`.) Memorized Train logits leave tiny non-top separation (`avg(p₂−p₃)=0.0670`, median `p₂/p₃=1.26` at `T*=4`), starving `S3` of reliable dark knowledge and propagating overconfident errors. **Fix:** **5-fold out-of-fold cross-fitting** on `Train` (optionally with val-NLL temperature scaling) so soft targets reflect true out-of-sample uncertainty.

![Teacher Confidence Train vs Val](figures/teacher_confidence_train_vs_val.png)

**D.4 Seed variation & limits.** Per-seed Test rankings: **s42** `S4 (0.6506) > S2 (0.6489) > S1 (0.6440) > S3 (0.6439)`; **s43** `S4 (0.6575) > S3 (0.6569) > S2 (0.6528) > S1 (0.6452)`; **s44** `S4 (0.6530) > S3 (0.6488) > S1 (0.6426) > S2 (0.6418)`. Only `S4 − S1` (`+0.0098 ± 0.0029`, 3/3 seeds, ~3.4× paired std) clearly clears seed noise; `S4 − S2` (`+0.0059`, 3/3) is modest (~1.2× std); `S2 − S1` (`+0.0039`, 2/3) and `S3 − S4` (`−0.0038`, 0/3) sit near seed variance, and **`S3` actually led on Val (`0.6574` vs `0.6518`)**. **Cannot conclude:** statistical significance at `n=3` student seeds / `1` teacher seed, or that dark knowledge never helps—we only tested `C=3` (1 extra DOF), one in-sample teacher, fixed `α=0.5`, and `T*` tuned on `S3` seed `42` alone.

## 4. Qualitative Errors: Teacher vs. `S3` (seed `42`, Part E)

Of `1,586` Test rows, Teacher and `S3` disagree on **335 (21.12%)**: Teacher right = **159**, `S3` right = **112**, both wrong vs. gold = **64**.

| # | ID | Text (gloss) | Gold | Teacher `[0,1,2]` | `S3` `[0,1,2]` | Verdict |
|---:|---:|---|---:|---|---|---|
| 1 | 21 | অমায়িক ব্যবহার এই রেস্টুরেন্টের স্টাফদের *(amiable staff)* | 1 | **1** `[.02,.97,.01]` | 2 `[.06,.02,.92]` | **Teacher right;** `S3` missed rare `অমায়িক`. |
| 2 | 10 | আমার পছন্দ সাদা ভা আর গরুর মাংস *(prefer rice & beef)* | 0 | **0** `[.83,.14,.03]` | 2 `[.20,.05,.75]` | **Teacher right;** typo `ভা` (`ভাত`) threw `S3`. |
| 3 | 65 | আপসহীন রিপটিং এভানেই আপসহীন ভাবে খবর প্রচার করে জান. *(keep bold reporting)* | 1 | **1** `[.07,.75,.18]` | 2 `[.05,.01,.94]` | **Teacher right;** spelling noise + `আপসহীন`. |
| 4 | 4 | আমিতো সেই ঝালপ্রিয়ো মানুষ *(total spice-lover)* | 1 | 0 `[.72,.25,.03]` | **1** `[.06,.91,.03]` | **`S3` right;** colloquial intensifier `সেই`. |
| 5 | 35 | রুটিওয়ালাকে অতিসত্বর বাংলাদেশ দলে তামিমের জায়গায় নেওয়া হোক । তাহলে আর ক্যাচ মিস হবেনা *(roti-maker > Tamim)* | 2 | 0 `[.51,.42,.07]` | **2** `[.29,.27,.44]` | **`S3` right;** cricket sarcasm missed by Teacher. |
| 6 | 30 | নাইস ভিডীও , ইলিশের দামটা কত *(nice video, hilsa price?)* | 0 | 1 `[.11,.84,.05]` | **0** `[.73,.08,.19]` | **Ambiguous (both defensible):** Teacher catches explicit praise (`নাইস`); `S3`/gold match the price question. |
| 7 | 26 | ডালনা মনে জানেন না মশাই ? *(don't know 'dalna', mister?)* | 0 | 2 `[.16,.03,.81]` | **0** `[.81,.09,.11]` | **Ambiguous (both defensible):** `?` fits `0` (`S3`/gold), while `মশাই ?` reads teasing/critical (`2`, Teacher). |
| 8 | 118 | আপনি অনেক খাবার খেয়ে বলেন না যে খাবার টা খেতে কেমন । খাবারটা আপনি রিকমেন্ড করেন কিনা । প্রতিটা খাবার যদি আরেকটু ভালোভাবে ব্যাখ্যা করতেন তাহলে আরো ভালো লাগতো *(polite critique)* | 1 | 2 `[.21,.38,.41]` | **1** `[.08,.87,.05]` | **Borderline (both defensible, gold questionable):** Polite complaint (`2`, Teacher) vs. constructive tone (`1`, `S3`/gold); Teacher's `0.38/0.41` split better reflects the mix. |
| 9 | 95 | এসব জালিমদের আল্লাহ বিচার করুক *(may Allah judge oppressors)* | 1 | 2 `[.26,.11,.63]` | 0 `[.64,.32,.05]` | **Gold wrong (Teacher right):** clearly Neg (`2`), not Pos. |
| 10 | 136 | শিক্ষা প্রতিষ্ঠানে সব রকমের রাজনীতি ❎ বন্ধকরা হোক । , শিক্ষা প্রতিষ্ঠানে রাজনীতির নামে সন্ত্রাস করার জায়গা নাকি *(ban campus violence)* | 1 | 2 `[.22,.22,.56]` | 0 `[.54,.21,.25]` | **Gold wrong (Teacher right):** anger at violence (`2`). |

Stronger Bangla vocabulary and typo robustness explain the teacher's lead, while genuine ambiguity and label noise (`row_id` 26, 30, 118, 95, 136 — mirroring the 140 conflicting Train groups and 36 Train–Test disagreements) favor soft confidence regularization (`S4`) over sharp targets.
