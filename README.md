# Knowledge Distillation on SentNoB (Bangla Sentiment Analysis)

Empirical study evaluating whether soft labels and "dark knowledge" from a fine-tuned `csebuetnlp/banglabert` teacher improve a smaller `csebuetnlp/banglabert_small` student on the `khondoker/SentNoB` 3-class Bangla sentiment dataset.

## Key Result

On the untouched official SentNoB test set (1,586 rows), **`S4` (confidence-only soft targets) outperformed `S3` (full KL "dark knowledge") on all 3/3 seeds** (`0.6537 ± 0.0035` vs. `0.6499 ± 0.0065`), recovering **62%** of the teacher–student macro-F1 gap (`0.6597` vs. `0.6439 ± 0.0013`) with **8.05× fewer parameters** and **~3.5× lower CPU latency**. See [REPORT.md](REPORT.md) for full details.

## Repository Structure

- `sentnob_distillation.ipynb`: Self-contained, executed Kaggle T4 notebook reproducing all data checks, LR/temperature selection, training, calibration diagnostics, figures, and test evaluations top-to-bottom.
- `PREDICTIONS.md`: Pre-registered hypothesis and ranking (`S3 > S4 > S2 >= S1`) committed prior to training any student (`6a7e247`).
- `REPORT.md`: Concise final report (≤ 2 pages equivalent) covering data audit, KL gradient derivation, results, calibration analysis, seed variability, and qualitative error inspection.
- `AI_USAGE.md`: Summary of AI tool usage during the project.
- `results.json`: Exact saved configuration, audit counts, tuning summaries, calibration stats, and per-run/aggregated metrics.
- `predictions/`: Test-set probability CSVs for all 13 evaluated runs (`teacher_seed42.csv` + `{S1,S2,S3,S4}_seed{42,43,44}.csv`).
- `figures/`: Five summary and diagnostic plots embedded in `REPORT.md`.
- `src/`: Earlier modular Python prototype (`data.py`, `losses.py`, `models.py`, `experiment.py`); note that `sentnob_distillation.ipynb` is the authoritative, executed Kaggle pipeline that produced `results.json` (adding Val-only LR checks, bias/LayerNorm weight-decay exclusion, non-top asymmetry stats, paired deltas, and plots).
