# AI Tool Usage

AI coding assistants (Antigravity) were used during this project for the following tasks:

- **Dataset auditing & cleaning pipeline (`src/data.py`, notebook Section 2):** Drafting scripts to inspect `khondoker/SentNoB`, identify the `load_dataset()` split-merging issue, measure whitespace/punctuation duplicates and cross-split overlaps, and implement leak-free cleaning while keeping `Test.csv` unchanged.
- **Experiment & notebook scaffolding (`src/losses.py`, `src/models.py`, `src/experiment.py`, `sentnob_distillation.ipynb`):** Helping structure the PyTorch training loop, custom manual CE/KL/non-top-averaging loss implementations, unit tests (including numerical gradient verification), plotting code, and Kaggle compatibility wrappers.
- **Pre-registration, debugging & documentation (`PREDICTIONS.md`, `REPORT.md`, `README.md`):** Helping diagnose a local GTX 1650 VRAM spillover issue (prompting the move to Kaggle T4 GPU), verify that all 13 saved prediction CSVs match `results.json` exactly, check the KL gradient derivation, and edit/format the final report text.

All experiments were executed end-to-end on Kaggle T4 GPU in `sentnob_distillation.ipynb`; every reported metric, plot, and qualitative error example comes directly from those outputs and was verified against the saved `predictions/*.csv` files.
