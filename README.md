# The Misconception Tax: Auditing LLM Distractors in Higher Secondary Economics Classrooms (v2 — Real/Uploaded Dataset)

Reproducible psychometric and statistical research pipeline executed directly on the uploaded master CSV datasets (`audit_master.csv`, `responses_master.csv`, `twotier_master.csv`).

## Data Provenance & Integrity
See `outputs/reports/data_provenance.json` for SHA-256 checksums, row counts, and column schemas verifying that the analysis ran strictly on the provided datasets.

## Quickstart (VS Code / Terminal)

```bash
python -m venv .venv
pip install -r requirements.txt
python run_all.py
```

## Outputs
- `data/processed/`: Cleaned dataset, CTT item/distractor tables, Misconception Tax Scorecard, and Two-Tier qualitative breakdown.
- `outputs/reports/analysis_summary.json`: Complete statistical report (participant flow, Fleiss' Kappa, Krippendorff's Alpha, KR-20, Chi-Square, Friedman + Bonferroni post-hoc tests).
- `outputs/reports/data_provenance.json`: Exact SHA-256 checksums and metadata of the input CSVs.
- `outputs/figures/`:
  - `figure1_participant_flow.png`
  - `figure2_occ_curves.png`
  - `figure3_misconception_tax.png`
