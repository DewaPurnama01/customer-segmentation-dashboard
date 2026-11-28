# Frontend Refresh — Branch `frontend`

## Basis
- Base commit: `8c532cb` (`origin/main` from the supplied Git bundle).
- The refresh changes `app.py` only; core modules in `src/` and existing experiment outputs are retained.
- UI direction follows the seven TK1 mockup pages: Dashboard, Data & EDA, Preprocessing, Clustering, Evaluation, Cluster Profiling, and Export.

## Main changes
- Sidebar workspace navigation and dataset status.
- Built-in dataset can be loaded from `data/raw/Bank_Personal_Loan_Modelling.csv`; CSV upload remains available.
- Dataset upload uses a content fingerprint so a different file with the same filename is still detected, while reruns do not repeatedly reset the analysis.
- Dashboard summary cards, data charts, preview, and analysis-stage status.
- Data & EDA tabs for structure, distributions, correlation, and raw rows.
- Preprocessing screen explains FS1–FS4 and P1–P3 and previews the selected features/results.
- Clustering screen runs the existing `src.clustering.run_kmeans` and `src.evaluation.evaluate_clustering` functions.
- Evaluation screen summarizes the experiment CSV and compares metrics across K, feature sets, and preprocessing scenarios.
- Cluster Profiling screen uses the existing profiling functions.
- Export screen uses the existing CSV and Excel export functions.
- Changing preprocessing configuration clears downstream clustering results to prevent stale outputs from being shown.

## Preserved interfaces
The frontend continues to use existing APIs from:
- `src.data_preprocessing`
- `src.feature_selection`
- `src.scaling`
- `src.clustering`
- `src.evaluation`
- `src.cluster_profiling`
- `src.visualization`
- `src.export`

No model algorithm, experiment result, dataset column, or metric calculation was rewritten in this frontend branch.

## Local run
```powershell
# Activate the existing project virtual environment first
pip install -r requirements.txt
streamlit run app.py
```

## Verification performed in the build environment
- `python -m py_compile app.py` — passed.
- Dataset load, validation, and preparation — passed (5,000 rows, 14 columns).
- All 12 combinations of FS1–FS4 and P1–P3 — passed preprocessing smoke tests.
- Sample K-Means run (FS1/P1, K=3, random_state=0) — passed; metrics and cluster labels produced.
- Cluster distribution and mean/median profiling — passed.
- CSV and Excel export generation — passed.
- Experiment results CSV loaded: 1,080 rows and 12 columns.

The build environment did not have Streamlit installed and had no network access to install it. Therefore, a live browser/UI interaction test was not performed here. Run the app locally with the pinned dependencies in `requirements.txt` and verify the seven navigation pages before merging.
