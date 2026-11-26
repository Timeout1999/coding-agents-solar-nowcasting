# Autonomous coding agents as forecasting engineers — code, delivered models and transcripts

Companion repository of

> J. Han, B. N. Nguyen, E. G. C. Ogliari. *Autonomous Coding Agents as Forecasting Engineers: A Controlled,
> Replicated Comparison of Claude Code and Codex on 60-s Solar Irradiance Nowcasting.* Submitted to *Forecasting* (MDPI), 2026.

Two subscription coding agents, **Claude Code (Claude Opus 5.5)** and **Codex (GPT-6.2 Astra)**, were each run three
times on the same one-page task (`agent_task/TASK.md`): build a 60-s-ahead nowcast of the clear-sky index at station
DH9 of the NREL Oahu Solar Measurement Grid from July–August 2010 data, without human intervention. The delivered
models were scored by the authors on a hidden month (September 2010), checked for look-ahead leakage, re-scored on
17 further months, tested under sensor removal and retrained from source.

## Contents

| Folder / file | What it holds |
|---|---|
| `agent_task/` | Exactly what each agent received: `TASK.md` and `data/stations.csv` (`data/train.csv` is rebuilt from NREL, see below) |
| `agent_runs/<run>/` | Everything each agent delivered: `train.py`, `predict.py`, helper modules, trained model files, `REPORT.md`; plus the authors' scores `eval/metrics.json`, `eval/predictions.csv` (September 2010) and `eval_winter/metrics.json` (January 2011). Runs: `codex_1..3`, `claude_1..3` |
| `transcripts/<run>/` | Complete agent transcripts (`*.jsonl`, redacted as described below), `run_info.txt` (versions, settings, timing), `usage.json` (token counts), `reproducibility.json` (retraining check) |
| `baselines/` | Reference models: smart persistence, LightGBM reference, long-window LightGBM and lasso, cloud-advection persistence; code, fitted models, selection files and scores. `PRESPEC_strong_references.md` holds the pre-specifications written before the additional references were trained or scored |
| `evaluate.py` | Unified scoring script: RMSE/MAE/MBE in $k_t$ and GHI, skill vs smart persistence, truncation leakage test |
| `check_reproducibility.py` | Copies a run's source only, executes `train.py`, re-scores, compares forecasts (verdict exact / close / different / failed) |
| `src/` | Data pipeline, all analyses (bootstrap, Diebold–Mariano, monthly, AP3 and leave-one-station-out tests), figures and tables of the paper |
| `results/` | All result tables (CSV/JSON) from which the paper's tables and figures are generated |
| `data/CHECKSUMS.md5` | MD5 of the rebuilt data files, to verify a rebuild |
| `setup_runs.ps1`, `run_agent.ps1`, `setup_all.ps1` | Scripts used to create the clean run folders and environment (Windows) |
| `extract_usage.py`, `collect_results.py` | Token counts from transcripts; collection of run metrics |
| `requirements.txt`, `environment_freeze.txt`, `analysis_env.txt` | Python 3.11.8 environment used by the agents (`pip freeze`) and for the analysis |

## Data

The NREL Oahu Solar Measurement Grid data (Sengupta & Andreas, DOI [10.7799/1052451](https://doi.org/10.7799/1052451))
are public and are not redistributed here. Download the monthly zip files (`YYYYMM.zip`, March 2010 – October 2011)
into one folder, then:

```bash
python src/build_dataset.py --zips "<zip folder>" --months 201007 201008 201009   # -> data/oahu_10s.parquet
python src/make_splits.py                                                        # -> agent_task/data/train.csv, private/test.csv
python src/make_winter_test.py --zips "<zip folder>"                              # -> eval_data/test_2011-01.csv
python src/make_monthly_tests.py --zips "<zip folder>"                            # -> eval_data/test_YYYY-MM.csv (17 months)
md5sum -c data/CHECKSUMS.md5                                                      # verify the rebuild
```

Preprocessing: quality control (−99999 and < −10 W m⁻² → missing), 10-s means over [t−10 s, t), Ineichen–Perez clear sky
in pvlib 0.16.1 with constant Linke turbidity 3.0 at the network centroid, clear-sky index clipped to [0, 2],
solar zenith < 80°. Target: $k_t$ at DH9, 60 s ahead. Note that station AP3 is recorded as −99999 in the original
archive from 28 April 2011 to the end of the record.

## Reproducing the results

Scripts take the folder of the agent runs as `--runs`; in this repository it is `agent_runs`.

```bash
python evaluate.py --run agent_runs/claude_3                    # score one run on September 2010 (+ leakage test)
python check_reproducibility.py --run agent_runs/claude_3 --repro-root repro --logs repro_logs
python src/run_analysis.py           --runs agent_runs          # main test: bootstrap CIs, DM tests, January 2011
python src/run_monthly_analysis.py   --runs agent_runs          # 18-month generalisation
python src/run_ap3_ablation.py       --runs agent_runs          # AP3 removed from September 2010
python src/run_sensor_ablation.py    --runs agent_runs --test private/test.csv   # leave-one-station-out
python src/feature_gain_shares.py    --runs agent_runs          # LightGBM gain shares of the Claude Code runs
python src/advection_diagnostics.py                             # availability of the cloud-advection forecast (Section 2.4)
python src/monthly_margins.py                                   # monthly margins over the references (Section 3.4)
python src/plot_monthly.py; python src/fig_methods.py           # Figures 5 and 7
```

The default paths in the scripts (`D:/agent_runs`, `D:/private/test.csv`, `D:/agent_runs_logs`) are those of the
authors' laptop; pass the arguments above to use the repository layout. The random seed of the day-block bootstrap is
20261123 (B = 2000).

Retraining from the delivered source (`check_reproducibility.py`, Windows laptop, CPU only) reproduced all six models:
the three Claude Code runs exactly and the three Codex runs to within floating-point noise
(|ΔRMSE| < 10⁻⁵ W m⁻²); see `transcripts/<run>/reproducibility.json`.

## Redactions in the transcripts

The transcripts are verbatim except for three substitutions made before publication: the user's e-mail address
(inserted into the context by Claude Code) → `<redacted-email>`; account and organisation identifiers
(`accountUuid`, `organizationUuid`) → `<redacted>`; the Windows user name in local paths → `<user>`.
Every line remains valid JSON.

## License

Code and documentation written by the authors: MIT License (see `LICENSE`). The code in `agent_runs/` was generated
by the coding agents during the experiment and is released under the same terms for reproducibility. The Oahu data
remain subject to NREL's terms.
