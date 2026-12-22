# Chest X-ray Abnormality Classification and Localization (VinDr-CXR)

**CMPS 261 · Group 20**: Saeed Moghrabi · Neama Neama · Hussein Zein  
**Final submission:** 20 November 2026

**Repository:** https://github.com/HusseinZein1/cmps261-vindr-cxr  
**Model release:** https://github.com/HusseinZein1/cmps261-vindr-cxr/releases/tag/v1.0-locked (`locked_models_v1.zip`: the locked model files and their parameters)

We classify 14 chest X-ray abnormalities (multi-label) and localize them with boxes on the VinBigData release of
VinDr-CXR. We compare a classical model with a small pretrained CNN. The focus is methodology: a leakage-free
selection protocol, calibration, label-target choice, failure analysis, split sensitivity and the complexity trade-off.
The evaluation split stayed locked until every choice was frozen, and was then scored **once**.

- **Final report:** `reports/final_report/main.tex`. Every number in it is generated from `results/`.
- **Walkthrough notebook:** `notebooks/Chest_X_Ray_Project.ipynb`, which follows the phases in order and reads the
  saved outputs.

## Final results (evaluation split, 2,250 images, scored once)

95% bootstrap confidence intervals use 1,000 image resamples. F1 uses the locked thresholds; Brier and ECE are after
Platt scaling. Source: `results/final_eval/evaluation/summary.json`; full discussion in
`results/final_eval/NOTES.md`.

| Classifier | Macro AP [95% CI] | Macro AUC | Macro F1 | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| **L2:** MobileNetV3-Small, last 3 blocks fine-tuned | **0.3521** [0.3338, 0.3939] | **0.9142** | **0.3507** | **0.0247** | **0.0075** |
| L1: HOG + intensity, logistic regression | 0.2518 [0.2386, 0.2907] | 0.8425 | 0.2899 | 0.0278 | 0.0094 |
| _Reference: the same MobileNetV3-Small, frozen_ | 0.2836 [0.2672, 0.3187] | 0.8682 | 0.2924 | 0.0271 | 0.0097 |

Paired macro-AP differences on the same images:

| Comparison | Difference [95% CI] |
| --- | --- |
| L2 − L1 | **+0.1003** [0.0663, 0.1331] |
| L2 − frozen reference (what fine-tuning adds) | **+0.0685** [0.0454, 0.0977] |
| Frozen reference − L1 | +0.0318 [0.0012, 0.0568] |

| Localizer (majority consensus boxes) | mAP@0.4 [95% CI] | mAP@0.5 |
| --- | --- | ---: |
| **L2:** frozen MobileNetV3 feature map, component decoder × L2 probability | **0.0529** [0.0455, 0.0782] | **0.0314** |
| L1: HOG patch classifier, peak decoder × L1 probability | 0.0238 [0.0157, 0.0559] | 0.0081 |
| _Reference: location prior × L2 probability_ | 0.0209 [0.0172, 0.0266] | 0.0078 |
| _Reference: location prior × L1 probability_ | 0.0204 [0.0165, 0.0263] | 0.0076 |

**In short:**
- **Fine-tuning** gives a large, significant gain at almost no extra inference cost.
- **Frozen transfer** gives a smaller but stable gain.
- **Calibration:** Platt scaling fixes the badly calibrated raw probabilities.
- **Localization is weak.** The classical localizer barely beats a fixed location prior, and the prior still beats L2
  on Cardiomegaly and Aortic enlargement.
- **Tune was mildly optimistic** (most for the baseline), but no ranking changed on evaluation.

## Folder guide

| Path | Contents |
| --- | --- |
| `src/` | All scripts: data preparation, models, the phase analyses, locking, final evaluation, report tables, notebook builder |
| `results/` | Saved outputs: one folder per phase (`phase0`–`phase7`), plus `audit/`, `locked/`, `final_eval/`, and the progress-report models in `baseline/` and `transfer/`. Each phase folder has a `NOTES.md`. |
| `results/locked/` | The locked models' parameters (Platt scaling, thresholds, decoder settings), `manifest.json` with SHA-256 hashes, and their tune predictions |
| `results/final_eval/` | The single evaluation run: summary, per-class results, predictions, run record and notes |
| `notebooks/` | `Chest_X_Ray_Project.ipynb`, built by `src/build_notebook.py` |
| `reports/final_report/` | `main.tex`; generated `tables/`; `figures/` (charts copied from `results/`) |
| `reports/Group_20_Progress_Report.pdf` | Progress report (6 November 2026) |
| `EXPERIMENT_PLAN.md` | The original plan from the progress-report stage |
| `data/` | Local only, never committed: annotations, images, partitions, consensus boxes and feature caches |

Key decision documents:
- `results/phase3/selection.md`: which models were locked, and why.
- `results/audit/NOTES.md`: the near-duplicate audit.
- `results/final_eval/NOTES.md`: how the single evaluation was run.

## How to reproduce

**Environment.** Python 3.14 with CPU-only PyTorch on Windows 11 (12 logical CPUs, 15.6 GB RAM). Install the pinned
packages with `pip install -r requirements.txt`. `results/environment.json` records the machine. The progress-report
models were trained on a different machine; `src/reproduction_check.py` confirms that they reproduce their stored
predictions here.

**Data.** Accept the Kaggle competition terms, then obtain:
- `data\raw\train.csv`: the competition annotations.
- `data\png512\`: the 512-px PNG conversion (xhlulu, version 1), with the 15,000 training PNGs and `_meta.csv` in one
  flat folder.

`python src\download_data.py` fetches both through `kagglehub` (needs Kaggle credentials stored locally, never
committed) and arranges the PNG release into this flat layout. If you download manually instead, put the files in
that layout and run `python src\download_data.py --check` to verify it (15,000 PNGs plus `_meta.csv`).

**Command order.** Run every command from the project root (Windows CMD). Each script records its own run time and
writes JSON/CSV under `results\`. The longest steps take tens of minutes on a laptop CPU; fine-tuning takes about 50
minutes.

```bat
REM --- Data preparation and progress-report models ---
python src\audit_annotations.py --csv data/raw/train.csv --output data/processed --seed 7057
python src\prepare_png_release.py
python src\train_baseline.py
python src\train_transfer.py
python src\analyze_results.py

REM --- Phase 0: checks and near-duplicate audit ---
python src\phase0_checks.py
python src\reproduction_check.py
python src\near_duplicates.py
python src\near_duplicate_check.py --per-distance 0

REM --- Phase 1: fair thresholds, calibration, bootstrap CIs (oof before evaluate) ---
python src\phase1_evaluation.py oof
python src\phase1_evaluation.py evaluate

REM --- Phase 2: majority / union / soft training targets ---
python src\phase2_label_targets.py

REM --- Phase 4: consensus boxes, localizers, location prior ---
python src\consensus_boxes.py
python src\localize_patches.py --jobs 6 --save-grids data/cache/grids_level1.npz
python src\localize_featuremap.py --save-grids data/cache/grids_level2.npz
python src\location_prior.py

REM --- Phase 5: failure analysis and the peak-decoder mitigation (tune only) ---
python src\phase5_failure_analysis.py
python src\phase5_decoder_mitigation.py

REM --- Phase 6: split sensitivity (evaluation split fixed and never loaded; ~30 min) ---
python src\phase6_split_sensitivity.py

REM --- Phase 3: ablations and limited fine-tuning (selection on the 20% train holdout) ---
python src\phase3_ablations.py classical
python src\phase3_ablations.py transfer
python src\phase3_finetune.py --max-minutes 90
python src\phase3_ablations.py table

REM --- Lock the final models (SHA-256 manifest), rerun Phase 5 on them, Phase 7 timings (on mains power) ---
python src\lock_models.py
python src\phase5_failure_analysis.py --predictions classifier_l1=results/locked/tune_predictions_classifier_l1.npz classifier_l2=results/locked/tune_predictions_classifier_l2.npz --localizer-predictions location_prior=results/locked/tune_predictions_reference_prior_x_l2.csv localizer_l1=results/locked/tune_predictions_localizer_l1.csv localizer_l2=results/locked/tune_predictions_localizer_l2.csv --high-errors results/locked/high_error_examples_locked.csv --output results/phase5/locked
python src\phase7_complexity.py

REM --- Phase 8: final evaluation (dry run on tune first; the evaluation run is done once) ---
python src\phase8_evaluate.py --split tune
REM   create results\EVAL_UNLOCKED (only after every choice is frozen), then:
python src\consensus_boxes.py --include-evaluation --boxes-output data/processed/boxes_with_evaluation --output results/final_eval/consensus
python src\phase8_evaluate.py --split evaluation

REM --- Report tables/macros and the notebook ---
python src\export_tables.py
python src\build_notebook.py --execute
```

**Phase order.** The phases are numbered by topic. Phase 3 ran after Phases 4–7, because it needed their analyses
first. The order above is the order in which the scripts were actually run.

**Do not re-run the evaluation.** This repository already contains the single evaluation run, and
`phase8_evaluate.py --split evaluation` refuses to run a second time. Re-running or tuning anything on the evaluation
split would invalidate it as a held-out estimate.

**Rebuilding the outputs.**
- **Report:** compile `reports/final_report/main.tex` with pdfLaTeX (e.g. on Overleaf; upload the folder with
  `tables/` and `figures/`). LaTeX is not installed on the project machine.
- **Notebook:** with `RUN_EXPERIMENTS = False` it reads `results/` only and needs no data.

**Using the released models.** Unzip `locked_models_v1.zip` into the project root. It restores the five model files
at their original paths and the `results/locked/*.json` parameter files. Each file's SHA-256 hash is in
`results/locked/manifest.json`. The scripts that use them are `src/lock_models.py` and `src/phase8_evaluate.py`; for
single images there is `src/predict_transfer.py` (frozen model).

## Data terms

- **Terms.** The images and annotations belong to the VinBigData Chest X-ray Abnormalities Detection competition and
  the VinDr-CXR dataset, and are subject to the Kaggle competition rules and the dataset's own license. The PNG
  conversion is a third-party Kaggle dataset under its own terms.
- **What is not committed.** This repository contains no images, annotation files, feature caches or credentials.
  `data/` is git-ignored, and so are the two files in `results/` that contain radiographs: the annotation-example
  sheet and the near-duplicate review sheets.
- **Model weights.** The released weights were trained on this data. They are shared for research and educational
  use only. Check the dataset terms before any other use. They are not a medical device and must not be used for
  diagnosis.

## Limitations

- **Split by image, not patient.** Anonymised IDs do not identify patients. The near-duplicate audit found no
  cross-split copies (pixel correlation ≥ 0.98), but same-patient follow-up scans cannot be ruled out. Every phase
  reports a sensitivity check without the 11 tune and 10 evaluation images in cross-split pairs with r ≥ 0.97.
- **Third-party PNG conversion.** DICOM windowing and resizing are inherited from it.
- **Rare classes.** Several classes have fewer than 20 tune or evaluation positives, so their per-class results are
  very uncertain.
- **Coarse localization.** The localizers work on a 16×16 grid or with 64-px patches, too coarse for small nodules
  and calcifications. Consensus boxes miss positives where the readers disagreed on the location. No detector (e.g.
  Faster R-CNN) was trained on the CPU budget.
- **No per-target re-tuning.** Hyperparameters were not re-tuned for the union and soft targets.
- **Classifier L2's training data and holdout.** It was trained on 80% of train, while L1 used 100%; this works
  against L2, so the comparison is conservative. Its 20% holdout was used both for early stopping and to fit its
  calibrators and thresholds, though never for gradient updates.
- **Split sensitivity** (Phase 6) covers only the frozen models, not the fine-tuned one.
- **No soft-target fine-tune** was run.
- **Tune was mildly optimistic,** most of all for the baseline, whose C was chosen on tune in the progress report.
