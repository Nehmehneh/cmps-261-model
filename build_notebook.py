"""Assemble notebooks/Chest_X_Ray_Project.ipynb: the project phases in order, read from the saved outputs in results/.

The notebook explains each choice in markdown and shows the saved tables and figures. With RUN_EXPERIMENTS = False
(the default) it only reads results/ and runs top to bottom without the images or data/. With RUN_EXPERIMENTS = True
each section re-runs its scripts (needs the local data; several steps take tens of minutes on a CPU). The evaluation
split is never re-scored from the notebook: Phase 8 was run once, and phase8_evaluate.py refuses a second run.

No patient image is ever displayed: figures go through figure(), which only accepts chart PNGs under results/ and
rejects the files that contain radiographs (results/annotation_examples.png, results/audit/*.png).

    python src\\build_notebook.py            (write the notebook, keeping outputs of unchanged code cells)
    python src\\build_notebook.py --execute  (write and execute it top to bottom; fails on any error)
"""
import argparse
from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

SETUP = r'''from pathlib import Path
import sys, json, subprocess, hashlib, ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
assert (ROOT / 'src').is_dir(), 'Open this notebook from the project folder or notebooks/'
sys.path.insert(0, str(ROOT / 'src'))

RUN_EXPERIMENTS = False   # True re-runs each phase's scripts (needs data/; slow). False reads results/ only.

pd.set_option('display.max_columns', 40)
pd.set_option('display.width', 220)
pd.set_option('display.precision', 4)
BLOCKED = ('annotation_examples', 'results/audit/')   # these PNGs contain patient radiographs: never displayed


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def csv(rel):
    return pd.read_csv(ROOT / rel)


def scalars(d):
    """The top-level scalar fields of a JSON record, as a one-column table."""
    return pd.Series({k: v for k, v in d.items() if not isinstance(v, (dict, list))}, name='value').to_frame()


def local_only(rel):
    """data/ is not distributed (dataset terms); show such files only when they exist locally."""
    if (ROOT / rel).exists():
        return ROOT / rel
    print(f'{rel}: local-only file (data/ is not distributed); skipped')
    return None


def figure(rel, width=950):
    """Show a saved chart. Only chart PNGs under results/; files with patient radiographs are refused."""
    assert rel.startswith('results/') and rel.endswith('.png'), rel
    assert not any(b in rel for b in BLOCKED), f'{rel} contains patient images and is never shown'
    display(Image(filename=str(ROOT / rel), width=width))


def run(*args):
    """Run one project script from the project root (only used when RUN_EXPERIMENTS is True)."""
    print('>', 'python', ' '.join(args))
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def ci(value, interval, digits=4):
    return f'{value:.{digits}f} [{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]'


def paired_table(records):
    """{name: {metric: {difference, ci, ...}}} -> one row per comparison and metric."""
    rows = []
    for name, rec in records.items():
        for metric, v in rec.items():
            if isinstance(v, dict) and 'difference' in v:
                share = v.get('prop_le_zero', v.get('share_le_zero'))
                rows.append(dict(comparison=name, metric=metric, difference=ci(v['difference'], v['ci']),
                                 share_of_resamples_le_0=share))
    return pd.DataFrame(rows)'''


def cells():
    c = []
    c.append(md('''# Chest X-ray Abnormality Classification and Localization (VinDr-CXR)

**CMPS 261 — Group 20** · Saeed Moghrabi · Neama Neama · Hussein Zein · Final submission, 20 November 2026

This notebook walks through the whole project in the order it was done, from the data audit to the single final
evaluation. Each section explains the choice that was made and why, then shows the saved outputs and figures from
`results/`. The final report (`reports/final_report/main.tex`) uses exactly these outputs.

**How to use it.**
- With `RUN_EXPERIMENTS = False` (the default) the notebook only reads `results/`. It runs top to bottom in under a
  minute, without the images.
- With `RUN_EXPERIMENTS = True`, each section first re-runs its scripts. This needs the local data (see `README.md`),
  and several steps take tens of minutes on a CPU.
- The evaluation split is **never** re-scored from here. It was opened once, in Phase 8.

**Rules followed throughout.**
- Nothing is scored on the rows it was fitted on.
- Every model choice after the progress report was made on a 20% holdout of the training split, never on tune.
- The evaluation split stayed locked until all choices were frozen.
- No patient X-ray is displayed anywhere in this notebook.'''))
    c.append(code(SETUP))

    c.append(md('''## 1. Data audit

**Data.** We use the VinBigData Kaggle release of VinDr-CXR. It has 15,000 training images, each read by three
radiologists, with 14 abnormality classes plus *No finding*. The images come from a third-party 512-pixel PNG
conversion, so we inherit its DICOM windowing.

**Checks before any modelling.** The audit scripts:
- check the annotation file;
- match every PNG to an official image ID and record pixel hashes, which exposes exact duplicates;
- record the software environment.

The data files themselves live in `data/`, which is not distributed, so those cells are skipped when the data is
absent. `reproduction_check.json` confirms that the saved progress-report models reproduce their stored predictions
on the machine used for the later phases.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/audit_annotations.py', '--csv', 'data/raw/train.csv', '--output', 'data/processed', '--seed', '7057')
    run('src/prepare_png_release.py')
    run('src/phase0_checks.py')
    run('src/reproduction_check.py')
classes = load_json('classes.json')
display(pd.DataFrame({'class_id': [int(k) for k in classes], 'name': list(classes.values())}).set_index('class_id').T)
for rel in ['data/processed/annotation_audit.json', 'data/processed/png_release_audit.json']:
    if local_only(rel):
        print(rel); display(scalars(load_json(rel)))
print('Reproduction check of the saved models on this machine:')
display(scalars(load_json('results/phase0/reproduction_check.json')))'''))

    c.append(md('''## 2. Labels and split

**Labels.** Readers often disagree, so the label is a choice:
- The **majority** label (at least 2 of 3 readers) is the main target. It is the most defensible single truth.
- The **union** label (at least 1 reader) and the **soft** label (fraction of readers) are kept for Phase 2.

**Split.** The images are split once, by image, into train / tune / evaluation (70/15/15, seed 7057), stratified on
whether any abnormality is present.
- Anonymised IDs do not identify patients, so the split cannot be checked at patient level.
- `common.load_partitions` refuses to return evaluation rows unless `results/EVAL_UNLOCKED` exists.

The table shows each class's support. Several classes have fewer than 20 tune or evaluation positives, so their
per-class results are very uncertain. The second table shows how much narrower the majority target is than the
union.'''))
    c.append(code('''sizes = load_json('results/audit/near_duplicates.json')['split_sizes']
display(pd.Series(sizes, name='images').to_frame().T)
support = csv('results/phase5/locked/ap_vs_support.csv').query("model == 'classifier_l1'")
evaluation = csv('results/final_eval/evaluation/per_class_classifiers.csv').query("model == 'classifier_l1'")
table = support[['class_name', 'train_positives', 'tune_positives']].merge(
    evaluation[['class_name', 'positives']].rename(columns={'positives': 'evaluation_positives'}), on='class_name')
display(table.set_index('class_name'))
targets = csv('results/phase2/target_statistics.csv').query("split == 'train'")
display(targets[['class_name', 'majority_positives', 'union_positives', 'majority_share_of_union',
                 'mean_soft_target']].set_index('class_name'))'''))

    c.append(md('''## 3. Near-duplicate audit

A split by image can leak information if near-identical images land in different splits.

**Hash search.** We hashed every image with a 64-bit difference hash (dHash) and searched for pairs within Hamming
distance 4. On chest X-rays the hash over-flags heavily: every frontal radiograph shares the same anatomy.

**Pixel check.** We therefore checked each flagged pair by pixel correlation on 64×64 thumbnails. The threshold
table below shows how quickly the candidates disappear as the correlation threshold rises.

**Decision.** Very few pairs are near-identical, and none of those crosses splits, so we kept the split. As a
sensitivity check, every phase also reports its metrics without the images in cross-split pairs with r ≥ 0.97. The
visual review sheets contain radiographs, so they are not shown or distributed.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/near_duplicates.py')
    run('src/near_duplicate_check.py', '--per-distance', '0')
nd = load_json('results/audit/near_duplicates.json')
display(pd.Series({k: nd[k] for k in ['images_hashed', 'candidate_pairs_checked', 'pairs_total', 'pairs_cross_split',
                                      'pairs_involving_evaluation', 'images_in_any_pair']}, name='value').to_frame())
pixel = load_json('results/audit/near_duplicate_pixel_check.json')
display(pd.DataFrame(pixel['threshold_sensitivity']).T.rename_axis('pixel correlation'))
from common import near_duplicate_exclusions
print('tune images excluded in the near-duplicate sensitivity check:', len(near_duplicate_exclusions('tune')))
print('evaluation images excluded (Phase 8):',
      load_json('results/final_eval/evaluation/summary.json')['record']['near_duplicate_images_excluded'])'''))

    c.append(md('''## 4. Classical baseline (Classifier L1)

**Model.** Images are resized to 128 px. Features are HOG (16-px cells), which captures edges and shapes such as the
heart border, plus a coarse intensity thumbnail, which captures diffuse opacity. One class-balanced logistic regression
is trained per class.

**Selection.** In the progress report, the feature set and C were chosen by macro AP on **tune**. That makes the
baseline's tune numbers optimistic, which shows up later as the largest evaluation − tune drop. Phase 3 re-checked
C on the train holdout and chose the same value.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/train_baseline.py')
display(csv('results/baseline/tuning_trials.csv'))
display(scalars(load_json('results/baseline/selection.json')))'''))

    c.append(md('''## 5. Frozen transfer model (reference)

**Model.** MobileNetV3-Small with ImageNet weights, at 224 px. The backbone is frozen and a 14-output linear head is
trained with weighted binary cross-entropy. A small backbone suits a CPU-only budget.

**Selection.** Weight decay and epoch were chosen on tune in the progress report.

**Role.** After Phase 3 this model is the **frozen reference**: the fine-tuned Classifier L2 uses the same
architecture, so comparing the two isolates what fine-tuning adds.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/train_transfer.py')
    run('src/analyze_results.py')
display(csv('results/transfer/tuning_trials.csv').tail(8))
display(scalars(load_json('results/transfer/selection.json')))'''))

    c.append(md('''## 6. Fair comparison and calibration (Phase 1)

**Fitting without leakage.** Thresholds and calibrators are fitted on **5-fold out-of-fold (OOF) predictions on
train** and applied unchanged to tune. The progress report instead fitted F1 thresholds on tune and scored them on
tune (`tune_fitted_leaky`), which flattered the baseline.

**Calibration.** Class weighting inflates the raw probabilities. We compare per-class Platt scaling (a logistic
regression on the logit) with isotonic regression:
- Platt is monotone, so AP and AUC are unchanged.
- Isotonic creates ties that lower AP.
- Both reach a similar Brier score, so Platt was kept.

**Uncertainty.** A paired bootstrap (1,000 image resamples, the same resamples for both models) gives the confidence
interval of each difference.

**Reliability diagrams** (below): raw curves fall below the diagonal (over-confident); calibrated curves sit on it.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/phase1_evaluation.py', 'oof')
    run('src/phase1_evaluation.py', 'evaluate')
cmp1 = csv('results/phase1/comparison_fixed.csv')
cols = ['model', 'calibration', 'threshold_policy', 'macro_ap', 'macro_auc', 'macro_f1', 'mean_brier', 'mean_ece',
        'brier_agreement', 'brier_disagreement']
display(cmp1[cols])
print('Paired bootstrap, transfer - baseline (tune):')
display(paired_table(load_json('results/phase1/bootstrap.json')['paired_transfer_minus_baseline']))
figure('results/phase1/figures/reliability_baseline.png')
figure('results/phase1/figures/reliability_transfer.png')'''))

    c.append(md('''## 7. Label targets (Phase 2)

**Question.** Does it matter which reader target we train on?

**Setup.** The same two models are retrained on union and soft targets with **unchanged hyperparameters** (a stated
limitation) and scored against both majority and union labels.

**What to read in the output.**
- A model is best at the target it was trained for.
- Broader targets raise AUC but not always AP.
- Soft targets help the frozen network slightly.

The locked models keep majority targets, because those match the evaluation labels.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/phase2_label_targets.py')
targets = csv('results/phase2/comparison_targets.csv')
display(targets[[c for c in ['model', 'train_target', 'eval_target', 'macro_ap', 'macro_auc', 'mean_brier',
                             'soft_brier_vs_votes'] if c in targets.columns]])
display(paired_table(load_json('results/phase2/bootstrap.json')['paired']))
figure('results/phase2/figures/ap_by_training_target.png')'''))

    c.append(md('''## 8. Ablations and limited fine-tuning (Phase 3)

**Protocol.** Every variant is trained on the 'fit' 80% of train. Its hyperparameter (C or epoch) and the ranking
between variants use macro AP on the 20% train holdout. Tune AP with a paired difference against the family reference
is reported, never used to choose.

**Variants tried.**
- Classical family: feature sets, HOG cell size, input size, PCA + logistic regression (a cheaper stand-in for
  gradient boosting, whose measured cost was outside the CPU budget), soft targets.
- Transfer family: larger frozen backbones, 320-px input, a hidden layer, soft targets.
- Fine-tuning of the last three MobileNetV3-Small blocks, with BatchNorm statistics frozen and light augmentation (no
  flip, because the heart's side matters). Early stopping is on holdout AP.

**Tie rule.** A variant replaces the reference only if its holdout gain is larger than holdout noise. The fine-tuned
network is the only clear winner and becomes **Classifier L2**. The classical soft-target variant's small holdout
edge falls under the tie rule, so Classifier L1 stays the original HOG model.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/phase3_ablations.py', 'classical')
    run('src/phase3_ablations.py', 'transfer')
    run('src/phase3_finetune.py', '--max-minutes', '90')   # about 50 minutes on a laptop CPU
    run('src/phase3_ablations.py', 'table')
ablation = csv('results/phase3/ablation_table.csv')
display(ablation[['family', 'variant', 'holdout_macro_ap', 'holdout_rank_in_family', 'tune_macro_ap', 'diff_vs_reference',
                  'diff_ci_low', 'diff_ci_high', 'params_trainable', 'train_seconds', 'ms_batch1']])
history = load_json('results/phase3/mnv3s_224_ft3_history.json')
h = pd.DataFrame(history['history'])
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(h.epoch, h.holdout_macro_ap, marker='o', color='#2a6fdb')
ax.axvline(history['best_epoch'], color='grey', ls='--', lw=1, label=f"best epoch {history['best_epoch']}")
ax.set_xlabel('epoch'); ax.set_ylabel('holdout macro AP'); ax.set_title('Fine-tuning: early stopping on the train holdout')
ax.legend(frameon=False); ax.spines[['top', 'right']].set_visible(False); plt.tight_layout(); plt.show()
print('stop reason:', history['stop_reason'], '| trainable parameters:', history['trainable_parameters'],
      '| whole run incl. final scoring (min):', round(history['wall_clock_seconds'] / 60, 1),
      '| training only (min):', round(float(ablation.query("variant == 'mnv3s_224_ft3'").train_seconds.iloc[0]) / 60, 1))'''))

    c.append(md('''## 9. Localization (Phase 4 and the Phase 5 decoder mitigation)

**Ground truth.** Readers draw boxes independently. Per image and class, we cluster their boxes greedily (IoU ≥ 0.4,
at most one box per reader per cluster) and keep clusters supported by at least 2 readers as **majority consensus
boxes**. Many boxes are tiny, and some positives have no agreed location at all.

**Localizers.**
- **Level 1 (classical):** 64×64 patches with HOG + intensity + position features, per-class logistic regression,
  giving a heatmap.
- **Level 2 (neural):** the frozen MobileNetV3-Small feature map of the 512-px image (16×16 cells) with a 1×1-conv
  head.
- Faster R-CNN was dropped: it is not feasible on a CPU budget.

**Decoders.** Heatmaps become boxes in one of two ways:
- the **component** decoder thresholds the heatmap and boxes each connected region;
- the **peak** decoder (the Phase 5 mitigation) places a class-typical box on each heatmap peak.

**Location prior.** A fixed box per class at its mean training location, scored by the classifier's probability. It
is the floor any localizer must beat.

**Selection.** C, epoch, thresholds and decoder are all chosen on the train holdout. Metric: COCO-style AP at IoU 0.4
and 0.5, averaged over classes.

**Locked choices.** Localizer L1 = Level 1 + peak decoder × L1 probability. Localizer L2 = Level 2 + component
decoder × L2 probability.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/consensus_boxes.py')
    run('src/localize_patches.py', '--jobs', '6', '--save-grids', 'data/cache/grids_level1.npz')
    run('src/localize_featuremap.py', '--save-grids', 'data/cache/grids_level2.npz')
    run('src/location_prior.py')
    run('src/phase5_decoder_mitigation.py')
boxes = load_json('results/phase4/consensus_boxes.json')
display(scalars(boxes))
stats = csv('results/phase4/consensus_box_stats.csv').query("split == 'tune'")
display(stats[['class_name', 'majority_label_images', 'majority_boxes', 'majority_positive_without_consensus_box',
               'majority_median_area_fraction', 'majority_share_below_1pct']].set_index('class_name'))
rows = []
for name, rel in [('Level 1', 'results/phase4/level1/summary.json'), ('Level 2', 'results/phase4/level2/summary.json'),
                  ('Location prior', 'results/phase4/prior/summary.json')]:
    for variant, r in load_json(rel)['results'].items():
        rows.append(dict(localizer=name, variant=variant, mAP_iou_04=ci(r['iou_0.4']['mAP'], r['iou_0.4']['mAP_ci']),
                         mAP_iou_05=ci(r['iou_0.5']['mAP'], r['iou_0.5']['mAP_ci'])))
print('Tune mAP, component decoder (Phase 4):')
display(pd.DataFrame(rows))
print('Decoder and variant selection on the train holdout:')
display(csv('results/phase3/localizer_holdout_selection.csv'))
print('Peak decoder (Phase 5 mitigation), paired tune differences:')
display(paired_table(load_json('results/phase5/mitigation/summary.json')['paired']))'''))

    c.append(md('''## 10. Failure analysis (Phase 5, locked models)

Phase 5 was rerun on the locked models, on tune, with raw probabilities. It is **descriptive, not causal**: the
groups differ in class mix and prevalence. Four lenses:
- **Support:** per-class AP against the number of training positives.
- **Lesion size:** terciles within each class, because box sizes differ by orders of magnitude between classes.
- **Reader agreement:** how many readers marked the class (0–3 of 3).
- **Image quality:** quintiles of contrast, brightness, sharpness and border fraction.

The high-error lists are summarised as counts only. Their images are not shown.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/phase5_failure_analysis.py')   # progress-report models -> results/phase5/
    run('src/phase5_failure_analysis.py',
        '--predictions', 'classifier_l1=results/locked/tune_predictions_classifier_l1.npz',
        'classifier_l2=results/locked/tune_predictions_classifier_l2.npz',
        '--localizer-predictions', 'location_prior=results/locked/tune_predictions_reference_prior_x_l2.csv',
        'localizer_l1=results/locked/tune_predictions_localizer_l1.csv',
        'localizer_l2=results/locked/tune_predictions_localizer_l2.csv',
        '--high-errors', 'results/locked/high_error_examples_locked.csv', '--output', 'results/phase5/locked')
run5 = load_json('results/phase5/locked/run.json')
display(pd.DataFrame(run5['spearman_train_positives_vs_ap']).T)
size = csv('results/phase5/locked/lesion_size.csv').query('enough_for_terciles')
display(size.groupby(['size_group', 'model']).ap_vs_all_negatives.mean().unstack().round(3))
recall = csv('results/phase5/locked/localization_recall_by_size.csv')
display(recall.groupby(['breakdown', 'group', 'localizer']).recall_at_iou_0_4.mean().unstack().round(3))
display(csv('results/phase5/locked/reader_agreement.csv')[['model', 'readers_marking', 'pairs', 'p_q50', 'brier']])
errors = csv('results/phase5/locked/high_error_examples_extended.csv')
display(pd.crosstab([errors.model, errors.kind], errors.readers_marking))
for name in ['ap_vs_support', 'lesion_size', 'reader_agreement', 'image_quality']:
    figure(f'results/phase5/locked/figures/{name}.png')'''))

    c.append(md('''## 11. Split sensitivity (Phase 6)

**Question.** Would the conclusions survive a different tune set?

**Setup.** The evaluation split stays fixed and unloaded. Train+tune is re-split with 5 seeds, the original plus 4
new tune sets. The frozen classifiers are refitted with their settings, and the Level 2 localizer re-selects its epoch
and thresholds on each split's own holdout.

**Findings.**
- The frozen network's AP and Brier advantages hold on every split; its AUC advantage does not.
- The original split was unusually good for localization.

**Limitation.** The fine-tuned model is not included, because five more fine-tunes were outside the CPU budget.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/phase6_split_sensitivity.py')   # about 30 minutes
display(csv('results/phase6/summary.csv'))
ranking = load_json('results/phase6/run.json')['ranking']
display(pd.DataFrame({m: {'winner': r['winner'], 'holds_on_every_split': r['holds_on_every_split'],
                          **{f'margin seed {k}': round(v, 4) for k, v in r['margin_per_split'].items()}}
                      for m, r in ranking.items()}).T)
figure('results/phase6/figures/split_sensitivity.png')'''))

    c.append(md('''## 12. Complexity trade-off (Phase 7)

**Protocol.** All models run on the same CPU and the same 32 tune images, decoded into memory beforehand:
- each model runs in a fresh process, so its peak RAM is its own;
- timings are the median of 20 runs, at batch 1 and batch 32;
- the laptop was on mains power, because it throttles on battery.

Absolute milliseconds vary between runs on a laptop, so the **ratios** within one run are the result.

**Verdict.** Fine-tuning keeps the frozen model's size and nearly its inference cost. Its cost is a one-off CPU
training run, which buys the largest accuracy gain in the project.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/phase7_complexity.py')   # plug the laptop in first
cx = csv('results/phase7/complexity.csv')
display(cx[['model', 'params_total', 'params_trainable', 'size_on_disk_mb', 'feature_ms_batch1', 'inference_ms_batch1',
            'inference_ms_per_image_batch32', 'peak_ram_mb', 'train_features_seconds', 'train_fit_seconds', 'main_metric',
            'main_metric_value']])
print('timings on mains power:', load_json('results/phase7/complexity.json').get('timings_on_mains_power'))'''))

    c.append(md('''## 13. Locking the final models

**What was locked.** Before the evaluation split was opened, `lock_models.py` recorded:
- the locked set (two classifiers, two localizers) and the reference rows;
- their Platt parameters and thresholds, as JSON;
- the SHA-256 hash of every model and lock file.

**Calibration sources.** Classifier L1 and the frozen reference use calibrators and thresholds from train OOF.
Classifier L2 was trained on the 80% fit part, so it uses its holdout predictions.

**Check below.** The cell re-hashes every locked file and compares it with the manifest. It also shows the decisions
document and the locked set's tune results, which are a final check, not a selection.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/lock_models.py')
display(Markdown((ROOT / 'results/phase3/selection.md').read_text(encoding='utf-8')))
manifest = load_json('results/locked/manifest.json')
files = {**manifest['model_files'], **{f'results/locked/{k}': v for k, v in manifest['lock_files'].items()}}
check = pd.DataFrame([dict(file=f, matches_manifest=hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h)
                      for f, h in files.items()])
print(f"{check.matches_manifest.sum()} of {len(check)} locked files match their SHA-256 hash")
display(check[~check.matches_manifest] if not check.matches_manifest.all() else check.head(5))
locked = load_json('results/locked/locked_tune_summary.json')
display(pd.DataFrame(locked['classifiers']).T[['macro_ap', 'macro_auc', 'macro_f1_locked_thresholds', 'mean_brier_platt',
                                               'mean_ece_platt']])
display(pd.DataFrame(locked['localizers'])[['model', 'mAP_iou_0.4', 'mAP_iou_0.5', 'predicted_boxes']])'''))

    c.append(md('''## 14. Final evaluation (Phase 8, run once)

**How it was run.**
1. A **dry run on tune** re-predicted every row from the locked files and reproduced the locked tune results.
2. Only then was `results/EVAL_UNLOCKED` created.
3. Consensus boxes for the evaluation images were built by the same rule.
4. The evaluation split was scored **once**. Nothing was re-tuned afterwards, and `phase8_evaluate.py` refuses to
   run a second time.

The cells below show the run record, the classifier and localizer results with paired differences, the per-class
results, how far tune was from evaluation, and the near-duplicate sensitivity check. With `RUN_EXPERIMENTS = True`
only the tune dry run is repeated.'''))
    c.append(code('''if RUN_EXPERIMENTS:
    run('src/phase8_evaluate.py', '--split', 'tune')   # dry run only; the evaluation run is never repeated
print((ROOT / 'results/EVAL_UNLOCKED').read_text(encoding='utf-8'))
final = load_json('results/final_eval/evaluation/summary.json')
record = final['record']
display(pd.Series({k: record[k] for k in ['split', 'started', 'finished', 'git_commit', 'images', 'ground_truth_boxes',
                                          'near_duplicate_images_excluded', 'wall_clock_seconds']}, name='value').to_frame())
print('manifest check:', record['manifest_check'])'''))
    c.append(code('''clf = pd.DataFrame(final['classifiers']).T
clf['macro_ap [95% CI]'] = [ci(r.macro_ap, r.macro_ap_ci) for r in clf.itertuples()]
display(clf[['macro_ap [95% CI]', 'macro_auc', 'macro_f1_locked_thresholds', 'mean_brier_platt', 'mean_ece_platt',
             'mean_brier_raw']])
display(paired_table(final['paired_classifiers']))
loc = pd.DataFrame(final['localizers']).set_index('model')
loc['mAP@0.4 [95% CI]'] = [ci(r['mAP_iou_0.4'], r['mAP_iou_0.4_ci']) for _, r in loc.iterrows()]
loc['mAP@0.5 [95% CI]'] = [ci(r['mAP_iou_0.5'], r['mAP_iou_0.5_ci']) for _, r in loc.iterrows()]
display(loc[['mAP@0.4 [95% CI]', 'mAP@0.5 [95% CI]', 'predicted_boxes']])'''))
    c.append(code('''per_class = csv('results/final_eval/evaluation/per_class_classifiers.csv').pivot(
    index='class_name', columns='model', values='average_precision')
per_loc = csv('results/final_eval/evaluation/per_class_localizers.csv').query('iou_threshold == 0.4').pivot(
    index='class_name', columns='variant', values='average_precision')
display(per_class.join(per_loc, rsuffix='_loc').round(3))
print('classes where L2 beats L1:', int((per_class.classifier_l2 > per_class.classifier_l1).sum()),
      '| where L2 beats the frozen reference:', int((per_class.classifier_l2 > per_class.reference_frozen_mnv3s).sum()))
rows = []
for name, c in final['classifiers'].items():
    t = locked['classifiers'][name]
    rows.append(dict(row=name, metric='macro AP', tune=t['macro_ap'], evaluation=c['macro_ap']))
    rows.append(dict(row=name, metric='macro F1', tune=t['macro_f1_locked_thresholds'], evaluation=c['macro_f1_locked_thresholds']))
tune_loc = {r['model']: r for r in locked['localizers']}
for r in final['localizers']:
    rows.append(dict(row=r['model'], metric='mAP@0.4', tune=tune_loc[r['model']]['mAP_iou_0.4'], evaluation=r['mAP_iou_0.4']))
gap = pd.DataFrame(rows)
gap['evaluation - tune'] = gap.evaluation - gap.tune
print('Evaluation vs tune:')
display(gap)
print('Near-duplicate sensitivity (without the excluded evaluation images):')
display(pd.DataFrame({'macro_ap': clf.macro_ap, 'without_near_duplicates': clf.macro_ap_without_near_duplicates}))
display(loc[['mAP_iou_0.4', 'mAP_iou_0_4_without_near_duplicates', 'mAP_iou_0.5', 'mAP_iou_0_5_without_near_duplicates']])'''))

    c.append(md('''## 15. Conclusions and limitations

**Conclusions.**
- **Fine-tuning** the last blocks of a small pretrained network gives a large, significant gain over the classical
  baseline and over the same network frozen, at almost no inference cost.
- **Frozen transfer** gives a smaller but stable gain.
- **Calibration:** Platt scaling fixes the badly calibrated raw probabilities without changing the ranking.
- **Localization** is weak. The classical localizer barely beats a fixed location prior, and the prior beats the best
  localizer on Cardiomegaly and Aortic enlargement.
- **Failures** concentrate on small lesions, rare classes and reader disagreement.

**Limitations.**
- The split is by image, not by patient.
- The images come from a third-party PNG conversion.
- Several classes are rare.
- Localization is coarse.
- Hyperparameters were not re-tuned per label target.
- Classifier L2 was trained on 80% of train, and its holdout served both early stopping and calibration.
- The split-sensitivity runs exclude the fine-tuned model.
- There was no soft-target fine-tune.
- Tune was optimistic for the baseline, whose C was chosen on tune.

The full discussion is in `reports/final_report/main.tex`.

**References.**
1. VinBigData, *Chest X-ray Abnormalities Detection*, Kaggle (2020).
2. Nguyen et al., *VinDr-CXR*, Scientific Data 9:429 (2022).
3. xhlulu, *VinBigData Chest X-ray PNG (512px)*, Kaggle.
4. Howard et al., *Searching for MobileNetV3*, ICCV (2019).
5. Dalal & Triggs, *HOG*, CVPR (2005).
6. Platt (1999).
7. Zadrozny & Elkan (2002).'''))

    c.append(md('''## Appendix: script index

Every script in `src/` with the first line of its docstring. The editable code lives there; `README.md` lists the full
command order.'''))
    c.append(code('''index = []
for path in sorted((ROOT / 'src').glob('*.py')):
    doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8'))) or ''
    index.append(dict(script=path.name, purpose=doc.strip().splitlines()[0] if doc.strip() else ''))
with pd.option_context('display.max_colwidth', 140):
    display(pd.DataFrame(index).set_index('script'))'''))
    return c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true', help='execute the notebook top to bottom after writing it')
    parser.add_argument('--timeout', type=int, default=600, help='per-cell timeout in seconds when executing')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    nb = nbf.v4.new_notebook()
    nb.cells = cells()
    nb.metadata = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                       language_info=dict(name='python', version='3.14'))
    target = root / 'notebooks/Chest_X_Ray_Project.ipynb'
    if args.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=args.timeout, kernel_name='python3',
                       resources={'metadata': {'path': str(root / 'notebooks')}}).execute()
    elif target.exists():
        # Keep the recorded outputs of code cells that did not change; changed cells stay unexecuted.
        previous = {cell.source: cell for cell in nbf.read(target, as_version=4).cells if cell.cell_type == 'code'}
        for cell in nb.cells:
            if cell.cell_type == 'code' and cell.source in previous:
                cell.outputs = previous[cell.source].get('outputs', [])
                cell.execution_count = previous[cell.source].get('execution_count')
    nbf.write(nb, target)
    images = sum('image/png' in o.get('data', {}) for cell in nb.cells if cell.cell_type == 'code' for o in cell.get('outputs', []))
    errors = [o for cell in nb.cells if cell.cell_type == 'code' for o in cell.get('outputs', []) if o.get('output_type') == 'error']
    print(f'wrote {target.relative_to(root)}: {len(nb.cells)} cells, {images} image outputs, {len(errors)} error outputs')


if __name__ == '__main__':
    main()
