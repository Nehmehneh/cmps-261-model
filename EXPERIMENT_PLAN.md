# Experiment plan — Chest X-ray Abnormality Detection

**CMPS 261 | Group 20**  
Saeed Moghrabi, Neama Neama, Hussein Zein  
**Updated:** 5 November 2026

## Aim and current progress

We want to compare a straightforward image-classification baseline with a pretrained convolutional model, then extend the work to locating abnormalities. We are also interested in two practical questions: how much radiologists' annotations differ, and whether any improvement from the more complex model is worth the additional compute.

We have finished the annotation audit and initial classification runs. The measured results are in `results/` and summarized in the progress report. Localization and the final evaluation are **not finished**.

## Dataset

We are using the VinBigData Kaggle competition release of VinDr-CXR: 15,000 annotated training images and 3,000 competition test images. Its 14 abnormality categories plus *No finding* should not be confused with the broader label set of the full PhysioNet dataset.

All 15,000 training image IDs were matched to the 512-pixel converted PNG release. The conversion is convenient for our hardware, but we need to be clear that the original DICOM intensity processing was handled by the dataset converter. We keep annotation files, original image IDs, and any data-preparation logs locally, outside the shared archive.

## Targets and data split

Our main target for each abnormality is **majority vote**: at least two distinct radiologists marked that class. We also retain union labels and vote fractions to see how much that choice affects the results. We will check class counts, missing or invalid boxes, and disagreements before constructing consensus boxes for localization.

We use one fixed 70/15/15 image-level split: **10,500 train / 2,250 tune / 2,250 evaluation**. Every annotation belonging to an image stays in the same split. Feature scaling, model fitting, and hyperparameter selection must use only the appropriate training/tuning data; the final evaluation portion stays untouched until the model choices are fixed.

Exact pixel duplicates have already been checked. Near duplicates still need review, and the anonymized IDs are not sufficient to guarantee that images from the same patient are separated. We will state that limitation instead of claiming a patient-level split.

## Models to compare

**Classical baseline — completed for classification.** We compare intensity/contrast summaries alone against those features combined with HOG. We standardize features on the training set and fit one class-weighted logistic-regression classifier per abnormality. Regularization strengths `C = 0.001, 0.01, 0.1, 1, 10` are compared on the tuning split. The selected model uses HOG plus intensity features with `C = 0.001`.

**Transfer model — initial classification run completed.** We use ImageNet-pretrained MobileNetV3 Small as a frozen feature extractor and train a 14-output head with weighted binary cross-entropy. The head experiments compare weight decay `0.001` and `0.1` over 40 epochs. The selected checkpoint is at epoch 25 with weight decay `0.1`. Fine-tuning the backbone is a separate planned experiment; it has not been performed yet.

**Localization — planned.** Start with a classical patch-based method and compare it with a neural localizer: a box-producing head on the frozen MobileNetV3 Small feature maps. A full detector such as Faster R-CNN was dropped (12 Nov) because the project machine has no CUDA GPU. Heatmaps should not be treated as measured bounding-box detections without explicit box generation and evaluation. Any consensus-box rule must be documented.

## How we will evaluate

| Area | Measures and checks |
| --- | --- |
| Classification | Macro and per-class average precision, ROC AUC when defined, prevalence and positive support |
| Thresholded predictions | Precision, recall, F1; select any thresholds only on tuning data |
| Localization | Per-class AP and mAP at stated IoU thresholds; one-to-one matching; sensitivity at fixed false positives per image if practical |
| Confidence | Brier score and reliability plots, including a descriptive comparison by reader agreement |
| Complexity | Feature-extraction and training time, inference latency, parameter count, model size and memory where measurable |

A simple prevalence predictor provides a reference for probability calibration. Metrics for classes with too few positive cases should be marked as undefined rather than filled with invented values. All final comparisons will use the reserved evaluation split after model selection.

## Work remaining

| When | Task |
| --- | --- |
| **5–6 Nov** | Finish annotation and PNG audits, train initial models, submit the two-page progress report — **completed** |
| **7–10 Nov** | Implement localization and test how annotation-aggregation choices affect the targets |
| **11–13 Nov** | Compare feature sets and resolutions, try limited backbone fine-tuning, measure calibration and compute |
| **14–16 Nov** | Review failures by class, lesion size, reader disagreement and image quality; test one targeted improvement |
| **17–18 Nov** | Repeat key runs with more seeds, finalize model choices, evaluate the held-out split |
| **19–20 Nov** | Clean up the notebook and repository documentation; prepare final report, model and presentation |

## Main risks

Our local machine has 8 GB of RAM and a 2 GB GPU, so memory and training time may limit the localization model. Rare classes have very few positive examples. Smaller images may hide small lesions, and the PNG conversion may affect visual details. Reader disagreement makes the target definition less clear-cut. Finally, we cannot yet verify patient independence or rule out near duplicates across the splits.

If a planned experiment proves impractical, we will explain what changed and why, rather than presenting it as completed work.

## Dataset references

- [VinBigData Chest X-ray Abnormalities Detection (Kaggle)](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data)
- [VinDr-CXR on PhysioNet](https://physionet.org/content/vindr-cxr/1.0.0/)
- [Converted 512-pixel PNG release](https://www.kaggle.com/datasets/xhlulu/vinbigdata-chest-xray-png-512px-original-ratio)
