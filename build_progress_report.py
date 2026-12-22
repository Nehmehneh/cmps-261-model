"""Generate the two-page progress report from the recorded experiment results.

If the raw audit files are not present, the report uses the dated summary saved
in results/progress_snapshot.json. That snapshot reflects the 5 November audit;
it is not a fresh data check.
"""

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DARK = colors.HexColor("#202935")
MUTED = colors.HexColor("#53606b")
LINE = colors.HexColor("#cbd1d5")
HEADER_BG = colors.HexColor("#edf0f2")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_report(root):
    comparison = load_json(root / "results/comparison.json")
    baseline = next(row for row in comparison if row["model"] == "baseline")
    transfer = next(row for row in comparison if row["model"] == "transfer")
    base_selection = baseline["selection"]
    transfer_selection = transfer["selection"]

    snapshot = load_json(root / "results/progress_snapshot.json")
    audit_path = root / "data/processed/annotation_audit.json"
    png_path = root / "data/processed/png_release_audit.json"
    audit = load_json(audit_path) if audit_path.exists() else snapshot["annotation_audit"]
    png = load_json(png_path) if png_path.exists() else snapshot["png_release_audit"]
    splits = png["final_split_sizes"]

    out = root / "reports/Group_20_Progress_Report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=(210 * mm, 297 * mm),
        leftMargin=21 * mm,
        rightMargin=21 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Chest X-ray Abnormality Detection — Group 20 Progress Report",
        author="CMPS 261 Group 20",
    )

    title = ParagraphStyle(
        "ReportTitle", fontName="Helvetica-Bold", fontSize=16,
        leading=20, textColor=DARK, spaceAfter=4,
    )
    subtitle = ParagraphStyle(
        "ReportMeta", fontName="Helvetica", fontSize=9, leading=12,
        textColor=MUTED, spaceAfter=9,
    )
    section = ParagraphStyle(
        "ReportSection", fontName="Helvetica-Bold", fontSize=10.7,
        leading=14, textColor=DARK, spaceBefore=10, spaceAfter=5,
    )
    body = ParagraphStyle(
        "ReportBody", fontName="Helvetica", fontSize=9.4,
        leading=13.9, textColor=DARK, spaceAfter=8,
    )
    small = ParagraphStyle(
        "ReportSmall", fontName="Helvetica", fontSize=8.15,
        leading=11, textColor=DARK, spaceAfter=4,
    )

    flow = []

    def heading(text):
        flow.append(Paragraph(text, section))

    def paragraph(text):
        flow.append(Paragraph(text, body))

    def header(canvas, document):
        canvas.saveState()
        width, _ = document.pagesize
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.45)
        canvas.line(21 * mm, 14.3 * mm, width - 21 * mm, 14.3 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(21 * mm, 10.4 * mm, "CMPS 261  /  Group 20  /  5 November 2026")
        canvas.drawRightString(width - 21 * mm, 10.4 * mm, str(document.page))
        canvas.restoreState()

    flow.append(Paragraph("Chest X-ray Abnormality Detection", title))
    flow.append(Paragraph(
        "Progress report  |  CMPS 261, Group 20  |  5 November 2026<br/>"
        "Saeed Moghrabi, Neama Neama, Hussein Zein", subtitle,
    ))
    flow.append(HRFlowable(width="100%", thickness=0.6, color=LINE))

    heading("1. Project question")
    paragraph(
        "Our project asks how well a chest X-ray model can recognize and eventually locate "
        "abnormalities, and whether a more complex model is worth the extra computation. "
        "We are also looking at the effect of radiologist disagreement on training labels "
        "and prediction confidence. For this checkpoint, we worked with the VinBigData "
        "Kaggle release of VinDr-CXR: 14 abnormality classes plus <i>No finding</i>. "
        "It has a narrower label set than the full PhysioNet dataset. "
        "The results reported here cover classification only; localization is next [1, 2]."
    )

    heading("2. Data preparation and split")
    paragraph(
        f"The official training CSV contains {audit['rows']:,} annotation rows across "
        f"{audit['images']:,} images. Each image has three distinct readers. "
        "Our audit found no exact duplicate annotation rows, invalid abnormality boxes, "
        "or conflicting normal/abnormal labels from the same reader. "
        "We count an abnormality as present when at least two readers marked it. "
        "We kept union labels and vote fractions for later comparisons. "
        f"In total, {audit['images_with_label_disagreement']:,} images "
        f"({audit['images_with_label_disagreement']/audit['images']:.1%}) "
        "have at least one class on which the readers disagree."
    )
    paragraph(
        "We matched all 15,000 training IDs to a community-provided 512-pixel PNG "
        "conversion [3]. This avoids downloading the much larger DICOM archive, but "
        "the conversion's original intensity processing is outside our pipeline. "
        "Our input images are converted to grayscale and resized to 256 x 256. "
        f"Using seed 7057, we split them into {splits['train']:,} training, "
        f"{splits['tune']:,} tuning, and {splits['evaluation']:,} reserved "
        "evaluation images, keeping all annotations for each image together. "
        "Exact pixel duplicates were checked. We still need to check for near "
        "duplicates, and anonymized image IDs do not let us verify patient independence. "
        "The competition test images are not used in these experiments."
    )

    heading("3. Models and evaluation")
    paragraph(
        "The classical baseline uses intensity/contrast features, either alone or with "
        "histograms of oriented gradients (HOG). We standardized features on training "
        "data and fit a class-weighted logistic classifier for each abnormality. "
        "We compared five regularization strengths from 0.001 to 10. "
        f"The selected configuration is <b>HOG + intensity, C = {base_selection['C']:g}</b> "
        f"({base_selection['feature_count']:,} features)."
    )
    paragraph(
        "For the second model, we froze an ImageNet-pretrained MobileNetV3 Small encoder "
        "and trained a 14-output classification head with weighted binary cross-entropy [4]. "
        "The input is resized to 224 x 224, copied into three channels, and ImageNet-normalized. "
        "We compared two weight-decay settings over 40 epochs; "
        f"the selected checkpoint is epoch {transfer_selection['epoch']} "
        f"with weight decay {transfer_selection['weight_decay']:g}. "
        "The backbone has not been fine-tuned on this dataset."
    )
    paragraph(
        "We use macro average precision (AP) as our main ranking metric because the "
        "classes are imbalanced. We also report macro ROC AUC and mean Brier score. "
        "F1 thresholds for the classical model were selected on the tuning split. "
        "The reserved evaluation split has not been used to choose models or thresholds."
    )

    flow.append(PageBreak())
    heading("4. Results so far — tuning split")

    table_data = [
        ["Model", "Macro AP", "Macro ROC AUC", "Mean Brier"],
        ["HOG + intensity baseline", f"{baseline['macro_average_precision']:.4f}",
         f"{baseline['macro_roc_auc']:.4f}", f"{baseline['mean_brier']:.4f}"],
        ["Frozen MobileNetV3 + head", f"{transfer['macro_average_precision']:.4f}",
         f"{transfer['macro_roc_auc']:.4f}", f"{transfer['mean_brier']:.4f}"],
    ]
    table = Table(table_data, colWidths=[62 * mm, 28 * mm, 43 * mm, 35 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, LINE),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    flow.append(table)
    flow.append(Spacer(1, 10))

    delta = transfer["macro_average_precision"] - baseline["macro_average_precision"]
    paragraph(
        f"The transfer model's macro AP is higher by {delta:.4f}, and its ROC AUC "
        "and mean Brier score are also better. That is encouraging, but the AP "
        "difference is modest. We have not run a significance test, and all these "
        "numbers come from the tuning data used for model selection. We cannot yet "
        "treat them as final estimates."
    )

    heading("5. What the first experiments tell us")
    paragraph(
        f"The MobileNetV3 encoder has {transfer_selection['frozen_encoder_parameters']:,} "
        f"frozen parameters; only {transfer_selection['trainable_parameters']:,} "
        "head parameters were trained. Feature extraction took "
        f"{transfer_selection['feature_extraction_seconds']/60:.1f} minutes on CPU. "
        f"The chosen classical classifier took {base_selection['fit_seconds']:.1f} "
        "seconds to fit after its own features had been extracted. These timings "
        "do not measure the same pipeline stages, so we still need comparable "
        "end-to-end timing and memory measurements."
    )
    paragraph(
        "The rare abnormalities remain difficult. Both models also have higher mean "
        "Brier scores than the training-prevalence reference "
        f"({transfer['training_prevalence_brier_reference']:.4f}), "
        "which suggests calibration is worth investigating. For the transfer model, "
        f"Brier score is {transfer['agreement_brier']:.4f} on images where "
        f"readers agree and {transfer['disagreement_brier']:.4f} on images "
        "with class disagreement. We should not interpret this difference as "
        "causal, since the two groups may contain different kinds of cases. "
        "We saved high-error examples for visual review."
    )

    heading("6. Next steps and limitations")
    paragraph(
        "By 10 November we plan to implement and assess localization, beginning with "
        "a classical patch approach and a compact neural or explicitly evaluated "
        "heatmap approach. We will also compare majority, union, and soft labels "
        "and define how reader boxes are combined. The localization evaluator is "
        "written, but we do not yet have a trained localizer or detection scores."
    )
    paragraph(
        "By 13 November we will run feature and image-resolution ablations, limited "
        "backbone fine-tuning, calibration checks, and matched compute measurements. "
        "By 16 November we plan to inspect errors by class, lesion size, disagreement, "
        "and image quality, then test a targeted fix. We aim to repeat the main "
        "comparison with more seeds and evaluate the locked models on the untouched "
        "split by 18 November. The final report, notebook, and presentation are due "
        "20 November."
    )
    paragraph(
        "Our main limitations are class imbalance, possible loss of small lesions "
        "at reduced resolution, reader-dependent targets, possible near duplicates, "
        "unverified patient-level separation, and transfer from natural-image "
        "pretraining. Available hardware is limited to 8 GB of RAM and a 2 GB GPU; "
        "the runs reported here used the CPU."
    )

    heading("References")
    refs = [
        "[1] VinBigData, <i>Chest X-ray Abnormalities Detection</i>, Kaggle competition.",
        "[2] Nguyen et al., <i>VinDr-CXR</i>, Scientific Data 9, 429 (2022). DOI: 10.1038/s41597-022-01498-w.",
        "[3] xhlulu, <i>VinBigData Chest X-ray PNG (512px original ratio)</i>, Kaggle, v1.",
        "[4] Howard et al., <i>Searching for MobileNetV3</i>, ICCV (2019); Torchvision ImageNet weights.",
    ]
    for entry in refs:
        flow.append(Paragraph(entry, small))

    doc.build(flow, onFirstPage=header, onLaterPages=header)
    print(out)


def main():
    make_report(Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    main()
