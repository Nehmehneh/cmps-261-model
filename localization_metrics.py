"""Box IoU and detection AP with one-to-one matching.

Input boxes use image_id, class_id, x_min, y_min, x_max, y_max.
Predictions additionally require confidence. Ground truth must already have
an explicit reader-consensus policy applied. No image labels are converted
to invented bounding boxes by this evaluator.
"""
import numpy as np
import pandas as pd


def iou(box,boxes):
    boxes=np.asarray(boxes,dtype=float).reshape(-1,4)
    if len(boxes)==0:
        return np.empty(0)
    low=np.maximum(np.asarray(box[:2]),boxes[:,:2])
    high=np.minimum(np.asarray(box[2:]),boxes[:,2:])
    intersection=np.clip(high-low,0,None).prod(axis=1)
    box_area=np.clip(np.asarray(box[2:])-np.asarray(box[:2]),0,None).prod()
    areas=np.clip(boxes[:,2:]-boxes[:,:2],0,None).prod(axis=1)
    return intersection/np.maximum(box_area+areas-intersection,1e-12)


def detection_ap(predictions,truth,iou_threshold=.5,classes=range(14)):
    coords=['x_min','y_min','x_max','y_max']
    records=[]
    for c in classes:
        target=truth[truth.class_id==c]
        detected=predictions[predictions.class_id==c].sort_values('confidence',ascending=False,kind='stable')
        groups={image:part[coords].to_numpy() for image,part in target.groupby('image_id')}
        matched={image:np.zeros(len(boxes),dtype=bool) for image,boxes in groups.items()}
        tp=[]
        for _,row in detected.iterrows():
            overlaps=iou(row[coords].to_numpy(dtype=float),groups.get(row.image_id,[]))
            if not len(overlaps):
                tp.append(0);continue
            # Select highest-IoU unmatched ground truth. Duplicate detections are false positives.
            overlaps[matched[row.image_id]]=-1
            index=int(np.argmax(overlaps))
            good=overlaps[index]>=iou_threshold
            tp.append(int(good))
            if good: matched[row.image_id][index]=True
        tp=np.asarray(tp,dtype=float)
        if len(target)==0:
            ap=None
        elif len(tp)==0:
            ap=0.
        else:
            cumulative=tp.cumsum()
            recall=cumulative/len(target)
            precision=cumulative/np.arange(1,len(tp)+1)
            # COCO-style 101-point interpolated AP at one fixed IoU.
            ap=float(np.mean([precision[recall>=r].max() if (recall>=r).any() else 0 for r in np.linspace(0,1,101)]))
        records.append(dict(class_id=c,ground_truth_boxes=len(target),predicted_boxes=len(detected),
                            average_precision=ap,iou_threshold=iou_threshold))
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Fast path with identical results: match once, then compute AP from TP flags.
# Matching only happens within an image, so a prediction's TP/FP status does not
# depend on other images. Bootstrap resamples of images can therefore reuse the
# flags and simply weight each image by its multiplicity.

def match_detections(predictions, truth, iou_threshold=.5, classes=range(14)):
    """Per class: dict(tp, image_id, confidence) in detection_ap's ranking order, plus gt boxes per image."""
    coords = ['x_min', 'y_min', 'x_max', 'y_max']
    out = {}
    for c in classes:
        target = truth[truth.class_id == c]
        detected = predictions[predictions.class_id == c].sort_values('confidence', ascending=False, kind='stable')
        gt_boxes = {image: part[coords].to_numpy(dtype=float) for image, part in target.groupby('image_id')}
        images = detected.image_id.to_numpy()
        boxes = detected[coords].to_numpy(dtype=float)
        tp = np.zeros(len(detected))
        for image in pd.unique(images):
            rows = np.flatnonzero(images == image)
            gt = gt_boxes.get(image)
            if gt is None:
                continue
            matched = np.zeros(len(gt), dtype=bool)
            for r in rows:   # rows are already in descending confidence order
                overlaps = iou(boxes[r], gt)
                overlaps[matched] = -1
                index = int(np.argmax(overlaps))
                if overlaps[index] >= iou_threshold:
                    tp[r] = 1
                    matched[index] = True
        out[c] = dict(tp=tp, image_id=images, confidence=detected.confidence.to_numpy(dtype=float),
                      gt_per_image={k: len(v) for k, v in gt_boxes.items()})
    return out


_RECALL_POINTS = np.linspace(0, 1, 101)


def ap_from_flags(tp, prediction_weight=None, total_gt=None):
    """COCO-style 101-point AP from ranked TP flags; weights = image multiplicities (bootstrap)."""
    if not total_gt:
        return None
    if len(tp) == 0:
        return 0.
    w = np.ones(len(tp)) if prediction_weight is None else prediction_weight
    keep = w > 0
    tp, w = tp[keep], w[keep]
    if len(tp) == 0:
        return 0.
    cumulative_tp = np.cumsum(w * tp)
    precision = cumulative_tp / np.cumsum(w)
    recall = cumulative_tp / total_gt
    envelope = np.maximum.accumulate(precision[::-1])[::-1]   # max precision at recall >= r
    index = np.searchsorted(recall, _RECALL_POINTS, side='left')
    values = np.where(index < len(recall), envelope[np.minimum(index, len(recall) - 1)], 0.)
    return float(values.mean())


def fast_detection_ap(predictions, truth, iou_threshold=.5, classes=range(14), matches=None):
    """Same table as detection_ap (verified equal), computed from match_detections."""
    matches = matches or match_detections(predictions, truth, iou_threshold, classes)
    records = []
    for c in classes:
        m = matches[c]
        total = sum(m['gt_per_image'].values())
        records.append(dict(class_id=c, ground_truth_boxes=total, predicted_boxes=len(m['tp']),
                            average_precision=ap_from_flags(m['tp'], total_gt=total), iou_threshold=iou_threshold))
    return pd.DataFrame(records)


def bootstrap_detection_ap(matches, image_ids, n_boot=1000, seed=7057, classes=range(14)):
    """Per-resample per-class AP (n_boot x classes, NaN where a resample has no GT boxes for the class).

    image_ids is the full evaluated image list (images without boxes or predictions still count).
    """
    image_ids = np.asarray(image_ids)
    position = {image: k for k, image in enumerate(image_ids)}
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(image_ids), len(image_ids)), minlength=len(image_ids))
                       for _ in range(n_boot)])
    classes = list(classes)
    out = np.full((n_boot, len(classes)), np.nan)
    for j, c in enumerate(classes):
        m = matches[c]
        pred_pos = np.array([position[i] for i in m['image_id']], dtype=int)
        gt_pos = np.array([position[i] for i in m['gt_per_image']], dtype=int)
        gt_n = np.array(list(m['gt_per_image'].values()), dtype=float)
        for b in range(n_boot):
            total = float((counts[b, gt_pos] * gt_n).sum()) if len(gt_pos) else 0.
            if total > 0:
                out[b, j] = ap_from_flags(m['tp'], counts[b, pred_pos].astype(float), total)
    return out
