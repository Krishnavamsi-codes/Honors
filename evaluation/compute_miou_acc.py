import os
import numpy as np
from PIL import Image

GT_LABEL_DIR = "../datasets/coco_stuff/test_label"
PRED_LABEL_DIR = "../evaluation/pred_labels"

NUM_CLASSES = 182
IGNORE_LABEL = 255  # COCO-Stuff ignore

def pixel_accuracy(pred, gt):
    mask = gt != IGNORE_LABEL
    return (pred[mask] == gt[mask]).sum() / mask.sum()

def mean_iou(pred, gt, num_classes):
    ious = []
    for cls in range(num_classes):
        pred_c = pred == cls
        gt_c = gt == cls

        intersection = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()

        if union == 0:
            continue
        ious.append(intersection / union)

    return np.mean(ious)

accs = []
mious = []

for file in os.listdir(PRED_LABEL_DIR):
    if not file.endswith(".npy"):
        continue

    base = file.replace(".npy", "")
    gt_path = os.path.join(GT_LABEL_DIR, base + ".png")

    if not os.path.exists(gt_path):
        continue

    # load prediction and GT
    pred = np.load(os.path.join(PRED_LABEL_DIR, file))
    gt = np.array(Image.open(gt_path))

    # 🔥 resize GT to prediction size
    h, w = pred.shape
    gt = np.array(
        Image.fromarray(gt).resize((w, h), resample=Image.NEAREST)
    )

    accs.append(pixel_accuracy(pred, gt))
    mious.append(mean_iou(pred, gt, NUM_CLASSES))

print("===================================")
print(f"Pixel Accuracy : {np.mean(accs) * 100:.2f}")
print(f"mIoU           : {np.mean(mious) * 100:.2f}")
print("===================================")
