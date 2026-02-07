import os
import cv2
import numpy as np
import math
from skimage.metrics import structural_similarity as ssim

# -----------------------------
# PATHS
# -----------------------------
GT_IMG_DIR = "../datasets/coco_stuff/test_img"
GT_EDGE_DIR = "../datasets/coco_stuff/test_edge"
FAKE_IMG_DIR = "../results/label2coco/test_latest/images/synthesized_image"

# -----------------------------
# METRIC FUNCTIONS
# -----------------------------
def compute_psnr(img1, img2):
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    return 20 * math.log10(255.0 / math.sqrt(mse))


def compute_ssim(img1, img2):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    return ssim(g1, g2, data_range=255)


def edge_fscore(gt_edge, fake_img):
    fake_edge = cv2.Canny(fake_img, 1, 1)

    gt = gt_edge > 0
    pred = fake_edge > 0

    tp = np.logical_and(gt, pred).sum()
    fp = np.logical_and(~gt, pred).sum()
    fn = np.logical_and(gt, ~pred).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    return 2 * precision * recall / (precision + recall + 1e-8)


# -----------------------------
# MAIN EVALUATION LOOP
# -----------------------------
psnr_scores = []
ssim_scores = []
edge_scores = []

files = [f for f in os.listdir(FAKE_IMG_DIR) if f.endswith((".png", ".jpg"))]

for name in files:
    base = os.path.splitext(name)[0]

    # GT image (jpg or png)
    gt_img_path = os.path.join(GT_IMG_DIR, base + ".jpg")
    if not os.path.exists(gt_img_path):
        gt_img_path = os.path.join(GT_IMG_DIR, base + ".png")

    # GT edge
    gt_edge_path = os.path.join(GT_EDGE_DIR, base + ".png")

    fake_img_path = os.path.join(FAKE_IMG_DIR, name)

    if not os.path.exists(gt_img_path) or not os.path.exists(gt_edge_path):
        continue

    gt_img = cv2.imread(gt_img_path)
    fake_img = cv2.imread(fake_img_path)
    gt_edge = cv2.imread(gt_edge_path, 0)

    # 🔥 RESIZE GT to fake image size
    h, w = fake_img.shape[:2]
    gt_img = cv2.resize(gt_img, (w, h), interpolation=cv2.INTER_AREA)
    gt_edge = cv2.resize(gt_edge, (w, h), interpolation=cv2.INTER_NEAREST)

    psnr_scores.append(compute_psnr(gt_img, fake_img))
    ssim_scores.append(compute_ssim(gt_img, fake_img))
    edge_scores.append(edge_fscore(gt_edge, fake_img))


# -----------------------------
# PRINT RESULTS
# -----------------------------
print("===================================")
print(f"PSNR          : {np.mean(psnr_scores):.4f}")
print(f"SSIM          : {np.mean(ssim_scores):.4f}")
print(f"Edge F-score  : {np.mean(edge_scores):.4f}")
print("===================================")
