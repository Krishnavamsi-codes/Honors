import os
import torch
import numpy as np
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"


processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)
model.to(DEVICE)
model.eval()

IMG_DIR = "../results/label2coco/test_latest/images/synthesized_image"
OUT_DIR = "../evaluation/pred_labels"
os.makedirs(OUT_DIR, exist_ok=True)

with torch.no_grad():
    for name in os.listdir(IMG_DIR):
        if not name.endswith((".png", ".jpg")):
            continue

        img = Image.open(os.path.join(IMG_DIR, name)).convert("RGB")
        inputs = processor(images=img, return_tensors="pt").to(DEVICE)

        outputs = model(**inputs)
        logits = outputs.logits  # (1, 182, H, W)

        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        np.save(os.path.join(OUT_DIR, name.replace(".png", ".npy")), pred)

print("Segmentation inference complete.")
