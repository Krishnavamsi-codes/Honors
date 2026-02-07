import os
import cv2

def generate_edges(img_dir, edge_dir):
    os.makedirs(edge_dir, exist_ok=True)

    for fname in os.listdir(img_dir):
        if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue

        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"Skipping unreadable image: {fname}")
            continue

        # Canny edge detection
        edges = cv2.Canny(img, threshold1=100, threshold2=200)

        # Save edge map with same base filename
        edge_name = os.path.splitext(fname)[0] + ".png"
        cv2.imwrite(os.path.join(edge_dir, edge_name), edges)

    print(f"✅ Edges generated in: {edge_dir}")


if __name__ == "__main__":
    generate_edges(
        img_dir="datasets/coco_val/train_img",
        edge_dir="datasets/coco_val/train_edge"
    )
