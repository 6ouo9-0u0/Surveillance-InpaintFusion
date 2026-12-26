import cv2
import numpy as np
import os

def make_masks(frames_dir, gt_bg_path, out_dir, thresh=30):
    os.makedirs(out_dir, exist_ok=True)
    gt_bg = cv2.imread(gt_bg_path)
    files = sorted(os.listdir(frames_dir))
    kernel = np.ones((5,5), np.uint8)

    for fname in files:
        frame = cv2.imread(os.path.join(frames_dir, fname))
        if frame.shape != gt_bg.shape:
            gt_bg_resized = cv2.resize(gt_bg, (frame.shape[1], frame.shape[0]))
        else:
            gt_bg_resized = gt_bg

        diff = cv2.absdiff(frame, gt_bg_resized)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cv2.imwrite(os.path.join(out_dir, fname), mask)

    print(f"완료: {len(files)}개 마스크 생성 -> {out_dir}")

make_masks(
    frames_dir="CAVIAR1",
    gt_bg_path="GT_extracted/GT_CAVIAR1.png",
    out_dir="CAVIAR1_masks",
    thresh=30
)
