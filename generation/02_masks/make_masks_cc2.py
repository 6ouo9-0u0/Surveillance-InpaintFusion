import cv2
import numpy as np
import os

def make_masks_cc2(frames_dir, gt_bg_path, out_dir, thresh=30, min_area_ratio=0.0005, max_aspect_ratio=5.0):
    os.makedirs(out_dir, exist_ok=True)
    gt_bg = cv2.imread(gt_bg_path)
    files = sorted(os.listdir(frames_dir))
    kernel = np.ones((5,5), np.uint8)

    for fname in files:
        frame = cv2.imread(os.path.join(frames_dir, fname))
        gt_bg_r = cv2.resize(gt_bg, (frame.shape[1], frame.shape[0])) if frame.shape != gt_bg.shape else gt_bg
        diff = cv2.absdiff(frame, gt_bg_r)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = min_area_ratio * mask.size

        clean_mask = np.zeros_like(mask)
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            if area < min_area:
                continue
            aspect = w / max(h, 1)
            if aspect > max_aspect_ratio:   # 가로로 너무 길고 얇은 건 노이즈로 판단
                continue
            clean_mask[labels == i] = 255

        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)
        cv2.imwrite(os.path.join(out_dir, fname), clean_mask)
    print(f"완료: {len(files)}개 -> {out_dir}")

def check(mask_dir):
    files = sorted(os.listdir(mask_dir))
    ratios = [np.sum(cv2.imread(os.path.join(mask_dir,f), cv2.IMREAD_GRAYSCALE)>0)/cv2.imread(os.path.join(mask_dir,f), cv2.IMREAD_GRAYSCALE).size for f in files]
    ratios = np.array(ratios)
    print(f"평균: {ratios.mean()*100:.2f}%, 최소: {ratios.min()*100:.2f}%, 최대: {ratios.max()*100:.2f}%, 0%:{(ratios==0).sum()}, 50%+:{(ratios>0.5).sum()}")

make_masks_cc2("HighwayI", "GT_extracted/GT_HighwayI.png", "HighwayI_masks_cc2", thresh=30, max_aspect_ratio=5.0)
check("HighwayI_masks_cc2")
