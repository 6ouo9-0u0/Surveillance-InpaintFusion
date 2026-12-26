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
        gt_bg_r = cv2.resize(gt_bg, (frame.shape[1], frame.shape[0])) if frame.shape != gt_bg.shape else gt_bg
        diff = cv2.absdiff(frame, gt_bg_r)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cv2.imwrite(os.path.join(out_dir, fname), mask)
    print(f"완료: {len(files)}개 -> {out_dir}")

def check(mask_dir):
    files = sorted(os.listdir(mask_dir))
    ratios = [np.sum(cv2.imread(os.path.join(mask_dir,f), cv2.IMREAD_GRAYSCALE)>0)/cv2.imread(os.path.join(mask_dir,f), cv2.IMREAD_GRAYSCALE).size for f in files]
    ratios = np.array(ratios)
    print(f"평균: {ratios.mean()*100:.2f}%, 최소: {ratios.min()*100:.2f}%, 최대: {ratios.max()*100:.2f}%, 0%:{(ratios==0).sum()}, 50%+:{(ratios>0.5).sum()}")

make_masks("HallAndMonitor", "GT_extracted/GT_HallAndMonitor.png", "HallAndMonitor_masks", thresh=30)
check("HallAndMonitor_masks")
