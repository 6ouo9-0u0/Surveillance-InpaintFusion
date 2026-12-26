import cv2
import numpy as np
import os

mask_dir = "Foliage_masks"
files = sorted(os.listdir(mask_dir))
ratios = []
for fname in files:
    mask = cv2.imread(os.path.join(mask_dir, fname), cv2.IMREAD_GRAYSCALE)
    ratios.append(np.sum(mask > 0) / mask.size)
ratios = np.array(ratios)
print(f"평균: {ratios.mean()*100:.2f}%, 최소: {ratios.min()*100:.2f}%, 최대: {ratios.max()*100:.2f}%")
print(f"0%: {(ratios==0).sum()}, 50%+: {(ratios>0.5).sum()}")
