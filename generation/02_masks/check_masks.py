import cv2
import numpy as np
import os

mask_dir = "CAVIAR1_masks"
files = sorted(os.listdir(mask_dir))

ratios = []
for fname in files:
    mask = cv2.imread(os.path.join(mask_dir, fname), cv2.IMREAD_GRAYSCALE)
    white_ratio = np.sum(mask > 0) / mask.size
    ratios.append(white_ratio)

ratios = np.array(ratios)
print(f"평균 흰 픽셀 비율: {ratios.mean()*100:.2f}%")
print(f"최소: {ratios.min()*100:.2f}%, 최대: {ratios.max()*100:.2f}%")
print(f"0%인 프레임 수 (마스크 전혀 없음): {(ratios==0).sum()}")
print(f"50% 넘는 프레임 수 (노이즈로 뒤덮임): {(ratios>0.5).sum()}")
