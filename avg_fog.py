import cv2
import numpy as np
import os

# 图片目录
img_dir = r"c:\code\pythonProject\ECE4512\project"

# 四张大雾照片的文件名
img_files = [
    "1.png",
    "2.png",
    "3.png",
]

# 读取所有图片
images = []
for f in img_files:
    path = os.path.join(img_dir, f)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] Cannot read: {f}")
        exit(1)
    images.append(img.astype(np.float32))
    print(f"[OK] Loaded: {f}  shape={img.shape}")

# 确保所有图片尺寸一致
shapes = [img.shape for img in images]
if len(set(shapes)) != 1:
    print(f"[WARNING] Image sizes differ: {shapes}")
    # 统一resize到第一张图的尺寸
    h, w = images[0].shape[:2]
    for i in range(1, len(images)):
        if images[i].shape[:2] != (h, w):
            images[i] = cv2.resize(images[i], (w, h))
            print(f"  Resized image #{i+1} to ({w}, {h})")

# 相加并除以4（求平均）
sum_img = np.zeros_like(images[0])
for img in images:
    sum_img += img

avg_img = sum_img / len(images)

# 转回 uint8
avg_img_uint8 = avg_img.astype(np.uint8)

# 保存结果
output_path = os.path.join(img_dir, "avg_fog_result.png")
cv2.imwrite(output_path, avg_img_uint8)
print(f"\n[SAVED] Average result saved to: {output_path}")

# 显示结果
print("Displaying average image, press any key to close...")
cv2.imshow("Average of 4 Fog Images", avg_img_uint8)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("[DONE] Complete!")
