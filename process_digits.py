import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

def visualize_preprocessing_steps(image_path):
    """
    展示图片预处理流程的每一步中间结果
    """
    # ==================== 步骤1: 读取图片 ====================
    img_original = Image.open(image_path).convert('L')
    img_array = np.array(img_original, dtype=np.float32)
    
    # ==================== 步骤2: 反色 ====================
    bg_value = np.mean(img_array[:5, :5] + img_array[-5:, -5:]) / 2
    is_inverted = False
    if bg_value > 200:  # 白底黑字
        img_inverted = 255 - img_array
        is_inverted = True
    else:
        img_inverted = img_array.copy()
    
    # ==================== 步骤3: 二值化 ====================
    _, img_binary = cv2.threshold(
        img_inverted.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    
    # ==================== 步骤4: 定位边界 ====================
    coords = np.argwhere(img_binary > 0)
    if len(coords) > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        h, w = img_binary.shape
        padding = 8
        y_min_crop = max(0, y_min - padding)
        x_min_crop = max(0, x_min - padding)
        y_max_crop = min(h, y_max + padding)
        x_max_crop = min(w, x_max + padding)
        
        # 裁剪
        img_cropped = img_binary[y_min_crop:y_max_crop+1, x_min_crop:x_max_crop+1]
        crop_box = (x_min_crop, y_min_crop, x_max_crop, y_max_crop)
    else:
        img_cropped = img_binary
        crop_box = None
    
    # ==================== 步骤5: 缩放到20x20 ====================
    img_pil = Image.fromarray(img_cropped)
    img_resized_20 = img_pil.resize((20, 20), Image.Resampling.LANCZOS)
    img_resized_20_array = np.array(img_resized_20)
    
    # ==================== 步骤6: 居中放到28x28画布 ====================
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - 20) // 2
    y_offset = (28 - 20) // 2
    canvas[y_offset:y_offset+20, x_offset:x_offset+20] = img_resized_20_array
    img_28x28 = canvas
    
    # ==================== 步骤7: 标准化（仅用于显示） ====================
    img_normalized = img_28x28.astype(np.float32) / 255.0
    img_normalized = (img_normalized - 0.1307) / 0.3081
    img_normalized = np.clip(img_normalized, -2, 2)
    
    # 反标准化用于显示
    img_display = img_normalized * 0.3081 + 0.1307
    img_display = np.clip(img_display, 0, 1)
    
    # ==================== 绘图展示 ====================
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    # 第1行：处理过程
    axes[0, 0].imshow(img_original, cmap='gray')
    axes[0, 0].set_title('1. origin', fontsize=10)
    axes[0, 0].axis('off')
    
    # 反色后
    axes[0, 1].imshow(img_inverted, cmap='gray')
    title = '2. inverted\n'
    title += '(white background, black text → black background, white text)' if is_inverted else '(already black background, white text)'
    axes[0, 1].set_title(title, fontsize=10)
    axes[0, 1].axis('off')
    
    # 二值化后
    axes[0, 2].imshow(img_binary, cmap='gray')
    axes[0, 2].set_title('3. binary\n(Otsu automatic threshold)', fontsize=10)
    axes[0, 2].axis('off')
    
    # 裁剪后
    axes[0, 3].imshow(img_cropped, cmap='gray')
    axes[0, 3].set_title(f'4. cropped\nsize: {img_cropped.shape[1]}x{img_cropped.shape[0]}', fontsize=10)
    axes[0, 3].axis('off')
    
    # 第2行：继续处理
    axes[1, 0].imshow(img_resized_20_array, cmap='gray')
    axes[1, 0].set_title(f'5. resized to 20x20\npixels: {np.sum(img_resized_20_array > 0)}', fontsize=10)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_28x28, cmap='gray')
    axes[1, 1].set_title('6. centered in 28x28\n(black canvas)', fontsize=10)
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(img_display, cmap='gray')
    axes[1, 2].set_title('7. normalized\n(input format)', fontsize=10)
    axes[1, 2].axis('off')
    
    # 第2行第4列：显示数字的边界信息
    axes[1, 3].axis('off')
    info_text = f"preprocessing info:\n"
    info_text += f"original size: {img_original.size[0]}x{img_original.size[1]}\n"
    info_text += f"background brightness: {bg_value:.1f}\n"
    info_text += f"inverted: {'yes' if is_inverted else 'no'}\n"
    if len(coords) > 0:
        info_text += f"digit size : {y_max-y_min}x{x_max-x_min}\n"
        info_text += f"aspect ratio: {(y_max-y_min)/(x_max-x_min):.2f}\n"
    info_text += f"non-zero pixels: {np.sum(img_28x28 > 0)}"
    axes[1, 3].text(0.1, 0.5, info_text, fontsize=10, verticalalignment='center')
    axes[1, 3].set_title('processing info summary', fontsize=10)
    
    plt.suptitle(f'figure process - {os.path.basename(image_path)}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'preprocess_steps_{os.path.basename(image_path).split(".")[0]}.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return {
        'original': img_original,
        'inverted': img_inverted,
        'binary': img_binary,
        'cropped': img_cropped,
        'resized_20': img_resized_20_array,
        'final_28x28': img_28x28,
        'info': {'inverted': is_inverted, 'crop_box': crop_box}
    }


# ==================== 批量展示文件夹中所有图片 ====================
def visualize_all_digits_preprocessing(folder_path):
    """
    展示文件夹中所有图片的预处理流程
    """
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')
    image_files = [f for f in sorted(os.listdir(folder_path)) 
                   if f.lower().endswith(image_extensions)]
    
    if not image_files:
        print(f"在 {folder_path} 中没有找到图片文件")
        return
    
    print(f"找到 {len(image_files)} 张图片，开始处理...")
    
    for filename in image_files:
        img_path = os.path.join(folder_path, filename)
        print(f"\n处理: {filename}")
        visualize_preprocessing_steps(img_path)


# ==================== 单张图片对比展示（紧凑版） ====================
def show_preprocessing_comparison(image_path):
    """
    紧凑版：6宫格展示预处理关键步骤
    """
    img_original = Image.open(image_path).convert('L')
    img_array = np.array(img_original, dtype=np.float32)
    
    # 反色
    bg_value = np.mean(img_array[:5, :5] + img_array[-5:, -5:]) / 2
    if bg_value > 200:
        img_inverted = 255 - img_array
    else:
        img_inverted = img_array
    
    # 二值化
    _, img_binary = cv2.threshold(
        img_inverted.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    
    # 裁剪
    coords = np.argwhere(img_binary > 0)
    if len(coords) > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        padding = 8
        h, w = img_binary.shape
        y_min = max(0, y_min - padding)
        x_min = max(0, x_min - padding)
        y_max = min(h, y_max + padding)
        x_max = min(w, x_max + padding)
        img_cropped = img_binary[y_min:y_max+1, x_min:x_max+1]
    else:
        img_cropped = img_binary
    
    # 缩放并居中
    img_pil = Image.fromarray(img_cropped)
    img_resized = img_pil.resize((20, 20), Image.Resampling.LANCZOS)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - 20) // 2
    y_offset = (28 - 20) // 2
    canvas[y_offset:y_offset+20, x_offset:x_offset+20] = np.array(img_resized)
    
    # 最终结果（反标准化显示）
    img_final = canvas.astype(np.float32) / 255.0
    img_final = np.clip(img_final, 0, 1)
    
    # 绘图
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    steps = [
        (axes[0, 0], img_original, '1. original'),
        (axes[0, 1], img_inverted, '2. inverted'),
        (axes[0, 2], img_binary, '3. binary'),
        (axes[1, 0], img_cropped, f'4. cropped ({img_cropped.shape[1]}x{img_cropped.shape[0]})'),
        (axes[1, 1], img_resized, '5. resized to 20x20'),
        (axes[1, 2], img_final, '6. final result (28x28)')
    ]
    
    for ax, img, title in steps:
        ax.imshow(img, cmap='gray')
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    
    plt.suptitle(f'预处理流程 - {os.path.basename(image_path)}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'comparison_{os.path.basename(image_path).split(".")[0]}.png', dpi=150)
    plt.show()


# ==================== 主程序 ====================
if __name__ == "__main__":
    folder_name = "digits"
    
    if os.path.exists(folder_name):
        print("="*60)
        print("展示所有图片的预处理流程（完整版）")
        print("="*60)
        visualize_all_digits_preprocessing(folder_name)
        
        print("\n" + "="*60)
        print("展示所有图片的预处理流程（紧凑版）")
        print("="*60)
        
        for filename in sorted(os.listdir(folder_name)):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(folder_name, filename)
                show_preprocessing_comparison(img_path)
    else:
        print(f"找不到文件夹: {folder_name}")