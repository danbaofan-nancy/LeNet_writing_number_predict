'''
编程题：

使用MNIST数据集，实现基于LeNet结构的手写数字识别模型训练。
使用训练好的LeNet模型识别digits.zip Download digits.zip中的手写数字图像。
需要考虑如何对MNIST数据集或提供的digits图像进行预处理，使它们风格统一，能进行准确识别。
'''

import ssl
import os
import zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
from matplotlib import pyplot as plt
from PIL import Image
import cv2
from PIL import Image, ImageFilter

# 禁用 SSL 验证（解决下载问题）
ssl._create_default_https_context = ssl._create_unverified_context

# 设置 MNIST 下载镜像源（解决下载失败问题）
MNIST.mirrors = [
    'https://storage.googleapis.com/cvdf-datasets/mnist/',
    'https://ossci-datasets.s3.amazonaws.com/mnist/',
]


# ==================== 1. LeNet 模型定义 ====================
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(42)
        
        # 卷积层 1: 1 → 32, 3x3 
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)  # 28 → 14
        
        # 卷积层 2: 32 → 64, 3x3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)  # 14 → 7
        
        # 卷积层 3: 64 → 128, 3x3 (新增，增强特征提取)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)  # 7 → 3
        
        # 全连接层
        self.fc1 = nn.Linear(128 * 3 * 3, 256)  # 128*9 = 1152
        self.bn4 = nn.BatchNorm1d(256)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(256, 128)
        self.relu5 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, 10)
    
    def forward(self, x):
        # x: [batch, 1, 28, 28]
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))  # [batch, 32, 14, 14]
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))  # [batch, 64, 7, 7]
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))  # [batch, 128, 3, 3]
        
        x = x.view(x.size(0), -1)  # [batch, 1152]
        
        x = self.relu4(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu5(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x


# ==================== 2. 加载 MNIST 数据 ====================
def load_mnist_data():
    """使用 torchvision.datasets.MNIST 加载数据"""
    
    # 数据预处理：转换为 Tensor 并标准化
    # MNIST 的均值和标准差
    transform = transforms.Compose([
        transforms.ToTensor(),  # 转为 Tensor，值域 [0, 1]
        transforms.Normalize((0.1307,), (0.3081,))  # 标准化
    ])
    
    print("正在加载 MNIST 训练集...")
    train_dataset = MNIST(
        root='data', 
        train=True, 
        transform=transform, 
        download=True
    )
    
    print("正在加载 MNIST 测试集...")
    test_dataset = MNIST(
        root='data', 
        train=False, 
        transform=transform, 
        download=True
    )
    
    # 创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    print(f"\n数据加载统计:")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"图像形状: {train_dataset[0][0].shape}")
    
    return train_loader, test_loader


# ==================== 3. 训练函数 ====================
def train_model(model, train_loader, test_loader, epochs=10, lr=0.001):
    """训练 LeNet 模型"""
    
    # 检查设备
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    model = model.to(device)
    print(f"\n使用设备: {device}")
    
    # 损失函数和优化器
    loss_func = F.cross_entropy
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 记录训练历史
    train_losses = []
    train_accs = []
    test_accs = []
    
    print("\n开始训练...\n")
    print("="*60)
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            output = model(x)
            loss = loss_func(output, y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
            
            # 打印进度
            if (batch_idx + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # 验证阶段
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                output = model(x)
                _, predicted = output.max(1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        
        test_acc = 100.0 * correct / total
        test_accs.append(test_acc)
        
        print(f'Epoch [{epoch+1}/{epochs}]: 训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%, 测试准确率: {test_acc:.2f}%')
        print("-"*60)
    
    return model, train_losses, train_accs, test_accs


# ==================== 4. 预处理 digits 图片 ====================
def preprocess_digit_image(image_path,debug=False):
    
    #将图片转换为与 MNIST 相同的风格：黑底白字，28x28

 # 1. 读取图片
    img = Image.open(image_path).convert('L')
    
    if debug:
        print(f"\n处理图片: {image_path}")
    
    # 2. 转换为 numpy 数组
    img_array = np.array(img, dtype=np.float32)
    
    if debug:
        print(f"  原始像素范围: [{img_array.min():.0f}, {img_array.max():.0f}]")
        print(f"  原始均值: {img_array.mean():.1f}")
    
    # 3. 反色：确保是黑底白字如果背景是白色（像素值 > 200），则反色
    bg_value = np.mean(img_array[:5, :5] + img_array[-5:, -5:]) / 2
    if bg_value > 200:  # 白底黑字
        img_array = 255 - img_array
        if debug:
            print(f"  检测到白底黑字 → 反色")
    else:
        if debug:
            print(f"  检测到黑底白字 → 无需反色")
    
    # 4. 二值化（增强对比度）
    # 使用 Otsu 方法找到最佳阈值
    _, img_binary = cv2.threshold(
        img_array.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    img = Image.fromarray(img_binary)
    
    if debug:
        print(f"  二值化后非零像素: {np.sum(img_binary > 0)}")
    
    # 5. 找到数字的边界并裁剪
    coords = np.argwhere(img_binary > 0)
    
    if len(coords) > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        # 添加边距
        h, w = img_binary.shape
        padding = 8  # 增加边距
        y_min = max(0, y_min - padding)
        x_min = max(0, x_min - padding)
        y_max = min(h, y_max + padding)
        x_max = min(w, x_max + padding)
        
        cropped = img.crop((x_min, y_min, x_max, y_max))
        
        if debug:
            print(f"  裁剪区域: ({x_min},{y_min}) -> ({x_max},{y_max})")
    else:
        cropped = img
        if debug:
            print(f"  未找到数字区域")
    
    # 6. 缩放到 20x20
    cropped = cropped.resize((20, 20), Image.Resampling.LANCZOS)
    
    # 8. 创建 28x28 画布，居中放置
    canvas = Image.new('L', (28, 28), 0)  # 黑底
    x_offset = (28 - 20) // 2
    y_offset = (28 - 20) // 2
    canvas.paste(cropped, (x_offset, y_offset))
    
    # 10. 标准化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    img_tensor = transform(canvas)
    
    if debug:
        # 显示处理后的图片
        img_display = img_tensor.squeeze().numpy()
        img_display = img_display * 0.3081 + 0.1307
        img_display = np.clip(img_display, 0, 1)
        
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(img_binary, cmap='gray')
        axes[0].set_title('二值化后')
        axes[0].axis('off')
        
        axes[1].imshow(img_display, cmap='gray')
        axes[1].set_title('预处理后 (28x28)')
        axes[1].axis('off')
        
        plt.show()
    
    return img_tensor

#展示转换好的图片
def show_preprocessed_image(image_path):
    img_original = Image.open(image_path).convert('L')
    
    # 预处理后的图片
    img_tensor = preprocess_digit_image(image_path)
    img_processed = img_tensor.squeeze().numpy()
    
    # 显示对比
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    
    axes[0].imshow(img_original, cmap='gray')
    axes[0].set_title('origin')
    axes[0].axis('off')
    
    # 反标准化显示
    img_display = img_processed * 0.3081 + 0.1307
    img_display = np.clip(img_display, 0, 1)
    axes[1].imshow(img_display, cmap='gray')
    axes[1].set_title('preprocessed (28x28)')
    axes[1].axis('off')
    
    plt.show()


# ==================== 5. 识别单张图片 ====================
def predict_single_image(model, image_path, device):
    """预测单张手写数字图片"""
    
    # 预处理
    img_tensor = preprocess_digit_image(image_path)
    img_tensor = img_tensor.unsqueeze(0).to(device)  # 添加 batch 维度
    
    # 预测
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    return predicted.item(), confidence.item()


# ==================== 6. 批量识别文件夹中的图片 ====================
def predict_folder_images(folder_path, model, device):
    """识别文件夹中的所有手写数字图片"""
    
    results = []
    
    # 支持的图片格式
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')
    
    # 遍历文件夹中的所有图片文件
    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(image_extensions):
            img_path = os.path.join(folder_path, filename)
            try:
                digit, confidence = predict_single_image(model, img_path, device)
                results.append((filename, digit, confidence))
                print(f"{filename}: 预测为 {digit} (置信度: {confidence:.4f})")
            except Exception as e:
                print(f"处理 {filename} 时出错: {e}")
    
    return results, folder_path


# ==================== 7. 可视化结果 ====================
def visualize_predictions(results, extract_path):
    """可视化 zip 中图片的预测结果"""
    
    n = min(len(results), 12)
    rows = (n + 3) // 4  # 每行4张
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3 * rows))
    axes = axes.flatten() if rows > 1 else [axes] if n > 0 else []
    
    for i, (filename, digit, conf) in enumerate(results[:n]):
        img_path = os.path.join(extract_path, filename)
        img = Image.open(img_path)
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'{filename}\npredicted: {digit}\nconfidence: {conf:.2f}', fontsize=10)
        axes[i].axis('off')
    
    # 隐藏多余的子图
    for j in range(n, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig('digits_predictions.png', dpi=150)
    plt.show()


def visualize_test_results(model, test_loader, num_images=10):
    """可视化测试集预测结果"""
    
    # 检查设备
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    model.eval()
    model = model.to(device)
    
    # 获取一批数据
    x, y = next(iter(test_loader))
    x, y = x.to(device), y.to(device)
    
    # 预测
    with torch.no_grad():
        output = model(x)
        _, predicted = output.max(1)
    
    # 显示图像
    rows = 2
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(12, 6))
    axes = axes.flatten()
    
    for i in range(min(num_images, len(x))):
        # 反标准化以便显示
        img = x[i].cpu().numpy().squeeze()
        img = img * 0.3081 + 0.1307
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'Ground Truth: {y[i].item()}\nPredicted: {predicted[i].item()}', fontsize=12)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('test_results.png', dpi=150)
    plt.show()


# ==================== 8. 绘制训练曲线 ====================
def plot_training_curves(train_losses, train_accs, test_accs):
    """绘制训练曲线"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 损失曲线
    ax1.plot(train_losses, 'b-', label='training loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Curves')
    ax1.legend()
    ax1.grid(True)
    
    # 准确率曲线
    ax2.plot(train_accs, 'b-', label='training accuracy')
    ax2.plot(test_accs, 'r-', label='test accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    plt.show()


# ==================== 9. 保存和加载模型 ====================
def save_model(model, filepath='lenet_mnist.pth'):
    """保存模型"""
    torch.save(model.state_dict(), filepath)
    print(f"\n模型已保存到: {filepath}")


# ==================== 主程序 ====================
if __name__ == "__main__":
    
    print("="*60)
    print("步骤1: 加载 MNIST 数据")
    print("="*60)
    
    # 加载数据
    train_loader, test_loader = load_mnist_data()
    
    print("\n" + "="*60)
    print("步骤2: 创建 LeNet 模型并训练")
    print("="*60)
    
    # 创建模型
    model = LeNet()
    print(model)
    
    # 训练模型
    model, train_losses, train_accs, test_accs = train_model(
        model, train_loader, test_loader, 
        epochs=10, lr=0.001
    )
    
    print("\n" + "="*60)
    print("步骤3: 保存模型")
    print("="*60)
    
    # 保存模型
    save_model(model)
    
    print("\n" + "="*60)
    print("步骤4: 可视化测试集预测结果")
    print("="*60)
    
    # 可视化测试集结果
    visualize_test_results(model, test_loader)
    
    print("\n" + "="*60)
    print("步骤5: 绘制训练曲线")
    print("="*60)
    
    # 绘制训练曲线
    plot_training_curves(train_losses, train_accs, test_accs)
    
    print("\n" + "="*60)
    print("步骤6: 识别 digits.zip 中的手写数字")
    print("="*60)
    
    # 检查 digits.zip 是否存在
    folder_name = "digits"
    if os.path.exists(folder_name):
        # 检查设备
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        
        model = model.to(device)
        results, extract_path = predict_folder_images(folder_name, model, device)
        
        # 可视化预测结果
        visualize_predictions(results, extract_path)
        
        # 打印汇总
        print("\n" + "="*60)
        print("识别结果汇总")
        print("="*60)
        for filename, digit, conf in results:
            print(f"{filename:<20} -> 数字: {digit}, 置信度: {conf:.4f}")
    else:
        print(f"警告: 找不到 {folder_name} 文件夹")
    for filename, digit, conf in results:
        show_preprocessed_image(os.path.join(folder_name, filename))  # 显示所有图片的预处理结果

    print("\n" + "="*60)
    print("程序执行完成！")
    print("="*60)