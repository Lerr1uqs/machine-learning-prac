import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple
from tqdm.rich import trange

# 1. 数据加载和预处理
def read_data(nrows=2000) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    root_path = "digital_minist_data/"
    dataset = pd.read_csv(root_path + "train.csv", nrows=nrows)
    x_train = dataset.values[0:, 1:] / 255.0  # 归一化像素值到[0,1]范围
    y_train = dataset.values[0:, 0]           # 标签
    
    # 使用小型数据集进行训练
    x_train_small = x_train[:1000, :]
    y_train_small = y_train[:1000]
    x_test = pd.read_csv(root_path + "test.csv", nrows=nrows).values / 255.0
    
    # 转换为PyTorch张量
    x_train_tensor = torch.FloatTensor(x_train_small)
    y_train_tensor = torch.LongTensor(y_train_small)
    x_test_tensor = torch.FloatTensor(x_test)
    
    return x_train_tensor, y_train_tensor, x_test_tensor

# 2. 神经网络模型定义
class NeuralNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super(NeuralNetwork, self).__init__()
        # 定义网络层
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 3. 训练函数
def train_model(X_train: torch.Tensor, y_train: torch.Tensor, 
                input_size: int = 784, hidden_size: int = 128, output_size: int = 10,
                batch_size: int = 32, epochs: int = 100, learning_rate: float = 0.1):
    
    # 创建数据加载器
    dataset = TensorDataset(X_train, y_train)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 初始化模型
    model = NeuralNetwork(input_size, hidden_size, output_size)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    # 优化器是用于计算完梯度后更新参数的，这里我们使用随机梯度下降优化器
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    print(f"训练配置:")
    print(f"- 输入层: {input_size}个神经元")
    print(f"- 隐藏层: {hidden_size}个神经元")
    print(f"- 输出层: {output_size}个神经元")
    print(f"- 批量大小: {batch_size}")
    print(f"- 训练轮数: {epochs}")
    print(f"- 学习率: {learning_rate}")
    
    # 训练循环
    for epoch in trange(epochs):
        epoch_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for X_batch, y_batch in dataloader:
            # 前向传播
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 统计信息
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct_predictions += (predicted == y_batch).sum().item()
            total_samples += y_batch.size(0)
        
        epoch_loss /= len(dataloader)
        epoch_acc = correct_predictions / total_samples
        
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")
    
    return model

# 4. 评估函数
def evaluate_model(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()  # 设置为评估模式
    with torch.no_grad():
        outputs = model(X)
        _, predicted = torch.max(outputs, 1)
        accuracy = (predicted == y).float().mean().item()
    return accuracy

# 5. 主程序
def main():
    # 读取数据
    X_train, y_train, X_test = read_data()
    
    # 训练模型
    model = train_model(
        X_train, 
        y_train,
        input_size=784,
        hidden_size=128,
        output_size=10,
        batch_size=64,
        epochs=100,
        learning_rate=0.1
    )
    
    # 在训练集上评估最终模型
    train_acc = evaluate_model(model, X_train, y_train)
    print(f"\n最终模型在训练集上的准确率: {train_acc:.4f}")
    
    # 预测测试集（示例）
    # model.eval()
    # with torch.no_grad():
    #     test_outputs = model(X_test)
    #     test_predictions = torch.argmax(test_outputs, dim=1)
    #     print(f"测试集预测完成，共 {len(test_predictions)} 个预测结果")

if __name__ == "__main__":
    main()