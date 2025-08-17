import numpy as np
import pandas as pd
from typing import Tuple

# 1. 数据加载和预处理
def read_data(nrows = 2000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    root_path = "digital_minist_data/"
    dataset = pd.read_csv(root_path + "train.csv", nrows=nrows)
    x_train = dataset.values[0:, 1:] / 255.0  # 归一化像素值到[0,1]范围
    y_train = dataset.values[0:, 0]           # 标签
    
    # 使用小型数据集进行训练
    x_train_small = x_train[:1000, :]
    y_train_small = y_train[:1000]
    x_test = pd.read_csv(root_path + "test.csv", nrows=nrows).values / 255.0
    return x_train_small, y_train_small, x_test


'''
>>> train.shape
(42000, 785)
'''
CorpusPair = Tuple[np.ndarray, np.ndarray]
def read_data2(train_rows = 2000, test_rows = 100) -> Tuple[CorpusPair, CorpusPair]:

    root_path = "digital_minist_data/"
    dataset = pd.read_csv(root_path + "train.csv", nrows=(train_rows + test_rows))
    
    x_train = dataset.values[0:train_rows, 1:] / 255.0  # 归一化像素值到[0,1]范围
    y_train = dataset.values[0:train_rows, 0]           # 标签

    x_test = dataset.values[train_rows:train_rows + test_rows, 1:] / 255.0
    y_test = dataset.values[train_rows:train_rows + test_rows, 0]

    return (x_train, y_train), (x_test, y_test)

# 2. 神经网络核心组件
class NeuralNetwork:
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        # 初始化参数(权重和偏置)
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
    
    def relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    def relu_derivative(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)
    
    def softmax(self, x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''
        returns: y_pred, a1, z1
        '''
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.softmax(self.z2) # softmax 多分类问题的输出层（如 CNN 或 RNN 的最后一层） 分布概率和为1
        return self.a2, self.a1, self.z1
    
    def cross_entropy_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        '''
        y_true: 真实标签, 大小为batch_size
        '''
        m = y_true.shape[0]
        # np.eye 生成单位矩阵
        '''
        [[1., 0., 0.],
         [0., 1., 0.],
         [0., 0., 1.]]
        '''
        # y_one_hot: (batch_size, output_size)
        # y_pred: (batch_size, output_size) batch组 每一个分类的概率
        y_one_hot = np.eye(y_pred.shape[1])[y_true] # 选择其中的n行 下标来自y_true
        epsilon = 1e-8
        # np.clip 它会将数组中小于给定最小值的元素设为最小值**，大于给定最大值的元素设为最大值，其余元素保持不变。
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        # y_one_hot * np.log(y_pred) 代表 类别 * 对应类别的概率 = yi * log(pi)
        # y_one_hot * np.log(y_pred): (batch_size, output_size)
        loss = -np.sum(y_one_hot * np.log(y_pred)) / m
        return loss
    
    def back_propagation(self, X: np.ndarray, y: np.ndarray) -> dict:
        '''
        y: 真实标签 (batch_size,)
        '''

        m = X.shape[0] # (图片个数, 图片像素)
        # y_one_hot: (batch_size, output_size) 每一个sample对应分类的概率向量
        y_one_hot = np.eye(self.W2.shape[1])[y]
        
        # a2 = softmax(w2 * a1 + b2)
        delta_z2 = self.a2 - y_one_hot # 计算损失
        delta_z1 = np.dot(delta_z2, self.W2.T) * self.relu_derivative(self.z1)
        
        dW2 = np.dot(self.a1.T, delta_z2) / m
        db2 = np.sum(delta_z2, axis=0, keepdims=True) / m
        dW1 = np.dot(X.T, delta_z1) / m
        db1 = np.sum(delta_z1, axis=0, keepdims=True) / m
        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
    
    def update_parameters(self, grads: dict, learning_rate: float):
        self.W1 -= learning_rate * grads["dW1"]
        self.b1 -= learning_rate * grads["db1"]
        self.W2 -= learning_rate * grads["dW2"]
        self.b2 -= learning_rate * grads["db2"]
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        a2, _, _ = self.forward(X)
        return np.argmax(a2, axis=1) # 返回最大值的下标
    
    def accuracy(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return np.mean(y_pred == y_true)

# 3. 训练函数
def train_model(X_train: np.ndarray, y_train: np.ndarray, 
                input_size: int = 784, hidden_size: int = 128, output_size: int = 10,
                batch_size: int = 32, epochs: int = 100, learning_rate: float = 0.1):
    nn = NeuralNetwork(input_size, hidden_size, output_size)
    
    print(f"训练配置:")
    print(f"- 输入层: {input_size}个神经元")
    print(f"- 隐藏层: {hidden_size}个神经元")
    print(f"- 输出层: {output_size}个神经元")
    print(f"- 批量大小: {batch_size}")
    print(f"- 训练轮数: {epochs}")
    print(f"- 学习率: {learning_rate}")
    
    for epoch in range(epochs):
        epoch_loss = 0
        correct_predictions = 0
        total_samples = 0
        
        for i in range(0, len(X_train), batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            
            y_pred, _, _ = nn.forward(X_batch)
            loss = nn.cross_entropy_loss(y_pred, y_batch)
            epoch_loss += loss
            
            grads = nn.back_propagation(X_batch, y_batch)
            nn.update_parameters(grads, learning_rate)
            
            predictions = np.argmax(y_pred, axis=1)
            correct_predictions += np.sum(predictions == y_batch)
            total_samples += len(X_batch)
        
        epoch_loss /= (len(X_train) // batch_size + 1)
        epoch_acc = correct_predictions / total_samples
        
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")
    
    return nn

# 4. 主程序
def main():
    # 读取数据
    # X_train, y_train, X_test = read_data()
    train, test = read_data2(train_rows=2000, test_rows=100)

    X_train, y_train = train
    X_test, y_test = test
    
    # 训练模型
    model = train_model(
        X_train, 
        y_train,
        input_size=784,
        hidden_size=128,
        output_size=10,
        batch_size=64,
        epochs=100, # 100轮差不多了
        learning_rate=0.1
    )
    
    # 在训练集上评估最终模型
    train_predictions = model.predict(X_test)
    test_acc = model.accuracy(train_predictions, y_test)
    print(f"\n最终模型在测试集上的准确率: {test_acc:.4f}")
    
    # 预测测试集（示例）
    # test_predictions = model.predict(X_test)
    # print(f"测试集预测完成，共 {len(test_predictions)} 个预测结果")

if __name__ == "__main__":
    main()

'''
~ uv run src/cross_entropy.py                                                 130 [16:55:31]
训练配置:
- 输入层: 784个神经元
- 隐藏层: 128个神经元
- 输出层: 10个神经元
- 批量大小: 64
- 训练轮数: 100
- 学习率: 0.1
Epoch [1/100] - Loss: 2.2731, Accuracy: 0.1790
Epoch [10/100] - Loss: 0.3483, Accuracy: 0.9110
Epoch [20/100] - Loss: 0.1999, Accuracy: 0.9460
Epoch [30/100] - Loss: 0.1278, Accuracy: 0.9720
Epoch [40/100] - Loss: 0.0836, Accuracy: 0.9880
Epoch [50/100] - Loss: 0.0569, Accuracy: 0.9965
Epoch [60/100] - Loss: 0.0404, Accuracy: 0.9975
Epoch [70/100] - Loss: 0.0298, Accuracy: 0.9990
Epoch [80/100] - Loss: 0.0227, Accuracy: 0.9995
Epoch [90/100] - Loss: 0.0180, Accuracy: 1.0000
Epoch [100/100] - Loss: 0.0147, Accuracy: 1.0000

最终模型在测试集上的准确率: 0.8900
'''