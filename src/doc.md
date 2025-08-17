输入矩阵: (batch_size, pixel_size)

输入层1: (pixel_size, hidden_size)
输出层1: (batch_size, hidden_size)

输入层2: (hidden_size, output_size)
输出层2: (hidden_size, output_size)



交叉熵损失：
交叉熵损失函数是分类任务中最常用的损失函数之一，特别适用于多分类问题。下面我将详细解释代码中实现的交叉熵损失函数。
$$
L = -\frac{1}{m} \sum_{i=1}^{m} \sum_{j=1}^{n} y_{i,j} \log(p_{i,j})
$$
其中：

- m: 样本数量
- n: 类别数量
- yi,j: 第i个样本的真实标签是否为类别j (one-hot编码)
- pi,j: 模型预测第i个样本属于类别j的概率

x -> ReLu(w1 * x + b1) = a1 -> Softmax(w2 * a1 + b2) = a2

神经网络，有两个隐藏层：
$$
\begin{aligned}
\mathbf{z}_1 &= \mathbf{X}\mathbf{W}_1 + \mathbf{b}_1 \\
\mathbf{f}_1 &= \text{ReLU}(\mathbf{z}_1) = \max(0, \mathbf{z}_1)
\end{aligned} \\
\frac{\partial L}{\partial \mathbf{W}_2} = \frac{1}{m} \mathbf{a}_1^\top (\mathbf{a}_2 - \mathbf{y_{onehot}}) 

$$
和
$$
\begin{aligned}
\mathbf{z}_2 &= \mathbf{a}_1\mathbf{W}_2 + \mathbf{b}_2 \\
\mathbf{f}_2 &= \text{Softmax}(\mathbf{z}_2) = \left( \frac{e^{z_{2,i}}}{\sum_{j=1}^n e^{z_{2,j}}} \right)_{i=1}^n
\end{aligned}
$$