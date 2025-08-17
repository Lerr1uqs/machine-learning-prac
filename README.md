# 文件夹
src: 我新改的代码
algorithm: 原本的项目
digital_minist_data: 数据集


# 交叉熵分类

从原本的项目clone来学习
![](./formula.png)

# 语料
```python
>>> train.columns[:10]
Index(['label', 'pixel0', 'pixel1', 'pixel2', 'pixel3', 'pixel4', 'pixel5',
       'pixel6', 'pixel7', 'pixel8'],
      dtype='object')
>>> test.columns[:10]
Index(['pixel0', 'pixel1', 'pixel2', 'pixel3', 'pixel4', 'pixel5', 'pixel6',
       'pixel7', 'pixel8', 'pixel9'],
      dtype='object')
```
# 步骤
1. forward
2. loss
3. backward
4. update parameters