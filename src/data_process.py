import pandas as pd
import numpy as np
from typing import Tuple, Dict, List

'''
>>> df = pd.read_csv("digital_minist_data/train.csv")
>>> df.head(11)
    label  pixel0  pixel1  pixel2  pixel3  pixel4  pixel5  pixel6  pixel7  pixel8  ... pixel783
0       1       0       0       0       0       0       0       0       0       0  ...        0
1       0       0       0       0       0       0       0       0       0       0  ...        0
2       1       0       0       0       0       0       0       0       0       0  ...        0
3       4       0       0       0       0       0       0       0       0       0  ...        0
4       0       0       0       0       0       0       0       0       0       0  ...        0
5       0       0       0       0       0       0       0       0       0       0  ...        0
6       7       0       0       0       0       0       0       0       0       0  ...        0
7       3       0       0       0       0       0       0       0       0       0  ...        0
8       5       0       0       0       0       0       0       0       0       0  ...        0
9       3       0       0       0       0       0       0       0       0       0  ...        0
10      8       0       0       0       0       0       0       0       0       0  ...        0
'''

# 读取数据
def read_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    :return: x_train_small, y_train_small, x_test
    '''
    root_path = "digital_minist_data/"
    dataset = pd.read_csv(root_path + "train.csv")

    x_train = dataset.values[0:, 1:] # input batch
    y_train = dataset.values[0:, 0]  # label vector

    # 1000以下的数据量，遍历时间在10s之内，方便测试
    x_train_small = x_train[:1000, :]
    y_train_small = y_train[:1000]
    x_test = pd.read_csv(root_path +"test.csv").values
    return x_train_small, y_train_small, x_test

