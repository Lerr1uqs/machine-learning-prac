import numpy as np
one_hot = np.eye(3)
print(one_hot)
'''
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
'''

print(one_hot[[1, 2]])
'''
[[0. 1. 0.]
 [0. 0. 1.]]
'''


a = np.array([[1, 2, 3], [4, 5, 6]])
b = a
c = 0
for i in range(2):
    for j in range(3):
        c += a[i, j] * b[i, j]
print(c)
print(np.sum(a * b))