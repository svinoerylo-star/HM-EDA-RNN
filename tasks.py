import numpy as np

wX = 0.1
wH = 0.5
ht = 0
X = np.array([2,4,3])
for x in X:
    h_t = np.tanh(wX * x + wH * ht)
    ht = h_t
    print(f'h{x}: {h_t:.3f}')