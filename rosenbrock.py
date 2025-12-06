# rosenbrock.py
import numpy as np

floatX = np.longdouble  # Windows 最高可用精度 (80 位扩展浮点)

def rosenbrock(x, mode='f'):
    x = np.asarray(x, dtype=floatX).ravel()
    if mode == 'f':
        return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)
    elif mode == 'grad':
        n = len(x)
        g = np.zeros(n, dtype=floatX)
        g[:-1] = -400 * x[:-1] * (x[1:] - x[:-1]**2) - 2 * (1 - x[:-1])
        g[1:] += 200 * (x[1:] - x[:-1]**2)
        return g