import numpy as np
from strong_wolfe import strong_wolfe
floatX = np.longdouble
def bfgs(fhandle, x0, max_iter=200000, ftol=1e-8, step_tol=1e-8,gtol=1e-8):
    #初始化
    x = np.asarray(x0, dtype=floatX).ravel().copy()
    n = len(x)
    H = np.eye(n, dtype=floatX)  # 初始逆 Hessian 近似为单位阵
    f_prev = fhandle(x, 'f')
    for k in range(1, max_iter+1):
        #计算搜索方向
        g = fhandle(x, 'grad')
        p = -H @ g  # p_k = -H_k * \nabla f_k
        # 线搜索 (Strong Wolfe)
        # alpha满足充分下降和曲率条件
        alpha = strong_wolfe(fhandle, x, p)
        x_new = x + alpha * p
        f_new = fhandle(x_new, 'f')
        # 停机判断
        if (abs(f_new - f_prev) < ftol and
                np.linalg.norm(alpha * p) < step_tol and
                np.linalg.norm(g) <= gtol):
            return x_new, f_new, k
        #计算 s 和 y
        s = alpha * p  # 位移向量
        y = fhandle(x_new, 'grad') - g  # 梯度差向量
        #更新逆 Hessian 矩阵 (标准 BFGS 公式)
        rho = 1.0 / np.dot(y, s)
        I = np.eye(n, dtype=floatX)
        # H_{k+1} = (I - rho*s*y^T) H_k (I - rho*y*s^T) + rho*s*s^T
        term1 = I - rho * np.outer(s, y)
        term2 = I - rho * np.outer(y, s)
        H = term1 @ H @ term2 + rho * np.outer(s, s)
        #更新迭代点
        x = x_new
        f_prev = f_new
    return x, fhandle(x, 'f'), max_iter
