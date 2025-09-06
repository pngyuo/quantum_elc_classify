"""
BIC 理论：固体层 2 夹在半空间 3 和 1 之间
扫描纵波入射角 α，计算 R_LL(α) 并绘图
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------------- 材料参数 -----------------
# 介质 3（上层半空间）
rho3 = 2.7           # kg/m^3
cl3  = 6.4e3         # m/s  纵波速
ct3  = 3.1e3         # m/s  横波速
# 介质 2（中间层）
rho2 = 2.3
cl2  = 5.9e3
ct2  = 2.9e3
d    = 0.02          # 层厚 20 mm
# 介质 1（下层半空间）
rho1 = 2.8
cl1  = 6.2e3
ct1  = 3.0e3
# 界面刚度（非理想粘结）
KN1 = 1e14           # 下界面法向刚度
KT1 = 1e14           # 下界面切向刚度
KN2 = 1e14           # 上界面法向刚度
KT2 = 1e14           # 上界面切向刚度
# 频率
f   = 1e6            # 1 MHz
omega = 2*np.pi*f

# ---------------- 工具函数 -----------------
def snell(theta, c_in, c_out):
    """返回透射角；若全反射返回 np.nan"""
    st = np.sin(theta)*c_out/c_in
    if np.abs(st)>1.0:
        return np.nan
    return np.arcsin(st)

def build_system(alpha):
    """
    按原文公式构造 4×4 复矩阵 M 和右端向量 N（L 波入射）
    返回 (M, N)
    """
    # ---- 入射角 ----
    # 上层纵波入射
    aLL = alpha
    # 由 Snell 得其它角度
    aLT = snell(alpha, cl3, ct3)          # 上层反射横波
    bLL = snell(alpha, cl3, cl1)          # 下层透射纵波
    bLT = snell(alpha, cl3, ct1)          # 下层透射横波
    # 若全反射，把角度设为 0 并后面把矩阵置零即可（简单处理）
    if np.isnan(aLT): aLT = 0.0
    if np.isnan(bLL): bLL = 0.0
    if np.isnan(bLT): bLT = 0.0

    # ---- 相位因子 ----
    L3 = 1j*omega*d*np.cos(aLL)/cl3
    T3 = 1j*omega*d*np.cos(aLT)/ct3

    # ---- 构造 M ----
    M = np.zeros((4,4), dtype=complex)

    # row 1
    M[0,0] = ( np.sin(aLL) + 1j*rho3*omega*(ct3**2/cl3)/KT2*np.sin(2*aLL) ) * np.exp(L3)
    M[0,1] = ( np.cos(aLT) + 1j*rho3*omega*ct3/KT2*np.cos(2*aLT) ) * np.exp(T3)
    # M[0,2], M[0,3] 较长，按原文逐项写
    c11 = 1.0; c12 = 1.0; c13 = 1.0; c14 = 1.0
    M[0,2] = -c11*( np.sin(bLL) + 1j*rho1*omega*(ct1**2/cl1)/KT1*np.sin(2*bLL) ) \
             -c12*( np.cos(bLL) + 1j*rho1*omega*cl1/KN1
                    - 2j*rho1*omega*(ct1**2/cl1)/KN1*np.sin(bLL)**2 ) \
             -c13*1j*rho1*omega*(ct1**2/cl1)*np.sin(2*bLL) \
             -c14*( 1j*rho1*omega*cl1
                    - 2j*rho1*omega*(ct1**2/cl1)*np.sin(bLL)**2 )
    M[0,3] = c11*( np.cos(bLT) + 1j*rho1*omega*ct1/KT1*np.cos(2*bLT) ) \
             -c12*( np.sin(bLT) + 1j*rho1*omega*ct1/KN1*np.sin(2*bLT) ) \
             +c13*1j*rho1*omega*ct1*np.cos(2*bLT) \
             -c14*1j*rho1*omega*ct1*np.sin(2*bLT)

    # row 2
    M[1,0] = ( -np.cos(aLL) - 1j*rho3*omega*cl3/KN2
                + 2j*rho3*omega*(ct3**2/cl3)/KN2*np.sin(aLL)**2 ) * np.exp(L3)
    M[1,1] = ( np.sin(aLT) + 1j*rho3*omega*ct3*np.sin(2*aLT)/KN2 ) * np.exp(T3)
    c21=c22=c23=c24=1.0
    M[1,2] = -c21*( np.sin(bLL) + 1j*rho1*omega*(ct1**2/cl1)/KT1*np.sin(2*bLL) ) \
             -c22*( np.cos(bLL) + 1j*rho1*omega*cl1/KN1
                    - 2j*rho1*omega*(ct1**2/cl1)/KN1*np.sin(bLL)**2 ) \
             -c23*1j*rho1*omega*(ct1**2/cl1)*np.sin(2*bLL) \
             -c24*( 1j*rho1*omega*cl1
                    - 2j*rho1*omega*(ct1**2/cl1)*np.sin(bLL)**2 )
    M[1,3] = c21*( np.cos(bLT) + 1j*rho1*omega*ct1/KT1*np.cos(2*bLT) ) \
             -c22*( np.sin(bLT) + 1j*rho1*omega*ct1/KN1*np.sin(2*bLT) ) \
             +c23*1j*rho1*omega*ct1*np.cos(2*bLT) \
             -c24*1j*rho1*omega*ct1*np.sin(2*bLT)

    # row 3
    M[2,0] = -1j*rho3*omega*(ct3**2/cl3)*np.sin(2*aLL) * np.exp(L3)
    M[2,1] = -1j*rho3*omega*ct3*np.cos(2*aLT) * np.exp(T3)
    c31=c32=c33=c34=1.0
    M[2,2] = -c31*( np.sin(bLL) + 1j*rho1*omega*(ct1**2/cl1)/KT1*np.sin(2*bLL) ) \
             -c32*( np.cos(bLL) + 1j*rho1*omega*cl1/KN1
                    - 2j*rho1*omega*(ct1**2/cl1)/KN1*np.sin(bLL)**2 ) \
             -c33*1j*rho1*omega*(ct1**2/cl1)*np.sin(2*bLL) \
             -c34*( 1j*rho1*omega*cl1
                    - 2j*rho1*omega*(ct1**2/cl1)*np.sin(bLL)**2 )
    M[2,3] = c31*( np.cos(bLT) + 1j*rho1*omega*ct1/KT1*np.cos(2*bLT) ) \
             -c32*( np.sin(bLT) + 1j*rho1*omega*ct1/KN1*np.sin(2*bLT) ) \
             +c33*1j*rho1*omega*ct1*np.cos(2*bLT) \
             -c34*1j*rho1*omega*ct1*np.sin(2*bLT)

    # row 4
    M[3,0] = ( 1j*rho3*omega*cl3
                - 2j*rho3*omega*(ct3**2/cl3)*np.sin(aLL)**2 ) * np.exp(L3)
    M[3,1] = -1j*rho3*omega*ct3*np.sin(2*aLT) * np.exp(T3)
    c41=c42=c43=c44=1.0
    M[3,2] = -c41*( np.sin(bLL) + 1j*rho1*omega*(ct1**2/cl1)/KT1*np.sin(2*bLL) ) \
             -c42*( np.cos(bLL) + 1j*rho1*omega*cl1/KN1
                    - 2j*rho1*omega*(ct1**2/cl1)/KN1*np.sin(bLL)**2 ) \
             -c43*1j*rho1*omega*(ct1**2/cl1)*np.sin(2*bLL) \
             -c44*( 1j*rho1*omega*cl1
                    - 2j*rho1*omega*(ct1**2/cl1)*np.sin(bLL)**2 )
    M[3,3] = c41*( np.cos(bLT) + 1j*rho1*omega*ct1/KT1*np.cos(2*bLT) ) \
             -c42*( np.sin(bLT) + 1j*rho1*omega*ct1/KN1*np.sin(2*bLT) ) \
             +c43*1j*rho1*omega*ct1*np.cos(2*bLT) \
             -c44*1j*rho1*omega*ct1*np.sin(2*bLT)

    # ---- 右端向量 N ----
    N = np.zeros(4, dtype=complex)
    N[0] = ( -np.sin(aLL) + 1j*rho3*omega*(ct3**2/cl3)*np.sin(2*aLL)/KT2 ) * np.exp(-L3)
    N[1] = ( -np.cos(aLL) + 1j*rho3*omega*cl3/KN2
              - 2j*rho3*omega*(ct3**2/cl3)*np.sin(aLL)**2/KN2 ) * np.exp(-L3)
    N[2] = -1j*rho3*omega*(ct3**2/cl3)*np.sin(2*aLL) * np.exp(-L3)
    N[3] = ( -1j*rho3*omega*cl3
              + 2j*rho3*omega*(ct3**2/cl3)*np.sin(aLL)**2 ) * np.exp(-L3)

    return M, N

def RLL(alpha):
    """返回纵波→纵波反射系数"""
    M, N = build_system(alpha)
    try:
        R = np.linalg.solve(M, N)
        return R[0]          # 第 0 个未知量是 RLL
    except np.linalg.LinAlgError:
        return np.nan

# ---------------- 扫描入射角 -----------------
alpha_deg = np.linspace(0, 89.5, 500)
rll       = np.zeros_like(alpha_deg, dtype=complex)

for i, a in enumerate(alpha_deg):
    rll[i] = RLL(np.radians(a))

# ---------------- 绘图 ----------------------
plt.figure(figsize=(5,3))
plt.plot(alpha_deg, np.abs(rll), label='|R_LL|')
plt.xlabel('incident angle α (deg)')
plt.ylabel('|R_LL|')
plt.title('Reflection coefficient vs incident angle (BIC)')
plt.grid(True)
plt.tight_layout()
plt.show()