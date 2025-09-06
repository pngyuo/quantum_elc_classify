import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.optimize import minimize_scalar

# 1. 读取数据
data = pd.read_csv("男_填充后_已筛选_异常值处理后.csv")
bmi_data = data['孕妇BMI'].values.reshape(-1, 1)


# 2. 改进的聚类数确定方法
def determine_optimal_clusters(data, max_k=8):
    """
    综合考虑肘部法则和轮廓系数确定最佳聚类数
    """
    inertias = []
    silhouette_scores = []
    k_range = range(2, max_k + 1)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data)

        inertias.append(kmeans.inertia_)

        # 只有当k>1时才能计算轮廓系数
        if k > 1:
            silhouette_scores.append(silhouette_score(data, labels))
        else:
            silhouette_scores.append(0)

    # 计算肘部法则的"肘点" - 使用二阶差分找到拐点
    inertia_diff = np.diff(inertias)
    inertia_diff2 = np.diff(inertia_diff)
    elbow_point = np.argmin(inertia_diff2) + 3  # 加3是因为二阶差分少了两个点

    # 找到轮廓系数最高的点
    best_silhouette = np.argmax(silhouette_scores) + 2  # 加2是因为k从2开始

    # 综合考虑两个指标，取平均值并四舍五入
    optimal_k = round((elbow_point + best_silhouette) / 2)
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from scipy.optimize import minimize_scalar

    # 1. 读取数据
    data = pd.read_csv("男_填充后_已筛选_异常值处理后.csv")
    bmi_data = data['孕妇BMI'].values.reshape(-1, 1)

    # 2. 改进的聚类数确定方法
    def determine_optimal_clusters(data, max_k=8):
        """
        综合考虑肘部法则和轮廓系数确定最佳聚类数
        """
        inertias = []
        silhouette_scores = []
        k_range = range(2, max_k + 1)

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(data)

            inertias.append(kmeans.inertia_)

            # 只有当k>1时才能计算轮廓系数
            if k > 1:
                silhouette_scores.append(silhouette_score(data, labels))
            else:
                silhouette_scores.append(0)

        # 计算肘部法则的"肘点" - 使用二阶差分找到拐点
        inertia_diff = np.diff(inertias)
        inertia_diff2 = np.diff(inertia_diff)
        elbow_point = np.argmin(inertia_diff2) + 3  # 加3是因为二阶差分少了两个点

        # 找到轮廓系数最高的点
        best_silhouette = np.argmax(silhouette_scores) + 2  # 加2是因为k从2开始

        # 综合考虑两个指标，取平均值并四舍五入
        optimal_k = round((elbow_point + best_silhouette) / 2)



