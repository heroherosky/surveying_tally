import numpy as np

def calculate_absolute_altitudes_with_confidence(measurements, known_altitudes):
    """
    複数の測量点間の相対高度データと、複数の絶対高度データから、
    各測量点の絶対高度と、その信頼度（標準偏差）を最小二乗法で計算する。

    Args:
        measurements (list): (p1, p2, rel_alt)のタプルリスト。
        known_altitudes (list): (index, value)のタプルリスト。

    Returns:
        tuple:
            - numpy.ndarray: 各地点の絶対高度
            - numpy.ndarray: 各地点の高度の標準偏差（信頼度）
    """
    all_points = set()
    for p1, p2, _ in measurements:
        all_points.add(p1)
        all_points.add(p2)
    for index, _ in known_altitudes:
        all_points.add(index)
    
    num_points = len(all_points)
    if not all_points:
        return np.array([]), np.array([])
    
    point_map = {point: i for i, point in enumerate(sorted(list(all_points)))}
    
    num_total_measurements = len(measurements) + len(known_altitudes)
    A = np.zeros((num_total_measurements, num_points))
    b = np.zeros(num_total_measurements)
    
    row = 0
    for p1, p2, rel_alt in measurements:
        A[row, point_map[p2]] = 1
        A[row, point_map[p1]] = -1
        b[row] = rel_alt
        row += 1
    
    for index, value in known_altitudes:
        A[row, point_map[index]] = 1
        b[row] = value
        row += 1
    
    # 線形最小二乗法で解を求める
    altitudes, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    
    # 共分散行列の計算
    # 観測誤差の分散 (s^2) を推定
    num_unknowns = num_points
    degrees_of_freedom = num_total_measurements - num_unknowns
    if degrees_of_freedom > 0:
        residual_sum_of_squares = residuals[0] if residuals.size > 0 else 0
        sigma_squared = residual_sum_of_squares / degrees_of_freedom
    else:
        sigma_squared = 1.0 # 自由度が0以下の場合、単位分散を仮定
    
    # (A^T A)^-1 を計算
    cov_matrix = np.linalg.inv(A.T @ A) * sigma_squared
    
    # 標準偏差を計算 (対角成分の平方根)
    standard_deviations = np.sqrt(np.diag(cov_matrix))
    
    # 結果を元の地点インデックスに対応させる
    result_altitudes = np.zeros(max(all_points) + 1)
    result_std_devs = np.zeros(max(all_points) + 1)
    
    for point, i in point_map.items():
        result_altitudes[point] = altitudes[i]
        result_std_devs[point] = standard_deviations[i]
        
    return result_altitudes, result_std_devs

# --- スクリプトの使用例 ---
if __name__ == '__main__':
    relative_altitudes = [
        (0, 1, 10.0),
        (1, 2, 5.0),
        (0, 2, 16.0),
        (1, 3, 7.0),
        (2, 3, 2.0),
    ]

    known_altitudes_with_errors = [
        (0, 0.5),
        (3, 17.5),
    ]

    absolute_altitudes, std_devs = calculate_absolute_altitudes_with_confidence(
        relative_altitudes,
        known_altitudes_with_errors
    )
    
    print("計算された絶対高度と信頼度（標準偏差）:")
    for i in range(len(absolute_altitudes)):
        if i in {0, 1, 2, 3}: # 例示のために存在する地点のみ出力
             print(f"地点 {i}: 高度={absolute_altitudes[i]:.2f} m, 信頼度(標準偏差)={std_devs[i]:.4f} m")