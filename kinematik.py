"""
İleri kinematik (Forward Kinematics) - Denavit-Hartenberg (DH) yöntemi.

Eklem açıları (theta1..theta6) verilince robotun uç noktasının (end-effector)
konumunu ve yönelimini hesaplar. Hiçbir hazır robotik kütüphanesi kullanılmaz,
sadece NumPy ile matris çarpımı.

Standart DH dönüşümü (eklem i için):
    T_i = Rz(theta_i) * Tz(d_i) * Tx(a_i) * Rx(alpha_i)

Taban -> uç dönüşümü:
    T_0_6 = T_1 * T_2 * T_3 * T_4 * T_5 * T_6
"""

import numpy as np

# ---------------------------------------------------------------------------
# Robot parametreleri: Universal Robots UR5 (yayınlanmış standart DH değerleri)
# Birimler: metre ve radyan
# ---------------------------------------------------------------------------
UR5_DH = {
    #        d          a          alpha
    "d":     [0.089159, 0.0,      0.0,      0.10915,  0.09465,  0.0823],
    "a":     [0.0,     -0.425,   -0.39225,  0.0,      0.0,      0.0],
    "alpha": [np.pi/2,  0.0,      0.0,      np.pi/2, -np.pi/2,  0.0],
}

# Eklem sınırları (radyan) - UR5 tüm eklemlerde ±360°
EKLEM_SINIRLARI = [(-2 * np.pi, 2 * np.pi)] * 6


def dh_matrisi(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Tek bir eklem için 4x4 homojen dönüşüm matrisi (standart DH)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def ileri_kinematik(thetalar, dh=UR5_DH, tum_cerceveler=False):
    """
    Eklem açılarından uç noktanın 4x4 dönüşüm matrisini hesaplar.

    Parametreler
    ------------
    thetalar : 6 elemanlı eklem açıları (radyan)
    dh       : DH parametre sözlüğü
    tum_cerceveler : True ise her eklemin çerçevesini liste olarak döndürür
                     (çizim ve hata analizi için kullanışlı)

    Dönüş
    -----
    T (4x4) ya da [T_0_0, T_0_1, ..., T_0_6]
    """
    T = np.eye(4)
    cerceveler = [T.copy()]
    for i, theta in enumerate(thetalar):
        T = T @ dh_matrisi(theta, dh["d"][i], dh["a"][i], dh["alpha"][i])
        cerceveler.append(T.copy())
    return cerceveler if tum_cerceveler else T


def konum_ve_euler(T: np.ndarray):
    """4x4 matristen konum (m) ve ZYX Euler açılarını (derece) çıkarır."""
    konum = T[:3, 3]
    R = T[:3, :3]
    # ZYX (yaw-pitch-roll)
    pitch = np.arcsin(-np.clip(R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-9:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    return konum, np.degrees([roll, pitch, yaw])


if __name__ == "__main__":
    # Hızlı örnek: tüm eklemler 0 iken uç nokta nerede?
    np.set_printoptions(precision=4, suppress=True)
    for aci in ([0, 0, 0, 0, 0, 0], [0, -np.pi/2, 0, -np.pi/2, 0, 0]):
        T = ileri_kinematik(aci)
        p, e = konum_ve_euler(T)
        print(f"Eklemler (derece): {np.degrees(aci).round(1)}")
        print(f"  Uç konum (m)   : {p}")
        print(f"  Roll/Pitch/Yaw : {e.round(2)}\n")
