"""
Ters kinematik (Inverse Kinematics) - Sayısal çözüm.

Soru: Uç noktanın ulaşması gereken konum ve yönelim belli. Eklem açıları ne olmalı?

Yöntem: Sönümlü en küçük kareler (Damped Least Squares / Levenberg-Marquardt)
  1) Şu anki açılarla ileri kinematiği hesapla, hedefe olan hatayı (e) bul.
  2) Geometrik Jacobian'ı (J) hesapla: eklemlerdeki küçük değişimin uç noktayı
     nasıl hareket ettirdiğini gösteren 6x6 matris.
  3) Açıları güncelle:  dq = J^T (J J^T + λ² I)^-1 e
     λ (sönüm) tekil noktalara yaklaşınca dev adımlar atılmasını engeller.
  4) Hata yeterince küçülene kadar tekrarla.
"""

import numpy as np
from kinematik import ileri_kinematik, UR5_DH

HAZIR_DURUS = np.array([0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0])


def jacobian(q, dh=UR5_DH):
    """
    Geometrik Jacobian (6x6). Döner eklem i için:
        doğrusal kısım:  z_(i-1) x (p_uç - p_(i-1))
        açısal kısım:    z_(i-1)
    """
    cerceveler = ileri_kinematik(q, dh, tum_cerceveler=True)
    p_uc = cerceveler[-1][:3, 3]
    J = np.zeros((6, len(q)))
    for i in range(len(q)):
        z = cerceveler[i][:3, 2]
        p = cerceveler[i][:3, 3]
        J[:3, i] = np.cross(z, p_uc - p)
        J[3:, i] = z
    return J


def yonelim_hatasi(R_simdiki, R_hedef):
    """İki dönme matrisi arasındaki farkı 3 elemanlı vektör olarak verir."""
    return 0.5 * sum(np.cross(R_simdiki[:, k], R_hedef[:, k]) for k in range(3))


def asagi_bakan_yonelim(yaw=np.pi/2):
    """Aleti dik aşağı baktıran dönme matrisi; yaw ile dikey eksen etrafında döner."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Rx_pi = np.diag([1.0, -1.0, -1.0])
    return Rz @ Rx_pi


def ters_kinematik(p_hedef, R_hedef=None, q_baslangic=None, maks_iter=200,
                   tol_konum=1e-4, tol_yonelim=1e-3, sonum=0.05, maks_adim=0.3,
                   dh=UR5_DH):
    """
    Parametreler
    ------------
    p_hedef     : hedef konum (m), 3 eleman
    R_hedef     : hedef yönelim (3x3). None ise sadece konum çözülür.
    q_baslangic : başlangıç tahmini. Gerçek zamanlı kontrolde bir önceki
                  çözümü vermek kolun ani zıplamasını engeller.

    Dönüş
    -----
    q, basarili (bool), bilgi (dict: iterasyon, konum_hatasi_mm, yonelim_hatasi_derece)
    """
    q = np.array(HAZIR_DURUS if q_baslangic is None else q_baslangic, dtype=float)
    p_hedef = np.asarray(p_hedef, dtype=float)
    sadece_konum = R_hedef is None

    for it in range(1, maks_iter + 1):
        T = ileri_kinematik(q, dh)
        e_p = p_hedef - T[:3, 3]
        e_o = np.zeros(3) if sadece_konum else yonelim_hatasi(T[:3, :3], R_hedef)

        if np.linalg.norm(e_p) < tol_konum and np.linalg.norm(e_o) < tol_yonelim:
            break

        J = jacobian(q, dh)
        if sadece_konum:
            J, e = J[:3], e_p
        else:
            e = np.concatenate([e_p, e_o])

        JJt = J @ J.T
        dq = J.T @ np.linalg.solve(JJt + sonum**2 * np.eye(len(e)), e)

        # Tek adımda aşırı büyük dönüşü sınırla (kararlılık için)
        n = np.abs(dq).max()
        if n > maks_adim:
            dq *= maks_adim / n
        q = q + dq

    # Açıları -π..π aralığına getir
    q = (q + np.pi) % (2 * np.pi) - np.pi

    T = ileri_kinematik(q, dh)
    hata_p = np.linalg.norm(p_hedef - T[:3, 3])
    hata_o = 0.0 if sadece_konum else np.linalg.norm(yonelim_hatasi(T[:3, :3], R_hedef))
    basarili = hata_p < 10 * tol_konum and hata_o < 10 * tol_yonelim
    return q, basarili, {"iterasyon": it,
                         "konum_hatasi_mm": hata_p * 1000,
                         "yonelim_hatasi_derece": np.degrees(hata_o)}


if __name__ == "__main__":
    # Test: Rastgele açılardan ulaşılabilir hedefler üret, IK ile geri bul.
    import time
    rng = np.random.default_rng(0)
    N = 500
    basari, iterler, hatalar, sureler = 0, [], [], []
    for _ in range(N):
        q_gercek = rng.uniform(-np.pi, np.pi, 6)
        T = ileri_kinematik(q_gercek)
        # Başlangıç tahmini: gerçek çözümün yakınında ama farklı (±0.5 rad)
        q0 = q_gercek + rng.uniform(-0.5, 0.5, 6)
        t0 = time.perf_counter()
        q, ok, bilgi = ters_kinematik(T[:3, 3], T[:3, :3], q0)
        sureler.append((time.perf_counter() - t0) * 1000)
        basari += ok
        iterler.append(bilgi["iterasyon"])
        hatalar.append(bilgi["konum_hatasi_mm"])

    print("=" * 55)
    print(f" Ters kinematik testi ({N} rastgele hedef, konum + yönelim)")
    print("=" * 55)
    print(f" Başarı oranı       : %{100 * basari / N:.1f}")
    print(f" Ortalama iterasyon : {np.mean(iterler):.1f}")
    print(f" Medyan konum hatası: {np.median(hatalar):.2e} mm")
    print(f" Ortalama süre      : {np.mean(sureler):.2f} ms / çözüm")
    print("=" * 55)
