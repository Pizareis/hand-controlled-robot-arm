"""
Doğrulama: Kendi yazdığımız ileri kinematik, MuJoCo'nun hesabıyla aynı mı?

Rastgele 1000 eklem konfigürasyonu üretilir. Her biri için:
  1) kinematik.py ile uç noktanın konumu ve yönelimi hesaplanır,
  2) aynı açılar MuJoCo'ya verilip simülatörün hesapladığı uç konum okunur,
  3) aradaki fark (konum: mm, yönelim: derece) kaydedilir.
"""

import numpy as np
import mujoco
from kinematik import ileri_kinematik
from model import mjcf_olustur

N = 1000
rng = np.random.default_rng(42)

model = mujoco.MjModel.from_xml_string(mjcf_olustur())
data = mujoco.MjData(model)
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "uc_nokta")

konum_hatalari = []
yonelim_hatalari = []

for _ in range(N):
    q = rng.uniform(-np.pi, np.pi, size=6)

    # 1) Bizim hesabımız
    T = ileri_kinematik(q)
    p_biz, R_biz = T[:3, 3], T[:3, :3]

    # 2) MuJoCo'nun hesabı
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    p_mj = data.site_xpos[site_id].copy()
    R_mj = data.site_xmat[site_id].reshape(3, 3)

    # 3) Fark
    konum_hatalari.append(np.linalg.norm(p_biz - p_mj) * 1000)  # mm
    R_fark = R_biz.T @ R_mj
    aci = np.degrees(np.arccos(np.clip((np.trace(R_fark) - 1) / 2, -1, 1)))
    yonelim_hatalari.append(aci)

konum_hatalari = np.array(konum_hatalari)
yonelim_hatalari = np.array(yonelim_hatalari)

satirlar = [
    "=" * 55,
    f" İleri kinematik doğrulaması ({N} rastgele konfigürasyon)",
    "=" * 55,
    f" Konum farkı   - ortalama: {konum_hatalari.mean():.2e} mm, "
    f"en büyük: {konum_hatalari.max():.2e} mm",
    f" Yönelim farkı - ortalama: {yonelim_hatalari.mean():.2e} °,  "
    f"en büyük: {yonelim_hatalari.max():.2e} °",
    "-" * 55,
]
basarili = konum_hatalari.max() < 1e-6 and yonelim_hatalari.max() < 1e-4
satirlar.append(" SONUÇ: " + ("BAŞARILI - hesaplar MuJoCo ile birebir aynı [OK]"
                              if basarili else "HATA - farklar beklenenden büyük [X]"))
satirlar.append("=" * 55)
metin = "\n".join(satirlar)
print(metin)

# Sonucu dosyaya da kaydet (README ve rapor için)
import os
os.makedirs("sonuclar", exist_ok=True)
with open(os.path.join("sonuclar", "dogrulama.txt"), "w", encoding="utf-8") as f:
    f.write(metin + "\n")
print("\nSonuç kaydedildi: sonuclar/dogrulama.txt")
