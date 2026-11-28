"""
İnteraktif demo: Kolu sağdaki 'Control' panelindeki kaydırıcılarla hareket ettir.

Pencerede:
  - Sağ panel > Control: motor1..motor6 kaydırıcıları (eklem açıları)
  - Fare sol tuş sürükle: kamerayı döndür, sağ tuş: kaydır, tekerlek: yakınlaştır

Terminalde her yarım saniyede bir:
  - eklem açıları, bizim hesapladığımız uç konum, MuJoCo'nun uç konumu ve farkı
"""

import time
import numpy as np
import mujoco
import mujoco.viewer
from kinematik import ileri_kinematik, konum_ve_euler
from model import mjcf_olustur

model = mujoco.MjModel.from_xml_string(mjcf_olustur())
data = mujoco.MjData(model)
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "uc_nokta")

# Başlangıç duruşu (UR5'in klasik "hazır" pozisyonu)
baslangic = np.array([0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0])
data.qpos[:] = baslangic
data.ctrl[:] = baslangic

print("Pencere açılıyor... Sağdaki 'Control' panelinden eklemleri oynat.")
print("Kapatmak için pencereyi kapat.\n")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 2.0
    viewer.cam.elevation = -20
    viewer.cam.azimuth = 135
    son_yazdirma = 0.0
    son_q = None
    while viewer.is_running():
        adim_baslangic = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()

        if time.time() - son_yazdirma > 0.5:
            son_yazdirma = time.time()
            q = data.qpos.copy()
            # Sadece kol hareket ettiyse yazdır
            if son_q is None or np.abs(q - son_q).max() > np.radians(0.5):
                son_q = q
                p_biz, euler = konum_ve_euler(ileri_kinematik(q))
                fark = np.linalg.norm(p_biz - data.site_xpos[site_id]) * 1000
                print(f"Eklemler(°): {np.degrees(q).round(0)}")
                print(f"   Uç konum (m): {p_biz.round(4)}   RPY(°): {euler.round(1)}"
                      f"   MuJoCo farkı: {fark:.1e} mm")

        kalan = model.opt.timestep - (time.time() - adim_baslangic)
        if kalan > 0:
            time.sleep(kalan)
