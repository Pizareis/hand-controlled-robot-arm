"""
DH parametrelerinden otomatik olarak MuJoCo modeli (MJCF/XML) üretir.

Böylece simülasyondaki robot, kinematik.py'deki matematikle birebir aynı
geometriye sahip olur. Her gövde (body) bir DH çerçevesine karşılık gelir:
  - eklem: gövdenin z ekseni etrafında döner  -> Rz(theta)
  - bir sonraki gövde (a, 0, d) konumunda     -> Tz(d) * Tx(a)
  - ve x ekseni etrafında alpha kadar dönük    -> Rx(alpha)
"""

import numpy as np
from kinematik import UR5_DH, EKLEM_SINIRLARI

RENKLER = ["0.25 0.25 0.28 1", "0.95 0.55 0.10 1", "0.75 0.75 0.78 1",
           "0.95 0.55 0.10 1", "0.75 0.75 0.78 1", "0.95 0.55 0.10 1"]


def _f(x):
    return f"{x:.10f}"


def mjcf_olustur(dh=UR5_DH, sinirlar=EKLEM_SINIRLARI, tutucu=False,
                 hedef_isareti=False) -> str:
    """
    tutucu        : True ise uca iki parmaklı basit bir tutucu (gripper) eklenir
    hedef_isareti : True ise hedef noktayı gösteren yeşil bir küre eklenir
    """
    n = len(dh["d"])
    govdeler = ""
    kapanis = ""
    for i in range(n):
        d, a, alpha = dh["d"][i], dh["a"][i], dh["alpha"][i]
        lo, hi = sinirlar[i]
        r = 0.045 - 0.004 * i  # uca doğru incelen kol
        geom = f'<geom type="cylinder" size="{_f(r*1.15)} {_f(r*0.9)}" rgba="{RENKLER[i]}"/>\n'
        if abs(d) > 1e-9:
            geom += (f'<geom type="capsule" fromto="0 0 0 0 0 {_f(d)}" '
                     f'size="{_f(r)}" rgba="{RENKLER[i]}"/>\n')
        if abs(a) > 1e-9:
            geom += (f'<geom type="capsule" fromto="0 0 {_f(d)} {_f(a)} 0 {_f(d)}" '
                     f'size="{_f(r)}" rgba="{RENKLER[i]}"/>\n')
        govdeler += (
            f'<body name="link{i+1}">\n'
            f'<joint name="eklem{i+1}" type="hinge" axis="0 0 1" '
            f'range="{_f(lo)} {_f(hi)}" damping="2"/>\n'
            f'{geom}'
            f'<body name="cerceve{i+1}" pos="{_f(a)} 0 {_f(d)}" '
            f'quat="{_f(np.cos(alpha/2))} {_f(np.sin(alpha/2))} 0 0">\n'
        )
        kapanis = "</body>\n</body>\n" + kapanis

    uc = ('<site name="uc_nokta" size="0.012" rgba="1 0 0 1"/>\n'
          '<geom type="box" size="0.03 0.012 0.01" pos="0 0 0.01" rgba="0.2 0.2 0.2 1"/>\n')

    if tutucu:
        # İki parmak; kayar eklemle merkeze doğru kapanır (0: açık, 0.025 m: kapalı)
        uc += (
            '<geom type="box" size="0.05 0.015 0.012" pos="0 0 0.022" rgba="0.2 0.2 0.2 1"/>\n'
            '<body name="parmak_sol" pos="0 0 0.034" quat="0.7071068 0 0 0.7071068">\n'
            '<joint name="parmak_sol" type="slide" axis="1 0 0" range="-0.025 0" damping="5"/>\n'
            '<geom type="box" size="0.006 0.012 0.03" pos="0.035 0 0.03" rgba="0.95 0.55 0.1 1"/>\n'
            '</body>\n'
            '<body name="parmak_sag" pos="0 0 0.034" quat="0.7071068 0 0 0.7071068">\n'
            '<joint name="parmak_sag" type="slide" axis="1 0 0" range="0 0.025" damping="5"/>\n'
            '<geom type="box" size="0.006 0.012 0.03" pos="-0.035 0 0.03" rgba="0.95 0.55 0.1 1"/>\n'
            '</body>\n')

    # Motor kazançları: kp = sertlik, kv = sönüm. Değerler aşım (overshoot) olmayacak
    # şekilde basamak yanıtı testiyle seçildi: büyük eklemler ~0.09 s, bilek ~0.045 s.
    kazanclar = [(3000, 130)] * 3 + [(3000, 60)] * (n - 3)
    aktuatorler = "".join(
        f'<position name="motor{i+1}" joint="eklem{i+1}" kp="{kazanclar[i][0]}" '
        f'kv="{kazanclar[i][1]}" ctrlrange="-6.2832 6.2832"/>\n' for i in range(n))
    if tutucu:
        aktuatorler += ('<position name="tutucu_sol" joint="parmak_sol" kp="200" ctrlrange="-0.025 0"/>\n'
                        '<position name="tutucu_sag" joint="parmak_sag" kp="200" ctrlrange="0 0.025"/>\n')

    hedef = ('<body name="hedef" mocap="true">'
             '<geom type="sphere" size="0.018" rgba="0.1 0.9 0.2 0.45"/></body>'
             if hedef_isareti else "")

    return f"""
<mujoco model="ur5_dh">
  <compiler angle="radian"/>
  <option gravity="0 0 0" timestep="0.002" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/>
  </visual>
  <asset>
    <texture name="gok" type="skybox" builtin="gradient" rgb1="0.6 0.75 0.9" rgb2="0.95 0.95 1" width="256" height="256"/>
    <texture name="zemin" type="2d" builtin="checker" rgb1="0.85 0.85 0.85"
             rgb2="0.75 0.75 0.75" width="512" height="512"/>
    <material name="zemin" texture="zemin" texrepeat="8 8"/>
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <light pos="1 1 2" dir="-1 -1 -2" diffuse="0.4 0.4 0.4"/>
    <geom type="plane" size="1.5 1.5 0.1" material="zemin"/>
    <site name="taban_cerceve" size="0.01" rgba="0 0 1 1"/>
    {hedef}
    {govdeler}{uc}{kapanis}
  </worldbody>
  <actuator>
    {aktuatorler}
  </actuator>
</mujoco>
"""


if __name__ == "__main__":
    with open("ur5_dh.xml", "w", encoding="utf-8") as f:
        f.write(mjcf_olustur())
    print("ur5_dh.xml oluşturuldu.")
