"""Kurulum testi: basit 2 eklemli bir kol MuJoCo penceresinde acilir."""
import mujoco
import mujoco.viewer
import numpy as np

print("MuJoCo surumu:", mujoco.__version__)
print("NumPy surumu:", np.__version__)

XML = """
<mujoco model="test_kol">
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <body name="taban" pos="0 0 0.05">
      <geom type="cylinder" size="0.08 0.05" rgba="0.2 0.2 0.2 1"/>
      <body name="kol1" pos="0 0 0.05">
        <joint name="eklem1" type="hinge" axis="0 0 1" damping="0.5"/>
        <joint name="eklem2" type="hinge" axis="0 1 0" damping="0.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.4" size="0.03" rgba="0.9 0.5 0.1 1"/>
        <body name="kol2" pos="0 0 0.4">
          <joint name="eklem3" type="hinge" axis="0 1 0" damping="0.5"/>
          <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.025" rgba="0.1 0.5 0.9 1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
print("Model yuklendi. Pencere aciliyor... (kapatmak icin pencereyi kapat)")
mujoco.viewer.launch(model, data)
