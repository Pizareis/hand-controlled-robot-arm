"""Hangi kamera numarası ve hangi Windows yöntemi (backend) görüntü veriyor, test eder."""
import os
import time
import cv2

YONTEMLER = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("VARSAYILAN", cv2.CAP_ANY)]
satirlar = []
for idx in range(3):
    for ad, kod in YONTEMLER:
        t0 = time.time()
        k = cv2.VideoCapture(idx, kod)
        acik = k.isOpened()
        basarili = 0
        boyut = None
        if acik:
            for _ in range(30):
                ok, kare = k.read()
                if ok and kare is not None:
                    basarili += 1
                    boyut = kare.shape
                time.sleep(0.03)
        k.release()
        s = (f"kamera {idx} / {ad:10s}: acildi={acik}, okunan kare={basarili}/30, "
             f"boyut={boyut}, sure={time.time() - t0:.1f}s")
        print(s)
        satirlar.append(s)

os.makedirs("sonuclar", exist_ok=True)
with open(os.path.join("sonuclar", "kamera_test.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(satirlar) + "\n")
