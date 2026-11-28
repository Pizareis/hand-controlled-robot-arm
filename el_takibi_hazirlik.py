"""El takibi için hazırlık: modeli indirir ve paketleri kontrol eder (kamera açmaz)."""
import os
import traceback
import urllib.request

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_DOSYA = os.path.join("modeller", "hand_landmarker.task")

rapor = []
try:
    import mediapipe as mp
    import cv2
    rapor.append(f"mediapipe {mp.__version__}, opencv {cv2.__version__}")

    if not os.path.exists(MODEL_DOSYA):
        os.makedirs("modeller", exist_ok=True)
        print("Model indiriliyor...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_DOSYA)
    rapor.append(f"model: {os.path.getsize(MODEL_DOSYA)} bayt")

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    secenek = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_DOSYA),
        running_mode=vision.RunningMode.VIDEO, num_hands=1)
    lm = vision.HandLandmarker.create_from_options(secenek)
    import numpy as np
    bos = mp.Image(image_format=mp.ImageFormat.SRGB,
                   data=np.zeros((480, 640, 3), dtype=np.uint8))
    sonuc = lm.detect_for_video(bos, 1)
    rapor.append(f"el takip testi: calisiyor (bos goruntude el sayisi: {len(sonuc.hand_landmarks)})")
    rapor.append("DURUM: HAZIR")
except Exception:
    rapor.append("DURUM: HATA")
    rapor.append(traceback.format_exc())

metin = "\n".join(rapor)
print(metin)
os.makedirs("sonuclar", exist_ok=True)
with open(os.path.join("sonuclar", "el_takibi_hazirlik.txt"), "w", encoding="utf-8") as f:
    f.write(metin + "\n")
