"""
El hareketiyle robot kol kontrolü (teleoperasyon).

Akış (her kamera karesinde):
  kamera -> MediaPipe el takibi -> el konumu/boyutu/açısı -> robot çalışma alanında hedef
         -> ters kinematik -> eklem motorları -> MuJoCo simülasyonu

Kontroller:
  - Elini sağa/sola, yukarı/aşağı hareket ettir  -> kol aynı yönde hareket eder
  - Elini kameraya yaklaştır / uzaklaştır       -> kol ileri / geri gider
  - Elini çevir (saat yönü / tersi)             -> tutucu dikey eksende döner
  - Başparmak ile işaret parmağını birleştir    -> tutucu kapanır (pinch)
  - Kamera penceresinde:  Q = çıkış,  R = kolu başlangıç duruşuna al

Kullanım:  python el_ile_kontrol.py            (varsayılan kamera)
           python el_ile_kontrol.py --kamera 1 (ikinci kamera)
"""

import argparse
import os
import time
import urllib.request

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from kinematik import ileri_kinematik
from model import mjcf_olustur
from ters_kinematik import HAZIR_DURUS, asagi_bakan_yonelim, ters_kinematik

# ---------------------------------------------------------------------------
# Ayarlar (kendi kamerana / ortamına göre değiştirebilirsin)
# ---------------------------------------------------------------------------
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_DOSYA = os.path.join("modeller", "hand_landmarker.task")

# Robotun güvenli çalışma alanı (metre). ters_kinematik testinde tamamı ulaşılabilir.
X_YAKIN, X_UZAK = -0.30, -0.60      # el kameraya yaklaşınca X_UZAK'a gider
Y_MIN, Y_MAX = -0.35, 0.15
Z_MIN, Z_MAX = 0.12, 0.50

# Görüntüde aktif bölge (bu kutunun dışı çalışma alanının kenarına sabitlenir)
AKTIF_U = (0.15, 0.85)              # yatay (0 = sol, 1 = sağ)
AKTIF_V = (0.15, 0.85)              # dikey (0 = üst, 1 = alt)
EL_BOYUTU = (0.12, 0.30)            # avuç boyu / görüntü yüksekliği: (uzak, yakın)

YAW_ORTA = np.pi / 2                # tutucunun varsayılan dönüş açısı
YAW_SINIR = 1.0                     # el çevirmeyle en fazla ±1 rad (~57°) dönüş
YAW_YONU = -1.0                     # dönüş ters geliyorsa +1.0 yap

PINCH_KAPAT, PINCH_AC = 0.35, 0.50  # histerezis: titremeyi önler
# One Euro filtresi: el yavaşken çok süzer (titreme yok), hızlıyken az süzer (gecikme yok)
FILTRE_MIN_KESIM = 1.0              # Hz; küçültürsen durağan haldeki titreme azalır
FILTRE_BETA = 8.0                   # büyütürsen hızlı harekette gecikme azalır

# MediaPipe el iskeleti bağlantıları (çizim için)
EL_BAGLANTILARI = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                   (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                   (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def _esle(deger, kaynak, hedef):
    """deger'i kaynak aralığından hedef aralığına doğrusal taşır ve sınırlar."""
    t = np.clip((deger - kaynak[0]) / (kaynak[1] - kaynak[0]), 0.0, 1.0)
    return hedef[0] + t * (hedef[1] - hedef[0])


def _aci_sar(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# 1) El takibi
# ---------------------------------------------------------------------------
class ElTakipci:
    def __init__(self):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import mediapipe as mp
        self._mp = mp

        if not os.path.exists(MODEL_DOSYA):
            os.makedirs(os.path.dirname(MODEL_DOSYA), exist_ok=True)
            print("El takip modeli indiriliyor (~8 MB, sadece ilk seferde)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_DOSYA)

        secenekler = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_DOSYA),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(secenekler)
        self._son_ms = -1

    def isle(self, kare_bgr):
        """El bulunursa ölçümleri sözlük olarak döndürür, yoksa None."""
        h, w = kare_bgr.shape[:2]
        rgb = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2RGB)
        goruntu = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ms = max(int(time.monotonic() * 1000), self._son_ms + 1)  # artan zaman damgası
        self._son_ms = ms
        sonuc = self.landmarker.detect_for_video(goruntu, ms)
        if not sonuc.hand_landmarks:
            return None

        lm = sonuc.hand_landmarks[0]
        # Piksel ölçeğine çevir (en-boy oranı bozulmasın), sonra yüksekliğe böl
        p = np.array([[n.x * w, n.y * h] for n in lm]) / h
        avuc = p[[0, 5, 9, 13, 17]].mean(axis=0)
        boyut = np.linalg.norm(p[9] - p[0])                 # bilek -> orta parmak kökü
        pinch = np.linalg.norm(p[4] - p[8]) / max(boyut, 1e-6)
        v = p[17] - p[5]                                    # işaret kökü -> serçe kökü
        aci = np.arctan2(v[1], v[0])
        return {"u": avuc[0] * h / w, "v": avuc[1], "boyut": boyut,
                "pinch": pinch, "aci": aci,
                "noktalar": [(int(n.x * w), int(n.y * h)) for n in lm]}


# ---------------------------------------------------------------------------
# One Euro filtresi (Casiez ve ark., CHI 2012)
# ---------------------------------------------------------------------------
class OneEuroFiltre:
    """Hıza göre kesim frekansını ayarlayan alçak geçiren filtre."""

    def __init__(self, min_kesim=1.0, beta=0.0, turev_kesim=1.0):
        self.min_kesim, self.beta, self.turev_kesim = min_kesim, beta, turev_kesim
        self.x = self.dx = self.t = None

    @staticmethod
    def _alfa(kesim, dt):
        tau = 1.0 / (2 * np.pi * kesim)
        return 1.0 / (1.0 + tau / dt)

    def sifirla(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alfa(self.turev_kesim, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        kesim = self.min_kesim + self.beta * np.linalg.norm(self.dx)
        a = self._alfa(kesim, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


# ---------------------------------------------------------------------------
# 2) El ölçümlerini robot hedefine çevirme
# ---------------------------------------------------------------------------
class HedefEsleyici:
    def __init__(self):
        self.p = None
        self.yaw = YAW_ORTA
        self.tutucu_kapali = False
        self.aci0 = None   # elin "düz" kabul edilen açısı (ilk görüldüğünde alınır)
        self.filtre_p = OneEuroFiltre(FILTRE_MIN_KESIM, FILTRE_BETA)
        self.filtre_yaw = OneEuroFiltre(FILTRE_MIN_KESIM, 0.5)

    def sifirla(self):
        self.p, self.yaw, self.aci0 = None, YAW_ORTA, None
        self.filtre_p.sifirla()
        self.filtre_yaw.sifirla()

    def guncelle(self, el, t=None):
        t = time.monotonic() if t is None else t
        x = _esle(el["boyut"], EL_BOYUTU, (X_YAKIN, X_UZAK))
        y = _esle(el["u"], AKTIF_U, (Y_MIN, Y_MAX))
        z = _esle(el["v"], AKTIF_V, (Z_MAX, Z_MIN))
        self.p = self.filtre_p(np.array([x, y, z]), t)

        if self.aci0 is None:
            self.aci0 = el["aci"]
        fark = np.clip(_aci_sar(el["aci"] - self.aci0), -YAW_SINIR, YAW_SINIR)
        self.yaw = float(self.filtre_yaw(YAW_ORTA + YAW_YONU * fark, t))

        if self.tutucu_kapali and el["pinch"] > PINCH_AC:
            self.tutucu_kapali = False
        elif not self.tutucu_kapali and el["pinch"] < PINCH_KAPAT:
            self.tutucu_kapali = True
        return self.p, self.yaw, self.tutucu_kapali


# ---------------------------------------------------------------------------
# 3) Robot: ters kinematik + simülasyon
# ---------------------------------------------------------------------------
class RobotKontrolcu:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(
            mjcf_olustur(tutucu=True, hedef_isareti=True))
        self.data = mujoco.MjData(self.model)
        self.sifirla()

    def sifirla(self):
        self.q_hedef = HAZIR_DURUS.copy()
        self.data.qpos[:6] = HAZIR_DURUS
        self.data.qvel[:] = 0
        self.data.ctrl[:6] = HAZIR_DURUS
        self.data.ctrl[6:8] = 0
        self.data.mocap_pos[0] = ileri_kinematik(HAZIR_DURUS)[:3, 3]
        mujoco.mj_forward(self.model, self.data)
        self.ik_hata_mm = 0.0

    def hedefe_git(self, p, yaw, tutucu_kapali):
        q, _, bilgi = ters_kinematik(p, asagi_bakan_yonelim(yaw), self.q_hedef,
                                     maks_iter=40)
        # Açı sarmasından kaynaklı 360° zıplamayı önle: önceki çözüme en yakın eşdeğer açı
        q = self.q_hedef + _aci_sar(q - self.q_hedef)
        self.q_hedef = q
        self.ik_hata_mm = bilgi["konum_hatasi_mm"]
        self.data.ctrl[:6] = q
        k = 0.025 if tutucu_kapali else 0.0
        self.data.ctrl[6:8] = [-k, k]
        self.data.mocap_pos[0] = p

    def ilerlet(self, sure_s):
        for _ in range(max(1, int(sure_s / self.model.opt.timestep))):
            mujoco.mj_step(self.model, self.data)


# ---------------------------------------------------------------------------
# 4) Kamera penceresine bilgi çizimi
# ---------------------------------------------------------------------------
def ciz(kare, el, esleyici, robot, fps):
    h, w = kare.shape[:2]
    u0, u1 = int(AKTIF_U[0] * w), int(AKTIF_U[1] * w)
    v0, v1 = int(AKTIF_V[0] * h), int(AKTIF_V[1] * h)
    cv2.rectangle(kare, (u0, v0), (u1, v1), (200, 200, 200), 1)

    if el is not None:
        renk = (0, 0, 255) if esleyici.tutucu_kapali else (0, 220, 0)
        for a, b in EL_BAGLANTILARI:
            cv2.line(kare, el["noktalar"][a], el["noktalar"][b], renk, 2)
        for pt in el["noktalar"]:
            cv2.circle(kare, pt, 3, (255, 255, 255), -1)

    satirlar = [f"FPS: {fps:4.1f}",
                f"El: {'VAR' if el is not None else 'YOK - kol bekliyor'}",
                f"Tutucu: {'KAPALI' if esleyici.tutucu_kapali else 'ACIK'}"]
    if esleyici.p is not None:
        x, y, z = esleyici.p
        satirlar.append(f"Hedef (m): x={x:+.3f} y={y:+.3f} z={z:+.3f}")
        satirlar.append(f"IK hatasi: {robot.ik_hata_mm:.2f} mm")
    satirlar.append("Q: cikis   R: sifirla")
    for i, s in enumerate(satirlar):
        cv2.putText(kare, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(kare, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return kare


# ---------------------------------------------------------------------------
# Kamera: Windows'ta bazı kameralar sadece belirli bir yöntemle (backend) görüntü verir
# ---------------------------------------------------------------------------
def kamera_ac(indeks):
    if os.name == "nt":
        yontemler = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("VARSAYILAN", cv2.CAP_ANY)]
    else:
        yontemler = [("VARSAYILAN", cv2.CAP_ANY)]
    for ad, kod in yontemler:
        kamera = cv2.VideoCapture(indeks, kod)
        if not kamera.isOpened():
            print(f"  kamera {indeks} / {ad}: açılamadı")
            continue
        kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(40):  # bazı kameralar ilk karelerde boş döner
            ok, kare = kamera.read()
            if ok and kare is not None:
                print(f"  kamera {indeks} / {ad}: çalışıyor ({kare.shape[1]}x{kare.shape[0]})")
                return kamera
            time.sleep(0.05)
        print(f"  kamera {indeks} / {ad}: açıldı ama görüntü gelmedi")
        kamera.release()
    raise SystemExit(
        f"\nKamera {indeks} görüntü vermedi. Kontrol et:\n"
        "  - Başka bir program (Zoom, Discord, tarayıcı, Kamera uygulaması) kamerayı kullanıyor mu?\n"
        "  - Windows Ayarlar > Gizlilik > Kamera: 'Masaüstü uygulamalarının erişimine izin ver' açık mı?\n"
        "  - Birden fazla kamera varsa:  calistir_el_kontrol.bat --kamera 1")


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0)
    args = ap.parse_args()

    kamera = kamera_ac(args.kamera)

    takipci = ElTakipci()
    esleyici = HedefEsleyici()
    robot = RobotKontrolcu()

    print("Hazır. Elini kameraya göster. Kamera penceresinde Q ile çıkış.\n")
    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        # Kamera robotun arka-yanında: ekrandaki sağ/sol kabaca senin sağ/solunla aynı
        viewer.cam.azimuth = 145
        viewer.cam.elevation = -30
        viewer.cam.distance = 1.5
        viewer.cam.lookat[:] = [-0.40, -0.10, 0.25]

        onceki = time.perf_counter()
        fps = 0.0
        son_iyi_kare = time.perf_counter()
        while viewer.is_running():
            ok, kare = kamera.read()
            if not ok or kare is None:
                if time.perf_counter() - son_iyi_kare > 3.0:
                    print("\nKameradan 3 saniyedir görüntü gelmiyor. Kamerayı büyük ihtimalle "
                          "başka bir program kullanıyor\n(programın başka bir kopyası, "
                          "kayıt uygulamasının webcam özelliği, Zoom, Discord...). "
                          "Onu kapatıp tekrar dene.")
                    break
                time.sleep(0.01)
                continue
            son_iyi_kare = time.perf_counter()
            kare = cv2.flip(kare, 1)  # ayna görüntüsü: sağ elin ekranda da sağda

            el = takipci.isle(kare)
            if el is not None:
                p, yaw, kapali = esleyici.guncelle(el)
                robot.hedefe_git(p, yaw, kapali)

            simdi = time.perf_counter()
            dt = simdi - onceki
            onceki = simdi
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))
            robot.ilerlet(min(dt, 0.1))
            viewer.sync()

            cv2.imshow("El takibi - robot kol kontrolu", ciz(kare, el, esleyici, robot, fps))
            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), ord("Q"), 27):
                break
            if tus in (ord("r"), ord("R")):
                esleyici.sifirla()
                robot.sifirla()

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
