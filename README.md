# Robot Kol Kinematiği ve El Hareketiyle Kontrol (Teleoperasyon)

6 eksenli bir endüstriyel robot kolun (UR5 geometrisi) kinematiği sıfırdan yazıldı. Kol, kameradan takip edilen el hareketleriyle gerçek zamanlı kontrol ediliyor.
Python, NumPy, MuJoCo, MediaPipe ve OpenCV ile yapıldı.

```
Kamera → MediaPipe el takibi → el konumu / boyutu / açısı → hedef poz
       → ters kinematik (Jacobian, DLS) → eklem motorları → MuJoCo simülasyonu
```

## Şu ana kadar yapılanlar

- [x] **İleri kinematik:** Denavit–Hartenberg (DH) yöntemiyle, hazır robotik kütüphanesi kullanmadan (`kinematik.py`)
- [x] **DH'den otomatik simülasyon modeli:** DH tablosundan MuJoCo XML modeli üretiliyor (`model.py`)
- [x] **Doğrulama:** 1000 rastgele duruşta kendi hesabım ile MuJoCo karşılaştırıldı. En büyük konum farkı ~1e-12 mm (`dogrulama.py`)
- [x] **İnteraktif demo:** Eklemler kaydırıcılarla hareket ettiriliyor, uç noktanın konumu anlık hesaplanıyor (`demo.py`)
- [x] **Ters kinematik:** Geometrik Jacobian ile sönümlü en küçük kareler (DLS) yöntemi. 500 rastgele hedefte %99.6 başarı, çözüm başına ~6 ms (`ters_kinematik.py`)
- [x] **El hareketiyle kontrol:** Elin konumu kolu, dönüşü tutucunun açısını, başparmak ile işaret parmağının birleşmesi (pinch) tutucuyu yönetiyor (`el_ile_kontrol.py`)
- [ ] Nesne alıp bırakma (pick & place) senaryosu
- [ ] Çalışma alanı analizi
- [ ] Peg-in-hole montaj senaryosu
- [ ] Monte Carlo ile eklem hatası → montaj doğruluğu analizi

## Kurulum (Windows)

`kurulum.bat` dosyasına çift tıkla. Sanal ortamı kurar ve gerekli paketleri yükler.

Elle kurmak istersen:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

| Dosya | Ne yapar |
|---|---|
| `calistir_dogrulama.bat` | İleri kinematiği MuJoCo ile karşılaştırır |
| `calistir_demo.bat` | 3D interaktif demo (sağ panel → Control → kaydırıcılar) |
| `calistir_ters_kinematik.bat` | Ters kinematik başarı/hız testi |
| `calistir_el_kontrol.bat` | Kamerayla el takibi ve robot kontrolü |

El takibi için ek paketler: `kurulum_el_takibi.bat` (mediapipe, opencv-python). İlk çalıştırmada el takip modeli (~8 MB) otomatik indirilir.

### El kontrolleri
| Hareket | Robotun tepkisi |
|---|---|
| Eli sağa/sola, yukarı/aşağı götürmek | Kol aynı yönde hareket eder |
| Eli kameraya yaklaştırmak/uzaklaştırmak | Kol ileri/geri gider |
| Eli çevirmek | Tutucu dikey eksende döner |
| Başparmak + işaret parmağı (pinch) | Tutucu kapanır |
| `Q` / `R` (kamera penceresinde) | Çıkış / başlangıç duruşu |

## Yöntem: DH parametreleri (UR5)

| Eklem | d (m) | a (m) | α (rad) |
|---|---|---|---|
| 1 | 0.089159 | 0 | π/2 |
| 2 | 0 | -0.425 | 0 |
| 3 | 0 | -0.39225 | 0 |
| 4 | 0.10915 | 0 | π/2 |
| 5 | 0.09465 | 0 | -π/2 |
| 6 | 0.0823 | 0 | 0 |

Her eklemin dönüşümü: `T_i = Rz(θi) · Tz(di) · Tx(ai) · Rx(αi)`, uç nokta: `T_0_6 = T_1 · T_2 · … · T_6`
