# İHA/Drone Görüntülerinden Gerçek Zamanlı Yangın ve İnsan Tespiti

Bu proje, İHA (İnsansız Hava Aracı/Otonom Dronlar) tarafından çekilen aerial (kuş bakışı) video akışları üzerinden derin öğrenme yöntemleri (YOLOv8) kullanılarak **yangın (`fire`)** ve **insan (`person`)** varlığını gerçek zamanlı tespit etmek amacıyla geliştirilmiştir.

> 💻 Modelin gerçek zamanlı C++/Qt masaüstü uygulaması (ONNX Runtime, ~8 ms/kare): [uav-detection-qt](https://github.com/RumeysaYucel17/uav-detection-qt)

---

## İçindekiler
1. [Proje Hakkında ve Amacı](#proje-hakkında-ve-amacı)
2. [Veri Seti Yapısı](#veri-seti-yapısı)
3. [Gereksinimler ve Kurulum](#gereksinimler-ve-kurulum)
4. [Klasör Hiyerarşisi](#klasör-hiyerarşisi)
5. [Kullanım ve Çalıştırma Rehberi](#kullanım-ve-çalıştırma-rehberi)
6. [Deneysel Sonuçlar ve Metrikler](#deneysel-sonuçlar-ve-metrikler)
7. [Çıkarım Hızı (ONNX ve C++/Qt)](#çıkarım-hızı-onnx-ve-cqt)
8. [Sınırlamalar ve Saha Zorlukları](#sınırlamalar-ve-saha-zorlukları)
9. [Gelecek Çalışmalar](#gelecek-çalışmalar)

---

## Proje Hakkında ve Amacı
Arama-kurtarma ve erken ihbar sistemlerinde İHA görüntülerinin işlenmesi kritik öneme sahiptir. Projenin temel hedefleri:
- Alev odaklarının erken safhada tespit edilerek yangın genişlemeden müdahale imkanı sağlanması.
- Afet alanlarında insan varlığının tespit edilerek arama-kurtarma ekiplerine canlı koordinat verilmesi.
- Kuş bakışı açılarda pikselleri küçülen nesnelerin (özellikle insan figurlerinin) düşük güven eşikleri ve sınıf filtreleri ile kaçırılmadan yakalanması.

---

## Veri Seti Yapısı
Projelerdeki veri seti İHA bakış açısından çekilmiş görsellerden derlenmiştir.

- **Toplam Görsel Sayısı:** 4.572
- **Dağılım:**
  - `train/`: 4.362 görüntü (%95.4)
  - `val/`: 175 görüntü (%3.8)
  - `test/`: 35 görüntü (%0.8)
- **Sınıflar (`data.yaml`):**
  - `0`: `fire` (Yangın / Alev)
  - `1`: `person` (İnsan)

- **Dataset:** Projede kullanılan aerial/drone veri setine [Roboflow bağlantısı](https://universe.roboflow.com/persontrain/person-and-fire-detection) üzerinden erişebilirsiniz.

---

## Gereksinimler ve Kurulum

Projenin sorunsuz çalışması için Python 3.8+ ortamında aşağıdaki bağımlılıkların yüklenmesi gerekmektedir:

```bash
pip install ultralytics opencv-python torch torchvision matplotlib
```

---

## Klasör Hiyerarşisi

```text
yolov8-drone-fire-person-detection/
├── egitim.py          # 3 deneyin eğitim betiği (varsayılan: Deney 3)
├── demo.py            # Test görselleri üzerinde toplu çıkarım
├── video_demo.py      # Video üzerinde sınıf bazlı eşikli tespit
├── cam_demo.py        # Canlı kamera (webcam) testi
├── requirements.txt   # Ortam bağımlılıkları
└── dataset/           # Roboflow veri seti (repoya dahil değil)
    ├── data.yaml
    └── train/  val/  test/
```

---

## Kullanım ve Çalıştırma Rehberi

1. Veri setini Roboflow'dan YOLOv8 formatında indirip `dataset/` klasörüne çıkarın.
2. Modeli eğitin (varsayılan olarak en iyi sonuç veren Deney 3 çalışır):
   ```bash
   python egitim.py
   ```
3. Eğitilen modeli test edin:
   ```bash
   python demo.py        # test görselleri → runs/detect/Test_Sonuclari
   python video_demo.py  # test_video.mp4 üzerinde gerçek zamanlı tespit
   python cam_demo.py    # canlı kamera testi (çıkış: q)
   ```

---

## Deneysel Sonuçlar ve Metrikler

3 farklı hipotez doğrultusunda gerçekleştirilen deneylerin sonuçları aşağıdadır:

| Deney | Model | Epoch | Batch | Learning Rate | Optimizer | mAP50 | mAP50-95 | Açıklama / Hipotez |
|---|---|---|---|---|---|---|---|---|
| Deney 1 | YOLOv8n | 30 | 16 | 0.010 | SGD | 0.68 | 0.42 | **Baseline:** Yüksek FPS sağlandı, dikey küçük nesneler kaçırıldı. |
| Deney 2 | YOLOv8s | 30 | 16 | 0.010 | SGD | 0.76 | 0.51 | **Model Büyütme:** Katman derinliği artırıldı, mAP %8 yükseldi. |
| Deney 3 | YOLOv8s | 50 | 16 | 0.005 | SGD | **0.84** | **0.59** | **Optimal Model:** İnce ayarlı LR ile en yüksek başarı yakalandı. |

**PR Eğrisi Değerleri (Deney 3):**

| Sınıf | mAP50 |
|---|---|
| person | %77.6 |
| fire | %66.5 |
| Genel Ortalama (All Classes) | %72.0 |

> **Not:** İki tablodaki değerler farklı veri bölümlerinden ölçülmüştür ve ikisi de doğrudur. Üstteki deney tablosu, eğitim sonunda doğrulama (`val`, 175 görüntü) seti üzerinde raporlanan metrikleri gösterir. PR eğrisi değerleri ise modelin eğitimde hiç görmediği test (`test`, 35 görüntü) seti üzerinde yapılan bağımsız değerlendirmeden alınmıştır. Test setindeki skorun daha düşük olması beklenen bir durumdur ve modelin gerçek saha performansını daha gerçekçi yansıtır.

---

## Çıkarım Hızı (ONNX ve C++/Qt)

"Gerçek zamanlı" iddiasını ölçmek için Deney 3 modeli (YOLOv8s) ONNX formatına çevrildi ve farklı çalışma ortamlarında aynı 35 test görüntüsü üzerinde hız ölçüldü (`benchmark.py`). Donanım: NVIDIA RTX 4060 Laptop GPU, prizde ve Windows *Performans* güç modunda, giriş 640×640.

```bash
python benchmark.py --weights runs/detect/Deney3_YOLOv8s_LR/weights/best.pt --images dataset/test/images --repeats 10
```

| Backend | Preprocess (ms) | Inference (ms) | Postprocess (ms) | End-to-end (ms) | p95 (ms) | FPS |
|---|---|---|---|---|---|---|
| PyTorch FP32 (CUDA) | 2.94 | 6.38 | 1.3 | 11.88 | 16.81 | **84.2** |
| PyTorch FP16 (CUDA) | 2.87 | 6.41 | 1.34 | 11.99 | 16.97 | **83.4** |
| PyTorch FP32 (CPU) | 2.55 | 115.42 | 0.64 | 119.66 | 136.5 | **8.4** |
| ONNX Runtime (CPU) | 3.69 | 56.67 | 1.24 | 63.38 | 66.26 | **15.8** |
| ONNX Runtime DirectML (GPU, inference only) | - | 5.59 | - | - | 5.99 | **178.9** |

C++ tarafında aynı ONNX model, **Qt 6 masaüstü uygulamasında** ONNX Runtime DirectML ile çalıştırıldı: ön işleme + çıkarım + NMS dahil uçtan uca **~8 ms (122–135 FPS)**. Bu, Python/PyTorch hattından (11,9 ms, 84 FPS) yaklaşık 1,5 kat hızlıdır. CPU'da ONNX Runtime, PyTorch'a göre yaklaşık 1,9 kat hızlıdır (15,8 FPS ve 8,4 FPS).

➡ Qt/C++ uygulaması: [uav-detection-qt](https://github.com/RumeysaYucel17/uav-detection-qt)

> TensorRT dönüşümü betikte destekleniyor; ölçüm yapılan bilgisayarda TensorRT kurulu olmadığı için tabloda yer almıyor.

---

## Sınırlamalar ve Saha Zorlukları

- **Aşırı İrtifa ve Piksel Boyutu:** Drone irtifası 50 metre üzerine çıktığında dikey duran insan figürlerinin kapladığı alan 10x10 pikselin altına düşmekte ve yalancı negatif (False Negative) oranı artmaktadır.
- **Optik Görüş Kısıtı ve Duman Örtüsü:** Yangından yükselen yoğun duman örtüsü, alevlerin üzerini kapattığında optik (RGB) kameralar yetersiz kalmaktadır.
- **Arka Plan Çakışmaları:** Gün ışığında parlayan çatı yüzeyleri veya sarı/kırmızı renkteki ekipmanlar zaman zaman yangın sınıfı ile karıştırılabilmektedir.
- **Çözüm Entegrasyonu:** Bu sınırlamaları aşmak adına `video_demo.py` içerisinde genel güven eşiği 0.15 seviyesine çekilmiş; yangın için %20, insan için %35 dinamik sınıf eşikleri entegre edilmiştir.

---

## Gelecek Çalışmalar

- **Termal (IR) Kamera Entegrasyonu:** Duman arkasındaki canlıları ve ısı kaynaklarını tespit etmek için RGB ve Termal görüntülerin birleştirilmesi (Image Fusion).
- **Edge AI Yayınlama:** ONNX'e dönüştürülen modelin TensorRT ile NVIDIA Jetson Orin Nano gibi gömülü sistemlerde çalıştırılması (masaüstü ONNX/C++ sürümü tamamlandı).
- **Nesne Takibi (Object Tracking):** ByteTrack algoritması eklenerek tespit edilen insanların ve yangın yayılımının anlık alan takibinin yapılması.
