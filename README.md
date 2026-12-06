# 🦁 Wildlife Object Detection Using YOLOv8 (`YOLOv8n` vs `YOLOv8s`)

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLOv8-Ultralytics%208.4.226-00FFFF?logo=yolo&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-76B900?logo=nvidia&logoColor=white)

Proyek ini merupakan implementasi *Computer Vision* untuk deteksi dan klasifikasi objek satwa liar (*wildlife object detection*) menggunakan arsitektur **YOLOv8** (`YOLOv8n` dan `YOLOv8s`). Eksperimen membandingkan akurasi deteksi, kecepatan inferensi, serta efisiensi komputasi kedua varian model pada empat kelas satwa liar: **`buffalo`**, **`elephant`**, **`rhino`**, dan **`zebra`**.

---

## 📋 Daftar Isi
- [Deskripsi Dataset](#-deskripsi-dataset)
- [Struktur Direktori](#-struktur-direktori)
- [Arsitektur & Spesifikasi Model](#-arsitektur--spesifikasi-model)
- [Konfigurasi Pelatihan (Hyperparameters)](#-konfigurasi-pelatihan-hyperparameters)
- [Hasil Evaluasi & Analisis](#-hasil-evaluasi--analisis)
- [Cara Menjalankan Proyek](#-cara-menjalankan-proyek)
- [Tech Stack](#-tech-stack)

---

## 📊 Deskripsi Dataset

Dataset diunduh secara otomatis dari Kaggle menggunakan `kagglehub`:
* **Sumber Dataset:** `ankanghosh651/object-detection-wildlife-dataset-yolo-format` 
LINK DATASET: https://www.kaggle.com/datasets/ankanghosh651/object-detection-wildlife-dataset-yolo-format

* **Format Anotasi:** YOLO `.txt` (`class_id x_center y_center width height`)
* **Jumlah Kelas (`nc`):** 4 (`0: buffalo`, `1: elephant`, `2: rhino`, `3: zebra`)
* **Validasi Label:** 0 baris label rusak / di luar indeks kelas (`invalid_lines = 0`)

### Pembagian Data (*Dataset Split*)
| Split | Jumlah Gambar | Jumlah Label | Persentase |
| :--- | :---: | :---: | :---: |
| **Train** | 1.203 | 1.203 | ~80% |
| **Validation** | 150 | 150 | ~10% |
| **Test** | 151 | 151 | ~10% |
| **Total** | **1.504** | **1.504** | **100%** |

### Distribusi Bounding Box per Kelas (Seluruh Split)
| ID | Nama Kelas | Jumlah Anotasi (*Bounding Box*) |
| :---: | :--- | :---: |
| `0` | `buffalo` | 551 |
| `1` | `elephant` | 748 |
| `2` | `rhino` | 563 |
| `3` | `zebra` | 823 |
| — | **Total Instans** | **2.685** |

---

## 📁 Struktur Direktori

```text
├── YOLOV8_UAS.ipynb                # Notebook utama (preprocessing, training, evaluasi)
├── wildlife_yolo/                  # Direktori kerja dataset terstruktur
│   ├── data.yaml                   # Konfigurasi path & kelas YOLO
│   ├── images/
│   │   ├── train/                  # 1.203 gambar latih
│   │   ├── val/                    # 150 gambar validasi
│   │   └── test/                   # 151 gambar uji
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── runs_wildlife/                  # Direktori output eksperimen Ultralytics
    ├── yolov8n/
    │   └── weights/
    │       ├── best.pt             # Bobot terbaik YOLOv8n (Epoch 58)
    │       └── last.pt
    ├── yolov8s/
    │   └── weights/
    │       ├── best.pt             # Bobot terbaik YOLOv8s (Epoch 48)
    │       └── last.pt
    ├── eval_yolov8n/               # Hasil metrik & kurva evaluasi test set YOLOv8n
    ├── eval_yolov8s/               # Hasil metrik & kurva evaluasi test set YOLOv8s
    └── sample_test_preds/          # Visualisasi hasil prediksi pada gambar uji
```

---

## 🧠 Arsitektur & Spesifikasi Model

Pelatihan menggunakan *transfer learning* dari bobot *pretrained* COCO (`yolov8n.pt` dan `yolov8s.pt`) dengan penyesuaian *detection head* menjadi 4 kelas:

| Spesifikasi | YOLOv8n (Nano) | YOLOv8s (Small) |
| :--- | :---: | :---: |
| **Jumlah Layer (Fused)** | 73 layers | 72 layers |
| **Jumlah Parameter** | 3.133.436 (~3,1M) | 11.127.132 (~11,1M) |
| **Komputasi (GFLOPs)** | 8.6 GFLOPs | 28.4 GFLOPs |
| **Ukuran File Bobot (`best.pt`)** | 6.5 MB | 22.5 MB |
| **Best Epoch (*Early Stopping*)** | Epoch 58 (berhenti di 68) | Epoch 48 (berhenti di 58) |

---

## ⚙️ Konfigurasi Pelatihan (*Hyperparameters*)

Eksperimen dijalankan di **Google Colab** menggunakan akselerator GPU **NVIDIA Tesla T4 (15 GB VRAM)**:

* **Image Size (`imgsz`):** `640 × 640`
* **Batch Size:** `16`
* **Max Epochs:** `100`
* **Early Stopping (`patience`):** `10` epoch
* **Optimizer:** `AdamW` (`lr0=0.00125`, `momentum=0.9`, `weight_decay=0.0005` — otomatis via `optimizer=auto`)
* **Augmentasi Data:**
  * `mosaic`: `1.0` (menggabungkan 4 gambar untuk variasi skala & konteks)
  * `fliplr`: `0.5` (*horizontal flip* 50%)
  * `flipud`: `0.0` (*vertical flip* dinonaktifkan agar orientasi satwa tetap natural)
* **Random Seed:** `42`

---

## 📈 Hasil Evaluasi & Analisis

### 1. Perbandingan Performa Keseluruhan (*Test Set* — 151 Gambar, 266 Instans)

| Model | Precision | Recall | mAP@50 | mAP@50-95 | Inference Speed | Waktu Training |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** | 0.8128 | 0.8077 | 0.8568 | 0.6759 | 3.8 ms/img | 28.65 menit |
| **YOLOv8s** | **0.9758** | **0.9835** | **0.9979** | **0.9114** | 7.7 ms/img | **27.24 menit** |

### 2. Performa Deteksi per Kelas (*Test Set*)

| Kelas | AP@50 (YOLOv8n) | AP@50 (YOLOv8s) | AP@50-95 (YOLOv8n) | AP@50-95 (YOLOv8s) |
| :--- | :---: | :---: | :---: | :---: |
| **buffalo** | 0.9080 | **0.9989** | 0.7399 | **0.9188** |
| **elephant** | 0.8593 | **0.9985** | 0.6850 | **0.9107** |
| **rhino** | 0.8811 | **0.9997** | 0.7324 | **0.9483** |
| **zebra** | 0.7789 | **0.9946** | 0.5461 | **0.8676** |

### 3. Ringkasan Analisis
* **Akurasi Superior (`YOLOv8s`):** Dengan kapasitas parameter ~3,5× lebih besar dari `YOLOv8n`, `YOLOv8s` meningkatkan `mAP@50-95` dari **0.6759** menjadi **0.9114** (+23,55%), terutama pada kelas `zebra` yang memiliki pola belang kompleks dan sering saling tumpang tindih (*occlusion*).
* **Konvergensi Lebih Cepat:** `YOLOv8s` mencapai titik optimal lebih awal (Epoch 48) dibandingkan `YOLOv8n` (Epoch 58), sehingga total waktu pelatihannya justru sedikit lebih singkat (27,24 menit vs 28,65 menit).
* **Trade-off Deployment:** `YOLOv8n` unggul dalam kecepatan inferensi (3,8 ms vs 7,7 ms) dan ukuran bobot ringan (6,5 MB) untuk perangkat *edge/mobile*, sedangkan `YOLOv8s` jauh lebih andal untuk sistem pemantauan yang memprioritaskan presisi tinggi.

---

## 🚀 Cara Menjalankan Proyek

### 1. Instalasi Dependensi
```bash
pip install ultralytics kagglehub pyyaml pandas
```

### 2. Menjalankan Training & Evaluasi via Notebook
1. Buka file `YOLOV8_UAS.ipynb` di Google Colab.
2. Atur akselerator ke GPU (**Runtime > Change runtime type > T4 GPU**).
3. Jalankan seluruh sel secara berurutan (*Run all*) untuk mengunduh dataset, membuat `data.yaml`, melatih `YOLOv8n` dan `YOLOv8s`, serta menyimpan hasil evaluasi.

### 3. Inferensi pada Gambar Baru (Python)
```python
from ultralytics import YOLO

# Muat bobot model terbaik (YOLOv8s)
model = YOLO("runs_wildlife/yolov8s/weights/best.pt")

# Jalankan prediksi
results = model.predict(
    source="path/to/wildlife_image.jpg",
    imgsz=640,
    conf=0.25,
    save=True
)

for r in results:
    print(f"Terdeteksi {len(r.boxes)} objek.")
```

---

## 🛠️ Tech Stack
* **Framework Deep Learning:** PyTorch, Ultralytics YOLOv8
* **Dataset & Data Processing:** KaggleHub, PyYAML, Pandas, Pathlib
* **Environment:** Google Colab (NVIDIA Tesla T4 GPU)
