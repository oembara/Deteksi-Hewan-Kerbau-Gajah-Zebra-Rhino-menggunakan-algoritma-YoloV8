# Deteksi Objek Satwa Liar Menggunakan YOLOv8

Proyek ini berisi eksperimen deteksi objek satwa liar menggunakan arsitektur **YOLOv8** (`yolov8n` dan `yolov8s`) untuk mengidentifikasi empat kelas hewan: **buffalo**, **elephant**, **rhino**, dan **zebra**.

## Dataset

Dataset yang digunakan bersumber dari Kaggle (`ankanghosh651/object-detection-wildlife-dataset-yolo-format`) dalam format anotasi YOLO. 

LINK DATASET: https://www.kaggle.com/datasets/ankanghosh651/object-detection-wildlife-dataset-yolo-format

* **Pembagian Data (Split):**
  * **Train:** 1.203 gambar
  * **Validation:** 150 gambar
  * **Test:** 151 gambar
* **Distribusi Bounding Box per Kelas (Total):**
  * `buffalo`: 551
  * `elephant`: 748
  * `rhino`: 563
  * `zebra`: 823

## Konfigurasi Pelatihan

Pelatihan dijalankan pada lingkungan Google Colab menggunakan GPU **Tesla T4** dengan library `ultralytics`.

* **Resolusi Gambar (`imgsz`):** 640×640
* **Batch Size:** 16
* **Maksimal Epoch:** 100 (dengan *Early Stopping* `patience=10`)
* **Augmentasi:** Mosaic (`1.0`), Horizontal Flip (`0.5`), tanpa Vertical Flip (`0.0`)
* **Seed:** 42

## Hasil Evaluasi (Test Set)

Evaluasi dilakukan pada 151 gambar uji (266 instans objek) menggunakan bobot terbaik (`best.pt`) dari masing-masing model:

| Model | Precision | Recall | mAP@50 | mAP@50-95 | Waktu Training |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** | 0.8128 | 0.8077 | 0.8568 | 0.6759 | 28.65 menit |
| **YOLOv8s** | 0.9758 | 0.9835 | 0.9979 | 0.9114 | 27.24 menit |

### Performa per Kelas (Test Set)

| Kelas | AP@50 (YOLOv8n) | AP@50 (YOLOv8s) | AP@50-95 (YOLOv8n) | AP@50-95 (YOLOv8s) |
| :--- | :---: | :---: | :---: | :---: |
| **buffalo** | 0.9080 | 0.9989 | 0.7399 | 0.9188 |
| **elephant** | 0.8593 | 0.9985 | 0.6850 | 0.9107 |
| **rhino** | 0.8811 | 0.9997 | 0.7324 | 0.9483 |
| **zebra** | 0.7789 | 0.9946 | 0.5461 | 0.8676 |

## Cara Menjalankan

1. **Instalasi Dependensi:**
   ```bash
   pip install ultralytics kagglehub pyyaml
