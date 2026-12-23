# Pelacak Waktu Duduk — Human Activity Recognition dari Sensor HP

Final project **COMP6826001 Deep Learning**, BINUS University.
Muhamad Fitra Kurnia (2802412332) · Xavier Michael Ang (2802426666)

Aplikasi web yang menebak aktivitas (jalan, naik/turun tangga, duduk, berdiri, berbaring, dan 6 transisi postur) dari rekaman
accelerometer + gyroscope HP, lalu menghitung total waktu duduk/berbaring, jumlah bangun dari duduk, durasi duduk terlama, dan
memberi peringatan kalau duduk ≥ 30 menit tanpa jeda.

**Aplikasi:** https://har-sedentary-tracker.streamlit.app/

## Isi repository

```
├── app.py, har_pipeline.py, sensor_io.py   ← aplikasi Streamlit (input → preprocessing → model → ringkasan)
├── hapt_preprocessing.py                   ← preprocessing yang SAMA dengan saat training
├── app_model/                              ← model terpilih (E3) + statistik normalisasi + metrik
├── samples/                                ← rekaman subjek test HAPT + label asli (mode demo)
├── notebooks/
│   ├── 01_preprocessing_hapt.ipynb         ← sinyal mentah → window 128×9, split per subjek, normalisasi
│   └── 02_training_keras.ipynb             ← baseline + 5 eksperimen, kurva training, confusion matrix, error analysis
├── results/
│   ├── comparison.csv                      ← metrik semua eksperimen (B0, E1–E5)
│   ├── classification_report_E3.csv        ← precision/recall/F1 per kelas, model E3, data test
│   └── confusion_matrix_E3.csv / .png
├── evaluation/
│   ├── evaluate_test.py                    ← menghitung ulang results/ dari app_model + data test
│   └── real_world/                         ← uji 2 rekaman phyphox (Galaxy A33) + percobaan kalibrasi
└── user_testing/                           ← script Google Form + ringkasan hasil pilot (n = 4)
```

## Dataset

UCI **HAPT** — *Smartphone-Based Recognition of Human Activities and Postural Transitions* (Reyes-Ortiz dkk., 2015),
https://doi.org/10.24432/C54G7M, lisensi CC BY 4.0. 30 subjek (19–48 tahun), Galaxy S II di pinggang, 50 Hz,
12 kelas (6 aktivitas dasar + 6 transisi). Data mentah tidak disertakan karena ukurannya; unduh dari tautan di atas.

**Preprocessing:** median filter + Butterworth low-pass 20 Hz → pisah gravitasi (0,3 Hz) → 9 kanal → window 128 sampel
(2,56 detik), overlap 50 %, label mayoritas ≥ 60 % → split **per subjek** (17 train / 4 val / 9 test) → z-score dari statistik train.
Total 12.272 window (train 7.095 / val 1.608 / test 3.569). Kelas transisi hanya 0,8–1,7 % data (class imbalance).

## Eksperimen

Setiap eksperimen mengubah satu variabel dari baseline. Optimizer Adam, sparse categorical cross-entropy, maks 60 epoch,
early stopping (patience 10, val_loss), seed 42. Model dipilih dari **val macro-F1**; test hanya untuk penilaian akhir.

| ID | Perubahan | Test acc | Test macro-F1 | F1 transisi | Val macro-F1 | Train (s) | Inferensi (ms/window) | Param |
|---|---|---|---|---|---|---|---|---|
| B0 | 1D-CNN baseline | 0,895 | 0,741 | 0,558 | 0,777 | 30 | 24,5 | 104.780 |
| E1 | BiLSTM | 0,892 | 0,788 | 0,663 | 0,841 | 268 | 1.668 | 145.740 |
| E2 | Transformer kecil | 0,868 | 0,741 | 0,592 | 0,819 | 214 | 48,1 | 76.556 |
| **E3** | **+ class weight** | **0,914** | **0,827** | **0,722** | **0,871** | 51 | 22,2 | 104.780 |
| E4 | + augmentasi (jitter, scaling, time shift) | 0,892 | 0,746 | 0,568 | 0,781 | 31 | 21,3 | 104.780 |
| E5 | learning rate 1e-4 | 0,896 | 0,773 | 0,625 | 0,834 | 53 | 21,6 | 104.780 |

Kesalahan terbanyak E3: STANDING ↔ SITTING (85 dan 73 window). Detail di `results/` dan notebook 02.

## Evaluasi dunia nyata

2 sesi rekaman phyphox (Samsung Galaxy A33 5G, ±340 detik). HP di pinggang: akurasi 0,60 tanpa kalibrasi,
0,86 dengan kalibrasi berdiri 20 detik. Saku celana: 0,29 → 0,53, belum didukung. Kalibrasi baru diuji di
`evaluation/real_world/calib_test.py` dan **belum dipasang di aplikasi**.

## Menjalankan

```
pip install -r requirements.txt
streamlit run app.py
python evaluation/evaluate_test.py --data <folder processed>/hapt_windows.npz --model app_model   # butuh scikit-learn
```
Deploy Streamlit Community Cloud: pilih repo ini, `app.py`, **Python 3.12** (versi Python lain tidak punya `tensorflow-cpu==2.21.0`).

Rekam sendiri dengan phyphox: *Add simple experiment* → Accelerometer + Gyroscope → HP di pinggang →
Export Data → CSV (Comma, decimal point) → upload `.zip` ke aplikasi.

## Keterbatasan

- Bukan alat medis.
- Data latih: 30 orang usia 19–48 tahun, satu jenis HP, posisi pinggang, protokol terkontrol.
- Duduk ↔ berdiri paling sering tertukar, sehingga total waktu duduk bisa meleset.
- Satu run per eksperimen (satu seed), validasi hanya 4 subjek; user testing masih pilot (n = 4).

## Penggunaan AI

AI assistant (Claude) dipakai untuk membantu membandingkan dataset, menulis draf kode notebook dan aplikasi, debugging deploy,
menganalisis rekaman dunia nyata, membuat script Google Form, dan merapikan slide. Semua hasil diverifikasi: notebook dijalankan
sendiri, metrik dihitung ulang dari model yang tersimpan (`evaluation/evaluate_test.py`) dan dicocokkan dengan `results/comparison.csv`,
rekaman dunia nyata dan jawaban user testing berasal dari orang sungguhan. Kesalahan AI yang ditemukan dan diperbaiki, antara lain:
versi TensorFlow di `requirements.txt` gagal di Streamlit Cloud (diatasi dengan Python 3.12), dan beberapa klaim di slide yang tidak
sesuai data (arah kesalahan waktu duduk, perbandingan Transformer vs baseline). Rincian ada di AI Usage Log laporan.
