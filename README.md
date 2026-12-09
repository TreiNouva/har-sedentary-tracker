# Pelacak Waktu Duduk — Human Activity Recognition dari Sensor HP

Final project COMP6826001 Deep Learning. Aplikasi Streamlit yang menebak aktivitas dari rekaman accelerometer + gyroscope HP
(model 1D-CNN + class weight, dilatih pada dataset UCI HAPT), lalu menghitung waktu duduk/berbaring, berdiri, aktif,
jumlah bangun dari duduk, dan durasi duduk terlama tanpa jeda.

## Isi repository

```
├── app.py                  ← tampilan Streamlit
├── har_pipeline.py         ← load model, prediksi, smoothing, ringkasan sedentary
├── sensor_io.py            ← baca file phyphox/CSV, resample 50 Hz, satuan, orientasi HP
├── hapt_preprocessing.py   ← preprocessing yang SAMA dengan saat training
├── app_model/              ← model terpilih (E3_cnn_classweight) + statistik normalisasi
├── samples/                ← rekaman mentah subjek test + label asli (mode demo)
└── requirements.txt
```

## Menjalankan di komputer sendiri

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Login ke https://share.streamlit.io dengan akun GitHub.
2. **Create app** → pilih repository ini, branch `main`, main file `app.py`.
3. **Advanced settings** → Python **3.12**.
4. **Deploy**. Build pertama butuh beberapa menit karena memasang TensorFlow.

`requirements.txt` mengunci `tensorflow-cpu==2.21.0`, sama dengan versi TensorFlow saat model dilatih.

## Merekam data sendiri (phyphox)

1. Di phyphox: **+** → *Add simple experiment* → centang **Accelerometer** dan **Gyroscope**.
2. Taruh HP di pinggang (landscape) atau saku depan celana (portrait).
3. Rekam, lalu **Export Data → CSV (Comma, decimal point)** → upload file `.zip`-nya ke aplikasi.

Aplikasi otomatis me-resample ke 50 Hz, mengubah m/s² ke g, dan memutar sumbu HP supaya sumbu gravitasinya
sama dengan posisi HP di dataset training.

## Dataset

Reyes-Ortiz, J., Anguita, D., Oneto, L., & Parra, X. (2015). *Smartphone-Based Recognition of Human Activities and
Postural Transitions* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54G7M (CC BY 4.0)

## Keterbatasan

- Bukan alat medis.
- Model dilatih dari 30 orang usia 19–48 tahun, satu jenis HP, posisi di pinggang.
- Duduk ↔ berdiri paling sering tertukar, sehingga waktu duduk bisa terhitung lebih kecil dari sebenarnya.
