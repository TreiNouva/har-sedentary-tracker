"""Pelacak Waktu Duduk — Human Activity Recognition dari sensor HP.
Jalankan:  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

import sensor_io as sio
import har_pipeline as har
import hapt_preprocessing as hp

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(APP_DIR, 'app_model')
DEMO_FILE = os.path.join(APP_DIR, 'samples', 'demo_hapt_subjek02_exp03.csv')

ORDER = ['Duduk', 'Berbaring', 'Berdiri', 'Jalan', 'Naik tangga', 'Turun tangga',
         'Berdiri → duduk', 'Duduk → berdiri', 'Duduk → berbaring', 'Berbaring → duduk',
         'Berdiri → berbaring', 'Berbaring → berdiri']
COLORS = ['#d1495b', '#e8875b', '#edae49', '#00798c', '#30a0b3', '#66c2d0',
          '#8d6cab', '#a98bc6', '#b9a7d6', '#7a6f9b', '#9c8fbf', '#c3b8e0']

st.set_page_config(page_title='Pelacak Waktu Duduk', page_icon='🪑', layout='wide')


@st.cache_resource(show_spinner='Memuat model...')
def get_model(model_dir):
    return har.load_model(model_dir)


def fmt_min(sec):
    m = sec / 60
    return f'{m:.1f} menit' if m < 60 else f'{int(m // 60)} jam {int(m % 60)} menit'


def macro_f1(y_true, y_pred):
    f1s = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c)); fp = np.sum((y_pred == c) & (y_true != c)); fn = np.sum((y_pred != c) & (y_true == c))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


@st.cache_data(show_spinner='Memproses rekaman...')
def process(file_items, orientation, model_dir):
    model, meta, _ = get_model(model_dir)
    rec = sio.load_recording(list(file_items))
    grid, acc, gyro, orig_fs = sio.resample(rec['t_acc'], rec['acc'], rec['t_gyro'], rec['gyro'], meta['fs'])
    acc_g, unit = sio.to_g(acc, rec.get('acc_unit_hint', ''))
    detected, grav = sio.gravity_axis(acc_g, meta['fs'])
    key = detected if orientation == 'Otomatis' else '+x'
    acc_a, gyro_a = sio.align(acc_g, gyro, key)
    starts, probs = har.predict_windows(acc_a, gyro_a, model, meta)
    labels = None
    if 'label' in rec:
        lab50 = sio.resample_labels(rec['t_acc'], rec['label'], grid)
        labels = hp.window_labels(lab50, starts, meta['win'], min_purity=meta.get('min_purity', 0.6))
    return dict(starts=starts, probs=probs, labels=labels, t=grid - grid[0], acc=acc_a,
                info=dict(source=rec['source'], unit=unit, orig_fs=orig_fs, detected=detected, applied=key,
                          gravity=grav.tolist(), duration_s=float(grid[-1] - grid[0])))


# ======================================================================= sidebar
st.sidebar.header('⚙️ Pengaturan')
model_dir = st.sidebar.text_input('Folder model', DEFAULT_MODEL_DIR,
                                  help='Folder app_model/ hasil notebook 02 (berisi model.keras dan preprocess_meta.json).')
if not os.path.exists(os.path.join(model_dir, 'model.keras')):
    st.error(f'Model tidak ditemukan di `{model_dir}`. Salin folder **app_model/** dari hasil notebook 02 ke folder aplikasi ini.')
    st.stop()
model, meta, info = get_model(model_dir)
st.sidebar.caption(f"Model: **{info.get('experiment', 'tidak diketahui')}**")

source = st.sidebar.radio('Sumber data', ['Upload rekaman sendiri', 'Data contoh (subjek test dataset)'])
orientation = st.sidebar.selectbox('Orientasi HP', ['Otomatis', 'Jangan diubah'],
                                   help='Otomatis: sumbu HP yang paling banyak menerima gravitasi diputar menjadi sumbu X, '
                                        'sama seperti posisi HP di dataset training (landscape di pinggang).')
k = st.sidebar.slider('Smoothing (jumlah window)', 1, 15, 1, step=2,
                      help='Rata-rata probabilitas beberapa window berurutan (1 window = 2,56 detik, geser 1,28 detik). '
                           '1 = tanpa smoothing.')
min_bout = st.sidebar.slider('Abaikan aktivitas lebih pendek dari (detik)', 0, 60, 10,
                             help='Dipakai saat menghitung "bangun dari duduk", supaya gerakan sesaat tidak dihitung.')
long_sit = st.sidebar.slider('Peringatan duduk lama (menit)', 5, 120, 30)

# ======================================================================= header
st.title('🪑 Pelacak Waktu Duduk')
st.markdown('Upload rekaman sensor HP (accelerometer + gyroscope). Model deep learning akan menebak aktivitasmu tiap ±1,3 detik, '
            'lalu menghitung **berapa lama kamu duduk/berbaring**, **berapa kali kamu bangun**, dan **bout duduk terlama**.')

with st.expander('📱 Cara merekam dengan phyphox'):
    st.markdown("""
1. Install **phyphox** (gratis, Android/iOS).
2. Buat eksperimen yang merekam **accelerometer (dengan gravitasi)** dan **gyroscope** sekaligus.
   Di phyphox: tombol **+** → *Add simple experiment* → centang *Accelerometer* dan *Gyroscope*.
   Kalau ada pilihan rate, isi 50 Hz atau lebih. (Nama menu bisa sedikit berbeda antar versi.)
3. Taruh HP **di pinggang** (pouch/klip ikat pinggang) atau **saku depan celana**, posisi tegak dan tidak goyang.
   Data training direkam dengan HP di pinggang, jadi posisi ini memberi hasil paling akurat.
4. Tekan ▶️, lakukan aktivitas (duduk, berdiri, jalan, dll.), lalu tekan ⏸️.
5. Menu ⋮ → **Export Data** → pilih **CSV (Comma, decimal point)** → simpan/kirim file **.zip**-nya, lalu upload di sini.

Format lain yang diterima: satu file CSV dengan kolom `time, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`
(waktu dalam detik, accelerometer dalam g atau m/s², gyroscope dalam rad/s).
""")

# ======================================================================= input
if source == 'Upload rekaman sendiri':
    ups = st.file_uploader('File rekaman (.zip dari phyphox, atau .csv)', type=['zip', 'csv'], accept_multiple_files=True)
    if not ups:
        st.info('Upload file rekaman, atau pilih **Data contoh** di sidebar untuk mencoba.')
        st.stop()
    items = tuple((u.name, u.getvalue()) for u in ups)
else:
    items = ((os.path.basename(DEMO_FILE), open(DEMO_FILE, 'rb').read()),)
    st.caption('Data contoh: rekaman mentah subjek 2 dari **test set** dataset HAPT (orang yang tidak dipakai saat training), '
               'lengkap dengan label asli untuk membandingkan prediksi.')

try:
    res = process(items, orientation, model_dir)
except sio.SensorFormatError as e:
    st.error(str(e)); st.stop()

inf = res['info']
names = meta['class_names']
probs = har.smooth_probs(res['probs'], k)
pred = probs.argmax(1)
conf = probs.max(1)
seg = har.to_segments(pred, res['starts'], names, meta['fs'], meta['win'])
summ = har.sedentary_summary(seg, min_bout, long_sit)

# ======================================================================= info rekaman
c = st.columns(4)
c[0].metric('Durasi rekaman', fmt_min(inf['duration_s']))
c[1].metric('Sampling asli', f"{inf['orig_fs']['acc']:.0f} Hz", help='Diubah ke 50 Hz sebelum masuk model.')
c[2].metric('Orientasi HP terdeteksi', sio.AXIS_SHORT[inf['detected']], help=sio.AXIS_DESC[inf['detected']])
c[3].metric('Jumlah window', len(pred))
if inf['applied'] != '+x':
    st.caption(f"ℹ️ Sumbu {inf['detected']} diputar ke +X supaya sama dengan posisi HP di dataset training.")
low = float((conf < 0.5).mean())
if low > 0.3:
    st.warning(f'{low:.0%} window punya keyakinan model < 50%. Posisi HP atau cara merekam mungkin berbeda jauh dari data training, '
               'jadi hasil di bawah perlu dibaca hati-hati.')

# ======================================================================= ringkasan
st.subheader('Ringkasan')
tot = summ['total_s'] or 1
c = st.columns(5)
c[0].metric(f"Duduk / berbaring ({summ['sedentary_s'] / tot:.0%})", fmt_min(summ['sedentary_s']))
c[1].metric(f"Berdiri ({summ['berdiri_s'] / tot:.0%})", fmt_min(summ['berdiri_s']))
c[2].metric(f"Aktif: jalan/tangga ({summ['aktif_s'] / tot:.0%})", fmt_min(summ['aktif_s']))
c[3].metric('Bangun dari duduk', f"{summ['breaks']}×")
c[4].metric('Duduk terlama tanpa jeda', fmt_min(summ['longest_sedentary_s']))
if summ['long_sit_bouts']:
    st.warning(f"Ada {summ['long_sit_bouts']} periode duduk/berbaring ≥ {long_sit} menit tanpa bangun. Coba selingi dengan berdiri atau jalan sebentar.")

# ======================================================================= timeline
st.subheader('Timeline aktivitas')
tl = seg.assign(baris='Prediksi model', mulai=seg.mulai_s / 60, selesai=seg.selesai_s / 60)
if res['labels'] is not None:
    gt = res['labels'].copy()
    valid = gt > 0
    gt_seg = har.to_segments(np.where(valid, gt - 1, -1)[valid], res['starts'][valid], names, meta['fs'], meta['win'])
    tl = pd.concat([gt_seg.assign(baris='Label asli', mulai=gt_seg.mulai_s / 60, selesai=gt_seg.selesai_s / 60), tl])
chart = alt.Chart(tl).mark_bar().encode(
    x=alt.X('mulai:Q', title='menit'), x2='selesai:Q',
    y=alt.Y('baris:N', title=None, sort=['Label asli', 'Prediksi model']),
    color=alt.Color('aktivitas:N', scale=alt.Scale(domain=ORDER, range=COLORS), legend=alt.Legend(title=None, orient='bottom', columns=6, labelLimit=160)),
    tooltip=['aktivitas', alt.Tooltip('mulai:Q', format='.2f', title='mulai (menit)'),
             alt.Tooltip('durasi_s:Q', format='.0f', title='durasi (detik)')],
).properties(height=alt.Step(38))
st.altair_chart(chart, use_container_width=True)

col1, col2 = st.columns([3, 2])
with col1:
    per = seg.groupby('aktivitas').durasi_s.sum().reindex(ORDER).dropna().reset_index()
    per['menit'] = per.durasi_s / 60
    st.altair_chart(alt.Chart(per).mark_bar().encode(
        x=alt.X('menit:Q', title='menit'), y=alt.Y('aktivitas:N', sort=ORDER, title=None),
        color=alt.Color('aktivitas:N', scale=alt.Scale(domain=ORDER, range=COLORS), legend=None),
        tooltip=['aktivitas', alt.Tooltip('menit:Q', format='.1f')]).properties(title='Total waktu per aktivitas', height=alt.Step(22)),
        use_container_width=True)
with col2:
    cdf = pd.DataFrame({'menit': (res['starts'] + meta['win'] / 2) / meta['fs'] / 60, 'keyakinan': conf})
    st.altair_chart(alt.Chart(cdf).mark_line().encode(
        x=alt.X('menit:Q'), y=alt.Y('keyakinan:Q', scale=alt.Scale(domain=[0, 1]))).properties(
        title='Keyakinan model per window', height=240), use_container_width=True)

# ======================================================================= evaluasi (mode demo)
if res['labels'] is not None:
    st.subheader('Evaluasi terhadap label asli')
    m = res['labels'] > 0
    yt = res['labels'][m] - 1
    raw_pred = res['probs'].argmax(1)[m]
    rows = [('Tanpa smoothing (k=1)', np.mean(raw_pred == yt), macro_f1(yt, raw_pred))]
    if k > 1:
        rows.append((f'Dengan smoothing (k={k})', np.mean(pred[m] == yt), macro_f1(yt, pred[m])))
    st.dataframe(pd.DataFrame(rows, columns=['Pengaturan', 'Accuracy', 'Macro-F1']).style.format(
        {'Accuracy': '{:.3f}', 'Macro-F1': '{:.3f}'}), hide_index=True)
    st.caption(f'Dihitung dari {m.sum()} window yang punya label jelas (≥60% sampelnya satu aktivitas). '
               'Ini satu rekaman satu orang, jadi angkanya ilustrasi, bukan pengganti evaluasi test set di notebook.')

# ======================================================================= detail
with st.expander('📈 Sinyal accelerometer (setelah penyelarasan orientasi)'):
    step = max(1, len(res['t']) // 3000)
    sig = pd.DataFrame(res['acc'][::step], columns=['x', 'y', 'z']).assign(menit=res['t'][::step] / 60)
    sig = sig.melt('menit', var_name='sumbu', value_name='g')
    st.altair_chart(alt.Chart(sig).mark_line(strokeWidth=1).encode(x='menit:Q', y='g:Q', color='sumbu:N').properties(height=220),
                    use_container_width=True)
    st.caption(f"Satuan: {inf['unit']}. Gravitasi rata-rata (x, y, z) sebelum diputar: "
               + ', '.join(f'{v:+.2f}' for v in inf['gravity']) + ' g')

with st.expander('📋 Detail segmen & unduh hasil'):
    st.dataframe(seg[['mulai_s', 'selesai_s', 'durasi_s', 'aktivitas', 'kategori']].round(1), hide_index=True,
                 use_container_width=True)
    out = pd.DataFrame({'waktu_tengah_s': (res['starts'] + meta['win'] / 2) / meta['fs'], 'prediksi': [names[i] for i in pred],
                        'keyakinan': conf.round(4)})
    for i, n in enumerate(names):
        out[f'p_{n}'] = probs[:, i].round(4)
    st.download_button('⬇️ Unduh prediksi per window (CSV)', out.to_csv(index=False).encode(), 'prediksi_aktivitas.csv', 'text/csv')

st.divider()
st.caption('⚠️ Bukan alat medis. Model dilatih dari 30 orang usia 19–48 tahun dengan satu jenis HP di pinggang '
           '(dataset UCI HAPT), jadi akurasi bisa turun untuk HP, posisi, atau kelompok usia lain. '
           'Kesalahan paling umum: duduk ↔ berdiri tertukar.')
