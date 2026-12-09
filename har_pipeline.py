"""Inference HAR: sinyal 50 Hz -> window -> model -> smoothing -> ringkasan sedentary."""
import json, os
import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from keras import layers

import hapt_preprocessing as hp


# Layer custom dari notebook training (dibutuhkan kalau model terpilih adalah Transformer).
@keras.saving.register_keras_serializable(package='hapt')
class PositionalEmbedding(layers.Layer):
    def __init__(self, length, dim, **kw):
        super().__init__(**kw); self.length, self.dim = length, dim
        self.pos = layers.Embedding(length, dim)
    def build(self, input_shape):
        self.pos.build((self.length,)); super().build(input_shape)
    def call(self, x):
        return x + self.pos(tf.range(self.length))
    def get_config(self):
        return {**super().get_config(), 'length': self.length, 'dim': self.dim}


LABEL_ID = {
    'WALKING': 'Jalan', 'WALKING_UPSTAIRS': 'Naik tangga', 'WALKING_DOWNSTAIRS': 'Turun tangga',
    'SITTING': 'Duduk', 'STANDING': 'Berdiri', 'LAYING': 'Berbaring',
    'STAND_TO_SIT': 'Berdiri → duduk', 'SIT_TO_STAND': 'Duduk → berdiri', 'SIT_TO_LIE': 'Duduk → berbaring',
    'LIE_TO_SIT': 'Berbaring → duduk', 'STAND_TO_LIE': 'Berdiri → berbaring', 'LIE_TO_STAND': 'Berbaring → berdiri',
}
CATEGORY = {'WALKING': 'Aktif', 'WALKING_UPSTAIRS': 'Aktif', 'WALKING_DOWNSTAIRS': 'Aktif',
            'SITTING': 'Sedentary', 'LAYING': 'Sedentary', 'STANDING': 'Berdiri'}
# Kelas lain = transisi


def load_model(model_dir):
    model = keras.models.load_model(os.path.join(model_dir, 'model.keras'))
    meta = json.load(open(os.path.join(model_dir, 'preprocess_meta.json')))
    info_path = os.path.join(model_dir, 'model_info.json')
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    return model, meta, info


def predict_windows(acc_g, gyro, model, meta):
    """acc_g (n,3) dalam g, gyro (n,3) rad/s, sudah 50 Hz dan sudah diselaraskan orientasinya."""
    sig = hp.filter_signals(acc_g, gyro, meta['fs'])
    W, starts = hp.sliding_windows(sig, meta['win'], meta['step'])
    mean = np.array(meta['mean'], np.float32); std = np.array(meta['std'], np.float32)
    Xn = hp.normalize(W, mean, std).astype(np.float32)
    probs = model.predict(Xn, batch_size=256, verbose=0)
    return starts, probs


def smooth_probs(probs, k):
    """Rata-rata probabilitas k window berurutan (centered). k=1 berarti tanpa smoothing.
    Intuisi: aktivitas seperti duduk berlangsung lama, jadi satu window yang 'beda sendiri'
    di tengah deretan window duduk kemungkinan besar salah prediksi."""
    if k <= 1:
        return probs
    kernel = np.ones(k) / k
    pad = k // 2
    padded = np.pad(probs, ((pad, k - 1 - pad), (0, 0)), mode='edge')
    return np.stack([np.convolve(padded[:, c], kernel, mode='valid') for c in range(probs.shape[1])], axis=1)


def to_segments(pred, starts, class_names, fs, win):
    """Gabungkan window berurutan dengan label sama menjadi segmen (detik)."""
    centers = (starts + win / 2) / fs
    step = (starts[1] - starts[0]) / fs if len(starts) > 1 else win / fs
    rows, i = [], 0
    while i < len(pred):
        j = i
        while j + 1 < len(pred) and pred[j + 1] == pred[i]:
            j += 1
        name = class_names[pred[i]]
        rows.append(dict(mulai_s=max(centers[i] - step / 2, 0), selesai_s=centers[j] + step / 2,
                         kelas=name, aktivitas=LABEL_ID[name], kategori=CATEGORY.get(name, 'Transisi')))
        i = j + 1
    seg = pd.DataFrame(rows)
    seg['durasi_s'] = seg.selesai_s - seg.mulai_s
    return seg


def sedentary_summary(seg, min_bout_s=10.0, long_sit_min=30.0):
    """Hitung total waktu per kategori, jumlah 'bangun' dari duduk/berbaring, dan bout duduk terpanjang.
    Segmen transisi diabaikan, dan segmen < min_bout_s dianggap noise lalu digabung ke segmen sebelumnya."""
    total = seg.groupby('kategori').durasi_s.sum()
    s = seg[seg.kategori != 'Transisi'][['kategori', 'durasi_s']].to_numpy()
    bouts = []
    for kat, dur in s:
        kat2 = 'Sedentary' if kat == 'Sedentary' else 'Tegak'
        if bouts and (bouts[-1][0] == kat2 or dur < min_bout_s):
            bouts[-1][1] += dur
        else:
            bouts.append([kat2, dur])
    breaks = sum(1 for a, b in zip(bouts, bouts[1:]) if a[0] == 'Sedentary' and b[0] == 'Tegak')
    sed_bouts = [d for k, d in bouts if k == 'Sedentary']
    return dict(
        total_s=float(seg.durasi_s.sum()),
        sedentary_s=float(total.get('Sedentary', 0)), berdiri_s=float(total.get('Berdiri', 0)),
        aktif_s=float(total.get('Aktif', 0)), transisi_s=float(total.get('Transisi', 0)),
        breaks=int(breaks), longest_sedentary_s=float(max(sed_bouts, default=0)),
        long_sit_bouts=int(sum(d >= long_sit_min * 60 for d in sed_bouts)),
    )
