"""Membaca rekaman sensor HP (phyphox / CSV template), resample ke 50 Hz,
konversi satuan, dan menyelaraskan orientasi HP dengan dataset training.

Asumsi dataset HAPT: HP di pinggang, posisi landscape. Saat user berdiri,
gravitasi (+1 g) terbaca di sumbu X. Rekaman user (misalnya HP portrait di saku)
diputar supaya sumbu yang paling banyak menerima gravitasi menjadi +X.
"""
import io, re, zipfile
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

G = 9.80665
FS = 50
TEMPLATE_COLS = ['time', 'acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']


class SensorFormatError(ValueError):
    """Pesan error yang bisa ditampilkan langsung ke user."""


# ---------------------------------------------------------------- membaca file
def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    text = raw.decode('utf-8-sig', errors='replace')
    first = text.splitlines()[0] if text else ''
    sep = ';' if first.count(';') > first.count(',') else ('\t' if '\t' in first else ',')
    df = pd.read_csv(io.StringIO(text), sep=sep)
    for c in df.columns:                      # phyphox bisa pakai desimal koma
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.', regex=False), errors='coerce')
    return df


def _norm(s: str) -> str:
    return re.sub(r'\s+', ' ', str(s).strip().lower())


def _sensor_kind(name: str, df: pd.DataFrame):
    head = _norm(name + ' ' + ' '.join(map(str, df.columns)))
    if 'gyro' in head or 'rad/s' in head or 'rotation' in head:
        return 'gyro'
    if 'acc' in head or 'm/s' in head or 'beschleunigung' in head:
        return 'acc'
    return None


def _time_and_xyz(df: pd.DataFrame, name: str):
    cols = list(df.columns)
    tcol = next((c for c in cols if 'time' in _norm(c) or _norm(c).startswith('t (')), cols[0])
    rest = [c for c in cols if c != tcol and 'abs' not in _norm(c)]
    picked = []
    for axis in 'xyz':                         # cari kolom yang menyebut sumbunya
        hit = [c for c in rest if re.search(rf'(^|[^a-z]){axis}([^a-z]|$)', _norm(c))]
        if hit:
            picked.append(hit[0])
    if len(picked) != 3:
        picked = rest[:3]
    if len(picked) != 3:
        raise SensorFormatError(f'File "{name}" tidak punya 3 kolom sumbu (x, y, z).')
    out = df[[tcol] + picked].dropna().to_numpy(dtype=float)
    unit_txt = _norm(' '.join(map(str, picked)))
    return out[:, 0], out[:, 1:], unit_txt


def load_recording(files):
    """files: list of (nama_file, bytes). Return dict(t_acc, acc, t_gyro, gyro, label?, units)."""
    csvs = []
    for name, raw in files:
        if name.lower().endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for n in z.namelist():
                    if n.lower().endswith('.csv') and 'meta' not in n.lower() and not n.startswith('__MACOSX'):
                        csvs.append((n, z.read(n)))
        elif name.lower().endswith(('.csv', '.txt', '.tsv')):
            csvs.append((name, raw))
    if not csvs:
        raise SensorFormatError('Tidak ada file CSV yang terbaca. Upload file .zip hasil export phyphox atau file .csv.')

    # 1) format template satu file: time, acc_x..gyro_z (+ label opsional)
    for name, raw in csvs:
        df = _read_csv_bytes(raw)
        cols = [_norm(c) for c in df.columns]
        if all(c in cols for c in TEMPLATE_COLS):
            df.columns = cols
            df = df.dropna(subset=TEMPLATE_COLS)
            rec = dict(t_acc=df['time'].to_numpy(float), acc=df[['acc_x', 'acc_y', 'acc_z']].to_numpy(float),
                       t_gyro=df['time'].to_numpy(float), gyro=df[['gyro_x', 'gyro_y', 'gyro_z']].to_numpy(float),
                       acc_unit_hint='', source='template')
            if 'label' in cols:
                rec['label'] = df['label'].fillna(0).to_numpy(int)
            return rec

    # 2) format phyphox: file accelerometer dan gyroscope terpisah
    found = {}
    for name, raw in csvs:
        df = _read_csv_bytes(raw)
        kind = _sensor_kind(name, df)
        if kind and kind not in found:
            t, xyz, unit = _time_and_xyz(df, name)
            found[kind] = (t, xyz, unit)
    missing = [k for k in ('acc', 'gyro') if k not in found]
    if missing:
        nama = {'acc': 'accelerometer', 'gyro': 'gyroscope'}
        raise SensorFormatError('Data ' + ' dan '.join(nama[m] for m in missing) + ' tidak ditemukan. '
                                'Rekam dengan accelerometer DAN gyroscope sekaligus (lihat panduan perekaman).')
    return dict(t_acc=found['acc'][0], acc=found['acc'][1], t_gyro=found['gyro'][0], gyro=found['gyro'][1],
                acc_unit_hint=found['acc'][2], gyro_unit_hint=found['gyro'][2], source='phyphox')


# ---------------------------------------------------------------- resample & satuan
def resample(t_acc, acc, t_gyro, gyro, fs=FS):
    """Samakan waktu kedua sensor dan ubah ke frekuensi sampling tetap 50 Hz (interpolasi linear)."""
    def clean(t, x):
        o = np.argsort(t); t, x = t[o], x[o]
        keep = np.r_[True, np.diff(t) > 0]
        return t[keep], x[keep]
    t_acc, acc = clean(np.asarray(t_acc, float), np.asarray(acc, float))
    t_gyro, gyro = clean(np.asarray(t_gyro, float), np.asarray(gyro, float))
    t0, t1 = max(t_acc[0], t_gyro[0]), min(t_acc[-1], t_gyro[-1])
    if t1 - t0 < 10:
        raise SensorFormatError('Rekaman terlalu pendek (butuh minimal 10 detik data accelerometer dan gyroscope yang overlap).')
    grid = np.arange(t0, t1, 1 / fs)
    A = np.column_stack([np.interp(grid, t_acc, acc[:, i]) for i in range(3)])
    W = np.column_stack([np.interp(grid, t_gyro, gyro[:, i]) for i in range(3)])
    orig_fs = dict(acc=(len(t_acc) - 1) / (t_acc[-1] - t_acc[0]), gyro=(len(t_gyro) - 1) / (t_gyro[-1] - t_gyro[0]))
    return grid, A, W, orig_fs


def to_g(acc, unit_hint=''):
    """Ubah accelerometer ke satuan g. Tolak data 'linear acceleration' (tanpa gravitasi)."""
    mag = np.median(np.linalg.norm(acc, axis=1))
    if mag < 0.3:
        raise SensorFormatError('Data accelerometer tidak mengandung gravitasi (besarnya ±0). '
                                'Di phyphox, pakai sensor "Accelerometer"/"Acceleration with g", bukan "without g".')
    if mag > 3 or 'm/s' in unit_hint:
        return acc / G, 'm/s² → g'
    return acc, 'g'


# ---------------------------------------------------------------- orientasi
ROT = {  # matriks rotasi (det = +1) yang memindahkan sumbu dominan gravitasi ke +X
    '+x': np.eye(3),
    '-x': np.diag([-1., -1., 1.]),
    '+y': np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float),
    '-y': np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float),
    '+z': np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
    '-z': np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),
}
AXIS_SHORT = {'+x': 'Landscape', '-x': 'Landscape (terbalik)', '+y': 'Portrait', '-y': 'Portrait (terbalik)',
              '+z': 'Mendatar', '-z': 'Mendatar'}
AXIS_DESC = {'+x': 'landscape (sama seperti dataset)', '-x': 'landscape terbalik',
             '+y': 'portrait tegak', '-y': 'portrait terbalik',
             '+z': 'mendatar (layar ke atas)', '-z': 'mendatar (layar ke bawah)'}


def gravity_axis(acc_g, fs=FS):
    b, a = butter(3, 0.3 / (fs / 2), btype='low')
    grav = filtfilt(b, a, acc_g, axis=0)
    med = np.median(grav, axis=0)
    i = int(np.argmax(np.abs(med)))
    return ('+' if med[i] >= 0 else '-') + 'xyz'[i], med


def align(acc_g, gyro, key):
    R = ROT[key]
    return acc_g @ R.T, gyro @ R.T


def resample_labels(t_src, labels, grid):
    """Label per sampel (untuk mode demo) dibawa ke grid 50 Hz dengan nearest neighbour."""
    idx = np.clip(np.searchsorted(t_src, grid), 0, len(t_src) - 1)
    return np.asarray(labels)[idx]
