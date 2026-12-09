"""Preprocessing sinyal inersial smartphone (dipakai di training & aplikasi)."""
import numpy as np
from scipy.signal import butter, filtfilt, medfilt

FS = 50
CHANNELS = ['body_acc_x', 'body_acc_y', 'body_acc_z',
            'gyro_x', 'gyro_y', 'gyro_z',
            'total_acc_x', 'total_acc_y', 'total_acc_z']

def _lowpass(x, cutoff, fs=FS, order=3):
    b, a = butter(order, cutoff / (fs / 2), btype='low')
    return filtfilt(b, a, x, axis=0)

def filter_signals(acc, gyro, fs=FS):
    """acc, gyro: array (n, 3). acc dalam g, gyro dalam rad/s.
    1) median filter + low-pass 20 Hz untuk buang noise (mengikuti paper dataset)
    2) low-pass 0.3 Hz untuk memisahkan gravitasi dari gerakan badan
    Return array (n, 9) dengan urutan CHANNELS."""
    acc  = _lowpass(medfilt(acc,  kernel_size=(3, 1)), 20, fs)
    gyro = _lowpass(medfilt(gyro, kernel_size=(3, 1)), 20, fs)
    gravity  = _lowpass(acc, 0.3, fs)
    body_acc = acc - gravity
    return np.concatenate([body_acc, gyro, acc], axis=1).astype(np.float32)

def sliding_windows(sig, win=128, step=64):
    """sig: (n, c) -> (n_windows, win, c) dan index awal tiap window."""
    starts = np.arange(0, len(sig) - win + 1, step)
    return np.stack([sig[s:s + win] for s in starts]), starts

def window_labels(sample_labels, starts, win=128, n_classes=13, min_purity=0.6):
    """Label window = label mayoritas (0 = tidak berlabel diabaikan).
    Window dibuang (label -1) kalau label mayoritas < min_purity dari panjang window."""
    out = np.full(len(starts), -1, dtype=int)
    for i, s in enumerate(starts):
        c = np.bincount(sample_labels[s:s + win], minlength=n_classes)
        c[0] = 0
        m = c.argmax()
        if c[m] / win >= min_purity:
            out[i] = m
    return out

def normalize(X, mean, std):
    return (X - mean) / std
