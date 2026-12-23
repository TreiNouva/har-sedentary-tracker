import sys, io, json, numpy as np
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import sensor_io as sio, har_pipeline as har, hapt_preprocessing as hp
from sklearn.metrics import f1_score, confusion_matrix
model, meta, info = har.load_model(os.path.join(ROOT, 'app_model'))
names = meta['class_names']; ID = {n: i + 1 for i, n in enumerate(names)}
notes = [(0,30,'STANDING'),(30,90,'SITTING'),(90,120,'STANDING'),(120,180,'WALKING'),(180,200,'STANDING'),
         (200,220,'SITTING'),(220,280,'LAYING'),(280,300,'SITTING'),(300,320,'LAYING'),(320,340,'STANDING')]
MARGIN = 3.0   # detik di sekitar tiap pergantian dianggap transisi -> tidak dinilai
for s in [1, 2]:
    raw = open(os.path.join(ROOT, 'evaluation', 'real_world', 'recordings', f'sesi{s}_phyphox.zip'), 'rb').read()
    rec = sio.load_recording([('rec.zip', raw)])
    grid, acc, gyro, fs = sio.resample(rec['t_acc'], rec['acc'], rec['t_gyro'], rec['gyro'])
    acc_g, unit = sio.to_g(acc, rec.get('acc_unit_hint', ''))
    det, grav = sio.gravity_axis(acc_g)
    t = grid - grid[0]
    # --- cek sinkronisasi: kapan jalan mulai/selesai & kapan gravitasi pindah (rebahan)
    mag = np.linalg.norm(acc_g, axis=1); w = 50
    sd = np.array([mag[max(0,i-w):i+w].std() for i in range(0, len(mag), 25)]); ts = t[::25]
    act = ts[sd > 0.15]
    walk = act[(act > 100) & (act < 200)]
    print(f'\n=== SESI {s}: durasi {t[-1]:.1f}s, fs asli {fs["acc"]:.1f}/{fs["gyro"]:.1f} Hz, satuan {unit}, sumbu gravitasi {det} {np.round(grav,2)}')
    print(f'  jalan terdeteksi dari sinyal: {walk.min():.1f}s - {walk.max():.1f}s (catatan: 120-180)')
    for key in [det, '+x']:
        a, g = sio.align(acc_g, gyro, key)
        starts, probs = har.predict_windows(a, g, model, meta)
        centers = (starts + meta['win'] / 2) / meta['fs']
        y = np.zeros(len(starts), int)
        for st, en, lab in notes:
            m = (centers >= st + MARGIN) & (centers <= en - MARGIN)
            y[m] = ID[lab] - 1 + 1
        ok = y > 0; yt = y[ok] - 1
        for k in [1, 5]:
            p = har.smooth_probs(probs, k).argmax(1)
            print(f'  orientasi={"auto "+det if key==det else "tidak diubah"} k={k}: acc={np.mean(p[ok]==yt):.3f} '
                  f'macroF1(4 kelas)={f1_score(yt, p[ok], average="macro"):.3f}  (n={ok.sum()} window)')
        if key == det:
            p = probs.argmax(1)
            labs = sorted(set(yt) | set(p[ok]))
            cm = confusion_matrix(yt, p[ok], labels=labs)
            print('  confusion (baris=asli, kolom=prediksi):', [names[l] for l in labs])
            for l, row in zip(labs, cm): print(f'   {names[l]:18s}', row)
            # per segmen: prediksi mayoritas
            for st, en, lab in notes:
                m = (centers >= st + MARGIN) & (centers <= en - MARGIN)
                vals, cnt = np.unique(p[m], return_counts=True)
                dist = ', '.join(f'{names[v]}:{c}' for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1]))
                print(f'   {st:3d}-{en:3d}s {lab:9s} -> {dist}')
            seg = har.to_segments(p, starts, names, meta['fs'], meta['win'])
            print('  ringkasan app:', {k: (round(v, 1) if isinstance(v, float) else v) for k, v in har.sedentary_summary(seg).items()})
            trans = seg[seg.kategori == 'Transisi']
            print('  transisi terdeteksi:', [(round(r.mulai_s), r.kelas) for r in trans.itertuples()])
