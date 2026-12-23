import sys, numpy as np, json
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import sensor_io as sio, har_pipeline as har
from scipy.signal import butter, filtfilt
from sklearn.metrics import f1_score
model, meta, info = har.load_model(os.path.join(ROOT, 'app_model'))
names = meta['class_names']; ID = {n: i for i, n in enumerate(names)}
# referensi: arah gravitasi saat BERDIRI di data TRAIN (subjek train saja)
P = os.environ.get('HAPT_RAW', 'data/hapt/RawData/'); lab = np.loadtxt(P + 'labels.txt', int)
tr = set(meta['train_subjects']); G = []
for e, u, a, s, t in lab:
    if a == 5 and u in tr:
        G.append(np.loadtxt(P + f'acc_exp{e:02d}_user{u:02d}.txt')[s-1:t].mean(0))
gref = np.mean(G, 0); print('gravitasi berdiri (train):', np.round(gref, 3), '|g|', round(np.linalg.norm(gref), 3))
def rot_from_to(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-8: return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))
notes = [(0,30,'STANDING'),(30,90,'SITTING'),(90,120,'STANDING'),(120,180,'WALKING'),(180,200,'STANDING'),
         (200,220,'SITTING'),(220,280,'LAYING'),(280,300,'SITTING'),(300,320,'LAYING'),(320,340,'STANDING')]
for s in [1, 2]:
    rec = sio.load_recording([('r.zip', open(os.path.join(ROOT, 'evaluation', 'real_world', 'recordings', f'sesi{s}_phyphox.zip'), 'rb').read())])
    grid, acc, gyro, fs = sio.resample(rec['t_acc'], rec['acc'], rec['t_gyro'], rec['gyro'])
    acc_g, _ = sio.to_g(acc); t = grid - grid[0]
    b, a = butter(3, 0.3 / 25, btype='low'); grav = filtfilt(b, a, acc_g, axis=0)
    gcal = grav[(t > 5) & (t < 25)].mean(0)
    R = rot_from_to(gcal, gref)
    A, W = acc_g @ R.T, gyro @ R.T
    starts, probs = har.predict_windows(A, W, model, meta)
    c = (starts + 64) / 50; y = -np.ones(len(c), int)
    for st, en, l in notes: y[(c >= st + 3) & (c <= en - 3)] = ID[l]
    ok = y >= 0; p = probs.argmax(1)
    print(f'\nSESI {s}: gravitasi kalibrasi {np.round(gcal,2)} -> diputar ke referensi')
    print(f'  KALIBRASI k=1: acc={np.mean(p[ok]==y[ok]):.3f} macroF1(4 kelas)={f1_score(y[ok], p[ok], average="macro"):.3f}')
    for st, en, l in notes:
        m = (c >= st + 3) & (c <= en - 3); v, n = np.unique(p[m], return_counts=True)
        print(f'   {st:3d}-{en:3d} {l:9s} -> ' + ', '.join(f'{names[i]}:{k}' for i, k in sorted(zip(v, n), key=lambda x: -x[1])))
    seg = har.to_segments(p, starts, names, 50, 128)
    sm = har.sedentary_summary(seg)
    print('  ringkasan:', {k: round(v, 1) if isinstance(v, float) else v for k, v in sm.items()})

print('\n===== RINGKASAN METRIK (macro-F1 atas 4 kelas asli: jalan, duduk, berdiri, berbaring) =====')
L4 = [ID['WALKING'], ID['SITTING'], ID['STANDING'], ID['LAYING']]
for s in [1, 2]:
    rec = sio.load_recording([('r.zip', open(os.path.join(ROOT, 'evaluation', 'real_world', 'recordings', f'sesi{s}_phyphox.zip'), 'rb').read())])
    grid, acc, gyro, fs = sio.resample(rec['t_acc'], rec['acc'], rec['t_gyro'], rec['gyro'])
    acc_g, _ = sio.to_g(acc); t = grid - grid[0]
    b, a = butter(3, 0.3 / 25, btype='low'); grav = filtfilt(b, a, acc_g, axis=0)
    for seg_ in [(5, 25), (95, 115), (185, 195), (325, 335)]:
        g = grav[(t > seg_[0]) & (t < seg_[1])].mean(0)
        print(f'  sesi {s} gravitasi {seg_[0]}-{seg_[1]}s (berdiri): {np.round(g, 2)}')
    det, _ = sio.gravity_axis(acc_g)
    modes = {'sumbu otomatis (versi app sekarang)': sio.ROT[det], 'kalibrasi berdiri 20 dtk': rot_from_to(grav[(t > 5) & (t < 25)].mean(0), gref)}
    for nm, R in modes.items():
        starts, probs = har.predict_windows(acc_g @ R.T, gyro @ R.T, model, meta)
        c = (starts + 64) / 50; y = -np.ones(len(c), int)
        for st, en, l in notes: y[(c >= st + 3) & (c <= en - 3)] = ID[l]
        ok = y >= 0; p = probs.argmax(1)
        rec_ = {names[l][:5]: round(float(np.mean(p[ok & (y == l)] == l)), 2) for l in L4}
        print(f'  SESI {s} | {nm:35s} acc={np.mean(p[ok]==y[ok]):.3f} macroF1={f1_score(y[ok], p[ok], labels=L4, average="macro"):.3f} recall={rec_}')
