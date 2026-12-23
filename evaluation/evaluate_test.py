"""Evaluasi ulang model aplikasi (E3) pada data test HAPT.
Pakai: python evaluation/evaluate_test.py --data processed/hapt_windows.npz --model app_model
Hasil: results/classification_report_E3.csv, results/confusion_matrix_E3.csv, results/confusion_matrix_E3.png"""
import argparse, json, os, numpy as np, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import keras
ap = argparse.ArgumentParser()
ap.add_argument('--data', default='processed/hapt_windows.npz')
ap.add_argument('--model', default='app_model')
ap.add_argument('--out', default='results')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
d = np.load(a.data); meta = json.load(open(os.path.join(a.model, 'preprocess_meta.json')))
names = meta['class_names']
m = keras.models.load_model(os.path.join(a.model, 'model.keras'))
p = m.predict(d['X_test'], batch_size=256, verbose=0).argmax(1); y = d['y_test']
print(f"test accuracy {accuracy_score(y, p):.4f} | macro-F1 {f1_score(y, p, average='macro'):.4f}")
rep = pd.DataFrame(classification_report(y, p, target_names=names, output_dict=True, digits=4)).T
rep.to_csv(os.path.join(a.out, 'classification_report_E3.csv'), float_format='%.4f'); print(rep.round(3))
cm = confusion_matrix(y, p, labels=range(len(names)))
pd.DataFrame(cm, index=names, columns=names).to_csv(os.path.join(a.out, 'confusion_matrix_E3.csv'))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=60, ha='right', fontsize=8); ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7, color='white' if cmn[i, j] > .5 else 'black')
    ax.set_xlabel('Prediksi'); ax.set_ylabel('Label asli'); ax.set_title('Confusion matrix E3 (data test, 9 subjek)')
    fig.colorbar(im, fraction=.046); fig.tight_layout(); fig.savefig(os.path.join(a.out, 'confusion_matrix_E3.png'), dpi=150)
except ImportError: pass
