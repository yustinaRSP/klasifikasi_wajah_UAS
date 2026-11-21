"""Siapkan folder reports/ project dari laporan Colab (RAF-DB + CK+).

Cara pakai (dari folder root project, yang berisi app.py dan config.py):
    python prepare_reports.py "C:/path/ke/hasil_vgg16_raf_ck/reports"

Argumen = folder 'reports' hasil ekstrak hasil_vgg16_raf_ck.zip.
Script ini TIDAK menghapus file lama; file lama dengan nama sama ditimpa
(lama dipindah ke reports/_lama/ dulu).
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

import config

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reports_colab")
dst = Path(config.REPORTS_DIR)
dst.mkdir(exist_ok=True)

# 1. Cadangkan file lama
backup = dst / "_lama"
backup.mkdir(exist_ok=True)
for f in dst.iterdir():
    if f.is_file():
        shutil.move(str(f), str(backup / f.name))

# 2. Salin gambar & file yang dipakai apa adanya
for name in ["confusion_matrix.png", "confusion_matrix_normalized.png", "training_history.png",
             "classification_report.txt", "model_config.json", "metrics_summary.json",
             "confusion_matrix.csv", "training_history.csv"]:
    if (src / name).exists():
        shutil.copy(src / name, dst / name)

# 3. summary.json dengan nama kunci yang dibaca app.py
m = json.loads((src / "metrics_summary.json").read_text())
summary = {"accuracy": m["accuracy"], "macro_f1": m["f1_macro"],
           "weighted_f1": m["f1_weighted"], "n_test": m["n_test"]}
(dst / "summary.json").write_text(json.dumps(summary, indent=2))

# 4. per_class_metrics.csv: hanya 7 kelas, index disesuaikan dengan NAMES_ID di evaluate.py
pc = pd.read_csv(src / "per_class_metrics.csv", index_col=0).loc[config.CLASS_NAMES]
try:
    from src.evaluation.evaluate import NAMES_ID
    if set(NAMES_ID) == set(config.LABELS_ID.values()):
        pc.index = [config.LABELS_ID[c] for c in pc.index]
    elif list(NAMES_ID) != list(config.CLASS_NAMES):
        print("PERINGATAN: isi NAMES_ID tidak dikenali, index dibiarkan Inggris.")
except Exception as e:
    print("PERINGATAN: gagal import NAMES_ID:", e)
pc.to_csv(dst / "per_class_metrics.csv")

# 4b. confusion_matrix.csv versi lama? tidak dipakai app, dibiarkan apa adanya.

# 5. confused_pairs.csv dari confusion matrix
cm = pd.read_csv(src / "confusion_matrix.csv", index_col=0)
rows = []
for a in cm.index:
    total = cm.loc[a].sum()
    for p in cm.columns:
        if a != p and cm.loc[a, p] > 0:
            rows.append({"Ekspresi asli": config.LABELS_ID[a], "Diprediksi sebagai": config.LABELS_ID[p],
                         "Jumlah": int(cm.loc[a, p]), "% dari kelas asli": round(100 * cm.loc[a, p] / total, 1)})
pd.DataFrame(rows).sort_values("Jumlah", ascending=False).to_csv(dst / "confused_pairs.csv", index=False)
print("Selesai. Isi reports/:", sorted(p.name for p in dst.iterdir() if p.is_file()))
