"""
AI Penentu Kelas - Haoxing Mandarin Center (versi CSV)
Dua model terpisah: HSK dan Shuo. Label = level_final_laoshi.
AI hanya merekomendasikan; keputusan akhir tetap di Laoshi.

Pakai di Colab:
    from placement_ai_csv import *
    shuo_model = train("assessments_dummy_shuo.csv", SHUO_CLASSES, "shuo")
    hsk_model  = train("assessments_dummy_hsk.csv",  HSK_CLASSES,  "hsk")
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

HSK_CLASSES = ["HSK 1", "HSK 2", "HSK 3", "HSK 4A", "HSK 4B"]
SHUO_CLASSES = ["Shuo 1", "Shuo 2", "Shuo 3", "Shuo 4", "Shuo 5"]

# Bobot rubrik (total 100%)
WEIGHTS = {
    "skor_pelafalan": 0.20, "skor_kelancaran": 0.20, "skor_tata_bahasa": 0.20,
    "skor_kosakata": 0.20, "skor_nada": 0.10, "skor_komunikasi": 0.10,
}
FEATURES = list(WEIGHTS)
LABELS = {
    "skor_pelafalan": "Pelafalan", "skor_kelancaran": "Kelancaran",
    "skor_tata_bahasa": "Tata Bahasa", "skor_kosakata": "Kosakata",
    "skor_nada": "Nada/Tone", "skor_komunikasi": "Komunikasi",
}
CONFIDENCE_THRESHOLD = 0.60  # di bawah ini -> tandai untuk dicek Laoshi


def kategori_nilai(skor):
    if skor >= 90: return "Excellent"
    if skor >= 80: return "Very Good"
    if skor >= 70: return "Good"
    if skor >= 60: return "Fair"
    return "Needs Improvement"


def validate_scores(scores: dict):
    """Dipakai di form admin: tolak skor kosong / di luar 0-100."""
    for f in FEATURES:
        v = scores.get(f)
        if v is None or pd.isna(v) or not (0 <= v <= 100):
            raise ValueError(f"{f} harus berupa angka 0-100, diterima: {v}")


def weighted_total(scores: dict) -> float:
    return sum(scores[k] * w for k, w in WEIGHTS.items())


# ------------------------------------------------------------------ DATA
def load_clean(path, classes):
    d = pd.read_csv(path)
    n0 = len(d)

    # 1) Hanya data penempatan (pretest). 'nilai_akhir_kelas' = nilai akhir
    #    siswa yang sudah belajar, bukan skenario pendaftar baru.
    d = d[d["jenis_penilaian"] == "pretest_wawancara"]

    # 2) Buang baris skor kosong / di luar rentang 0-100
    bad = d[FEATURES].isna().any(axis=1) | (d[FEATURES] < 0).any(axis=1) \
        | (d[FEATURES] > 100).any(axis=1)
    d = d[~bad].copy()

    d["y"] = d["level_final_laoshi"].map({c: i for i, c in enumerate(classes)})
    d = d.dropna(subset=["y"])
    d["y"] = d["y"].astype(int)
    print(f"{path}: {n0} baris -> {len(d)} dipakai (pretest, bersih)")
    print(d["level_final_laoshi"].value_counts().reindex(classes).to_string())
    return d


# ------------------------------------------------------------------ TRAIN
def train(path, classes, name):
    d = load_clean(path, classes)
    # Split per siswa agar siswa yang sama tidak ada di train & test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(gss.split(d, groups=d["student_id"]))
    X_tr, y_tr = d.iloc[tr][FEATURES], d.iloc[tr]["y"]
    X_te, y_te = d.iloc[te][FEATURES], d.iloc[te]["y"]

    model = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced",
        random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    print(f"\n===== {name.upper()} =====")
    print(classification_report(y_te, pred, target_names=classes, digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_te, pred))
    print(f"Akurasi eksak: {(pred == y_te).mean():.3f} | "
          f"Selisih maks 1 level: {(abs(pred - y_te) <= 1).mean():.3f}")

    joblib.dump(model, f"model_{name}.joblib")
    return model


# ------------------------------------------------------------------ PREDIKSI
def predict(model, classes, scores: dict) -> dict:
    validate_scores(scores)
    proba = model.predict_proba(pd.DataFrame([scores])[FEATURES])[0]
    idx = int(np.argmax(proba))
    conf = float(proba[idx])
    total = weighted_total(scores)
    urut = sorted(FEATURES, key=lambda k: scores[k])
    lemah = [LABELS[k] for k in urut[:2]]
    kuat = [LABELS[k] for k in urut[-2:]][::-1]
    return {
        "nilai_akhir": round(total, 1),
        "kategori": kategori_nilai(total),
        "rekomendasi_kelas": classes[model.classes_[idx]],
        "confidence": round(conf, 3),
        "probabilitas": {classes[c]: round(float(p), 3)
                         for c, p in zip(model.classes_, proba)},
        "perlu_perhatian_laoshi": conf < CONFIDENCE_THRESHOLD,
        "evaluasi": (f"Nilai {total:.1f} ({kategori_nilai(total)}). "
                     f"Kekuatan: {', '.join(kuat)}. "
                     f"Perlu ditingkatkan: {', '.join(lemah)}."),
    }


if __name__ == "__main__":
    shuo = train("assessments_dummy_shuo.csv", SHUO_CLASSES, "shuo")
    hsk = train("assessments_dummy_hsk.csv", HSK_CLASSES, "hsk")
    contoh = dict(skor_pelafalan=75, skor_kelancaran=70, skor_tata_bahasa=68,
                  skor_kosakata=72, skor_nada=65, skor_komunikasi=80)
    print("\nContoh Shuo:", predict(shuo, SHUO_CLASSES, contoh))
    print("\nContoh HSK:", predict(hsk, HSK_CLASSES, contoh))
