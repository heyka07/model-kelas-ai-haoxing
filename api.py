"""
API Penentu Kelas - Haoxing Mandarin Center
Jalankan:  uvicorn api:app --reload
Dokumentasi interaktif otomatis: http://127.0.0.1:8000/docs

Butuh file di folder yang sama:
  placement_ai_csv.py, model_shuo.joblib, model_hsk.joblib
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from placement_ai_csv import HSK_CLASSES, SHUO_CLASSES, predict

app = FastAPI(title="AI Penentu Kelas Haoxing Mandarin Center")

MODELS = {
    "shuo": (joblib.load("model_shuo.joblib"), SHUO_CLASSES),
    "hsk": (joblib.load("model_hsk.joblib"), HSK_CLASSES),
}
DB_PATH = "placement.db"


# ------------------------------------------------------------------ DATABASE
@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


with db() as c:
    c.execute("""
        CREATE TABLE IF NOT EXISTS penempatan (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu TEXT, program TEXT,
            nama TEXT, student_id TEXT,
            skor_pelafalan REAL, skor_kelancaran REAL, skor_tata_bahasa REAL,
            skor_kosakata REAL, skor_nada REAL, skor_komunikasi REAL,
            nilai_akhir REAL, kategori TEXT,
            rekomendasi_ai TEXT, confidence REAL,
            kelas_final_laoshi TEXT, catatan_laoshi TEXT
        )""")


# ------------------------------------------------------------------ SKEMA INPUT
class Skor(BaseModel):
    skor_pelafalan: float = Field(..., ge=0, le=100)
    skor_kelancaran: float = Field(..., ge=0, le=100)
    skor_tata_bahasa: float = Field(..., ge=0, le=100)
    skor_kosakata: float = Field(..., ge=0, le=100)
    skor_nada: float = Field(..., ge=0, le=100)
    skor_komunikasi: float = Field(..., ge=0, le=100)


class SimpanRequest(Skor):
    program: Literal["shuo", "hsk"]
    nama: str
    student_id: Optional[str] = None
    kelas_final_laoshi: str = Field(..., description="Keputusan akhir Laoshi")
    catatan_laoshi: Optional[str] = None


# ------------------------------------------------------------------ ENDPOINT
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/{program}")
def prediksi(program: Literal["shuo", "hsk"], skor: Skor):
    """Langkah 'AI Menganalisis Nilai' dan 'AI Menghasilkan Evaluasi'."""
    model, classes = MODELS[program]
    return predict(model, classes, skor.model_dump())


@app.post("/simpan")
def simpan(req: SimpanRequest):
    """Langkah 'Hasil Sesuai? -> Ya -> Simpan ke Database'.
    Menyimpan saran AI DAN keputusan Laoshi (berguna untuk retraining)."""
    model, classes = MODELS[req.program]
    if req.kelas_final_laoshi not in classes:
        raise HTTPException(400, f"kelas_final_laoshi harus salah satu dari {classes}")

    skor = {k: getattr(req, k) for k in Skor.model_fields}
    hasil = predict(model, classes, skor)

    with db() as c:
        cur = c.execute(
            """INSERT INTO penempatan (waktu, program, nama, student_id,
                skor_pelafalan, skor_kelancaran, skor_tata_bahasa, skor_kosakata,
                skor_nada, skor_komunikasi, nilai_akhir, kategori,
                rekomendasi_ai, confidence, kelas_final_laoshi, catatan_laoshi)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now().isoformat(timespec="seconds"), req.program, req.nama,
             req.student_id, *skor.values(), hasil["nilai_akhir"], hasil["kategori"],
             hasil["rekomendasi_kelas"], hasil["confidence"],
             req.kelas_final_laoshi, req.catatan_laoshi))
        new_id = cur.lastrowid
    return {"id": new_id, "rekomendasi_ai": hasil["rekomendasi_kelas"],
            "kelas_final_laoshi": req.kelas_final_laoshi}


@app.get("/riwayat")
def riwayat(limit: int = 50):
    with db() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT * FROM penempatan ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
