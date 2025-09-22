#!/usr/bin/env python3
"""
ai_vocal.py — AI multifunzione:
- Modalità CLI/API:
    python ai_vocal.py train
    python ai_vocal.py predict --eta 44 --stipendio 4600 --esperienza 18
    python ai_vocal.py serve --host 0.0.0.0 --port 8000
- Modalità Vocale (default se nessun argomento):
    python ai_vocal.py
"""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

# Carica .env se presente
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("⚠️ Consiglio: installa python-dotenv per usare i file .env")

# ---------- Config ----------
BASE = Path(__file__).parent
DATA_PATH = Path(os.getenv("DATA_PATH", BASE / "dataset.csv"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE / "model.joblib"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ---------- Dataset ----------
def ensure_dataset(n_new: int = 500, seed: int = 42) -> pd.DataFrame:
    """Crea dataset sintetico se non esiste."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    df0 = pd.DataFrame({
        'età': [22, 25, 47, 52, 46, 56, 33, 40, 29, 60, 35, 28, 44, 50, 38],
        'stipendio': [1500, 2000, 5000, 6000, 3500, 8000, 4200, 4800, 3000, 9000,
                      4100, 2900, 4600, 5500, 3800],
        'esperienza': [1, 2, 20, 25, 15, 30, 8, 12, 4, 35, 9, 3, 18, 22, 10],
        'compra': [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0]
    })

    rng = np.random.default_rng(seed)
    eta = rng.integers(20, 66, size=n_new)
    stipendio = rng.integers(1500, 9001, size=n_new)
    esperienza = rng.integers(1, 41, size=n_new)

    score = (
        0.02 * (eta - 20) +
        0.00045 * stipendio +
        0.06 * esperienza +
        rng.normal(0, 1.2, size=n_new)
    )
    prob = 1 / (1 + np.exp(-score/10))
    compra = (prob > 0.5).astype(int)

    df_syn = pd.DataFrame({
        "età": eta, "stipendio": stipendio, "esperienza": esperienza, "compra": compra
    })

    df = pd.concat([df0, df_syn], ignore_index=True)
    df.to_csv(DATA_PATH, index=False)
    return df

# ---------- Modello ----------
def build_pipeline() -> Pipeline:
    """Costruisce pipeline di ML."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, solver="lbfgs"))
    ])

def train_model():
    """Allena e salva il modello."""
    df = ensure_dataset()
    X = df[["età", "stipendio", "esperienza"]].values
    y = df["compra"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

    print(f"✅ Training completato — Accuracy: {acc:.3f}, AUC: {auc:.3f}")
    joblib.dump(model, MODEL_PATH)
    print(f"💾 Modello salvato in {MODEL_PATH}")

def load_model() -> Pipeline:
    """Carica il modello allenato."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modello mancante, esegui prima: python ai_vocal.py train")
    return joblib.load(MODEL_PATH)

def predict_single(eta: float, stipendio: float, esperienza: float):
    """Predizione per un singolo campione."""
    model = load_model()
    X = np.array([[eta, stipendio, esperienza]])
    prob = float(model.predict_proba(X)[0][1])
    return int(prob >= 0.5), prob

# ---------- CLI ----------
def cli_predict(args):
    label, prob = predict_single(args.eta, args.stipendio, args.esperienza)
    txt = "Sì (compra)" if label else "No (non compra)"
    print(f"🔮 Predizione: {txt} — Probabilità {prob*100:.1f}%")

def cli_train(_):
    train_model()

def cli_serve(args):
    """Avvia server FastAPI."""
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel
        import uvicorn
    except ImportError:
        raise ImportError("⚠️ Devi installare fastapi, uvicorn e pydantic (pip install fastapi uvicorn pydantic)")

    model = load_model()
    app = FastAPI(title="Acquisto Predictor", version="1.0.0")

    class Payload(BaseModel):
        eta: float
        stipendio: float
        esperienza: float

    @app.post("/predict")
    def predict(p: Payload):
        X = np.array([[p.eta, p.stipendio, p.esperienza]])
        prob = float(model.predict_proba(X)[0][1])
        label = int(prob >= 0.5)
        return {"prediction": label, "probability": prob}

    uvicorn.run(app, host=args.host, port=args.port)

# ---------- Vocale ----------
def run_voice_chat():
    """Modalità chatbot vocale con OpenAI + TTS."""
    if not OPENAI_API_KEY:
        raise EnvironmentError("❌ OPENAI_API_KEY mancante. Definiscilo in .env o variabili d’ambiente.")

    import speech_recognition as sr
    from openai import OpenAI
    from gtts import gTTS
    import tempfile
    import pygame

    client = OpenAI(api_key=OPENAI_API_KEY)

    def speak(text: str):
        tts = gTTS(text=text, lang="en")
        with tempfile.NamedTemporaryFile(delete=True, suffix=".mp3") as fp:
            tts.save(fp.name)
            pygame.mixer.init()
            pygame.mixer.music.load(fp.name)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)

    def listen() -> str | None:
        r = sr.Recognizer()
        with sr.Microphone() as source:
            print("🎙️ Speak now...")
            audio = r.listen(source)
        try:
            return r.recognize_google(audio)
        except sr.UnknownValueError:
            print("❌ Non capito.")
        except sr.RequestError:
            print("❌ Errore servizio di riconoscimento.")
        return None

    print("🎤 Voice AI Chatbot (dici 'exit' per uscire)")
    while True:
        text = listen()
        if not text:
            continue
        if text.lower() == "exit":
            speak("Goodbye!")
            print("👋 Goodbye!")
            break

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": text},
            ],
            max_tokens=150,
            temperature=0.7,
        )
        reply = response.choices[0].message.content
        print("AI:", reply)
        speak(reply)

# ---------- Main ----------
def build_parser():
    p = argparse.ArgumentParser(description="AI multifunzione")
    sub = p.add_subparsers(dest="cmd")

    sp_train = sub.add_parser("train", help="Allena e salva il modello")
    sp_train.set_defaults(func=cli_train)

    sp_pred = sub.add_parser("predict", help="Predizione da CLI")
    sp_pred.add_argument("--eta", type=float, required=True)
    sp_pred.add_argument("--stipendio", type=float, required=True)
    sp_pred.add_argument("--esperienza", type=float, required=True)
    sp_pred.set_defaults(func=cli_predict)

    sp_serve = sub.add_parser("serve", help="API REST con FastAPI")
    sp_serve.add_argument("--host", type=str, default=os.getenv("HOST", "127.0.0.1"))
    sp_serve.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    sp_serve.set_defaults(func=cli_serve)

    return p

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd:  # CLI/API
        args.func(args)
    else:  # Default: Chat vocale
        run_voice_chat()
