from pathlib import Path
import numpy as np
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

app = FastAPI(title="EEG Model Embed Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"


def generate_synthetic_eeg(
    duration_s: float = 6.0,
    sfreq: int = 250,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration_s, int(duration_s * sfreq), endpoint=False)
    channels = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]
    signals: dict[str, list[float]] = {}

    for idx, ch in enumerate(channels):
        phase = idx * 0.65
        alpha_amp = 38.0 if ch.startswith("O") else 16.0
        sig = (
            18.0 * np.sin(2 * np.pi * 2.0 * t + phase)
            + 12.0 * np.sin(2 * np.pi * 6.0 * t + phase * 1.3)
            + alpha_amp * np.sin(2 * np.pi * 10.5 * t + phase * 0.7)
            + 6.0 * np.sin(2 * np.pi * 20.0 * t + phase * 1.9)
            + rng.normal(0.0, 5.0, size=t.shape)
        )
        if ch in ("Fp1", "Fp2"):
            for blink_t in (1.7, 4.4):
                sig += 95.0 * np.exp(-0.5 * ((t - blink_t) / 0.11) ** 2)

        signals[ch] = np.round(sig, 2).tolist()

    return {
        "sfreq": sfreq,
        "unit": "uV",
        "times_s": np.round(t, 4).tolist(),
        "channels": signals,
        "events": [
            {"time_s": 1.7, "label": "Blink"},
            {"time_s": 3.0, "label": "Eyes Closed"},
            {"time_s": 4.4, "label": "Blink"},
        ],
    }


@app.get("/api/eeg")
def get_eeg(
    duration_s: float = Query(6.0, ge=1.0, le=30.0),
    sfreq: int = Query(250, ge=50, le=1000),
    seed: int = Query(42),
):
    payload = generate_synthetic_eeg(duration_s=duration_s, sfreq=sfreq, seed=seed)
    return JSONResponse(payload)



@app.get("/embed")
@app.get("/")
def embed_view():
    response = FileResponse(STATIC_DIR / "embed.html")
    response.headers["Content-Security-Policy"] = "frame-ancestors *"
    return response


@app.get("/health")
def health():
    return {"status": "ok"}