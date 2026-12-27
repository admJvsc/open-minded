import base64
import io
import tempfile
import threading
from pathlib import Path

import mne
import numpy as np
from matplotlib.figure import Figure
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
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

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
READERS = {".edf": mne.io.read_raw_edf, ".bdf": mne.io.read_raw_bdf}
MAX_BYTES = 20 * 1024 * 1024
MONTAGE = mne.channels.make_standard_montage("standard_1005")
KNOWN = {name.lower() for name in MONTAGE.ch_names}
PREFERRED = ["fp1", "fp2", "c3", "c4", "o1", "o2"]
LOCK = threading.Lock()  # jedna analiza naraz (mała instancja, matplotlib)


class UploadError(Exception):
    pass


def clean_name(name: str) -> str:
    return name.replace("EEG ", "").replace("-REF", "").replace("-LE", "").strip(" .")


def generate_synthetic_eeg(
    duration_s: float = 6.0,
    sfreq: int = 250,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration_s, int(duration_s * sfreq), endpoint=False)
    channels = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]
    signals: dict[str, list[float]] = {}

    blinks = [float(rng.uniform(0.1, 0.4) * duration_s), float(rng.uniform(0.6, 0.9) * duration_s)]
    alpha_hz = rng.uniform(8.5, 12.0)
    alpha_gain = rng.uniform(0.5, 1.5)

    for ch in channels:
        phases = rng.uniform(0, 2 * np.pi, size=4)
        alpha_amp = alpha_gain * (38.0 if ch.startswith("O") else 16.0)
        sig = (
            rng.uniform(8, 25) * np.sin(2 * np.pi * 2.0 * t + phases[0])
            + rng.uniform(5, 18) * np.sin(2 * np.pi * 6.0 * t + phases[1])
            + alpha_amp * np.sin(2 * np.pi * alpha_hz * t + phases[2])
            + rng.uniform(3, 10) * np.sin(2 * np.pi * 20.0 * t + phases[3])
            + rng.normal(0.0, 5.0, size=t.shape)
        )
        if ch in ("Fp1", "Fp2"):
            for blink_t in blinks:
                sig += 95.0 * np.exp(-0.5 * ((t - blink_t) / 0.11) ** 2)

        signals[ch] = np.round(sig, 2).tolist()

    return {
        "sfreq": sfreq,
        "unit": "uV",
        "times_s": np.round(t, 4).tolist(),
        "channels": signals,
        "events": [{"time_s": round(b, 2), "label": "Blink"} for b in blinks],
    }


@app.get("/api/eeg")
def get_eeg(
    duration_s: float = Query(6.0, ge=1.0, le=30.0),
    sfreq: int = Query(250, ge=50, le=1000),
    seed: int = Query(42),
):
    payload = generate_synthetic_eeg(duration_s=duration_s, sfreq=sfreq, seed=seed)
    return JSONResponse(payload)



@app.post("/api/upload")
def upload_eeg(file: UploadFile = File(...), band: str = "alpha"):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in READERS or band not in BANDS:
        raise HTTPException(400, "Obsługiwane pliki: EDF i BDF")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Plik jest większy niż 20 MB")

    with LOCK:
        # plik tymczasowy znika po analizie
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                return analyze(tmp.name, suffix, band)
            except UploadError as error:
                raise HTTPException(422, str(error))
            except Exception:
                raise HTTPException(422, "Nie udało się odczytać pliku EEG")


def analyze(path: str, suffix: str, band: str) -> dict:
    raw = READERS[suffix](path, preload=False, verbose="error")
    raw.rename_channels(clean_name)
    picks = [c for c in raw.ch_names if c.lower() in KNOWN]
    if len(picks) < 4:
        raise UploadError("Za mało rozpoznanych elektrod (potrzebne min. 4, np. Fp1, C3, O1)")
    raw.pick(picks).crop(tmax=min(60, raw.times[-1])).load_data(verbose="error")
    if raw.times[-1] < 4 or raw.info["sfreq"] < 64:
        raise UploadError("Potrzebne min. 4 s nagrania i próbkowanie min. 64 Hz")
    raw.set_montage(MONTAGE, match_case=False, verbose="error")

    psd = raw.compute_psd(fmin=1, fmax=30, verbose="error")
    lo, hi = BANDS[band]
    mask = (psd.freqs >= lo) & (psd.freqs < hi)
    power = 10 * np.log10(psd.get_data()[:, mask].mean(axis=1) * 1e12 + 1e-20)

    fig = Figure(figsize=(4, 4))
    ax = fig.subplots()
    image, _ = mne.viz.plot_topomap(
        power, raw.info, axes=ax, cmap="viridis", vlim=(power.min(), power.max()), show=False
    )
    fig.colorbar(image, ax=ax, label="dB")
    ax.set_title(f"{band} ({lo}-{hi} Hz)")
    png = io.BytesIO()
    fig.savefig(png, format="png")

    # do wykresu: pierwsze 10 s, filtr 1-30 Hz, 125 Hz, maks. 8 kanałów
    view = raw.copy().crop(tmax=min(10, raw.times[-1]))
    view.filter(1, 30, verbose="error").resample(125, verbose="error")
    names = [c for c in view.ch_names if c.lower() in PREFERRED]
    names += [c for c in view.ch_names if c not in names]
    names = names[:8]
    values = view.get_data(picks=names) * 1e6

    return {
        "sfreq": 125,
        "unit": "uV",
        "times_s": np.round(view.times, 4).tolist(),
        "channels": {n: np.round(v, 2).tolist() for n, v in zip(names, values)},
        "events": [],
        "topomap": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(),
    }


@app.get("/embed")
@app.get("/")
def embed_view():
    response = FileResponse(STATIC_DIR / "embed.html")
    response.headers["Content-Security-Policy"] = "frame-ancestors *"
    return response


@app.get("/health")
def health():
    return {"status": "ok"}