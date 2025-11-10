from fastapi import APIRouter, File, UploadFile
import os
import librosa
import parselmouth
import numpy as np
import math
import tempfile
import shutil
from faster_whisper import WhisperModel

model = WhisperModel("small", device="cpu")

def safe_float(value):
    """Converte valores inválidos (NaN, inf) para 0.0"""
    try:
        if isinstance(value, (float, np.floating)):
            if math.isnan(value) or math.isinf(value):
                return 0.0
            return float(value)
        return float(value)
    except Exception:
        return 0.0

router = APIRouter(prefix="/voice", tags=["voice"])

@router.post("/transcribe")
async def transcribe_voice(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        segments, info = model.transcribe(tmp_path)
        text = " ".join([segment.text for segment in segments])
        return {"text": text.strip(), "language": info.language}
    except Exception as e:
        return {"error": str(e)}
    finally:
        os.remove(tmp_path)

@router.post("/analyze")
async def analyze_voice(file: UploadFile = File(...)):
    print(f"Recebido arquivo: {file.filename}, tipo: {file.content_type}")

    os.makedirs("temp_uploads", exist_ok=True)
    save_path = os.path.join("temp_uploads", file.filename)

    with open(save_path, "wb") as f:
        f.write(await file.read())

    result = {"error": "Falha ao processar o áudio"}

    try:
        # --- Librosa ---
        y, sr = librosa.load(save_path, sr=None)
        duration = float(librosa.get_duration(y=y, sr=sr))
        rms = float(np.mean(librosa.feature.rms(y=y)))
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo_value = float(tempo) if not isinstance(tempo, np.ndarray) else float(tempo[0])
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr).T, axis=0).tolist()
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

        # --- Parselmouth ---
        snd = parselmouth.Sound(save_path)

        pitch_floor = 75.0
        pitch_ceiling = 500.0

        min_period = 1.0 / pitch_ceiling
        max_period = 1.0 / pitch_floor

        pitch = snd.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
        print("Pitch criado com sucesso.", pitch)

        pitch_values = pitch.selected_array["frequency"]
        pitch_values = pitch_values[pitch_values > 0] # Filtra frames sem voz
        pitch_mean = float(np.mean(pitch_values)) if len(pitch_values) > 0 else 0.0
        pitch_std = float(np.std(pitch_values)) if len(pitch_values) > 0 else 0.0

        pointProcess = parselmouth.praat.call(pitch, "To PointProcess")
        print(f"DEBUG: PointProcess criado a partir do Pitch -> {str(pointProcess)}")

        try:
            jitter_local = parselmouth.praat.call(
                pointProcess, "Get jitter (local)", 0.0, 0.0, min_period, max_period, 1.3
            )
        except Exception as e:
            print(f"Erro ao calcular jitter: {e}")
            jitter_local = 0.0

        try:
            # Shimmer precisa do Som E do PointProcess
            shimmer_local = parselmouth.praat.call(
                [snd, pointProcess], "Get shimmer (local)", 0.0, 0.0, min_period, max_period, 1.3, 1.6
            )
        except Exception as e:
            print(f"Erro ao calcular shimmer: {e}")
            shimmer_local = 0.0

        # O resto do seu código está correto
        harmonicity = snd.to_harmonicity_ac()
        hnr = float(np.mean(harmonicity.values)) if harmonicity is not None else 0.0

        formant = snd.to_formant_burg()
        mid_time = snd.get_total_duration() / 2
        f1 = float(formant.get_value_at_time(1, mid_time)) if formant is not None else 0.0
        f2 = float(formant.get_value_at_time(2, mid_time)) if formant is not None else 0.0
        f3 = float(formant.get_value_at_time(3, mid_time)) if formant is not None else 0.0

        # Combina tudo
        result = {
            "duration_seconds": safe_float(duration),
            "rms": safe_float(rms),
            "tempo_bpm": safe_float(tempo_value),
            "mfccs_mean": [safe_float(v) for v in mfccs],
            "spectral_centroid": safe_float(spectral_centroid),
            "spectral_bandwidth": safe_float(spectral_bandwidth),
            "rolloff": safe_float(rolloff),
            "zcr": safe_float(zcr),
            "pitch_mean": safe_float(pitch_mean),
            "pitch_std": safe_float(pitch_std),
            "jitter_local": safe_float(jitter_local),
            "shimmer_local": safe_float(shimmer_local),
            "hnr": safe_float(hnr),
            "formant_f1": safe_float(f1),
            "formant_f2": safe_float(f2),
            "formant_f3": safe_float(f3)
        }


        print("Características extraídas com sucesso:", result)

    except Exception as e:
        print(f"Erro ao processar o arquivo de áudio: {e}")
        result = {"error": str(e)}

    finally:
        if os.path.exists(save_path):
            os.remove(save_path)

    return {
        "message": "Análise concluída!",
        "filename": file.filename,
        "content_type": file.content_type,
        "analysis": result
    }
