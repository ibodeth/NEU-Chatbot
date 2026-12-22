"""Model kayıt defteri: her bileşenin dosyası, boyutu ve VRAM maliyeti için gereken sayılar.

Planlayıcı buradaki gerçek dosya boyutlarını kullanır; olcum.json varsa ölçülen
gecikmelerle değiştirir.
"""
from pathlib import Path

from ayarlar import KOK

MODEL_DIZIN = KOK / "modeller"

# --------------------------------------------------------------------------- LLM
# Qwen3.5-4B: 32 katmanın 24'ü lineer (sabit durum), 8'i full attention.
LLM_MODELERI = {
    "qwen3.5-4b-q4_k_m": {
        "ad": "Qwen3.5-4B Q4_K_M",
        "dosya": MODEL_DIZIN / "llm" / "Qwen3.5-4B-Q4_K_M.gguf",
        "boyut_gb": 2.55,
        "katman": 32,
        "full_attn_katman": 8,
        "kv_head": 4,
        "head_dim": 256,
        "gizli": 2560,
        "baglam_egitim": 262144,
        # Lineer attention katmanlarının sabit durumu (conv + recurrent) — ölçümle güncellenir
        "lineer_durum_gb": 0.06,
        "sessiz_ornek": "gemma3-4b",
    },
    "bilge-9b-talimat-iq4_xs": {
        "ad": "Bilge-9B-Talimat IQ4_XS",
        "dosya": MODEL_DIZIN / "llm" / "Bilge-9B-Talimat-IQ4_XS.gguf",
        "boyut_gb": 4.66,
        "katman": 36,
        "full_attn_katman": 36,
        "kv_head": 8,
        "head_dim": 128,
        "gizli": 4096,
        "baglam_egitim": 32768,
        "lineer_durum_gb": 0.0,
        "sessiz_ornek": None,
    },
    "gemma3-4b": {   # eski motorla karşılaştırma için (Ollama'da)
        "ad": "Gemma 3 4B",
        "dosya": None,
        "boyut_gb": 3.3,
        "katman": 34,
        "full_attn_katman": 34,
        "kv_head": 4,
        "head_dim": 256,
        "gizli": 2560,
        "baglam_egitim": 131072,
        "lineer_durum_gb": 0.0,
        "sessiz_ornek": None,
    },
}

# --------------------------------------------------------------------------- STT
STT_MOTORLERI = {
    "whisper-large-v3-turbo": {
        "ad": "Whisper large-v3-turbo", "dosya": MODEL_DIZIN / "whisper" / "large-v3-turbo",
        "vram_gb": 1.85, "cpu_sn": 8.0, "gpu_sn": 0.9, "not": "En doğru, işlemcide yavaş",
    },
    "whisper-medium": {
        "ad": "Whisper medium", "dosya": MODEL_DIZIN / "whisper" / "medium",
        "vram_gb": 1.35, "cpu_sn": 4.0, "gpu_sn": 0.5, "not": "",
    },
    "whisper-small": {
        "ad": "Whisper small", "dosya": MODEL_DIZIN / "whisper" / "small",
        "vram_gb": 0.75, "cpu_sn": 1.6, "gpu_sn": 0.35, "not": "",
    },
    "turkish-stt-66m": {
        "ad": "Türkçe STT 66M", "dosya": MODEL_DIZIN / "stt" / "66m" / "encoder.int8.onnx",
        # sherpa-onnx'in CPU paketi kurulu: GPU'ya taşımanın ölçülebilir kazancı yok
        "vram_gb": 0.10, "cpu_sn": 0.30, "gpu_sn": 0.30, "not": "Çok hızlı, işlemcide de hızlı",
    },
}

# --------------------------------------------------------------------------- TTS
TTS_MOTORLERI = {
    "piper": {
        "ad": "Piper (fettah)", "dosya": MODEL_DIZIN / "piper" / "tr_TR-fettah-medium.onnx",
        "vram_gb": 0.15, "cpu_sn": 0.10, "gpu_sn": 0.06, "not": "Hazır, hızlı",
    },
    "ema": {
        "ad": "EMA Lightning", "dosya": MODEL_DIZIN / "ema" / "sound.onnx",
        "vram_gb": 0.07, "cpu_sn": 0.12, "gpu_sn": 0.02, "not": "En doğal Türkçe ses",
    },
}

# --------------------------------------------------------------------------- Embedding
GOMME_MOTORLERI = {
    "embeddinggemma": {
        "ad": "embeddinggemma (Ollama)", "dosya": None,
        "vram_gb": 0.75, "cpu_sn": 0.15, "gpu_sn": 0.05, "not": "",
    },
    "harrier-oss-v1-0.6b": {
        "ad": "Harrier 0.6B", "dosya": MODEL_DIZIN / "gomme" / "harrier" / "model_q4f16.onnx",
        "vram_gb": 0.50, "cpu_sn": 0.12, "gpu_sn": 0.03, "not": "Çok dilli, Türkçe güçlü",
    },
    "bilge-embedding-1b": {
        "ad": "Bilge-embedding-1B (TÜBİTAK)",
        "dosya": MODEL_DIZIN / "gomme" / "bilge" / "Bilge-embedding-1B-Q8_0.gguf",
        "vram_gb": 1.35, "cpu_sn": 0.25, "gpu_sn": 0.04, "not": "TÜBİTAK BİLGEM yerli Türkçe vektör modeli",
    },
}

# Kullanıcıya gösterilecek seçenekler (ayarlar.py bunları kullanır)
LLM_SECENEK = {"llamacpp": "llama.cpp (yerel, hızlı)", "ollama": "Ollama (eski motor)"}
STT_SECENEK = {
    "whisper": "Whisper (large / medium / small)",
    "turkish-stt-66m": "Türkçe STT 66M (hızlı)",
}
TTS_SECENEK = {"piper": "Piper", "ema": "EMA Lightning", "evren": "EVREN (internet)"}
GOMME_SECENEK = {
    "embeddinggemma": "embeddinggemma (Ollama)",
    "harrier-oss-v1-0.6b": "Harrier 0.6B",
    "bilge-embedding-1b": "Bilge-embedding-1B (TÜBİTAK)",
}


def dosya_var_mi(yol):
    if yol is None:
        return False
    p = Path(yol)
    return p.is_file() if p.suffix else p.is_dir()


def stt_anahtari(motor, whisper_model):
    """Ayarlardaki (stt_motor, whisper_model) ikilisini kayıt defteri anahtarına çevirir."""
    if motor == "turkish-stt-66m":
        return "turkish-stt-66m"
    return f"whisper-{whisper_model}"
