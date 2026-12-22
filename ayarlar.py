"""Yollar ve kalıcı ayarlar."""
import copy
import json
import os
import threading
from pathlib import Path

KOK = Path(__file__).resolve().parent
VERI = KOK / "veri"
MODELLER = KOK / "modeller"
WHISPER_DIZIN = MODELLER / "whisper"
PIPER_DIZIN = MODELLER / "piper"
KAYITLAR = KOK / "kayitlar"
STATIC = KOK / "static"

AYAR_DOSYASI = VERI / "ayarlar.json"
HAFIZA_DOSYASI = VERI / "hafiza.json"
HATA_LOG = VERI / "hata.log"

PORT = 8765
PIPER_VARSAYILAN_SES = "tr_TR-fettah-medium"

VARSAYILAN = {
    "asistan_adi": "Asistan",
    "kullanici_adi": "",
    "llm_motor": "llamacpp",          # llamacpp (yerel GGUF) | ollama (eski motor)
    "llm_secili": "Qwen3.5-4B-Q4_K_M.gguf",  # modeller/llm içindeki seçili GGUF (boşsa otomatik)
    "llm_model": "gemma3:4b",         # yalnızca Ollama motoru için
    "llm_baglam": 8192,               # llama.cpp bağlam penceresi (token)
    "llm_kv_tipi": "q8_0",            # q8_0 (az VRAM) | fp16
    "ollama_adres": "http://127.0.0.1:11434",
    "whisper_model": "large-v3-turbo",  # small (hızlı) | medium | large-v3-turbo (en doğru)
    "whisper_secildi": False,         # kurulumda model seçimi soruldu mu
    "whisper_cihaz": "otomatik",      # otomatik | gpu | cpu
    "piper_ses": PIPER_VARSAYILAN_SES,
    "tts_motoru": "piper",            # piper (yerel) | ema (yerel) | evren (EVREN LLM API, internet gerekir)
    "stt_motor": "whisper",           # whisper (large/medium/small) | turkish-stt-66m (sherpa-onnx)
    "evren_adres": "https://evren-llmapi.ssyz.org.tr/v1",
    "evren_anahtar": "",              # API anahtarı; arayüze hiçbir zaman geri gönderilmez
    "evren_ses": "deniz",             # deniz | ece | emre | kaan
    "sesli_cevap": True,
    "konusma_hizi": 1.0,              # 1.0 normal, >1 daha hızlı
    "sessizlik_sn": 1.0,              # bu kadar susunca konuşman bitti sayılır
    "vad_esik": 0.5,                  # konuşma algılama eşiği (0.3 hassas, 0.8 seçici)
    "mikrofon": None,                 # cihaz numarası, None = Windows varsayılanı
    "hoparlor": None,
    "cevap_uzunlugu": "kisa",         # kisa | normal
    "bilgi_kullan": True,             # bilgi klasöründeki soru-cevapları kullan (RAG)
    "bilgi_modeli": "embeddinggemma", # anlam araması için Ollama embedding modeli
    "gecmis_tur": 10,                 # modele verilen son soru-cevap sayısı
}

# Ayar adı -> (tip, alt sınır, üst sınır) ; sınır None ise denetlenmez
_KURALLAR = {
    "asistan_adi": (str, None, None),
    "kullanici_adi": (str, None, None),
    "llm_model": (str, None, None),
    "llm_secili": (str, None, None),
    "llm_motor": (str, None, None),
    "llm_baglam": (int, 1024, 65536),
    "llm_kv_tipi": (str, None, None),
    "stt_motor": (str, None, None),
    "ollama_adres": (str, None, None),
    "whisper_model": (str, None, None),
    "whisper_secildi": (bool, None, None),
    "whisper_cihaz": (str, None, None),
    "piper_ses": (str, None, None),
    "tts_motoru": (str, None, None),
    "evren_adres": (str, None, None),
    "evren_anahtar": (str, None, None),
    "evren_ses": (str, None, None),
    "sesli_cevap": (bool, None, None),
    "konusma_hizi": (float, 0.6, 1.6),
    "sessizlik_sn": (float, 0.4, 3.0),
    "vad_esik": (float, 0.2, 0.9),
    "mikrofon": (int, None, None),
    "hoparlor": (int, None, None),
    "cevap_uzunlugu": (str, None, None),
    "bilgi_kullan": (bool, None, None),
    "bilgi_modeli": (str, None, None),
    "gecmis_tur": (int, 1, 40),
}

WHISPER_MODELLERI = ("small", "medium", "large-v3-turbo")

EVREN_SESLERI = ("deniz", "ece", "emre", "kaan")

_SECENEKLER = {
    "tts_motoru": ("piper", "ema", "evren"),
    "stt_motor": ("whisper", "turkish-stt-66m"),
    "llm_motor": ("llamacpp", "ollama"),
    "llm_kv_tipi": ("q8_0", "fp16"),
    "bilgi_modeli": ("embeddinggemma", "harrier-oss-v1-0.6b", "bilge-embedding-1b"),
    "evren_ses": EVREN_SESLERI,
    "whisper_model": WHISPER_MODELLERI,
    "whisper_cihaz": ("otomatik", "gpu", "cpu"),
    "cevap_uzunlugu": ("kisa", "normal"),
}


def klasorleri_olustur():
    for d in (VERI, MODELLER, WHISPER_DIZIN, PIPER_DIZIN, KAYITLAR,
              MODELLER / "llm", MODELLER / "stt" / "66m", MODELLER / "ema",
              MODELLER / "gomme" / "harrier", MODELLER / "gomme" / "bilge",
              KOK / "llamacpp"):
        d.mkdir(parents=True, exist_ok=True)


def _json_oku(yol: Path, varsayilan):
    try:
        with open(yol, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return varsayilan


def _json_yaz(yol: Path, veri):
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(yol.suffix + ".tmp")
    with open(gecici, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)
    os.replace(gecici, yol)


def _donustur(ad, deger):
    tip, alt, ust = _KURALLAR[ad]
    if deger is None:
        if ad in ("mikrofon", "hoparlor"):
            return None
        raise ValueError(ad)
    if tip is bool:
        if isinstance(deger, str):
            deger = deger.strip().lower() in ("1", "true", "evet", "acik", "açık")
        return bool(deger)
    if tip is int:
        if isinstance(deger, str) and deger.strip() in ("", "varsayilan", "null"):
            if ad in ("mikrofon", "hoparlor"):
                return None
        deger = int(deger)
    elif tip is float:
        deger = float(deger)
    else:
        deger = str(deger).strip()[:200]
    if alt is not None:
        deger = max(alt, deger)
    if ust is not None:
        deger = min(ust, deger)
    if ad in _SECENEKLER and deger not in _SECENEKLER[ad]:
        raise ValueError(ad)
    if ad == "evren_adres" and not deger.startswith(("https://", "http://")):
        raise ValueError(ad)
    if ad == "evren_anahtar":
        # Sık yapılan yapıştırma hataları: tırnaklar, "Bearer " öneki, görünmez karakterler
        deger = deger.strip().strip("\"'“”‘’`").strip()
        if deger.lower().startswith("bearer "):
            deger = deger[7:].strip()
        deger = "".join(ch for ch in deger if ch.isprintable())
        if any(ch.isspace() for ch in deger):
            raise ValueError(ad)
    return deger


class Ayarlar:
    def __init__(self):
        self._kilit = threading.Lock()
        okunan = _json_oku(AYAR_DOSYASI, {})
        self._veri = copy.deepcopy(VARSAYILAN)
        if isinstance(okunan, dict):
            for ad, deger in okunan.items():
                if ad in _KURALLAR:
                    try:
                        self._veri[ad] = _donustur(ad, deger)
                    except (ValueError, TypeError):
                        pass
        if not self._veri["asistan_adi"]:
            self._veri["asistan_adi"] = VARSAYILAN["asistan_adi"]

    def __getitem__(self, ad):
        with self._kilit:
            return self._veri[ad]

    def hepsi(self):
        with self._kilit:
            return copy.deepcopy(self._veri)

    def arayuz_icin(self):
        """Arayüze gönderilecek ayarlar: API anahtarının kendisi yerine yalnızca var/yok bilgisi."""
        veri = self.hepsi()
        veri["evren_anahtar_var"] = bool(veri.pop("evren_anahtar", ""))
        return veri

    def guncelle(self, yeni: dict):
        """Geçerli alanları günceller, değişen alan adlarını döndürür."""
        degisen = []
        with self._kilit:
            for ad, deger in (yeni or {}).items():
                if ad not in _KURALLAR:
                    continue
                try:
                    deger = _donustur(ad, deger)
                except (ValueError, TypeError):
                    continue
                if ad == "asistan_adi" and not deger:
                    continue
                if self._veri.get(ad) != deger:
                    self._veri[ad] = deger
                    degisen.append(ad)
            if degisen:
                _json_yaz(AYAR_DOSYASI, self._veri)
        return degisen


class Hafiza:
    """Asistanın kalıcı olarak hatırladığı kısa bilgiler."""

    SINIR = 60

    def __init__(self):
        self._kilit = threading.Lock()
        veri = _json_oku(HAFIZA_DOSYASI, {})
        bilgiler = veri.get("bilgiler", []) if isinstance(veri, dict) else []
        self._bilgiler = [b for b in bilgiler if isinstance(b, dict) and b.get("metin")]

    def liste(self):
        with self._kilit:
            return [dict(b) for b in self._bilgiler]

    def ekle(self, metin: str, zaman: str):
        metin = " ".join(str(metin).split())[:300]
        if not metin:
            return False
        with self._kilit:
            if any(b["metin"].lower() == metin.lower() for b in self._bilgiler):
                return True
            self._bilgiler.append({"metin": metin, "zaman": zaman})
            self._bilgiler = self._bilgiler[-self.SINIR:]
            _json_yaz(HAFIZA_DOSYASI, {"bilgiler": self._bilgiler})
        return True

    def sil(self, sira: int):
        with self._kilit:
            if 0 <= sira < len(self._bilgiler):
                del self._bilgiler[sira]
                _json_yaz(HAFIZA_DOSYASI, {"bilgiler": self._bilgiler})
                return True
        return False
