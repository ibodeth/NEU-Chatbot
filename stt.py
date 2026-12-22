"""Ses tanıma motorları.

- Whisper (faster-whisper): mevcut `ses.Kulak`, en doğru seçenek.
- Türkçe STT 66M (sherpa-onnx zipformer transducer): çok hızlı, işlemcide bile
  gerçek zamanın çok üstünde; noktalama üretmez, burada basitçe düzeltilir.

İkisi de aynı arayüzü verir:  yukle(model, tercih) / yaziya_dok(ses, ipucu) / bosalt()
"""
import json
import logging
import threading
import time

import numpy as np

from ayarlar import KOK
from motorlar import MODEL_DIZIN
from ses import SesHatasi, halusinasyon_mu

log = logging.getLogger("asistan.stt")

STT_DIZIN = MODEL_DIZIN / "stt" / "66m"


class KulakSherpa:
    """sherpa-onnx ile çalışan 66M'lik Türkçe zipformer transducer."""

    motor = "turkish-stt-66m"

    def __init__(self):
        self.model = None
        self.cihaz = None
        self.bilgi = ""
        self.model_adi = ""
        self._kilit = threading.Lock()

    def _eksikler(self):
        return [ad for ad in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx",
                              "tokens.txt", "config.json") if not (STT_DIZIN / ad).exists()]

    def yukle(self, model_adi="turkish-stt-66m", tercih="otomatik"):
        eksik = self._eksikler()
        if eksik:
            raise SesHatasi(
                "Türkçe STT 66M dosyaları eksik (" + ", ".join(eksik) +
                "). Bir kez internet açıkken kurulum.bat çalıştır ya da `python indir.py stt`.")
        try:
            import sherpa_onnx
        except Exception as e:
            raise SesHatasi(f"sherpa-onnx kurulu değil: {e}") from e

        cfg = json.loads((STT_DIZIN / "config.json").read_text(encoding="utf-8"))
        t0 = time.time()
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(STT_DIZIN / "tokens.txt"),
            encoder=str(STT_DIZIN / "encoder.int8.onnx"),
            decoder=str(STT_DIZIN / "decoder.int8.onnx"),
            joiner=str(STT_DIZIN / "joiner.int8.onnx"),
            num_threads=max(1, min(4, (__import__("os").cpu_count() or 4) - 1)),
            sample_rate=int(cfg.get("sample_rate", 16000)),
            feature_dim=int(cfg.get("feature_dim", 80)),
            decoding_method=cfg.get("decoding_method", "greedy_search"),
            max_active_paths=int(cfg.get("max_active_paths", 4)),
            provider="cpu",
        )
        # Isınma: ilk çözümleme her zaman daha yavaş
        self._coz(rec, np.zeros(16000, dtype=np.float32) + 1e-3)
        with self._kilit:
            self.model, self.cihaz = rec, "cpu"
            self.model_adi = "turkish-stt-66m"
        self.bilgi = "İşlemci"
        log.info("Türkçe STT 66M yüklendi (%.1f sn)", time.time() - t0)
        return self.bilgi

    def bosalt(self):
        with self._kilit:
            self.model = None
            self.cihaz = None

    @staticmethod
    def _coz(rec, ses):
        akis = rec.create_stream()
        akis.accept_waveform(16000, ses.astype(np.float32))
        akis.input_finished()
        while rec.is_ready(akis):
            rec.decode_stream(akis)
        return rec.get_result(akis)

    def yaziya_dok(self, ses: np.ndarray, ipucu: str = None) -> str:
        with self._kilit:
            rec = self.model
        if rec is None:
            raise SesHatasi("Ses tanıma modeli henüz hazır değil")
        metin = (self._coz(rec, ses) or "").strip()
        if not metin or halusinasyon_mu(metin):
            return ""
        return _duzenle(metin)


_SORU_KELIMELERI = ("mi", "mı", "mu", "mü", "neden", "niye", "nasıl", "kaç", "kim",
                    "nerede", "nereye", "hangi", "ne zaman")


def _duzenle(metin: str) -> str:
    """Transducer çıktısını okunur hale getirir: ilk harf büyük, soru işareti."""
    metin = " ".join(metin.split())
    if not metin:
        return metin
    metin = metin[0].upper() + metin[1:]
    if metin[-1] not in ".!?":
        kelimeler = set(metin.lower().replace("?", " ").split())
        if kelimeler & set(_SORU_KELIMELERI):
            metin += "?"
        else:
            metin += "."
    return metin


def olustur(motor: str):
    """Ayarlardaki motora göre ses tanıma nesnesi."""
    if motor == "turkish-stt-66m":
        return KulakSherpa()
    from ses import Kulak
    return Kulak()


def hazir_mi(motor: str) -> bool:
    if motor == "turkish-stt-66m":
        return not KulakSherpa()._eksikler()
    from ses import whisper_model_sec
    return whisper_model_sec("large-v3-turbo")[1] is not None
