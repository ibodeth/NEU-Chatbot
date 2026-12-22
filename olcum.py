"""Bileşen gecikmelerini ölçer: CPU ve (varsa) GPU'da kaç saniye sürdüğünü yazar.

Planlayıcı `veri/olcum.json`'daki gerçek sayıları kullanır; tahminle yetinmez.

    python olcum.py             # hepsini dene (eksik modeli atlar)
    python olcum.py stt tts     # yalnızca seçilenler: stt | tts | gomme | llm

Not: tarayıcı/oyun gibi başka bir şey ekran kartını kullanırken ölçüm şişer; boşta çalıştır.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from ayarlar import KOK

VERI = KOK / "veri"
OLCUM_DOSYA = VERI / "olcum.json"
log = logging.getLogger("asistan.olcum")

ORNEK_SES_SN = 3.0
TEKRAR = 2


def _sure(fn, tekrar=TEKRAR):
    """Isınmadan sonraki en iyi süre (saniye)."""
    sureler = []
    for _ in range(max(1, tekrar)):
        t0 = time.monotonic()
        fn()
        sureler.append(time.monotonic() - t0)
    return min(sureler)


def _oku():
    try:
        return json.loads(OLCUM_DOSYA.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _yaz(veri):
    VERI.mkdir(parents=True, exist_ok=True)
    gecici = OLCUM_DOSYA.with_suffix(".json.tmp")
    gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(gecici, OLCUM_DOSYA)


# --------------------------------------------------------------------------- STT
def stt_olc():
    sonuc = {}
    ses = np.zeros(int(16000 * ORNEK_SES_SN), dtype=np.float32)

    # Whisper (faster-whisper): CPU ve GPU ayrı ayrı
    try:
        from ses import Kulak
        kayit = sonuc.setdefault("whisper-large-v3-turbo", {"vram_gb": 1.85})
        for istenen in ("cpu", "gpu"):
            k = Kulak()
            try:
                k.yukle("large-v3-turbo", istenen)
            except Exception as e:
                log.warning("Whisper %s yüklenemedi: %s", istenen, e)
                continue
            gercek = "gpu" if k.cihaz == "cuda" else "cpu"
            if istenen == "gpu" and gercek != "gpu":
                log.info("Whisper GPU'da açılamadı, GPU ölçümü atlandı")
                continue
            try:
                k.yaziya_dok(ses)                      # ısınma
                kayit[f"{gercek}_sn"] = round(_sure(lambda: k.yaziya_dok(ses)), 3)
                print(f"  Whisper large {gercek}: {kayit[f'{gercek}_sn']:.2f} sn "
                      f"({ORNEK_SES_SN:.0f} sn ses)")
            finally:
                k.bosalt()
    except Exception:
        log.exception("Whisper ölçülemedi")

    # Türkçe STT 66M (sherpa-onnx)
    try:
        from stt import KulakSherpa
        k = KulakSherpa()
        k.yukle()
        k.yaziya_dok(ses)
        t = round(_sure(lambda: k.yaziya_dok(ses)), 4)
        sonuc["turkish-stt-66m"] = {"cpu_sn": t, "gpu_sn": t, "vram_gb": 0.10}
        print(f"  Türkçe STT 66M cpu: {t:.3f} sn ({ORNEK_SES_SN:.0f} sn ses)")
        k.bosalt()
    except Exception as e:
        log.warning("66M STT ölçülemedi: %s", e)
    return sonuc


# --------------------------------------------------------------------------- TTS
def tts_olc():
    sonuc = {}
    metin = "Merhaba, bu bir ses ölçümü. Sayılar da okuyorum: 2024 yılında yüzde 50 indirim."

    # Piper
    try:
        from ses import Agiz
        agiz = Agiz(lambda *a, **k: None)
        agiz.yukle("fettah")
        agiz._piper_sentezle(metin)                # ısınma
        t = round(_sure(lambda: agiz._piper_sentezle(metin)), 3)
        sonuc["piper"] = {"cpu_sn": t, "gpu_sn": t, "vram_gb": 0.15}
        print(f"  Piper cpu: {t:.3f} sn")
    except Exception as e:
        log.warning("Piper ölçülemedi: %s", e)

    # EMA Lightning
    try:
        from tts_ema import EmaSes, var_mi
        if var_mi():
            e = EmaSes()
            e.yukle("cpu")
            e.sentezle(metin)
            t = round(_sure(lambda: e.sentezle(metin)), 3)
            # GPU ölçümü onnxruntime-gpu kuruluysa yapılabilir; şimdilik CPU'nun 1/3'ü varsayılır
            sonuc["ema"] = {"cpu_sn": t, "gpu_sn": round(t / 3, 3), "vram_gb": 0.07,
                            "gpu_tahmini": True}
            print(f"  EMA cpu: {t:.3f} sn")
            e.bosalt()
        else:
            log.info("EMA dosyaları yok, atlandı")
    except Exception as e:
        log.warning("EMA ölçülemedi: %s", e)
    return sonuc


# --------------------------------------------------------------------------- gomme
def gomme_olc():
    sonuc = {}
    metinler = ["İş yeri eğitimi kaç hafta sürer?", "Staj süresi ne kadar?",
                "Ücretli izin hakkı kaç gün?", "Başarı notu nasıl hesaplanır?"]
    try:
        from gomme import Harrier, harrier_var_mi
        if not harrier_var_mi():
            log.info("harrier dosyaları yok, atlandı")
            return sonuc
        h = Harrier()
        h.yukle("cpu")
        h.gom(metinler)                            # ısınma
        t = round(_sure(lambda: h.gom(metinler)), 3)
        sonuc["harrier-oss-v1-0.6b"] = {"cpu_sn": t, "gpu_sn": round(t / 2, 3),
                                        "vram_gb": 0.50, "gpu_tahmini": True}
        print(f"  harrier cpu ({len(metinler)} metin): {t:.3f} sn")
        h.bosalt()
    except Exception as e:
        log.warning("harrier ölçülemedi: %s", e)
    return sonuc


# --------------------------------------------------------------------------- LLM
def llm_olc():
    """llama-server çalışıyorsa TTFT ve saniyedeki token sayısını ölçer."""
    try:
        from ayarlar import Ayarlar
        from llm_llamacpp import LlamaCpp
        import llamacpp_yerel
        import threading
        if not llamacpp_yerel.calisiyor_mu():
            log.info("llama-server çalışmıyor, LLM ölçümü atlandı (uygulama açıkken çalıştır)")
            return {}
        istemci = LlamaCpp(lambda: llamacpp_yerel.ADRES)
        model = llamacpp_yerel.model_yolu()
        ad = model.stem if model else "yerel-model"
        mesajlar = [{"role": "user", "content": "Kısaca merhaba de."}]
        t0 = time.monotonic()
        ilk = None
        parcalar = []
        for tip, veri in istemci.akis(ad, mesajlar, {"num_predict": 48}, threading.Event()):
            if tip == "parca":
                if ilk is None:
                    ilk = time.monotonic() - t0
                parcalar.append(veri)
            elif tip == "son":
                break
        toplam = time.monotonic() - t0
        n = max(1, len("".join(parcalar).split()))
        return {"ttft_sn": round(ilk or toplam, 3), "toplam_sn": round(toplam, 3),
                "kelime_sn": round(n / max(toplam, 1e-6), 2)}
    except Exception as e:
        log.warning("LLM ölçülemedi: %s", e)
        return {}


# --------------------------------------------------------------------------- ana
def calistir(parcalar):
    veri = _oku()
    eski = dict(veri)
    if "stt" in parcalar:
        veri["stt"] = {**veri.get("stt", {}), **stt_olc()}
    if "tts" in parcalar:
        veri["tts"] = {**veri.get("tts", {}), **tts_olc()}
    if "gomme" in parcalar:
        veri["gomme"] = {**veri.get("gomme", {}), **gomme_olc()}
    if "llm" in parcalar:
        olcum = llm_olc()
        if olcum:
            veri["llm"] = olcum
    veri["tarih"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if veri != eski:
        _yaz(veri)
        print(f"\nYazıldı: {OLCUM_DOSYA}")
    else:
        print("\nÖlçüm değişmedi.")
    return veri


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    secili = [a.lower() for a in sys.argv[1:]] or ["stt", "tts", "gomme", "llm"]
    print("Ölçüm başlıyor:", ", ".join(secili))
    calistir(secili)
