"""Yerel Sesli Asistan: sunucuyu başlatır ve uygulama penceresini açar.

Çalıştırma:  python app.py     (ya da baslat.bat)
"""
import os
import sys
from pathlib import Path

# Çalışırken internete çıkılmasın; modeller yalnızca yerelden yüklenir.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ayarlar as ayar_modulu  # noqa: E402

ayar_modulu.klasorleri_olustur()

# pythonw ile (konsolsuz) açıldığında çıktıları hata.log'a yönlendir
if sys.stdout is None or sys.stderr is None:
    _log_dosyasi = open(ayar_modulu.VERI / "cikti.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log_dosyasi
    sys.stderr = sys.stderr or _log_dosyasi

import asyncio  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import logging.handlers  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402
import webbrowser  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402

import uvicorn  # noqa: E402
from fastapi import Body, FastAPI, WebSocket  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from asistan import Asistan  # noqa: E402
from bilgi import BILGI_DIZIN  # noqa: E402
from ayarlar import HATA_LOG, PORT, STATIC, VERI, Ayarlar, Hafiza  # noqa: E402
from kayit import TXT  # noqa: E402
from ses import (EvrenHatasi, cihazlari_listele, evren_sartlari_getir,  # noqa: E402
                 evren_sartlari_kabul_et, indirilen_whisper_modelleri)

UYGULAMA_KIMLIGI = "yerel-sesli-asistan"


# --------------------------------------------------------------------------- günlük
def gunlugu_kur():
    kok = logging.getLogger()
    kok.setLevel(logging.INFO)
    bicim = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    dosya = logging.handlers.RotatingFileHandler(HATA_LOG, maxBytes=1_000_000, backupCount=2,
                                                 encoding="utf-8")
    dosya.setFormatter(bicim)
    kok.addHandler(dosya)
    if sys.stdout is not None and getattr(sys.stdout, "isatty", lambda: False)():
        konsol = logging.StreamHandler(sys.stdout)
        konsol.setFormatter(bicim)
        kok.addHandler(konsol)
    for gurultulu in ("uvicorn.access", "httpx", "faster_whisper", "piper"):
        logging.getLogger(gurultulu).setLevel(logging.WARNING)


log = logging.getLogger("app")


# --------------------------------------------------------------------------- yayın
class Yayinci:
    """Arka plan iş parçacıklarından gelen olayları tüm pencerelere iletir."""

    def __init__(self):
        self.loop = None
        self._istemciler = set()
        self._kilit = threading.Lock()
        self.hic_baglandi = False
        self.son_ayrilma = time.monotonic()

    def ekle(self, q):
        with self._kilit:
            self._istemciler.add(q)
            self.hic_baglandi = True

    def cikar(self, q):
        with self._kilit:
            self._istemciler.discard(q)
            self.son_ayrilma = time.monotonic()

    @property
    def istemci_sayisi(self):
        with self._kilit:
            return len(self._istemciler)

    def gonder(self, mesaj: dict):
        if self.loop is None:
            return
        veri = json.dumps(mesaj, ensure_ascii=False)
        with self._kilit:
            hedefler = list(self._istemciler)
        for q in hedefler:
            try:
                self.loop.call_soon_threadsafe(self._koy, q, veri, mesaj.get("tip") == "seviye")
            except RuntimeError:
                pass

    @staticmethod
    def _koy(q, veri, atlanabilir):
        if atlanabilir and q.qsize() > 50:
            return
        try:
            q.put_nowait(veri)
        except asyncio.QueueFull:
            pass


yayinci = Yayinci()
ayarlar = Ayarlar()
hafiza = Hafiza()
PENCERE = None


def yayinla(mesaj):
    yayinci.gonder(mesaj)
    if mesaj.get("tip") == "ayarlar" and PENCERE is not None:
        try:
            PENCERE.set_title(mesaj["ayarlar"].get("asistan_adi") or "Asistan")
        except Exception:
            pass


asistan = Asistan(ayarlar, hafiza, yayinla)


@asynccontextmanager
async def omur(_app):
    yayinci.loop = asyncio.get_running_loop()
    asistan.hazirla()
    yield


app = FastAPI(lifespan=omur, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def onbellek_yok(request, call_next):
    yanit = await call_next(request)
    yanit.headers["Cache-Control"] = "no-store"
    return yanit


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def ana_sayfa():
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/kimlik")
def kimlik():
    return {"uygulama": UYGULAMA_KIMLIGI}


@app.get("/api/durum")
def durum():
    return asistan.anlik()


@app.get("/api/plan")
def plan():
    """Donanım planı: hangi bileşen nerede çalışıyor, kaç MB VRAM kullanılıyor."""
    if asistan.plan is None:
        asistan._plani_hesapla()
    return asistan.plan or {}


@app.get("/api/donanim")
def donanim():
    try:
        import donanim as donanim_modulu
        return donanim_modulu.topla()
    except Exception as e:
        return JSONResponse({"hata": str(e)}, status_code=200)


PRESETLER = {
    "en_iyi": {
        "ad": "En iyi seçenek (Hızlı + Türkçe RAG)",
        "aciklama": "Qwen3.5-4B GPU (8K q8_0) · Bilge-embedding-1B · Türkçe STT 66M · Piper",
        "ayarlar": {
            "llm_motor": "llamacpp",
            "llm_secili": "Qwen3.5-4B-Q4_K_M.gguf",
            "llm_baglam": 8192,
            "llm_kv_tipi": "q8_0",
            "bilgi_kullan": True,
            "bilgi_modeli": "bilge-embedding-1b",
            "stt_motor": "turkish-stt-66m",
            "tts_motoru": "piper",
        },
    },
    "tubitak": {
        "ad": "Tam TÜBİTAK (Bilge)",
        "aciklama": "Bilge-9B-Talimat (Hibrit GPU) · Bilge-embedding-1B · Türkçe STT 66M · Piper",
        "ayarlar": {
            "llm_motor": "llamacpp",
            "llm_secili": "Bilge-9B-Talimat-IQ4_XS.gguf",
            "llm_baglam": 4096,
            "llm_kv_tipi": "q8_0",
            "bilgi_kullan": True,
            "bilgi_modeli": "bilge-embedding-1b",
            "stt_motor": "turkish-stt-66m",
            "tts_motoru": "piper",
        },
    },
}


@app.get("/api/benchmark")
def benchmark():
    """Kayıtlı benchmark sonuçlarını (LLM, embedding, STT, TTS) ve hazır kombinasyonları döndürür."""
    def _oku_json(yol):
        try:
            return json.loads(yol.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {
        "bilge": _oku_json(VERI / "bilge_benchmark.json"),
        "olcum": _oku_json(VERI / "olcum.json"),
        "presetler": PRESETLER,
    }


@app.post("/api/preset/{ad}")
def preset_uygula(ad: str):
    if ad not in PRESETLER:
        return JSONResponse({"ok": False, "hata": "Bilinmeyen kombinasyon"}, status_code=404)
    p = PRESETLER[ad]
    degisen = asistan.ayarlari_guncelle(p["ayarlar"])
    return {"ok": True, "preset": ad, "ad": p["ad"], "degisen": degisen,
            "ayarlar": ayarlar.arayuz_icin()}


@app.post("/api/baslat")
def baslat():
    return {"ok": asistan.baslat()}


@app.post("/api/durdur")
def durdur():
    asistan.durdur()
    return {"ok": True}


@app.post("/api/sustur")
def sustur():
    asistan.sustur()
    return {"ok": True}


@app.post("/api/yazi")
def yazi(veri: dict = Body(...)):
    asistan.yazi_gonder(str(veri.get("metin", "")))
    return {"ok": True}


@app.get("/api/ayarlar")
def ayarlari_getir():
    return ayarlar.arayuz_icin()


@app.post("/api/ayarlar")
def ayarlari_kaydet(veri: dict = Body(...)):
    degisen = asistan.ayarlari_guncelle(veri)
    return {"ok": True, "degisen": degisen, "ayarlar": ayarlar.arayuz_icin()}


@app.delete("/api/hafiza/{sira}")
def hafiza_sil(sira: int):
    return {"ok": asistan.hafiza_sil(sira), "liste": hafiza.liste()}


@app.get("/api/cihazlar")
def cihazlar():
    try:
        return cihazlari_listele()
    except Exception as e:
        return JSONResponse({"hata": str(e), "girisler": [], "cikislar": []}, status_code=200)


@app.get("/api/whisper_modelleri")
def whisper_modelleri():
    return {"indirilen": indirilen_whisper_modelleri(), "kullanilan": asistan.kulak.model_adi}


@app.get("/api/modeller")
def modeller():
    try:
        return {"modeller": asistan._llm.modeller()}
    except Exception as e:
        return {"modeller": [], "hata": str(e)}


@app.post("/api/ses_test")
def ses_test():
    asistan.ses_test()
    return {"ok": True}


@app.get("/api/evren/sartlar")
def evren_sartlar():
    a = ayarlar.hepsi()
    if not a["evren_anahtar"]:
        return {"ok": False, "hata": "Önce Ayarlar'dan EVREN API anahtarını kaydet."}
    try:
        return {"ok": True, **evren_sartlari_getir(a["evren_adres"], a["evren_anahtar"])}
    except EvrenHatasi as e:
        return {"ok": False, "hata": str(e)}


@app.post("/api/evren/sartlar_kabul")
def evren_sartlar_kabul(veri: dict = Body(...)):
    """Kullanıcı arayüzde 'kabul ediyorum'a bastığında çağrılır."""
    a = ayarlar.hepsi()
    if not a["evren_anahtar"]:
        return {"ok": False, "hata": "EVREN API anahtarı kayıtlı değil."}
    try:
        surum = int(veri.get("surum") or 1)
        cevap = evren_sartlari_kabul_et(a["evren_adres"], a["evren_anahtar"], surum)
    except (EvrenHatasi, ValueError) as e:
        return {"ok": False, "hata": str(e)}
    log.info("EVREN kullanım şartları (sürüm %s) kullanıcı tarafından onaylandı", surum)
    asistan.agiz._evren_ara = 0.0          # hemen EVREN'i yeniden dene
    return {"ok": True, "cevap": cevap}


@app.post("/api/yenile")
def yenile():
    asistan.yenile()
    return {"ok": True}


def _sistemde_ac(yol):
    """Dosyayı varsayılan programla, klasörü Dosya Gezgini ile açar."""
    try:
        if os.name == "nt":
            os.startfile(str(yol))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(yol)])
        else:
            subprocess.Popen(["xdg-open", str(yol)])
        return {"ok": True, "yol": str(yol)}
    except Exception as e:
        return {"ok": False, "hata": str(e), "yol": str(yol)}


@app.post("/api/kayit_ac")
def kayit_ac():
    if not TXT.exists():
        TXT.parent.mkdir(parents=True, exist_ok=True)
        TXT.write_text("", encoding="utf-8")
    return _sistemde_ac(TXT)  # Not Defteri ile açar


@app.get("/api/bilgi")
def bilgi_durumu():
    return asistan.bilgi_durumu()


@app.post("/api/bilgi/yenile")
def bilgi_yenile():
    asistan.bilgi_yeniden_oku()
    return {"ok": True}


@app.post("/api/bilgi/klasor_ac")
def bilgi_klasor_ac():
    BILGI_DIZIN.mkdir(parents=True, exist_ok=True)
    return _sistemde_ac(BILGI_DIZIN)


@app.post("/api/one_cik")
def one_cik():
    if PENCERE is not None:
        try:
            PENCERE.restore()
            PENCERE.show()
        except Exception:
            pass
    return {"ok": True}


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    q = asyncio.Queue(maxsize=2000)
    yayinci.ekle(q)

    async def gonderici():
        await websocket.send_text(json.dumps(asistan.anlik(), ensure_ascii=False))
        while True:
            await websocket.send_text(await q.get())

    async def alici():
        while True:
            await websocket.receive_text()

    gorevler = [asyncio.create_task(gonderici()), asyncio.create_task(alici())]
    try:
        await asyncio.wait(gorevler, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for g in gorevler:
            g.cancel()
        yayinci.cikar(q)


# --------------------------------------------------------------------------- başlatma
def _bizim_sunucu_mu(port):
    try:
        acici = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with acici.open(f"http://127.0.0.1:{port}/api/kimlik", timeout=1.5) as r:
            return json.loads(r.read().decode()).get("uygulama") == UYGULAMA_KIMLIGI
    except Exception:
        return False


def _port_bos_mu(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _bos_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _edge_bul():
    adaylar = [shutil.which("msedge")]
    for degisken in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        kok = os.environ.get(degisken)
        if kok:
            adaylar.append(os.path.join(kok, "Microsoft", "Edge", "Application", "msedge.exe"))
    for a in adaylar:
        if a and os.path.exists(a):
            return a
    return None


def pencereyi_ac(url):
    """Önce kendi penceresi (pywebview), olmazsa Edge uygulama modu, o da olmazsa tarayıcı."""
    global PENCERE
    try:
        import webview
        PENCERE = webview.create_window(
            ayarlar["asistan_adi"], url, width=1180, height=800, min_size=(760, 560),
            background_color="#05070d")
        webview.start()
        return
    except Exception:
        log.exception("pywebview penceresi açılamadı, Edge/tarayıcı denenecek")
        PENCERE = None

    edge = _edge_bul()
    if edge:
        subprocess.Popen([edge, f"--app={url}", f"--user-data-dir={VERI / 'edge_profil'}",
                          "--no-first-run", "--no-default-browser-check", "--window-size=1180,800"])
    else:
        webbrowser.open(url)
    # Pencere kapanınca (bağlı istemci kalmayınca) uygulamayı kapat
    bas = time.monotonic()
    while True:
        time.sleep(1)
        if yayinci.istemci_sayisi == 0:
            if yayinci.hic_baglandi and time.monotonic() - yayinci.son_ayrilma > 8:
                return
            if not yayinci.hic_baglandi and time.monotonic() - bas > 120:
                return


def main():
    gunlugu_kur()
    log.info("===== Uygulama başlıyor =====")
    port = PORT
    if not _port_bos_mu(port):
        if _bizim_sunucu_mu(port):
            log.info("Uygulama zaten açık, pencere öne getiriliyor")
            try:
                acici = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                acici.open(urllib.request.Request(f"http://127.0.0.1:{port}/api/one_cik",
                                                  data=b"{}", method="POST"), timeout=2)
            except Exception:
                pass
            return
        port = _bos_port()

    sunucu = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None,
                                           log_level="warning", access_log=False))
    threading.Thread(target=sunucu.run, daemon=True, name="sunucu").start()
    for _ in range(200):
        if sunucu.started:
            break
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}/"
    log.info("Sunucu hazır: %s", url)

    if "--tarayici" in sys.argv:
        webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    else:
        pencereyi_ac(url)

    log.info("Kapanıyor")
    asistan.kapat()
    sunucu.should_exit = True
    time.sleep(0.3)
    logging.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
