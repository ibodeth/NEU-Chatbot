"""Tek seferlik kurulum ve kontrol.

    python kurulum.py            eksik modelleri indirir, her şeyi kontrol eder (internet gerekir)
    python kurulum.py --kontrol  yalnızca kontrol eder, hiçbir şey indirmez

kurulum.bat bunu otomatik çalıştırır.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

KOK = Path(__file__).resolve().parent
os.chdir(KOK)
sys.path.insert(0, str(KOK))
os.environ.pop("HF_HUB_OFFLINE", None)          # kurulumda indirme serbest
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import indir  # noqa: E402
import llamacpp_yerel  # noqa: E402
import ollama_yerel  # noqa: E402
import planlayici  # noqa: E402
from ayarlar import PIPER_DIZIN, STATIC, WHISPER_DIZIN, Ayarlar, klasorleri_olustur  # noqa: E402

SADECE_KONTROL = "--kontrol" in sys.argv

sorunlar = []
uyarilar = []


def baslik(metin):
    print(f"\n── {metin} " + "─" * max(0, 56 - len(metin)))


def tamam(metin):
    print(f"  [OK]    {metin}")


def uyar(metin):
    print(f"  [UYARI] {metin}")
    uyarilar.append(metin)


def sorun(metin):
    print(f"  [EKSİK] {metin}")
    sorunlar.append(metin)


def bilgi(metin):
    print(f"          {metin}")


def _boyut(n):
    return f"{n / 1024 / 1024:,.0f} MB".replace(",", ".")


def indir(url, hedef: Path):
    gecici = hedef.with_name(hedef.name + ".part")
    istek = urllib.request.Request(url, headers={"User-Agent": "yerel-sesli-asistan-kurulum"})
    with urllib.request.urlopen(istek, timeout=60) as r, open(gecici, "wb") as f:
        toplam = int(r.headers.get("Content-Length") or 0)
        inen, son = 0, 0.0
        while True:
            parca = r.read(1 << 20)
            if not parca:
                break
            f.write(parca)
            inen += len(parca)
            if time.time() - son > 0.3:
                son = time.time()
                oran = f" (%{inen * 100 // toplam})" if toplam else ""
                print(f"\r          {hedef.name}: {_boyut(inen)}{oran}   ", end="", flush=True)
    print()
    os.replace(gecici, hedef)


# --------------------------------------------------------------------------- adımlar
def python_kontrol():
    baslik("Python")
    v = sys.version_info
    bit64 = sys.maxsize > 2 ** 32
    if v < (3, 10) or not bit64:
        sorun(f"Python {v.major}.{v.minor} {'64' if bit64 else '32'}-bit. Python 3.10-3.13 (64-bit) gerekli.")
    else:
        tamam(f"Python {v.major}.{v.minor}.{v.micro} (64-bit)")


def paket_kontrol():
    baslik("Paketler")
    gerekli = {
        "numpy": "numpy", "sounddevice": "sounddevice", "faster_whisper": "faster-whisper",
        "piper": "piper-tts", "onnxruntime": "onnxruntime", "fastapi": "fastapi",
        "uvicorn": "uvicorn", "websockets": "websockets", "webview": "pywebview",
        "sherpa_onnx": "sherpa-onnx", "normalizer_tr": "normalizer-tr",
        "tokenizers": "tokenizers", "huggingface_hub": "huggingface-hub",
    }
    eksik = []
    for modul, paket in gerekli.items():
        try:
            __import__(modul)
        except Exception as e:
            eksik.append(paket)
            if modul == "webview":
                uyar(f"pywebview yüklenemedi ({e}). Uygulama Edge penceresinde açılacak.")
            else:
                sorun(f"{paket} yüklenemedi: {e}")
    if not eksik:
        tamam("Tüm paketler kurulu")


def gpu_bilgisi():
    baslik("Ekran kartı")
    smi = shutil.which("nvidia-smi")
    if not smi:
        bilgi("NVIDIA ekran kartı bulunamadı. Ses tanıma işlemcide çalışacak (biraz daha yavaş).")
        return None
    try:
        cikti = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        cikti = ""
    if not cikti:
        bilgi("nvidia-smi çalıştı ama ekran kartı bilgisi alınamadı.")
        return None
    tamam(f"NVIDIA: {cikti.splitlines()[0]}")
    return cikti


WHISPER_SECENEKLERI = {
    "1": ("small", "Hızlı    (small, ~0,5 GB): işlemcide tahminen 1-2 sn; biraz daha sık yanlış duyar"),
    "2": ("medium", "Dengeli  (medium, ~1,5 GB): işlemcide tahminen 3-5 sn"),
    "3": ("large-v3-turbo", "En doğru (large-v3-turbo, ~1,6 GB): işlemcide 7-10 sn, ekran kartında çok hızlı"),
}


def whisper_sec(ayar, gpu):
    """Ses tanıma modelini bir kez sorar; cevabı ayarlara yazar."""
    model = ayar["whisper_model"]
    if SADECE_KONTROL or ayar["whisper_secildi"] or not (sys.stdin and sys.stdin.isatty()):
        return model
    baslik("Ses tanıma modeli seçimi")
    if gpu:
        bilgi("Ekran kartı var: en doğru model hızlı çalışır, önerilen 3.")
        varsayilan = "3"
    else:
        bilgi("Ekran kartı yok, ses tanıma işlemcide çalışacak. Hızlı model önerilir (1).")
        varsayilan = "1"
    for anahtar, (_, aciklama) in WHISPER_SECENEKLERI.items():
        bilgi(f"  {anahtar}) {aciklama}")
    try:
        cevap = input(f"          Seçimin [1/2/3, Enter = {varsayilan}]: ").strip() or varsayilan
    except EOFError:
        cevap = varsayilan
    secim = WHISPER_SECENEKLERI.get(cevap, WHISPER_SECENEKLERI[varsayilan])[0]
    ayar.guncelle({"whisper_model": secim, "whisper_secildi": True})
    tamam(f"Seçilen ses tanıma modeli: {secim} (sonradan uygulamanın Ayarlar penceresinden değiştirilebilir)")
    return secim


def whisper_kontrol(model):
    baslik(f"Ses tanıma modeli (Whisper {model})")
    hedef = WHISPER_DIZIN / model
    if (hedef / "model.bin").exists():
        tamam(f"Hazır: {hedef}")
        return True
    if SADECE_KONTROL:
        sorun(f"Whisper modeli yok: {hedef}")
        return False
    boyut = {"small": "0,5 GB", "medium": "1,5 GB", "large-v3-turbo": "1,6 GB"}.get(model, "")
    bilgi(f"İndiriliyor ({'yaklaşık ' + boyut + ', ' if boyut else ''}bir kez)...")
    try:
        import warnings
        warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")
        try:   # "HF_TOKEN yok" uyarısı gereksiz: modeller herkese açık
            from huggingface_hub.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
        except Exception:
            pass
        from faster_whisper import download_model
        download_model(model, output_dir=str(hedef))
    except Exception as e:
        sorun(f"Whisper modeli indirilemedi: {e}")
        return False
    if (hedef / "model.bin").exists():
        tamam(f"İndirildi: {hedef}")
        return True
    sorun("Whisper modeli indirildi ama model.bin bulunamadı")
    return False


def _dosya_saglam(yol: Path) -> bool:
    """İndirilen dosya gerçekten ses modeli mi (hata sayfası değil mi)?"""
    try:
        if yol.suffix == ".json":
            json.loads(yol.read_text(encoding="utf-8"))
            return True
        return yol.stat().st_size > 5_000_000
    except Exception:
        return False


def _curl_indir(url, hedef: Path):
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl bulunamadı")
    gecici = hedef.with_name(hedef.name + ".part")
    r = subprocess.run([curl, "-L", "--fail", "-sS", "--retry", "3", "--connect-timeout", "30",
                        "-o", str(gecici), url], capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        gecici.unlink(missing_ok=True)
        raise RuntimeError(f"curl çıkış kodu {r.returncode}: {(r.stderr or '').strip()[-400:]}")
    os.replace(gecici, hedef)


def _elle_indirileni_bul(dosya_adi: str):
    ev = Path.home()
    for klasor in (ev / "Downloads", ev / "İndirilenler", ev / "Desktop" / "İndirilenler",
                   ev / "Desktop", ev / "OneDrive" / "Desktop", KOK):
        aday = klasor / dosya_adi
        if aday.exists() and _dosya_saglam(aday):
            return aday
    return None


# Hugging Face'teki "main" dalından Türkçe sesler kaldırıldı; önce sabit v1.0.0 sürümü,
# sonra ana dal, en son da aynı sesin bir yansısı denenir.
PIPER_KAYNAKLARI = (
    ("rhasspy/piper-voices", "v1.0.0", "{aile}/{dil}/{ad}/{kalite}/"),
    ("rhasspy/piper-voices", "main", "{aile}/{dil}/{ad}/{kalite}/"),
    ("csukuangfj/vits-piper-{ses_adi}", "main", ""),
)


def _hf_adres(repo, surum, yol):
    return f"https://huggingface.co/{repo}/resolve/{surum}/{yol}?download=true"


def _tek_dosya_indir(repo, surum, repo_yolu, hedef: Path, hatalar: list):
    url = _hf_adres(repo, surum, repo_yolu)

    def huggingface_hub_ile():
        from huggingface_hub import hf_hub_download
        gecici_dizin = PIPER_DIZIN / "_indirilen"
        try:
            inen = hf_hub_download(repo, repo_yolu, revision=surum, local_dir=str(gecici_dizin))
            shutil.copyfile(str(inen), str(hedef))
        finally:
            shutil.rmtree(gecici_dizin, ignore_errors=True)

    for yontem_adi, yontem in (("huggingface_hub", huggingface_hub_ile),
                               ("urllib", lambda: indir(url, hedef)),
                               ("curl", lambda: _curl_indir(url, hedef))):
        try:
            yontem()
        except Exception as e:
            ilk_satir = str(e).strip().splitlines()[0] if str(e).strip() else ""
            hatalar.append(f"{repo}@{surum} {hedef.name} [{yontem_adi}]: {type(e).__name__}: {ilk_satir[:160]}")
            if "404" in str(e) or "NotFound" in type(e).__name__:
                return False          # dosya bu kaynakta yok, diğer yöntemleri deneme
        if hedef.exists() and _dosya_saglam(hedef):
            return True
        if hedef.exists():
            hatalar.append(f"{repo}@{surum} {hedef.name} [{yontem_adi}]: inen dosya bozuk")
            hedef.unlink()
    return False


def piper_kontrol(ses_adi):
    baslik(f"Türkçe ses (Piper {ses_adi})")
    onnx = PIPER_DIZIN / f"{ses_adi}.onnx"
    jsn = PIPER_DIZIN / f"{ses_adi}.onnx.json"
    for yol in (onnx, jsn):          # yarım ya da bozuk inmiş dosyayı at
        if yol.exists() and not _dosya_saglam(yol):
            bilgi(f"Bozuk dosya silindi: {yol.name}")
            yol.unlink()
    if onnx.exists() and jsn.exists():
        tamam(f"Hazır: {onnx.name}")
        return True
    if SADECE_KONTROL:
        sorun(f"Piper ses dosyası yok: {onnx}")
        return False
    try:
        dil, ad, kalite = ses_adi.split("-")
    except ValueError:
        sorun(f"Geçersiz Piper ses adı: {ses_adi}")
        return False
    aile = dil.split("_")[0]

    # Kullanıcı elle indirdiyse İndirilenler klasöründen al
    for yol in (jsn, onnx):
        if not yol.exists():
            elle = _elle_indirileni_bul(yol.name)
            if elle:
                shutil.copy2(elle, yol)
                bilgi(f"Elle indirilen dosya kullanıldı: {elle}")
    if onnx.exists() and jsn.exists():
        tamam(f"Hazır: {onnx.name}")
        return True

    hatalar = []
    for repo_kalibi, surum, onek_kalibi in PIPER_KAYNAKLARI:
        repo = repo_kalibi.format(ses_adi=ses_adi)
        onek = onek_kalibi.format(aile=aile, dil=dil, ad=ad, kalite=kalite)
        bilgi(f"Deneniyor: {repo} ({surum})")
        # İki dosya aynı kaynaktan gelsin
        for yol in (onnx, jsn):
            yol.unlink(missing_ok=True)
        ok = True
        for uzanti, yol in ((".onnx.json", jsn), (".onnx", onnx)):
            if not _tek_dosya_indir(repo, surum, f"{onek}{ses_adi}{uzanti}", yol, hatalar):
                ok = False
                break
        if ok:
            tamam(f"İndirildi: {onnx.name} ({repo} {surum})")
            return True
        for yol in (onnx, jsn):
            yol.unlink(missing_ok=True)

    sorun(f"Piper sesi ({ses_adi}) indirilemedi.")
    for h in hatalar:
        bilgi(h)
    onek = PIPER_KAYNAKLARI[0][2].format(aile=aile, dil=dil, ad=ad, kalite=kalite)
    bilgi("")
    bilgi("Elle indirmek için şu iki adresi tarayıcıda aç. Dosyalar İndirilenler'e iner;")
    bilgi("sonra kurulum.bat'ı tekrar çalıştırınca oradan alınır:")
    for uzanti in (".onnx.json", ".onnx"):
        bilgi(_hf_adres(PIPER_KAYNAKLARI[0][0], PIPER_KAYNAKLARI[0][1], f"{onek}{ses_adi}{uzanti}"))
    return False


_GPU_TEST = r"""
import sys, numpy as np
sys.path.insert(0, r"{kok}")
from ses import cuda_dll_yollari
cuda_dll_yollari()
from faster_whisper import WhisperModel
m = WhisperModel(r"{yol}", device="cuda", compute_type="int8_float16", local_files_only=True)
s, _ = m.transcribe(np.zeros(16000, dtype=np.float32), language="tr", beam_size=1)
list(s)
print("GPU_OK")
"""


def _gpu_dene(model_yolu):
    kod = _GPU_TEST.format(kok=str(KOK), yol=str(model_yolu))
    try:
        r = subprocess.run([sys.executable, "-c", kod], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, "zaman aşımı"
    if "GPU_OK" in r.stdout:
        return True, ""
    hata = (r.stderr or r.stdout).strip().splitlines()
    return False, hata[-1] if hata else "bilinmeyen hata"


def gpu_whisper_kontrol(model):
    baslik("Ses tanımanın ekran kartında çalışması")
    yol = WHISPER_DIZIN / model
    if not (yol / "model.bin").exists():
        bilgi("Whisper modeli olmadığı için atlandı.")
        return
    ok, hata = _gpu_dene(yol)
    if ok:
        tamam("Whisper ekran kartında çalışıyor")
        return
    bilgi(f"İlk deneme başarısız: {hata}")
    if SADECE_KONTROL:
        uyar("Ekran kartı kullanılamıyor. Düzeltmek için: python kurulum.py (CUDA kütüphanelerini kurar)")
        return
    bilgi("NVIDIA CUDA kütüphaneleri kuruluyor (cuBLAS + cuDNN, yaklaşık 1,2 GB)...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"])
    if r.returncode != 0:
        uyar("CUDA kütüphaneleri kurulamadı. Ses tanıma işlemcide çalışacak.")
        return
    ok, hata = _gpu_dene(yol)
    if ok:
        tamam("Whisper artık ekran kartında çalışıyor")
    else:
        uyar(f"Ekran kartı yine kullanılamadı ({hata}). Ses tanıma işlemcide çalışacak. "
             "NVIDIA sürücünüzü güncellemek işe yarayabilir.")


def llamacpp_kontrol():
    baslik("Dil modeli (llama.cpp + Qwen3.5-4B)")
    if not llamacpp_yerel.var_mi():
        if SADECE_KONTROL:
            sorun("llama.cpp kurulu değil (chatbot\\llamacpp). kurulum.bat'ı internet açıkken çalıştır.")
            return False
        bilgi("llama.cpp Windows CUDA derlemesi indiriliyor (yaklaşık 780 MB)...")
        try:
            if not llamacpp_yerel.kur():
                sorun("llama.cpp açıldı ama llama-server.exe bulunamadı.")
                return False
        except Exception as e:
            sorun(f"llama.cpp kurulamadı: {type(e).__name__}: {e}")
            return False
    surum = llamacpp_yerel.surum()
    tamam(f"llama.cpp hazır: {surum or llamacpp_yerel.exe_yolu()}")
    if list(llamacpp_yerel.DIZIN.glob("cudart64*.dll")):
        tamam("CUDA çalışma kütüphaneleri klasörde (ekran kartı kullanılabilir)")
    else:
        uyar("cudart DLL'leri yok; llama.cpp yalnızca işlemcide çalışabilir. kurulum.bat'ı tekrar çalıştır.")
    model = llamacpp_yerel.model_yolu()
    if model is None:
        if SADECE_KONTROL:
            sorun("Dil modeli (GGUF) yok: modeller\\llm")
            return False
        bilgi("Qwen3.5-4B Q4_K_M indiriliyor (yaklaşık 2,7 GB)...")
        indir.parca("llm")
        model = llamacpp_yerel.model_yolu()
        if model is None:
            sorun("Dil modeli indirilemedi (modeller\\llm).")
            return False
    tamam(f"Dil modeli: {model.name} ({model.stat().st_size / 1024 ** 3:.2f} GB)")
    return True


def stt66_kontrol():
    baslik("Türkçe ses tanıma (66M, sherpa-onnx)")
    from stt import STT_DIZIN, KulakSherpa
    gerekli = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
    eksik = [a for a in gerekli if not (STT_DIZIN / a).exists()]
    if eksik:
        if SADECE_KONTROL:
            uyar(f"66M modeli yok ({', '.join(eksik)}). İsteğe bağlı; seçilirse Whisper kullanılır.")
            return False
        bilgi("Türkçe STT 66M indiriliyor (yaklaşık 72 MB)...")
        indir.parca("stt")
        eksik = [a for a in gerekli if not (STT_DIZIN / a).exists()]
        if eksik:
            uyar(f"66M indirilemedi ({', '.join(eksik)}). İsteğe bağlı; Whisper kullanılır.")
            return False
    try:
        import numpy as np
        kulak = KulakSherpa()
        bilgi_metni = kulak.yukle()
        kulak.yaziya_dok(np.zeros(16000, dtype=np.float32))      # kısa deneme
        kulak.bosalt()
        tamam(f"66M hazır: {bilgi_metni}")
        return True
    except Exception as e:
        uyar(f"66M yüklenemedi: {type(e).__name__}: {e}")
        return False


def ema_kontrol():
    baslik("Türkçe seslendirme (EMA Lightning, ONNX)")
    import tts_ema
    if not tts_ema.var_mi():
        if SADECE_KONTROL:
            uyar("EMA dosyaları yok. İsteğe bağlı; seçilmezse Piper kullanılır.")
            return False
        bilgi("EMA Lightning indiriliyor (yaklaşık 45 MB)...")
        indir.parca("ema")
        if not tts_ema.var_mi():
            uyar("EMA indirilemedi. İsteğe bağlı; Piper kullanılır.")
            return False
    try:
        motor = tts_ema.EmaSes()
        bilgi_metni = motor.yukle("cpu")
        t0 = time.monotonic()
        ses, hiz = motor.sentezle("Merhaba, bu bir ses denemesi.")
        sure = time.monotonic() - t0
        motor.bosalt()
        if ses is None or not len(ses):
            uyar("EMA sessiz çıktı verdi.")
            return False
        tamam(f"EMA hazır ({bilgi_metni}): {len(ses) / hiz:.1f} sn ses {sure:.2f} sn'de üretildi")
        return True
    except Exception as e:
        uyar(f"EMA denenemedi: {type(e).__name__}: {e}")
        return False


def harrier_kontrol():
    baslik("Bilgi bankası vektörleri (harrier-oss-v1-0.6b)")
    import gomme
    if not gomme.harrier_var_mi():
        if SADECE_KONTROL:
            uyar("harrier dosyaları yok. İsteğe bağlı; embeddinggemma ya da kelime araması kullanılır.")
            return False
        bilgi("harrier-oss-v1-0.6b indiriliyor (yaklaşık 353 MB)...")
        indir.parca("gomme")
        if not gomme.harrier_var_mi():
            uyar("harrier indirilemedi. İsteğe bağlı; embeddinggemma kullanılabilir.")
            return False
    try:
        import numpy as np
        h = gomme.Harrier()
        bilgi_metni = h.yukle("cpu")
        v = np.asarray(h.gom(["İş yeri eğitimi kaç hafta sürer?", "Staj süresi ne kadar?"]),
                       dtype=np.float32)
        h.bosalt()
        tamam(f"harrier hazır ({bilgi_metni}): {v.shape[1]} boyutlu vektör, "
              f"örnek benzerlik {float(v[0] @ v[1]):.2f}")
        return True
    except Exception as e:
        uyar(f"harrier denenemedi: {type(e).__name__}: {e}")
        return False


def plan_kontrol(ayar):
    baslik("Donanım planı (VRAM)")
    try:
        plan = planlayici.planla(ayar)
        planlayici.yazdir(plan)
        for u in plan.get("uyarilar", []):
            uyar(u)
        for ad, deger in (plan.get("oneriler") or {}).items():
            bilgi(f"Öneri: {ad} → {deger}")
        return True
    except Exception as e:
        uyar(f"Plan hesaplanamadı: {type(e).__name__}: {e}")
        return False


def _ollama_istek(adres, yol, veri=None, zaman_asimi=5):
    acici = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if veri is None:
        istek = urllib.request.Request(adres + yol)
    else:
        istek = urllib.request.Request(adres + yol, data=json.dumps(veri).encode(),
                                       headers={"Content-Type": "application/json"})
    return acici.open(istek, timeout=zaman_asimi)


def _ollama_modelleri(adres):
    with _ollama_istek(adres, "/api/tags") as r:
        return [m["name"] for m in json.loads(r.read().decode()).get("models", [])]


def _ollama_bekle(adres, saniye):
    for _ in range(saniye):
        try:
            return _ollama_modelleri(adres)
        except Exception:
            time.sleep(1)
    return None


def _ollama_pull(adres, model, zorunlu=True):
    try:
        with _ollama_istek(adres, "/api/pull", {"model": model, "stream": True}, zaman_asimi=3600) as r:
            son = 0.0
            for satir in r:
                if not satir.strip():
                    continue
                v = json.loads(satir.decode())
                if v.get("error"):
                    raise RuntimeError(v["error"])
                if time.time() - son > 0.3:
                    son = time.time()
                    durum = v.get("status", "")
                    if v.get("total"):
                        durum += f" %{int(v.get('completed', 0) * 100 / v['total'])}"
                    print(f"\r          {durum[:60]:<60}", end="", flush=True)
        print()
        return True
    except Exception as e:
        print()
        (sorun if zorunlu else bilgi)(f"{model} indirilemedi: {e}")
        return False


def _klasor_boyutu(d: Path):
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file())


def _ollama_kopyala(kaynak: Path):
    """Bilgisayara kurulu Ollama'nın programını (ollama.exe + lib) klasöre kopyalar."""
    hedef = ollama_yerel.OLLAMA_DIZIN
    hedef.mkdir(parents=True, exist_ok=True)
    exe_adi = ollama_yerel._EXE_ADI
    if (kaynak / "lib").is_dir():
        shutil.copytree(kaynak / "lib", hedef / "lib", dirs_exist_ok=True)
    for dll in kaynak.glob("*.dll"):
        shutil.copy2(dll, hedef / dll.name)
    shutil.copy2(kaynak / exe_adi, hedef / exe_adi)   # en son: yarım kopya "hazır" sayılmasın


def _ollama_zip_indir():
    """Resmi, kurulum gerektirmeyen ollama-windows-amd64.zip'i indirip klasöre açar."""
    import zipfile
    hedef = ollama_yerel.OLLAMA_DIZIN
    hedef.mkdir(parents=True, exist_ok=True)
    zip_yol = hedef / "ollama-windows-amd64.zip"
    try:
        indir(ollama_yerel.ZIP_ADRESI, zip_yol)
    except Exception as e:
        bilgi(f"Python ile indirilemedi ({e}), curl deneniyor...")
        _curl_indir(ollama_yerel.ZIP_ADRESI, zip_yol)
    bilgi("Zip açılıyor...")
    with zipfile.ZipFile(zip_yol) as z:
        uyeler = z.namelist()
        exe = [u for u in uyeler if u.lower().endswith("ollama.exe")]
        z.extractall(hedef, members=[u for u in uyeler if u not in exe])
        z.extractall(hedef, members=exe)
    zip_yol.unlink(missing_ok=True)
    # Zip içinde alt klasör varsa içeriği bir üste taşı
    if not ollama_yerel.var_mi():
        for bulunan in hedef.rglob(ollama_yerel._EXE_ADI):
            kok = bulunan.parent
            for oge in list(kok.iterdir()):
                os.replace(oge, hedef / oge.name)
            break


def _listede(model, liste):
    return model in liste or (":" not in model and f"{model}:latest" in liste)


def _gomme_dene(adres, model):
    """Embedding modelinden Türkçe bir cümlenin vektörünü ister; vektör boyunu döndürür."""
    with _ollama_istek(adres, "/api/embed", {"model": model, "input": ["İş yeri eğitimi kaç hafta sürer?"],
                                             "keep_alive": 0}, zaman_asimi=180) as r:
        return len(json.loads(r.read().decode())["embeddings"][0])


def tasinabilir_ollama_kontrol(model, bilgi_modeli=None):
    """Ollama'yı ve dil modelini chatbot\\ollama klasörüne alır, çalıştırıp dener.

    bilgi_modeli: bilgi bankasının anlam araması için embedding modeli (isteğe bağlı; yoksa
    yalnızca uyarı verilir, asistan kelime aramasıyla çalışır)."""
    baslik(f"Dil modeli (Ollama {model}, chatbot\\ollama klasöründe)")
    hedef_modeller = ollama_yerel.MODELLER_DIZIN

    # 1) Ollama programı
    if ollama_yerel.var_mi():
        tamam(f"Ollama klasörde: {ollama_yerel.OLLAMA_DIZIN}")
    elif SADECE_KONTROL:
        sorun("chatbot\\ollama klasöründe Ollama yok. kurulum.bat'ı internet açıkken çalıştır.")
        return False
    else:
        kaynak = ollama_yerel.sistem_ollama_dizini()
        try:
            if kaynak:
                bilgi(f"Bilgisayardaki Ollama klasöre kopyalanıyor ({kaynak})...")
                _ollama_kopyala(kaynak)
            else:
                bilgi("Ollama indiriliyor (resmi, kurulum gerektirmeyen sürüm; 1-2 GB)...")
                _ollama_zip_indir()
        except Exception as e:
            sorun(f"Ollama klasöre alınamadı: {type(e).__name__}: {e}")
            return False
        if not ollama_yerel.var_mi():
            sorun("Ollama klasöre alındı ama ollama.exe bulunamadı.")
            return False
        tamam(f"Ollama klasöre alındı ({_boyut(_klasor_boyutu(ollama_yerel.OLLAMA_DIZIN))})")

    # 2) Modeller: önce bilgisayardaki Ollama'dan kopyala (indirmeden)
    for m in [model] + ([bilgi_modeli] if bilgi_modeli else []):
        if ollama_yerel.model_var_mi(hedef_modeller, m):
            tamam(f"{m} klasörde")
        elif not SADECE_KONTROL:
            sistem = ollama_yerel.sistem_modeller_dizini()
            if ollama_yerel.model_var_mi(sistem, m):
                bilgi(f"{m} bilgisayardaki Ollama'dan kopyalanıyor ({sistem})...")

                def ilerleme(a, t):
                    print(f"\r          {_boyut(a)} / {_boyut(t)}   ", end="", flush=True)

                ok = ollama_yerel.model_kopyala(sistem, hedef_modeller, m, ilerleme)
                print()
                if ok:
                    tamam(f"{m} klasöre kopyalandı")

    # 3) Klasördeki Ollama'yı çalıştırıp dene; model hâlâ yoksa indir
    adres = ollama_yerel.ADRES
    surec = None
    try:
        liste = _ollama_modelleri(adres)        # uygulama açıksa zaten çalışıyordur
    except Exception:
        surec = ollama_yerel.baslat()
        liste = _ollama_bekle(adres, 40)
    try:
        if liste is None:
            sorun("Klasördeki Ollama başlamadı. Ayrıntı: veri\\ollama.log")
            return False
        if not _listede(model, liste):
            if SADECE_KONTROL:
                sorun(f"{model} klasörde yok. kurulum.bat'ı internet açıkken çalıştır.")
                return False
            bilgi(f"{model} indiriliyor (gemma3:4b için yaklaşık 3,3 GB)...")
            if not _ollama_pull(adres, model):
                return False
        tamam(f"Klasördeki Ollama çalışıyor, {model} hazır")
        if bilgi_modeli:
            _bilgi_modeli_kontrol(adres, bilgi_modeli, liste)
        return True
    finally:
        ollama_yerel.durdur(surec)


def _bilgi_modeli_kontrol(adres, model, liste):
    """Bilgi bankasının anlam araması için embedding modelini indirir ve dener."""
    yedek = "asistan bilgi bankasında yalnızca kelime araması yapar (yine çalışır)"
    if not _listede(model, liste):
        if SADECE_KONTROL:
            uyar(f"Bilgi bankası modeli ({model}) yok; {yedek}. İndirmek için kurulum.bat")
            return
        bilgi(f"Bilgi bankası için {model} indiriliyor (yaklaşık 620 MB)...")
        if not _ollama_pull(adres, model, zorunlu=False):   # dil modeli kadar önemli değil: uyarı
            uyar(f"{model} indirilemedi; {yedek}. Ollama eskiyse güncellemek işe yarayabilir.")
            return
    try:
        boy = _gomme_dene(adres, model)
        tamam(f"Bilgi bankası modeli hazır: {model} ({boy} boyutlu anlam vektörleri)")
    except Exception as e:
        uyar(f"{model} denenemedi ({e}); {yedek}.")


def bilgi_dosyalari_kontrol():
    baslik("Bilgi bankası (bilgi klasörü)")
    from bilgi import BILGI_DIZIN, dosya_oku
    dosyalar = sorted(BILGI_DIZIN.glob("*.txt")) if BILGI_DIZIN.is_dir() else []
    if not dosyalar:
        bilgi("bilgi klasöründe soru-cevap dosyası yok; asistan genel sohbet eder.")
        return
    for yol in dosyalar:
        try:
            maddeler, kaynak, _, _ = dosya_oku(yol)
        except Exception as e:
            uyar(f"{yol.name} okunamadı: {e}")
            continue
        if maddeler:
            tamam(f"{yol.name}: {len(maddeler)} soru-cevap" + (f" ({kaynak[:60]})" if kaynak else ""))
        else:
            uyar(f"{yol.name} içinde \"S:\" / \"C:\" biçiminde madde bulunamadı")


def mikrofon_kontrol():
    baslik("Mikrofon ve hoparlör")
    try:
        import sounddevice as sd
        giris = sd.query_devices(kind="input")
        tamam(f"Varsayılan mikrofon: {giris['name']}")
    except Exception as e:
        sorun(f"Mikrofon bulunamadı: {e}")
        bilgi("Windows Ayarlar > Gizlilik ve güvenlik > Mikrofon: masaüstü uygulamalarına izin ver.")
        return
    try:
        cikis = sd.query_devices(kind="output")
        tamam(f"Varsayılan hoparlör: {cikis['name']}")
    except Exception as e:
        uyar(f"Hoparlör bulunamadı: {e}")
    try:
        import numpy as np
        kayit = sd.rec(int(0.4 * 16000), samplerate=16000, channels=1, dtype="float32", blocking=True)
        seviye = float(np.sqrt(np.mean(kayit ** 2)))
        if seviye == 0.0:
            uyar("Mikrofondan tamamen sessizlik geliyor. Gizlilik izni ya da mikrofon sessize alınmış olabilir.")
        else:
            tamam("Mikrofondan ses alınabiliyor")
    except Exception as e:
        uyar(f"Mikrofondan kısa deneme kaydı alınamadı: {e}")


def arayuz_kontrol():
    baslik("Arayüz dosyaları")
    eksik = [d for d in ("index.html", "style.css", "app.js") if not (STATIC / d).exists()]
    if eksik:
        sorun(f"static klasöründe eksik dosya: {', '.join(eksik)}")
        return
    dis = []
    for d in ("index.html", "style.css", "app.js"):
        icerik = (STATIC / d).read_text(encoding="utf-8")
        if "http://" in icerik.replace("http://127.0.0.1", "") or "https://" in icerik:
            dis.append(d)
    if dis:
        uyar(f"Arayüzde dış adres geçiyor: {', '.join(dis)}")
    else:
        tamam("Arayüz tamamen yerel (dış adres yok)")


class _Tee:
    """Ekrana yazılanı veri/kurulum.log dosyasına da yazar."""

    def __init__(self, ekran, dosya):
        self.ekran, self.dosya = ekran, dosya

    def write(self, metin):
        for akis in (self.ekran, self.dosya):
            try:
                akis.write(metin)
                akis.flush()
            except Exception:
                pass

    def flush(self):
        for akis in (self.ekran, self.dosya):
            try:
                akis.flush()
            except Exception:
                pass

    def isatty(self):
        return getattr(self.ekran, "isatty", lambda: False)()


def main():
    print("=" * 62)
    print("  Yerel Sesli Asistan — " + ("kontrol" if SADECE_KONTROL else "kurulum ve kontrol"))
    print("=" * 62)
    klasorleri_olustur()
    ayar = Ayarlar()
    python_kontrol()
    paket_kontrol()
    gpu = gpu_bilgisi()
    model = whisper_sec(ayar, gpu)
    whisper_ok = whisper_kontrol(model)
    if whisper_ok and gpu:
        gpu_whisper_kontrol(model)
    piper_kontrol(ayar["piper_ses"])
    if ayar["llm_motor"] == "llamacpp":
        llamacpp_kontrol()
    else:
        tasinabilir_ollama_kontrol(ayar["llm_model"],
                                   ayar["bilgi_modeli"] if ayar["bilgi_kullan"] else None)
    stt66_kontrol()
    ema_kontrol()
    harrier_kontrol()
    bilgi_dosyalari_kontrol()
    mikrofon_kontrol()
    arayuz_kontrol()
    plan_kontrol(ayar)

    print("\n" + "=" * 62)
    if sorunlar:
        print("  Eksikler var:")
        for s in sorunlar:
            print(f"   - {s}")
        print("\n  Bunları giderip kurulum.bat'ı tekrar çalıştır.")
    else:
        print("  Her şey hazır.")
        print("  Uygulamayı açmak için: baslat.bat (çift tıkla)")
        print("  Bundan sonra internet gerekmez.")
    if uyarilar:
        print("\n  Uyarılar:")
        for u in uyarilar:
            print(f"   - {u}")
    print("=" * 62)
    return 1 if sorunlar else 0


if __name__ == "__main__":
    klasorleri_olustur()
    from ayarlar import VERI
    _gunluk = open(VERI / "kurulum.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _gunluk)
    sys.stderr = _Tee(sys.__stderr__, _gunluk)
    print(f"Kurulum günlüğü: {time.strftime('%Y-%m-%d %H:%M:%S')}  Python {sys.version.split()[0]}  {sys.executable}")
    try:
        kod = main()
    except Exception:
        import traceback
        traceback.print_exc()
        print("\nBeklenmeyen hata. Bu pencerenin metnini ya da veri\\kurulum.log dosyasını paylaş.")
        kod = 1
    sys.exit(kod)
