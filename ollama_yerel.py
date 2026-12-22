"""chatbot\\ollama klasöründeki (taşınabilir) Ollama'yı yönetir.

Klasör düzeni:
    ollama\\ollama.exe          Ollama'nın kendisi (resmi ollama-windows-amd64.zip içeriği)
    ollama\\lib\\...             Ollama'nın kitaplıkları (işlemci ve NVIDIA ekran kartı)
    ollama\\models\\             Dil modelleri (blobs + manifests)

Bilgisayarda ayrıca kurulu bir Ollama varsa ona karışmamak için başka bir portta (11435)
çalışır ve modelleri yalnızca kendi klasöründen okur.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

from ayarlar import KOK, VERI

OLLAMA_DIZIN = KOK / "ollama"
MODELLER_DIZIN = OLLAMA_DIZIN / "models"
PORT = 11435
ADRES = f"http://127.0.0.1:{PORT}"
ZIP_ADRESI = "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"

_EXE_ADI = "ollama.exe" if os.name == "nt" else "ollama"


def exe_yolu():
    yol = OLLAMA_DIZIN / _EXE_ADI
    return yol if yol.exists() else None


def var_mi() -> bool:
    return exe_yolu() is not None


def baslat():
    """Klasördeki Ollama sunucusunu başlatır, süreci döndürür."""
    exe = exe_yolu()
    if exe is None:
        raise FileNotFoundError(str(OLLAMA_DIZIN / _EXE_ADI))
    MODELLER_DIZIN.mkdir(parents=True, exist_ok=True)
    VERI.mkdir(parents=True, exist_ok=True)
    ortam = dict(os.environ)
    ortam["OLLAMA_HOST"] = f"127.0.0.1:{PORT}"
    ortam["OLLAMA_MODELS"] = str(MODELLER_DIZIN)
    gunluk = open(VERI / "ollama.log", "ab")
    return subprocess.Popen(
        [str(exe), "serve"], env=ortam, cwd=str(OLLAMA_DIZIN),
        stdin=subprocess.DEVNULL, stdout=gunluk, stderr=gunluk,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def durdur(surec):
    if surec is None or surec.poll() is not None:
        return
    try:
        surec.terminate()
        surec.wait(timeout=5)
    except Exception:
        try:
            surec.kill()
        except Exception:
            pass


# --------------------------------------------------------------------------- sistemdeki Ollama
def sistem_ollama_dizini():
    """Bilgisayara normal yoldan kurulmuş Ollama'nın klasörü (varsa)."""
    adaylar = []
    if os.name == "nt":
        adaylar.append(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama")
    bulunan = shutil.which("ollama")
    if bulunan:
        adaylar.append(Path(bulunan).resolve().parent)
    for d in adaylar:
        if (d / _EXE_ADI).exists() and d.resolve() != OLLAMA_DIZIN.resolve():
            return d
    return None


def sistem_modeller_dizini():
    ozel = os.environ.get("OLLAMA_MODELS")
    if ozel and Path(ozel).is_dir():
        return Path(ozel)
    return Path.home() / ".ollama" / "models"


# --------------------------------------------------------------------------- model dosyaları
def manifest_yolu(modeller_dizini: Path, model: str) -> Path:
    ad, _, etiket = model.partition(":")
    etiket = etiket or "latest"
    if "/" in ad:
        ad_alani, ad = ad.split("/", 1)
    else:
        ad_alani = "library"
    return Path(modeller_dizini) / "manifests" / "registry.ollama.ai" / ad_alani / ad / etiket


def model_var_mi(modeller_dizini: Path, model: str) -> bool:
    m = manifest_yolu(modeller_dizini, model)
    if not m.exists():
        return False
    try:
        return all(_blob_bul(modeller_dizini, oz) for oz in _ozetler(m))
    except Exception:
        return False


def _ozetler(manifest: Path):
    veri = json.loads(manifest.read_text(encoding="utf-8"))
    ozetler = [veri["config"]["digest"]] if veri.get("config", {}).get("digest") else []
    ozetler += [k["digest"] for k in veri.get("layers", [])]
    return ozetler


def _blob_bul(modeller_dizini: Path, ozet: str):
    for ad in (ozet.replace(":", "-"), ozet):
        yol = Path(modeller_dizini) / "blobs" / ad
        if yol.exists():
            return yol
    return None


def model_kopyala(kaynak: Path, hedef: Path, model: str, ilerleme=None) -> bool:
    """Bir modeli (manifest + dosyaları) bir Ollama model klasöründen diğerine kopyalar."""
    m = manifest_yolu(kaynak, model)
    if not m.exists():
        return False
    ozetler = _ozetler(m)
    kaynaklar = [_blob_bul(kaynak, oz) for oz in ozetler]
    if not all(kaynaklar):
        return False
    (Path(hedef) / "blobs").mkdir(parents=True, exist_ok=True)
    toplam = sum(k.stat().st_size for k in kaynaklar)
    kopyalanan = 0
    for oz, k in zip(ozetler, kaynaklar):
        h = Path(hedef) / "blobs" / oz.replace(":", "-")
        boyut = k.stat().st_size
        if not (h.exists() and h.stat().st_size == boyut):
            gecici = h.with_name(h.name + ".part")
            shutil.copyfile(k, gecici)
            os.replace(gecici, h)
        kopyalanan += boyut
        if ilerleme:
            ilerleme(kopyalanan, toplam)
    hm = manifest_yolu(hedef, model)
    hm.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(m, hm)
    return True
