"""Klasördeki llama.cpp (llama-server) sürecini yönetir.

Kurulum `llamacpp\\` klasörüne resmi Windows CUDA derlemesini açar:
    llamacpp\\llama-server.exe, ggml*.dll, cudart64_12.dll ...
Model: modeller\\llm\\*.gguf
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from ayarlar import KOK, VERI

DIZIN = KOK / "llamacpp"
MODELLER = KOK / "modeller" / "llm"
PORT = 11435
ADRES = f"http://127.0.0.1:{PORT}"
_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"

_GUNLUK = None


# --------------------------------------------------------------------------- dosyalar
def exe_yolu():
    if (DIZIN / _EXE).exists():
        return DIZIN / _EXE
    for aday in DIZIN.rglob(_EXE):
        return aday
    return None


def var_mi():
    return exe_yolu() is not None


def modeller_listesi():
    """modeller\\llm içindeki kullanılabilir GGUF dosyalarının adları."""
    if not MODELLER.is_dir():
        return []
    return sorted(p.name for p in MODELLER.glob("*.gguf") if "mmproj" not in p.name.lower())


def model_yolu(tercih=None):
    """modeller\\llm içindeki seçili .gguf (yoksa Qwen3.5-4B, yoksa en küçük/ilk uygun GGUF)."""
    adaylar = [p for p in MODELLER.glob("*.gguf") if "mmproj" not in p.name.lower()]
    if not adaylar:
        return None
    if tercih:
        hedef = MODELLER / Path(str(tercih)).name
        if hedef.exists():
            return hedef
    for p in adaylar:
        if "qwen3.5-4b" in p.name.lower():
            return p
    return max(adaylar, key=lambda p: p.stat().st_size)


def _zip_ac(zip_yol: Path):
    """Zip'i DIZIN'e açar; içinde alt klasör varsa içeriği bir üste taşır."""
    DIZIN.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_yol) as z:
        z.extractall(DIZIN)
    if not (DIZIN / _EXE).exists():
        bulunan = list(DIZIN.rglob(_EXE))
        if bulunan:
            kok = bulunan[0].parent
            for oge in list(kok.iterdir()):
                hedef = DIZIN / oge.name
                if hedef.exists():
                    shutil.rmtree(hedef, ignore_errors=True) if hedef.is_dir() else hedef.unlink()
                shutil.move(str(oge), str(hedef))


def kur(indir_fn=None):
    """llamacpp.zip ve cudart.zip varsa açar. (kuruldu mu?)"""
    indir_fn = indir_fn or (lambda: __import__("indir").parca("llamacpp"))
    if var_mi():
        return True
    zips = [KOK / "llamacpp.zip", KOK / "cudart.zip"]
    if not all(z.exists() for z in zips):
        indir_fn()
    for z in zips:
        if z.exists():
            _zip_ac(z)
            try:
                z.unlink()               # yer kaplamasın
            except OSError:
                pass
    return var_mi()


# --------------------------------------------------------------------------- ortam
def _dll_yollari():
    """CUDA DLL'lerini PATH'e ekle: llama.cpp klasörü + pip nvidia paketleri."""
    yollar = [str(DIZIN)]
    try:
        import importlib.util
        for paket in ("nvidia.cublas", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
            spec = importlib.util.find_spec(paket)
            for kok in (spec.submodule_search_locations if spec else []) or []:
                bin_ = os.path.join(kok, "bin")
                if os.path.isdir(bin_):
                    yollar.append(bin_)
    except Exception:
        pass
    for y in reversed(yollar):
        if y and y not in os.environ.get("PATH", ""):
            os.environ["PATH"] = y + os.pathsep + os.environ.get("PATH", "")
    return yollar


# --------------------------------------------------------------------------- başlat/durdur
def calisiyor_mu(zaman_asimi=2):
    try:
        acici = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with acici.open(ADRES + "/health", timeout=zaman_asimi) as r:
            return r.status == 200
    except Exception:
        return False


def baslat(model=None, ctx=8192, kv_tipi="q8_0", ngl=99, bekle_sn=180):
    """llama-server'ı başlatır, hazır olana kadar bekler. Süreci döndürür."""
    global _GUNLUK
    exe = exe_yolu()
    if exe is None:
        raise FileNotFoundError("llama-server.exe yok (kurulum.bat çalıştırılmalı)")
    model = Path(model).resolve() if model else model_yolu()
    if model is None or not model.exists():
        raise FileNotFoundError("GGUF modeli yok (modeller\\llm)")

    if calisiyor_mu():
        return None

    _dll_yollari()
    VERI.mkdir(parents=True, exist_ok=True)
    _GUNLUK = open(VERI / "llamacpp.log", "ab")
    komut = [
        str(exe), "--model", str(model), "--host", "127.0.0.1", "--port", str(PORT),
        "--ctx-size", str(int(ctx)), "--parallel", "1",
        "--n-gpu-layers", str(int(ngl)),
        "--batch-size", "512", "--ubatch-size", "256",
        "--jinja", "--no-webui",
    ]
    if ngl != 0:
        komut += ["--flash-attn", "on"]
        if str(kv_tipi).lower() in ("q8_0", "q4_0", "q5_0"):
            komut += ["--cache-type-k", kv_tipi, "--cache-type-v", kv_tipi]
    else:
        komut += ["--threads", str(max(1, (os.cpu_count() or 4) - 1))]

    surec = subprocess.Popen(komut, cwd=str(exe.parent), env=dict(os.environ),
                             stdin=subprocess.DEVNULL, stdout=_GUNLUK, stderr=_GUNLUK,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    t0 = time.monotonic()
    while time.monotonic() - t0 < bekle_sn:
        if surec.poll() is not None:
            raise RuntimeError(f"llama-server kapandı (kod {surec.returncode}). Ayrıntı: veri\\llamacpp.log")
        if calisiyor_mu(1):
            return surec
        time.sleep(0.5)
    raise RuntimeError(f"llama-server {bekle_sn} sn içinde hazır olmadı (veri\\llamacpp.log)")


def durdur(surec):
    if surec is None or surec.poll() is not None:
        return
    try:
        surec.terminate()
        surec.wait(timeout=8)
    except Exception:
        try:
            surec.kill()
        except Exception:
            pass


# --------------------------------------------------------------------------- bilgi
def surum():
    exe = exe_yolu()
    if not exe:
        return ""
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=20,
                           env=dict(os.environ), cwd=str(exe.parent),
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for satir in (r.stdout or r.stderr).splitlines():
            if "version" in satir.lower():
                return satir.strip()[:120]
    except Exception:
        pass
    return ""


def kurulu_bilgi():
    m = model_yolu()
    return {"exe": str(exe_yolu() or ""), "surum": surum(),
            "model": m.name if m else "", "boyut_gb": round(m.stat().st_size / 1024 ** 3, 2) if m else 0}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None
    print("llama.cpp:", kurulu_bilgi())
