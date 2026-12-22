"""Donanım tespiti: GPU/VRAM, RAM, disk, çalışma ortamı.

Planlayıcı (planlayici.py) buradan gelen gerçek sayılarla çalışır; tahmin etmez.

    python donanim.py            # özet yazdırır, veri/donanim.json'a kaydeder
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent
VERI = KOK / "veri"
DOSYA = VERI / "donanim.json"


# --------------------------------------------------------------------------- GPU
def _smi():
    yol = shutil.which("nvidia-smi")
    if not yol:
        for aday in (r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
                     r"C:\Windows\System32\nvidia-smi.exe"):
            if os.path.exists(aday):
                yol = aday
                break
    return yol


def gpu_listesi():
    """[{ad, toplam_mb, kullanilan_mb, bos_mb, surucu, indeks}] — NVIDIA yoksa boş liste."""
    smi = _smi()
    if not smi:
        return []
    try:
        cikti = subprocess.run(
            [smi, "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip()
    except Exception:
        return []
    liste = []
    for satir in cikti.splitlines():
        parcalar = [p.strip() for p in satir.split(",")]
        if len(parcalar) < 6:
            continue
        try:
            liste.append({
                "indeks": int(parcalar[0]), "ad": parcalar[1],
                "toplam_mb": int(float(parcalar[2])), "kullanilan_mb": int(float(parcalar[3])),
                "bos_mb": int(float(parcalar[4])), "surucu": parcalar[5],
            })
        except ValueError:
            continue
    return liste


def gpu_sec(gpus=None):
    """En çok boş belleği olan kartı seçer (laptopda tek kart olur)."""
    gpus = gpus if gpus is not None else gpu_listesi()
    if not gpus:
        return None
    return max(gpus, key=lambda g: g["bos_mb"])


def gpu_yetenekleri():
    """Hangi yığınların CUDA kullanabildiğini dener (import etmeden, hızlı)."""
    sonuc = {"ctranslate2": False, "onnxruntime": [], "torch": False}
    try:
        import ctranslate2
        sonuc["ctranslate2"] = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        pass
    try:
        import onnxruntime as ort
        sonuc["onnxruntime"] = list(ort.get_available_providers())
    except Exception:
        pass
    try:
        import torch  # noqa: F401
        sonuc["torch"] = torch.cuda.is_available()
    except Exception:
        pass
    return sonuc


# --------------------------------------------------------------------------- RAM / disk
class _BELLEK(ctypes.Structure):
    _alanlar = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    _fields_ = _alanlar


def ram():
    if os.name != "nt":
        try:
            import resource
            return {"toplam_mb": None, "bos_mb": None}
        except Exception:
            return {"toplam_mb": None, "bos_mb": None}
    b = _BELLEK()
    b.dwLength = ctypes.sizeof(_BELLEK)
    try:
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(b))
        return {"toplam_mb": b.ullTotalPhys // 1024 ** 2, "bos_mb": b.ullAvailPhys // 1024 ** 2,
                "yuk_yuzde": b.dwMemoryLoad}
    except Exception:
        return {"toplam_mb": None, "bos_mb": None}


def disk(yol=None):
    try:
        toplam, kullanilan, bos = shutil.disk_usage(yol or str(KOK))
        return {"toplam_gb": round(toplam / 1024 ** 3, 1), "bos_gb": round(bos / 1024 ** 3, 1)}
    except Exception:
        return {"toplam_gb": None, "bos_gb": None}


def cpu():
    return {"cekirdek": os.cpu_count() or 4, "ad": os.environ.get("PROCESSOR_IDENTIFIER", "")[:80]}


# --------------------------------------------------------------------------- özet
def topla(yaz=True):
    gpus = gpu_listesi()
    secili = gpu_sec(gpus)
    veri = {
        "cpu": cpu(),
        "ram": ram(),
        "disk": disk(),
        "gpu_listesi": gpus,
        "gpu": secili,
        "yetenekler": gpu_yetenekleri(),
        # Laptop ekranı iGPU'daysa dGPU'nun neredeyse tamamı boş olur; masaüstü payı ölçümle
        "masaustu_payi_mb": (secili["kullanilan_mb"] if secili else 0),
        "tarih": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
    }
    if yaz:
        VERI.mkdir(parents=True, exist_ok=True)
        gecici = DOSYA.with_suffix(".json.tmp")
        gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(gecici, DOSYA)
    return veri


def oku():
    try:
        return json.loads(DOSYA.read_text(encoding="utf-8"))
    except Exception:
        return topla(yaz=False)


def yazdir(veri=None):
    v = veri or topla(yaz=False)
    g = v.get("gpu")
    print(f"CPU     : {v['cpu']['ad']} ({v['cpu']['cekirdek']} çekirdek)")
    r = v["ram"]
    if r.get("toplam_mb"):
        print(f"RAM     : {r['toplam_mb'] / 1024:.1f} GB toplam, {r['bos_mb'] / 1024:.1f} GB boş")
    d = v["disk"]
    print(f"Disk    : {d['bos_gb']} GB boş (C:)")
    if g:
        print(f"GPU     : {g['ad']} — {g['toplam_mb'] / 1024:.1f} GB toplam, "
              f"{g['bos_mb'] / 1024:.1f} GB boş, sürücü {g['surucu']}")
        if g["kullanilan_mb"] < 500:
            print("          (masaüstü bu kartı kullanmıyor gibi: VRAM'in tamamına yakını boş)")
    else:
        print("GPU     : NVIDIA bulunamadı — her şey işlemcide çalışır")
    y = v["yetenekler"]
    print(f"CUDA    : ctranslate2={y['ctranslate2']}, torch={y['torch']}")
    if y["onnxruntime"]:
        print(f"ORT EP  : {', '.join(y['onnxruntime'])}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None
    yazdir()
