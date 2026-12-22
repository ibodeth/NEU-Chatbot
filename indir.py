"""Dosya indirme: kaldığı yerden devam eden, doğrulayan indirici.

    python indir.py <parca> [<parca> ...]     # ör. python indir.py llama llm piper
    python indir.py --liste

Parçalar CATALOG sözlüğünde tanımlıdır; kurulum.py de bunu kullanır.
İndirme yarıda kalırsa dosya `.part` olarak kalır, tekrar çağrıldığında
kaldığı bayttan devam eder. Boyut biliniyorsa inen boyut doğrulanır.
"""
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

KOK = Path(__file__).resolve().parent

HF = "https://huggingface.co"
LC = "https://github.com/ggml-org/llama.cpp/releases/download"

# parça -> [(adres, hedef yol, yaklaşık boyut MB ya da None)]
CATALOG = {
    "llamacpp": [
        (f"{LC}/b13304/llama-b13304-bin-win-cuda-12.4-x64.zip", "llamacpp.zip", 387),
        (f"{LC}/b13304/cudart-llama-bin-win-cuda-12.4-x64.zip", "cudart.zip", 391),
    ],
    "llm": [
        (f"{HF}/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
         "modeller/llm/Qwen3.5-4B-Q4_K_M.gguf", 2740),
    ],
    "piper": [
        (f"{HF}/rhasspy/piper-voices/resolve/v1.0.0/tr/tr_TR/fettah/medium/tr_TR-fettah-medium.onnx",
         "modeller/piper/tr_TR-fettah-medium.onnx", 63),
        (f"{HF}/rhasspy/piper-voices/resolve/v1.0.0/tr/tr_TR/fettah/medium/tr_TR-fettah-medium.onnx.json",
         "modeller/piper/tr_TR-fettah-medium.onnx.json", 0.01),
    ],
    "stt": [
        (f"{HF}/mihuai/turkish-stt-66m-v2/resolve/main/encoder.int8.onnx",
         "modeller/stt/66m/encoder.int8.onnx", 71),
        (f"{HF}/mihuai/turkish-stt-66m-v2/resolve/main/decoder.int8.onnx",
         "modeller/stt/66m/decoder.int8.onnx", 0.5),
        (f"{HF}/mihuai/turkish-stt-66m-v2/resolve/main/joiner.int8.onnx",
         "modeller/stt/66m/joiner.int8.onnx", 0.3),
        (f"{HF}/mihuai/turkish-stt-66m-v2/resolve/main/tokens.txt",
         "modeller/stt/66m/tokens.txt", 0.001),
        (f"{HF}/mihuai/turkish-stt-66m-v2/resolve/main/config.json",
         "modeller/stt/66m/config.json", 0.001),
        (f"{HF}/mihuai/turkish-stt-66m-v2/resolve/main/bpe.model",
         "modeller/stt/66m/bpe.model", 0.2),
    ],
    "ema": [
        (f"{HF}/ozcancelik/ema-lightning-onnx/resolve/main/text.onnx",
         "modeller/ema/text.onnx", 4.8),
        (f"{HF}/ozcancelik/ema-lightning-onnx/resolve/main/decoder.onnx",
         "modeller/ema/decoder.onnx", 12),
        (f"{HF}/ozcancelik/ema-lightning-onnx/resolve/main/sound.onnx",
         "modeller/ema/sound.onnx", 18),
        (f"{HF}/ozcancelik/ema-lightning-onnx/resolve/main/meta.json",
         "modeller/ema/meta.json", 0.001),
        (f"{HF}/ozcancelik/ema-lightning-onnx/resolve/main/fp16/sound.onnx",
         "modeller/ema/fp16_sound.onnx", 9.6),
    ],
    "gomme": [
        (f"{HF}/onnx-community/harrier-oss-v1-0.6b-ONNX/resolve/main/onnx/model_q4f16.onnx",
         "modeller/gomme/harrier/model_q4f16.onnx", 0.4),
        (f"{HF}/onnx-community/harrier-oss-v1-0.6b-ONNX/resolve/main/onnx/model_q4f16.onnx_data",
         "modeller/gomme/harrier/model_q4f16.onnx_data", 353),
        (f"{HF}/onnx-community/harrier-oss-v1-0.6b-ONNX/resolve/main/tokenizer.json",
         "modeller/gomme/harrier/tokenizer.json", 9.1),
        (f"{HF}/onnx-community/harrier-oss-v1-0.6b-ONNX/resolve/main/tokenizer_config.json",
         "modeller/gomme/harrier/tokenizer_config.json", 0.01),
    ],
    "bilge_llm": [
        (f"{HF}/DenizDius/Bilge-9B-Talimat-GGUF/resolve/main/Bilge-9B-Talimat-IQ4_XS.gguf",
         "modeller/llm/Bilge-9B-Talimat-IQ4_XS.gguf", 4760),
    ],
    "bilge_gomme": [
        (f"{HF}/UlkuTuncerKucuktas/Bilge-embedding-1B-GGUF/resolve/main/Bilge-embedding-1B-Q8_0.gguf",
         "modeller/gomme/bilge/Bilge-embedding-1B-Q8_0.gguf", 1290),
    ],
}

MB = 1024 * 1024


def _boyut(n):
    if n >= 1024 * MB:
        return f"{n / 1024 / MB:.2f} GB"
    return f"{n / MB:.0f} MB"


def _istenen_boyut(url):
    """Sunucudan toplam boyutu öğren (HEAD ya da Range)."""
    try:
        istek = urllib.request.Request(url, method="HEAD",
                                       headers={"User-Agent": "yerel-sesli-asistan"})
        with urllib.request.urlopen(istek, timeout=30) as r:
            n = int(r.headers.get("Content-Length") or 0)
            if n:
                return n
    except Exception:
        pass
    try:
        istek = urllib.request.Request(url, headers={"User-Agent": "yerel-sesli-asistan",
                                                     "Range": "bytes=0-0"})
        with urllib.request.urlopen(istek, timeout=30) as r:
            aralik = r.headers.get("Content-Range") or ""
            if "/" in aralik:
                return int(aralik.rsplit("/", 1)[1])
    except Exception:
        pass
    return 0


def indir(url, hedef: Path, boyut_mb=None, sifirla=False, deneme=4):
    """Tek dosya indir; varsa kaldığı yerden devam eder. Başarılıysa True."""
    hedef = hedef if hedef.is_absolute() else KOK / hedef
    hedef.parent.mkdir(parents=True, exist_ok=True)
    gecici = hedef.with_name(hedef.name + ".part")
    hedef_boyut = (boyut_mb or 0) * MB

    if hedef.exists():
        if hedef_boyut and hedef.stat().st_size < hedef_boyut * 0.9:
            hedef.replace(gecici)          # yarım inmiş dosyayı devam ettir
        else:
            print(f"  [var]   {hedef.name}")
            return True
    if sifirla:
        gecici.unlink(missing_ok=True)

    for deneme_no in range(1, deneme + 1):
        basla = gecici.stat().st_size if gecici.exists() else 0
        istek = urllib.request.Request(url, headers={
            "User-Agent": "yerel-sesli-asistan/2",
            **({"Range": f"bytes={basla}-"} if basla else {}),
        })
        try:
            with urllib.request.urlopen(istek, timeout=60) as r:
                if basla and r.status != 206:      # sunucu devamı desteklemiyor
                    basla = 0
                    gecici.unlink(missing_ok=True)
                toplam = int(r.headers.get("Content-Length") or 0) + basla
                inen = basla
                son = 0.0
                with open(gecici, "ab" if basla else "wb") as f:
                    while True:
                        parca = r.read(1 << 20)
                        if not parca:
                            break
                        f.write(parca)
                        inen += len(parca)
                        if time.time() - son > 2:
                            son = time.time()
                            oran = f" (%{inen * 100 // toplam})" if toplam else ""
                            print(f"\r          {hedef.name}: {_boyut(inen)}{oran}   ",
                                  end="", flush=True)
            print()
            if toplam and gecici.stat().st_size != toplam:
                raise IOError(f"boyut tutmadı: {gecici.stat().st_size}/{toplam}")
            os.replace(gecici, hedef)
            print(f"  [OK]    {hedef.name}  {_boyut(hedef.stat().st_size)}")
            return True
        except Exception as e:
            print(f"\n  [HATA]  {hedef.name} (deneme {deneme_no}/{deneme}): {type(e).__name__}: {e}")
            if deneme_no < deneme:
                time.sleep(min(10, deneme_no * 3))
    return False


def parca(ad):
    """Bir parçayı indir. (başarılı, başarısız) sayıları döndürür."""
    if ad not in CATALOG:
        raise SystemExit(f"Bilinmeyen parça: {ad}. Seçenekler: {', '.join(CATALOG)}")
    print(f"\n── {ad} " + "─" * 50)
    basarili = basarisiz = 0
    for url, yol, mb in CATALOG[ad]:
        if indir(url, Path(yol), mb):
            basarili += 1
        else:
            basarisiz += 1
            print(f"          Elle indirmek için: {url}")
    return basarili, basarisiz


def eksikler():
    """Katalogdaki eksik dosyaların listesi (kurulum/kontrol için)."""
    sonuc = {}
    for ad, liste in CATALOG.items():
        yok = [yol for _, yol, _ in liste if not (KOK / yol).exists()]
        if yok:
            sonuc[ad] = yok
    return sonuc


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--liste"]
    if not args or "--liste" in sys.argv[1:]:
        print("Parçalar:")
        for ad in CATALOG:
            print(f"  {ad:10s} {sum(m for *_, m in CATALOG[ad]):8.0f} MB  "
                  f"({len(CATALOG[ad])} dosya)")
        sys.exit(0)
    hata = 0
    for ad in args:
        _, basarisiz = parca(ad)
        hata += basarisiz
    print(f"\nBitti. Başarısız dosya: {hata}")
    sys.exit(1 if hata else 0)
