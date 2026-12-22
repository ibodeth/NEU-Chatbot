"""VRAM planlayıcı.

Mantık (PLAN.md §4):

1. Bütçe = toplam VRAM − masaüstü payı (ölçülür) − çalışma zamanı payı − güvenlik.
2. Dil modeli zorunlu rezerv: ağırlık + KV (ctx'e göre) + lineer durum + hesap tamponu.
3. Kalan bileşenler "GB başına kazanılan saniye" sırasıyla denenir; **kısmi yerleştirme yok**.
4. Aşamalar sıralı çalıştığı için toplam değil **tepe** hesaplanır: LLM + en büyük aktif bileşen.
5. Kazanç eşiğin altındaysa bileşen CPU'da bırakılır (VRAM'i Whisper'dan çalmaya değmez).

    python planlayici.py            # planı hesapla, yazdır, veri/plan.json'a yaz
"""
import json
import os
import sys
from pathlib import Path

import donanim
import motorlar
from ayarlar import KOK

VERI = KOK / "veri"
PLAN_DOSYA = VERI / "plan.json"
OLCUM_DOSYA = VERI / "olcum.json"

RUNTIME_PAYI_MB = 220      # her eşzamanlı CUDA bağlamı (llama.cpp, ctranslate2, onnxruntime)
GUVENLIK_ORANI = 0.05
GUVENLIK_MIN_MB = 256


def _mb(gb):
    return int(gb * 1024)


def kv_gb(meta, ctx, kv_tipi="q8_0"):
    bayt = 1.0625 if kv_tipi == "q8_0" else 2.0
    return (2 * meta["full_attn_katman"] * meta["kv_head"] * meta["head_dim"]
            * ctx * bayt) / 1024 ** 3


def llm_maliyet(meta, ctx=8192, kv_tipi="q8_0"):
    """Dil modelinin VRAM'de kapladığı tepe alan (GB) — parçalarıyla."""
    agirlik = meta["boyut_gb"]
    kv = kv_gb(meta, ctx, kv_tipi)
    durum = meta.get("lineer_durum_gb", 0.0)
    # Hesap tamponu: llama.cpp CUDA ölçümü (Qwen3.5-4B 4K→2.82 GiB, 8K→2.96 GiB) ile kalibre edildi
    hesap = 0.18 + 0.07 * min(1.0, ctx / 8192)
    return {"agirlik": agirlik, "kv": kv, "durum": durum, "hesap": hesap,
            "tepe": agirlik + kv + durum + hesap}


def butce(don=None, runtime_sayisi=2):
    d = don or donanim.oku()
    g = d.get("gpu")
    if not g:
        return {"toplam_mb": 0, "butce_mb": 0, "gpu": None,
                "aciklama": "NVIDIA GPU yok: her şey işlemcide çalışır"}
    toplam = g["toplam_mb"]
    masaustu = max(0, g["kullanilan_mb"])
    runtime = RUNTIME_PAYI_MB * max(1, runtime_sayisi)
    guvenlik = max(GUVENLIK_MIN_MB, int(toplam * GUVENLIK_ORANI))
    b = toplam - masaustu - runtime - guvenlik
    return {"toplam_mb": toplam, "masaustu_mb": masaustu, "runtime_mb": runtime,
            "guvenlik_mb": guvenlik, "butce_mb": max(0, b), "gpu": g["ad"],
            "aciklama": ""}


def _kazanc(anahtar, tip, olcum):
    """Bileşenin GPU'ya taşınınca tur başına kazandırdığı saniye (ölçüm varsa gerçek)."""
    tablo = {"stt": motorlar.STT_MOTORLERI, "tts": motorlar.TTS_MOTORLERI,
             "gomme": motorlar.GOMME_MOTORLERI}[tip]
    m = tablo.get(anahtar, {})
    o = (olcum.get(tip) or {}).get(anahtar) or {}
    cpu = o.get("cpu_sn", m.get("cpu_sn", 0))
    gpu = o.get("gpu_sn", m.get("gpu_sn", 0))
    vram = o.get("vram_gb", m.get("vram_gb", 0))
    kazanc = max(0.0, cpu - gpu)
    oran = (kazanc / cpu) if cpu else 0.0
    return {"cpu_sn": cpu, "gpu_sn": gpu, "vram_gb": vram,
            "kazanc_sn": round(kazanc, 3), "kazanc_oran": round(oran, 3),
            "gb_basina": (kazanc / vram) if vram else 0.0,
            "olculdu": bool(o)}


def planla(ayar, don=None, olcum=None, yaz=True):
    """ayar: Ayarlar nesnesi ya da sözlük. Plan sözlüğü döndürür."""
    al = (lambda ad: ayar[ad]) if hasattr(ayar, "__getitem__") else (lambda ad: ayar.get(ad))
    don = don or donanim.oku()
    if olcum is None:
        try:
            olcum = json.loads(OLCUM_DOSYA.read_text(encoding="utf-8"))
        except Exception:
            olcum = {}
    b = butce(don)
    ctx = int(al("llm_baglam") or 8192)
    kv_tipi = al("llm_kv_tipi") or "q8_0"
    secili_dosya = str(al("llm_secili") or "").lower()
    if "bilge" in secili_dosya:
        llm_anahtar = "bilge-9b-talimat-iq4_xs"
    else:
        llm_anahtar = "qwen3.5-4b-q4_k_m"
    meta = motorlar.LLM_MODELERI[llm_anahtar]
    maliyet = llm_maliyet(meta, ctx, kv_tipi)

    plan = {
        "tarih": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": b["gpu"], "butce_mb": b["butce_mb"], "hesap": b,
        "llm": {"anahtar": llm_anahtar, "ad": meta["ad"], "ctx": ctx, "kv_tipi": kv_tipi,
                **{k: round(v, 2) for k, v in maliyet.items()}, "ngl": 0, "cihaz": "cpu"},
        "bilesenler": {},
        "oneriler": {},
        "uyarilar": [],
    }

    if not b.get("butce_mb"):
        plan["bilesenler"] = {ad: {"cihaz": "cpu", "neden": "GPU yok"}
                              for ad in ("stt", "tts", "gomme")}
        if yaz:
            _yaz(plan)
        return plan

    llm_mb = _mb(maliyet["tepe"])
    if llm_mb <= b["butce_mb"] * 0.95:
        plan["llm"].update({"ngl": 99, "cihaz": "gpu", "gpu_mb": llm_mb})
        tepe = llm_mb
    elif meta.get("katman") and b["butce_mb"] >= 1800 and "bilge" in llm_anahtar:
        # Büyük model (9B) tamamı sığmıyorsa güvenli hibrit katman sayısı hesapla
        # (Ölçüm: Bilge-9B-Talimat ngl=22 → +3230 MB, ~4.1 tok/s vs CPU ~1.5 tok/s)
        katman = int(meta["katman"])
        kullanilabilir_mb = int(b["butce_mb"] * 0.92)
        katman_mb = _mb(maliyet["agirlik"]) / katman
        ngl = max(8, min(katman - 4, int((kullanilabilir_mb - _mb(maliyet["kv"] + maliyet["hesap"])) / katman_mb)))
        hibrit_mb = int(ngl * katman_mb + _mb(maliyet["kv"] + maliyet["hesap"]))
        plan["llm"].update({"ngl": ngl, "cihaz": "hibrit", "gpu_mb": hibrit_mb})
        plan["uyarilar"].append(
            f"{meta['ad']} tamamı bütçeye sığmıyor: hibrit modda (-ngl {ngl}/{katman}, ~{hibrit_mb} MB) çalışacak.")
        tepe = hibrit_mb
    else:
        # Tamamı sığmıyorsa hiç yerleştirilmez: yarım offload her token'da PCIe beklemesi yapar.
        plan["llm"].update({"ngl": 0, "cihaz": "cpu"})
        plan["uyarilar"].append(
            f"Dil modeli bütçeye sığmıyor ({llm_mb} MB > {b['butce_mb']} MB): "
            f"ctx'i {ctx}→{max(2048, ctx // 2)} düşür ya da daha küçük quant (Q3_K_M) kullan.")
        tepe = 0

    adaylar = []
    stt_anahtar = motorlar.stt_anahtari(al("stt_motor"), al("whisper_model"))
    for tip, anahtar in (("stt", stt_anahtar), ("tts", al("tts_motoru")), ("gomme", al("bilgi_modeli"))):
        if tip == "tts" and anahtar == "evren":
            plan["bilesenler"][tip] = {"anahtar": anahtar, "cihaz": "bulut", "neden": "internet sesi"}
            continue
        if tip == "gomme" and not al("bilgi_kullan"):
            plan["bilesenler"][tip] = {"anahtar": anahtar, "cihaz": "kapali", "neden": "bilgi bankası kapalı"}
            continue
        k = _kazanc(anahtar, tip, olcum)
        k.update({"anahtar": anahtar, "tip": tip})
        adaylar.append(k)

    adaylar.sort(key=lambda x: x["gb_basina"], reverse=True)
    for a in adaylar:
        kayit = {"anahtar": a["anahtar"], "cihaz": "cpu", "kazanc_sn": a["kazanc_sn"],
                 "vram_gb": a["vram_gb"], "olculdu": a["olculdu"]}
        if a["kazanc_sn"] < 0.15 or a["kazanc_oran"] < 0.30:
            kayit["neden"] = f"kazanç küçük ({a['kazanc_sn']:.2f} sn): CPU'da kalır"
        elif tepe + _mb(a["vram_gb"]) <= b["butce_mb"]:
            kayit["cihaz"] = "gpu"
            tepe += _mb(a["vram_gb"])
            kayit["neden"] = f"GB başına {a['gb_basina']:.2f} sn kazanç"
        else:
            kayit["neden"] = (f"sığmıyor ({tepe} + {_mb(a['vram_gb'])} > "
                              f"{b['butce_mb']} MB)")
        plan["bilesenler"][a["tip"]] = kayit

    plan["tepe_mb"] = tepe
    plan["bos_mb"] = max(0, b["butce_mb"] - tepe)
    if plan["bos_mb"] < 300:
        plan["uyarilar"].append(
            "VRAM neredeyse tamamen dolu: tarayıcı ya da başka bir uygulama açılınca "
            "model CPU'ya düşebilir.")

    # Ses tanıma işlemcide çok yavaşsa ve hızlı Türkçe modeli indirilmişse öner
    stt_karar = plan["bilesenler"].get("stt") or {}
    if stt_karar.get("cihaz") == "cpu":
        stt_cpu = next((a["cpu_sn"] for a in adaylar if a["tip"] == "stt"), 0.0)
        hizli = motorlar.STT_MOTORLERI["turkish-stt-66m"]
        if stt_cpu >= 2.0 and motorlar.dosya_var_mi(hizli["dosya"]):
            plan["oneriler"]["stt_motor"] = "turkish-stt-66m"
            plan["uyarilar"].append(
                f"Seçili ses tanıma işlemcide {stt_cpu:.1f} sn sürüyor (ekran kartına sığmıyor). "
                f"Ayarlar > Ses tanıma'dan 'Türkçe STT 66M' seçilirse aynı ses ~0,3 sn'de yazılır.")
    if yaz:
        _yaz(plan)
    return plan


def _yaz(plan):
    VERI.mkdir(parents=True, exist_ok=True)
    gecici = PLAN_DOSYA.with_suffix(".json.tmp")
    gecici.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(gecici, PLAN_DOSYA)


def oku():
    try:
        return json.loads(PLAN_DOSYA.read_text(encoding="utf-8"))
    except Exception:
        return None


def yazdir(plan):
    p = plan
    print(f"GPU     : {p.get('gpu') or 'yok'}  |  bütçe {p['butce_mb']} MB")
    if p.get("hesap", {}).get("masaustu_mb") is not None:
        h = p["hesap"]
        print(f"          toplam {h['toplam_mb']} − masaüstü {h['masaustu_mb']} − "
              f"runtime {h['runtime_mb']} − güvenlik {h['guvenlik_mb']}")
    l = p["llm"]
    print(f"LLM     : {l['ad']} ctx {l['ctx']} kv {l['kv_tipi']} → "
          f"ağırlık {l['agirlik']:.2f} + kv {l['kv']:.2f} + hesap {l['hesap']:.2f} "
          f"= {l['tepe']:.2f} GB → {l['cihaz'].upper()}" + (f" (-ngl {l['ngl']})" if l['cihaz'] == 'gpu' else ""))
    for ad, b in p["bilesenler"].items():
        ek = f" ({b.get('kazanc_sn', 0):.2f} sn)" if b.get("kazanc_sn") else ""
        print(f"{ad.upper():8s}: {b['cihaz'].upper():7s} {b.get('anahtar','')}{ek} — {b.get('neden','')}")
    print(f"Tepe    : {p.get('tepe_mb', 0)} MB kullanılıyor, {p.get('bos_mb', 0)} MB boş")
    for ad, deger in (p.get("oneriler") or {}).items():
        print(f"ÖNERİ   : {ad} → {deger}")
    for u in p.get("uyarilar", []):
        print(f"[UYARI] {u}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None
    from ayarlar import Ayarlar
    yazdir(planla(Ayarlar()))
