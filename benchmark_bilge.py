"""Karşılaştırmalı benchmark: Qwen3.5-4B vs Bilge-9B-Talimat ve Harrier vs Bilge-embedding-1B.

    python benchmark_bilge.py            # hepsi
    python benchmark_bilge.py gomme      # yalnızca embedding karşılaştırması
    python benchmark_bilge.py llm        # yalnızca LLM karşılaştırması
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import bilgi as bilgi_mod
import gomme as gomme_mod
import llamacpp_yerel
from llm_llamacpp import LlamaCpp

# Gerçek bilgi bankasındaki (isletmede_mesleki_egitim_sss.txt + kosb_myo_web_sitesi.txt)
# eş anlamlı/günlük dil Türkçe sorgular ve beklenen konu anahtar kelimeleri.
EMBED_TESTLER = [
    ("Staj kaç hafta sürüyor?", ["hafta", "süre", "14", "15", "16"]),
    ("Stajyer maaşı ve ücreti ne kadar?", ["ücret", "asgari", "maaş"]),
    ("İşe giderken sigorta yapılıyor mu?", ["sigorta", "sgk", "iş kazası"]),
    ("Hasta olursam rapor alınca devamsızlık sayılır mı?", ["rapor", "sağlık", "devamsızlık"]),
    ("Başarı notu nasıl hesaplanır?", ["not", "puan", "başarı"]),
    ("Stajdan başarısız olursam ne olur?", ["başarısız", "tekrar"]),
    ("Okulun adresi veya iletişim bilgileri nedir?", ["adres", "telefon", "iletişim", "konya"]),
    ("Devamsızlık sınırı kaç gün?", ["devam", "devamsız", "gün", "oran"]),
]

KONU_DISI = [
    "Merhaba, bugün hava nasıl?",
    "Bana güzel bir fıkra anlatır mısın?",
    "Akşam yemeği için makarna tarifi öner.",
    "Saat kaç?",
]

LLM_TESTLER = [
    ("kisa_selam", "Merhaba, kısaca kendini tanıt ve bana nasıl yardımcı olabileceğini söyle."),
    ("rag_turkce", (
        "[Bilgi bankasından ilgili maddeler]\n"
        "(1) S: İşletmede mesleki eğitim ücreti ödeniyor mu?\n"
        "C: 3308 sayılı kanun kapsamında işletmede mesleki eğitim gören öğrencilere en az asgari ücretin "
        "yüzde otuzu oranında ücret ödenir.\n"
        "[Kullanıcının mesajı]\n"
        "Stajda ne kadar maaş alırım?"
    )),
    ("mantik", "Bir sınıfta 12 kız ve 8 erkek öğrenci var. Öğrencilerin dörtte biri gözlüklü ise kaç öğrenci gözlüklüdür? Sadece kısa cevabı ve işlemini yaz."),
    ("dil_bilgisi", "Şu cümleyi daha resmi ve akıcı bir Türkçeye çevir: 'Yarın hocaya ödevi atcam ama biraz geç kalabilirim.'"),
]


def gpu_vram_mb():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        used, total = r.stdout.strip().split(",")
        return int(used.strip()), int(total.strip())
    except Exception:
        return 0, 0


def benchmark_gomme():
    print("\n" + "=" * 68)
    print("  EMBEDDING BENCHMARK (Gerçek Bilgi Bankası - 90 madde)")
    print("=" * 68)
    bb = bilgi_mod.BilgiBankasi(lambda m, t: [], lambda: "")
    bb.yenile(zorla=True)
    maddeler = bb.maddeler
    print(f"Toplam madde: {len(maddeler)}")
    if not maddeler:
        print("Bilgi maddesi bulunamadı!")
        return {}

    sonuclar = {}
    adaylar = []
    if gomme_mod.harrier_var_mi():
        adaylar.append(("harrier-oss-v1-0.6b", "cpu", lambda: gomme_mod.Harrier()))
    if gomme_mod.bilge_var_mi():
        adaylar.append(("bilge-embedding-1b", "cpu", lambda: gomme_mod.BilgeGomme(port=11436)))
        adaylar.append(("bilge-embedding-1b", "gpu", lambda: gomme_mod.BilgeGomme(port=11436)))

    for model_adi, cihaz, kurucu in adaylar:
        etiket = f"{model_adi} ({cihaz})"
        print(f"\n── {etiket} ──")
        g = kurucu()
        try:
            t_load0 = time.monotonic()
            g.yukle(cihaz)
            t_load = time.monotonic() - t_load0

            doc_metinler = [bilgi_mod._belge_metni(model_adi, m) for m in maddeler]
            # Uzunluğa göre sıralı küçük yığınlar (gereksiz padding'i önler, CPU'da çok daha hızlı)
            t_idx0 = time.monotonic()
            sirali_idx = sorted(range(len(doc_metinler)), key=lambda i: len(doc_metinler[i]))
            batch = 8
            vektor_kutu = [None] * len(doc_metinler)
            for s in range(0, len(sirali_idx), batch):
                parca_idx = sirali_idx[s:s + batch]
                parca_metin = [doc_metinler[i] for i in parca_idx]
                tb0 = time.monotonic()
                parca_vec = g.gom(parca_metin)
                print(f"    yığın {s // batch + 1}/{(len(sirali_idx) + batch - 1) // batch}: "
                      f"{len(parca_idx)} madde, {time.monotonic() - tb0:.1f} sn", flush=True)
                for idx, v in zip(parca_idx, parca_vec):
                    vektor_kutu[idx] = v
            doc_vecs = np.asarray(vektor_kutu, dtype=np.float32)
            t_idx = time.monotonic() - t_idx0

            hit1 = hit3 = 0
            mrr = 0.0
            sorgu_sureleri = []
            top1_ilgili = []
            for sorgu, anahtarlar in EMBED_TESTLER:
                q_txt = bilgi_mod._sorgu_metni(model_adi, sorgu)
                tq0 = time.monotonic()
                q_vec = np.asarray(g.gom([q_txt])[0], dtype=np.float32)
                sorgu_sureleri.append((time.monotonic() - tq0) * 1000)
                skorlar = doc_vecs @ q_vec
                sirali = np.argsort(-skorlar)
                top1_ilgili.append(float(skorlar[sirali[0]]))

                bulundu_sira = None
                for rank, idx in enumerate(sirali[:5], 1):
                    m = maddeler[idx]
                    birlesik = (m.soru + " " + m.cevap).lower()
                    if any(k.lower() in birlesik for k in anahtarlar):
                        bulundu_sira = rank
                        break
                if bulundu_sira == 1:
                    hit1 += 1
                if bulundu_sira is not None and bulundu_sira <= 3:
                    hit3 += 1
                if bulundu_sira is not None:
                    mrr += 1.0 / bulundu_sira

            noise_max = []
            for sorgu in KONU_DISI:
                q_txt = bilgi_mod._sorgu_metni(model_adi, sorgu)
                q_vec = np.asarray(g.gom([q_txt])[0], dtype=np.float32)
                noise_max.append(float((doc_vecs @ q_vec).max()))

            ort_ms = float(np.mean(sorgu_sureleri))
            ort_ilgili = float(np.mean(top1_ilgili))
            ort_gurultu = float(np.mean(noise_max))
            ayirim = ort_ilgili - ort_gurultu
            n = len(EMBED_TESTLER)
            sonuclar[etiket] = {
                "yukleme_sn": round(t_load, 2),
                "indeks_sn": round(t_idx, 2),
                "sorgu_ms": round(ort_ms, 1),
                "boyut": int(doc_vecs.shape[1]),
                "recall_1": round(hit1 / n, 3),
                "recall_3": round(hit3 / n, 3),
                "mrr": round(mrr / n, 3),
                "ort_ilgili": round(ort_ilgili, 3),
                "ort_gurultu": round(ort_gurultu, 3),
                "ayirim": round(ayirim, 3),
            }
            print(f"  Yükleme: {t_load:.2f} sn | İndeks (90 madde): {t_idx:.2f} sn | Sorgu: {ort_ms:.1f} ms")
            print(f"  Boyut: {doc_vecs.shape[1]} | R@1: {hit1}/{n} ({hit1/n:.2f}) | R@3: {hit3}/{n} ({hit3/n:.2f}) | MRR: {mrr/n:.3f}")
            print(f"  Benzerlik: ilgili {ort_ilgili:.3f} vs gürültü {ort_gurultu:.3f} (ayırım +{ayirim:.3f})")
        except Exception as e:
            print(f"  [HATA] {e}")
            sonuclar[etiket] = {"hata": str(e)}
        finally:
            try:
                g.bosalt()
            except Exception:
                pass
    return sonuclar


def benchmark_llm():
    print("\n" + "=" * 68)
    print("  LLM BENCHMARK (llama.cpp CUDA/CPU)")
    print("=" * 68)
    vram_bos, vram_top = gpu_vram_mb()
    print(f"Başlangıç VRAM: {vram_bos} / {vram_top} MB")

    # (dosya adı, ctx, kv_tipi, ngl, etiket)
    konfigler = [
        ("Qwen3.5-4B-Q4_K_M.gguf", 4096, "q8_0", 99, "Qwen3.5-4B (GPU, 4K, q8_0)"),
        ("Qwen3.5-4B-Q4_K_M.gguf", 8192, "q8_0", 99, "Qwen3.5-4B (GPU, 8K, q8_0)"),
        ("Bilge-9B-Talimat-IQ4_XS.gguf", 4096, "q8_0", 20, "Bilge-9B-Talimat (Hibrit ngl=20, 4K)"),
        ("Bilge-9B-Talimat-IQ4_XS.gguf", 4096, "q8_0", 0, "Bilge-9B-Talimat (CPU, 4K)"),
    ]

    sonuclar = {}
    for dosya, ctx, kv, ngl, etiket in konfigler:
        yol = KOK / "modeller" / "llm" / dosya
        if not yol.exists():
            print(f"\n── {etiket} ── [ATLANDI: dosya yok: {dosya}]")
            continue
        print(f"\n── {etiket} ──")
        surec = None
        try:
            t_l0 = time.monotonic()
            surec = llamacpp_yerel.baslat(model=yol, ctx=ctx, kv_tipi=kv, ngl=ngl, bekle_sn=120)
            t_load = time.monotonic() - t_l0
            v_used, _ = gpu_vram_mb()
            istemci = LlamaCpp(lambda: llamacpp_yerel.ADRES)

            # Kısa ısınma
            for _ in istemci.akis(yol.stem, [{"role": "user", "content": "Selam"}],
                                  {"num_predict": 8, "temperature": 0.0}, threading.Event()):
                pass

            test_detay = []
            ttft_list, tps_list = [], []
            for ad, prompt in LLM_TESTLER:
                mesajlar = [
                    {"role": "system", "content": "Sen yardımsever, kısa ve net cevap veren bir Türkçe sesli asistansın."},
                    {"role": "user", "content": prompt},
                ]
                t0 = time.monotonic()
                ilk = None
                parcalar = []
                for tip, veri in istemci.akis(yol.stem, mesajlar,
                                              {"num_predict": 140, "temperature": 0.3},
                                              threading.Event()):
                    if tip == "parca":
                        if ilk is None:
                            ilk = time.monotonic() - t0
                        parcalar.append(veri)
                    elif tip == "son":
                        break
                toplam = time.monotonic() - t0
                cevap = "".join(parcalar).strip()
                tahmini_tok = max(1, len(cevap) / 3.8)
                uretim_sn = max(0.05, toplam - (ilk or 0))
                tps = tahmini_tok / uretim_sn
                ttft_list.append(ilk or toplam)
                tps_list.append(tps)
                test_detay.append({"test": ad, "ttft_sn": round(ilk or toplam, 2),
                                   "toplam_sn": round(toplam, 2), "tps": round(tps, 1),
                                   "cevap": cevap[:220]})
                print(f"  [{ad:11s}] TTFT={ilk or toplam:.2f}s | {toplam:.2f}s | ~{tps:.1f} tok/s | {cevap[:90].replace(chr(10),' ')}")

            sonuclar[etiket] = {
                "yukleme_sn": round(t_load, 2),
                "vram_mb": v_used,
                "vram_delta_mb": max(0, v_used - vram_bos),
                "ort_ttft_sn": round(float(np.mean(ttft_list)), 2),
                "ort_tps": round(float(np.mean(tps_list)), 1),
                "testler": test_detay,
            }
            print(f"  ÖZET: yükleme={t_load:.1f}s | VRAM={v_used} MB (+{max(0, v_used-vram_bos)} MB) | "
                  f"ort TTFT={np.mean(ttft_list):.2f}s | ort ~{np.mean(tps_list):.1f} tok/s")
        except Exception as e:
            print(f"  [HATA] {e}")
            sonuclar[etiket] = {"hata": str(e)}
        finally:
            llamacpp_yerel.durdur(surec)
            time.sleep(1.5)
    return sonuclar


def main():
    sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None
    sec = [a.lower() for a in sys.argv[1:]] or ["gomme", "llm"]
    rapor = {"tarih": time.strftime("%Y-%m-%d %H:%M:%S")}
    if "gomme" in sec:
        rapor["gomme"] = benchmark_gomme()
    if "llm" in sec:
        rapor["llm"] = benchmark_llm()
    cikti = KOK / "veri" / "bilge_benchmark.json"
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor kaydedildi: {cikti}")


if __name__ == "__main__":
    main()
