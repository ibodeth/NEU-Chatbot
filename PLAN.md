# Yerel Sesli Asistan — Sürüm 2 Planı

> Durum: **uygulandı** (15 Aralık 2026) — kod tamam; model indirmeleri ve ölçümler sürüyor.
> Kapsam: Ollama → llama.cpp, model seçeneklerinin çoğaltılması, VRAM planlayıcı.

---

## 1. Kararlar (özet)

| Konu | Karar |
|---|---|
| Dil modeli motoru | **llama.cpp** (`llama-server`, klasörde taşınabilir) — Ollama kaldırılır |
| Dil modeli | **Qwen3.5-4B**, GGUF `Q4_K_M` (2,74 GB), `mmproj` **indirilmez**, thinking **kapalı** |
| Ses tanıma | **faster-whisper** (mevcut: small / medium / large-v3-turbo) **+** `mihuai/turkish-stt-66m-v2` (sherpa-onnx) seçenek olarak |
| Seslendirme | **Piper** (mevcut) **+** **EMA Lightning** (ONNX, onnxruntime) **+** EVREN (mevcut) |
| Anlam araması | `embeddinggemma` (mevcut) **+** `microsoft/harrier-oss-v1-0.6b` (ONNX q4f16) seçenek olarak |
| Donanım politikası | **Sıralı tepe (peak) analizi** + "GB başına kazanılan saniye" sıralaması + ölçümle kalibrasyon |
| EMA yolu | **ONNX + onnxruntime** (torch yok; venv Python 3.14) |
| Ollama indirmesi | **iptal edildi** (≈5 GB / ≈3 saat tasarruf) |

---

## 2. Doğrulanmış bileşenler (15.12.2026)

| Bileşen | Kaynak / sürüm | Boyut | Lisans | Not |
|---|---|---|---|---|
| llama.cpp | `ggml-org/llama.cpp` **b13304** | `llama-b13304-bin-win-cuda-12.4-x64.zip` 387 MB + `cudart-...cuda-12.4-x64.zip` 391 MB | MIT | `qwen35.cpp` mevcut → `LLM_ARCH_QWEN35` destekli |
| Qwen3.5-4B | `unsloth/Qwen3.5-4B-GGUF` | Q4_K_M **2,74 GB** (Q5_K_M 3,14 / Q8 4,48) | Apache-2.0 | 32 katman, **8'i full attention** (interval 4), 4 KV head, head_dim 256, ctx 262 144, vocab 248 320, **görüntü girişi var** (mmproj atlanır), `thinking` şablonu var |
| turkish-stt-66m-v2 | `mihuai/turkish-stt-66m-v2` | 72 MB (`encoder.int8.onnx` 70,5 + decoder 0,5 + joiner 0,3) | model kartında LICENSE dosyası | **sherpa-onnx transducer**; `sherpa-onnx` **2.0.4 cp314-win_amd64 wheel var** → torch gerekmez. Çıktıda noktalama/büyük harf yok |
| EMA Lightning | `canberkkkkkk/ema-lightning` + `ozcancelik/ema-lightning-onnx` (fp16) | 8,6M param, **34 MB** (ONNX fp16: text 4,8 + decoder 12 + sound 9,6) | Apache-2.0 | 0,92% WER (Freya-TR-Eval); **pypi paketi Python 3.11–3.13 + torch≥2.1 istiyor → kullanılmaz**; ONNX yolu |
| harrier-oss-v1-0.6b | `microsoft/harrier-oss-v1-0.6b` (ONNX: `onnx-community`) | ONNX q4f16 **353 MB**, quantized 706 MB, GGUF Q8 **639 MB** | MIT | Çok dilli, `tr` etiketli, **last-token pooling**, L2 normalize; sorgu öneki (`web_search_query`) ayrı verilmeli |
| CUDA (mevcut) | `nvidia-cublas-cu12`, `nvidia-cudnn-cu12==9.*` | ~1,25 GB | NVIDIA | Whisper + EMA + (gerekirse) onnxruntime-gpu için |

**Mevcut ortam:** Python **3.14.7** 64-bit, NVIDIA RTX 3050 **6 GB** (Laptop), RAM ve disk durumu `veri/donanim.json`'a yazılacak. Kurulu: ctranslate2 4.9.3, faster-whisper 1.2.1, piper-tts 1.9.1, onnxruntime 1.32.0, pywebview 6.2.1.

---

## 3. Neden llama.cpp?

Ollama zaten llama.cpp'nin üstünde bir sarmalayıcı; tek kullanıcıda beklenen kazanç **TTFT %10–30, decode %10–20**. Gerçek faydalar:

- `-ngl` ile **katman katman** VRAM kontrolü (planlayıcının ihtiyacı olan şey),
- `--cache-type-k/v q8_0` + `--flash-attn` (6 GB kartta kritik),
- prompt cache ve `--parallel 1` ile kontrollü bellek,
- arka plan servisi/durum makinesi yok, tek süreç, `--no-webui`,
- **–1,7 GB disk**, taşınabilirlik (tek klasör + cudart),
- OpenAI uyumlu uçlar: `/v1/chat/completions` (stream), `/v1/embeddings`.

**Kural:** Bu kazanç iddiası ölçümle doğrulanmadan README'ye yazılmaz (bkz. §7).

---

## 4. VRAM planlayıcı — asıl mantık

### 4.1 Yanlış olan sezgisel model
"Kalan VRAM'i CPU'da en yavaş olandan başlayarak doldur" → **toplam** varsayımı yapıyor. Oysa uygulama **sıralı** çalışıyor:

```
dinle (STT) → düşün (LLM) → konuş (TTS)        aramada: (EMB) bir kez, LLM beklemede
```

Hiçbir aşama diğeriyle aynı anda çalışmaz. Dolayısıyla ölçüt **toplam değil, eşzamanlı tepe**:

```
tepe = max( LLM_ağırlık + LLM_kv + LLM_hesap,                  # üretim
            LLM_ağırlık + LLM_kv + STT,                        # dinleme
            LLM_ağırlık + LLM_kv + TTS,                        # konuşma
            LLM_ağırlık + LLM_kv + EMB )                       # arama
```

### 4.2 Bütçe
```
toplam_vram      = nvidia-smi (memory.total)
masaustu_payi    = nvidia-smi (memory.used, model yüklemeden ÖNCE ölçülür)   # Optimus'ta ~0,1 GB, harici ekranda ~0,9 GB
runtime_payi     = 0,2 GB × eşzamanlı CUDA bağlamı sayısı (llama.cpp, ctranslate2, onnxruntime)
guvenlik         = max(0,25 GB, %5)
butce            = toplam_vram − masaustu_payi − runtime_payi − guvenlik
```

### 4.3 Bileşen maliyetleri
| Bileşen | Formül / ölçüm | Qwen3.5-4B @8k için |
|---|---|---|
| LLM ağırlık | GGUF dosya boyutu | 2,74 GB |
| LLM KV | `2 × full_attn_katman (8) × kv_head (4) × head_dim (256) × ctx × bayt` — fp16 2 B, q8_0 ≈ 1,06 B | 8k: 268 MB / q8_0 134 MB; 4k: 134 / 67 MB |
| Lineer attention durumu | 24 katman × (conv 4×2560 + recurrent) — **ölçülecek** | tahmini 40–70 MB |
| LLM hesap tamponu | llama.cpp `--batch/--ubatch` ile ölçülür | 0,35–0,6 GB |
| STT Whisper | CT2 model boyutu + 0,25 GB tampon | large int8_float16: 1,55 + 0,3 = **1,85 GB**; int8: 1,05 GB; small: 0,75 GB |
| STT 66M | ONNX toplamı + 30 MB | **0,10 GB** |
| TTS EMA (ONNX fp16) | toplam + 40 MB | 0,07 GB |
| Embedding harrier q4f16 | 0,35 GB + 0,15 GB | 0,50 GB |

### 4.4 Algoritma
```python
def planla(donanim, olcum, secim):            # secim: kullanıcının seçtiği modeller
    butce = donanim.butce()
    llm   = maliyet(secim.llm, ctx=secim.ctx, kv=secim.kv)      # zorunlu, tamamı GPU
    if llm.tepe > butce * 0.85:              # 4B Q8 + 32k gibi aşırı istekler
        return uyari("model/kantitat/ctx küçültülmeli")
    tepe = llm.tepe
    adaylar = [stt, tts, emb]
    # sıralama: GB başına kazanılan saniye (ölçümden), eşik altındakiler CPU'da kalır
    for a in sorted(adaylar, key=lambda x: x.kazanc_sn_per_gb, reverse=True):
        if a.kazanc_sn < 0.15 or a.kazanc_oran < 0.30:      # eşik
            a.cihaz = "cpu"; continue
        if tepe + a.vram <= butce and a.tam_sigar:           # kısmi yerleştirme YOK
            a.cihaz = "gpu"; tepe += a.vram
        else:
            a.cihaz = "cpu"
    kaydet("veri/plan.json", butce, llm, adaylar, tepe)
```

**Ek kurallar**
1. **Kısmi yerleştirme yalnızca LLM'de** (`-ngl`), ve yalnızca son 1–2 katman CPU'da kalacaksa **hiç** yapılmaz (PCIe senkronu hızı düşürür). Diğerleri ya tam GPU ya CPU.
2. **Eşik:** GPU'ya taşımanın tur başına kazancı < 150 ms ise taşınmaz (VRAM'i Whisper'dan çalmaya değmez).
3. **Tembel yükleme:** LLM her zaman yerleşik; STT sığmıyorsa istek üzerine yüklenir (1,55 GB NVMe'den ≈ 0,5–1,5 sn) — ölçülüp CPU'da çalıştırmayla karşılaştırılır.
4. **OOM dayanıklılığı:** `-ngl` 2'şer düşür → `compute_type` int8 → provider CPU. Her düşüş kullanıcıya "şu an CPU'da" olarak gösterilir ve `veri/plan.json`'a yazılır.
5. **Yeniden planlama:** model, ctx, quant veya ekran kartı değişince; ayrıca her açılışta boş VRAM öncekinden %15 farklıysa.

### 4.5 6 GB RTX 3050 için beklenen sonuç
Bütçe ≈ 5,2 GB (masaüstü iGPU'da ise) / 4,6 GB (dGPU sürüyorsa).

| Profil | Yerleşim | Tepe |
|---|---|---|
| **Kalite** | LLM 3,37 + Whisper large int8_float16 1,85 → **5,22** (sınırda) | int8'e düşünce 4,42 ✔ |
| **Dengeli (varsayılan öneri)** | LLM 3,37 + 66M STT 0,10 = 3,47; EMA/harrier CPU | %35 boşluk ✔ |
| **Hız** | LLM ctx 4k + Whisper large GPU, 66M kapalı | 3,2 + 1,85 = 5,05 ✔ |
| **Sığmayan** | LLM Q8 (4,48) + Whisper large → 6,3 ✘ | planlayıcı reddeder |

> **Not:** TTS (34 MB) ve embedding (sorgu başına 1 kısa metin, doküman vektörleri önbellekte) **CPU'da kalır**; GPU'ya almanın kazancı ~0, VRAM maliyeti Whisper'ı dışarı iter.

---

## 5. Kod mimarisi

### 5.1 Yeni dosyalar
| Dosya | İş |
|---|---|
| `donanim.py` | GPU/RAM/disk tespiti, `nvidia-smi` ile **boş VRAM**, Optimus tespiti, `veri/donanim.json` |
| `planlayici.py` | §4 algoritması, GGUF başlığı okuyucu, `veri/plan.json` |
| `olcum.py` | İlk açılışta/istek üzerine CPU vs GPU gecikme ölçümü, `veri/olcum.json` |
| `motorlar.py` | Kayıt defteri: `{ad, tür, dosyalar, boyut, lisans, cihazlar, vram_mb, arayüz}` |
| `llamacpp_yerel.py` | llama-server başlat/durdur, port 11435, `ollama_yerel.py`'nin yerini alır; GGUF indirme + sha256 |
| `llm_llamacpp.py` | `beyin.Ollama` ile aynı arayüz: stream chat, `-ngl`, `--cache-type-k q8_0`, `enable_thinking=False`, prompt cache |
| `stt.py` | `WhisperMotor` (faster-whisper, mevcut kod taşınır) + `SherpaMotor` (transducer); noktalama son işleme |
| `tts_ema.py` | EMA ONNX hattı: metin → süreler → flow adımları → vocoder; 22,05/24 kHz çıkış, cümle bazlı stream |
| `gomme.py` | Embedding motorları: `ollama_embed` (mevcut), `harrier_onnx` (last-token pooling + L2), `harrier_gguf` (llama.cpp `/v1/embeddings`, opsiyonel) |

### 5.2 Değişen dosyalar
- `beyin.py`: `Ollama` sınıfı → `LLMMotoru` arayüzü; araç (`ARAC:`) protokolü aynı kalır.
- `ses.py`: `Kulak`/`Agiz` ince sarmalayıcıya dönüşür; VAD ve mikrofon aynı.
- `bilgi.py`: `BilgiBankasi` embedding motorunu `gomme.py`'den alır; **sorgu/doküman öneki ayrımı** (harrier).
- `ayarlar.py`: `llm_motor`, `stt_motor`, `tts_motor`, `gomme_motor`, `ctx`, `kv_tipi`, `ngl`, `plan_modu`; eski `llm_model`/`ollama_adres` şemasından **göç** (ayarlar.json bozulmadan).
- `asistan.py`: aşama sırası aynı; her aşamada "hangi cihazda, kaç ms" bilgisi yayınlanır.
- `app.py`: `/api/donanim`, `/api/plan` uçları; başlangıçta planı yükle.
- `kurulum.py`: §6 akışı; `--kontrol` tüm yeni dosyaları denetler.
- `static/`: Ayarlar > **Donanım** kartı — VRAM çubuğu, bileşen başına "GPU/CPU + ms", "yeniden planla" düğmesi.
- `README.md`, `kontrol.bat`, `tasima_paketi.bat`: yeni klasörler (`llamacpp/`, `modeller/stt`, `modeller/ema`, `modeller/gomme`).

### 5.3 Dizin
```
chatbot\
  llamacpp\            (kurulumda) llama-server.exe, ggml*.dll, cudart\*.dll
  modeller\
    whisper\<model>    (mevcut)
    piper\*.onnx       (mevcut)
    stt\66m\           encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt
    ema\               text.onnx, decoder.onnx, sound.onnx, meta.json
    gomme\harrier\     model_q4f16.onnx + *_data
    llm\qwen3.5-4b-q4_k_m.gguf
```

---

## 6. Kurulum akışı (yeni)

1. Python/paket kontrolü (+ `sherpa-onnx`, gerekirse `onnxruntime-gpu`).
2. GPU tespiti (mevcut) + **CUDA kütüphaneleri** (mevcut adım).
3. Whisper modeli (mevcut).
4. Piper sesi (mevcut).
5. **llama.cpp**: `llama-b*-bin-win-cuda-12.4-x64.zip` + `cudart-...zip` → `llamacpp\`; `llama-server --version` ile doğrula; GPU'da 8 token üretim testi.
6. **Qwen3.5-4B GGUF** indirme (HF `resolve`, `.part` + sha256, kaldığı yerden devam); `llama-server -ngl 99` ile 32 token testi.
7. **66M STT** (4 dosya, 72 MB) + `sherpa-onnx` ile 1 sn sessizlik testi.
8. **EMA ONNX** (3 dosya + meta, 26 MB) + 1 cümle sentez testi.
9. **harrier ONNX q4f16** (353 MB) + "İş yeri eğitimi kaç hafta?" vektör testi (boyut + süre).
10. Donanım/plan hesapla → `veri/plan.json`; mikrofon/hoparlör/arayüz kontrolü (mevcut).
11. Özet: hangi motor nerede çalışıyor, beklenen tur süresi.

Her adım idempotent: dosya varsa ve sha256 tutuyorsa atlanır.

---

## 7. Ölçüm protokolü (kabul için)

**Ses tanıma (WER)** — 10 kayıt (5 bilgi bankası sorusu, 3 serbest sohbet, 2 gürültülü), elle referans metin:
- Whisper large / medium / small / 66M; CPU ve GPU; süre + WER.

**LLM** — 15 soru (10'u `bilgi\` bankasından):
- TTFT, üretim tok/s, toplam süre, Türkçe doğruluk (1–5 puan, 3 değerlendirici), uydurma oranı.
- Qwen3.5-4B Q4_K_M vs gemma3:4b (karşılaştırma için geçici).

**Embedding** — 57 soruluk bankada `hit@1`/`hit@3`:
- `embeddinggemma` vs `harrier 0.6b`; sorgu öneki var/yok.

**TTS** — 10 cümle:
- İlk ses gecikmesi, toplam süre, doğal okuma (1–5), sayı/tarih/kısaltma okuma doğruluğu (EMA iddiası).

**Sistem** — tur başına uçtan uca süre, tepe VRAM (`nvidia-smi` 200 ms örnekleme), RAM, 10 turluk bağlamda bellek artışı.

Kabul eşikleri: 66M WER ≤ Whisper large + 3 puan **veya** 3× hızlı; EMA doğallık ≥ Piper; harrier hit@3 ≥ embeddinggemma; LLM doğruluk ≥ gemma3:4b; planlayıcı hiçbir senaryoda OOM vermemeli.

---

## 8. Aşamalar

| # | İş | Çıktı | Kabul |
|---|---|---|---|
| **M1** | llama.cpp + Qwen3.5-4B + `donanim.py`/`planlayici.py` çekirdeği | Çalışan `llama-server`, sohbet akışı, `veri/plan.json` | 15 soruda cevap, TTFT ölçülü, OOM yok |
| **M2** | 66M STT + `stt.py` + Ayarlar'da motor seçimi | Whisper ↔ 66M geçişi | WER/hız tablosu, seçim kalıcı |
| **M3** | harrier embedding + `gomme.py` + önek ayrımı | Banka araması iki motorla | hit@3 karşılaştırması |
| **M4** | EMA ONNX + `tts_ema.py` + Ayarlar | Piper ↔ EMA ↔ EVREN | sentez testi, gecikme < 300 ms |
| **M5** | Donanım/plan arayüzü, README, `tasima_paketi.bat` | Yayınlanabilir sürüm | `kontrol.bat` temiz |

Her aşama sonunda eski motor **varsayılan** kalır; yeni motor "dene" olarak açılır. Ölçüm kötüyse varsayılan değişmez.

---

## 9. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| Qwen3.5 thinking modu yavaşlatır | TTFT 3–10 sn | Şablonda `enable_thinking=false`; `max_tokens` sınırı; ölçümle doğrula |
| 66M STT noktalamasız çıktı | TTS cümle bölme, LLM kalitesi | Hafif noktalama modeli (isteğe bağlı) veya cümle sınırında VAD; WER testi |
| EMA ONNX portu (flow döngüsü) belirsiz | M4 gecikir | JS referansı (`web/tts.js`) var; 3 gün sınırı, olmazsa Piper varsayılan kalır |
| harrier öneki yanlış | İsabet düşer | `web_search_query` öneki + hit@3 testi |
| 6 GB'da Whisper large + LLM sınırda | OOM | int8 fallback, `-ngl` düşürme, lazy load |
| Windows WDDM VRAM'i geri alır | Ani yavaşlama | %5 güvenlik + `--no-mmap` yerine mmap + plan yenileme |
| GGUF/zip indirme kopar | Kurulum yarım | `.part` + sha256 + devam; elle indirme talimatı (mevcut desen) |
| Paket ~10 GB | Taşıma zorluğu | `tasima_paketi.bat` seçenekli kopyalama (LLM/STT ayrı) |

---

## 10. Disk bütçesi (yeni)

| Kalem | Boyut |
|---|---|
| llama.cpp + cudart (zip açılmış) | ~1,2 GB |
| Qwen3.5-4B Q4_K_M | 2,74 GB |
| 66M STT | 72 MB |
| EMA ONNX fp16 | 26 MB |
| harrier q4f16 ONNX | 353 MB |
| Whisper large (mevcut) | 1,55 GB |
| Piper (mevcut) | 63 MB |
| CUDA pip (mevcut) | ~1,25 GB |
| Python venv | ~0,9 GB |
| **Toplam** | **~8,2 GB** (Ollama iptal edildiği için 5 GB tasarruf) |

---

## 11. Açık noktalar
1. Varsayılan `ctx`: **8k** öneriliyor (KV q8_0 ile 134 MB). Kullanıcı 4k/8k/16k seçebilir.
2. `llm_llamacpp` için `--jinja` + Qwen şablonu mu, yoksa kendi mesaj biçimimiz mi? (Şablon → araç çağrısı uyumu daha iyi.)
3. 66M STT'nin **GPU** varyantı: sherpa-onnx'in CUDA paketi ayrı dağıtılıyor; 72 MB CPU'da zaten hızlı olduğu için plan CPU'da bırakıyor.
4. EMA'nın örnekleme hızı ve çıkış formatı `meta.json`'dan okunacak; cümle bazlı stream desteği korunacak.
