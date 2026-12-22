# KALINAN YER — devir teslim notu (22 Aralık 2026)

> Kapsam: Ollama → llama.cpp + Qwen3.5-4B geçişi, yeni seçilebilir motorlar
> (`turkish-stt-66m`, EMA Lightning, `harrier-oss-v1-0.6b`) ve VRAM/donanım planlayıcı.
> Plan dosyası: `chatbot\PLAN.md` (durum: "uygulandı — kod tamam; model indirmeleri ve
> ölçümler sürüyor" yazıyor; indirmeler artık bitti, doğrulama kaldı).

## 1. Özet durum

**Kod tarafı bitti, tüm dosyalar indi; sıra uçtan uca doğrulama ve ölçümlerde.**

- Tüm model/araç indirmeleri **tamamlandı** (`indir.py llamacpp llm piper stt ema gomme`,
  "Başarısız dosya: 0"). Arka planda çalışan indirici süreç kalmadı.
- `chatbot\llamacpp\` klasörü **var ama boş**: `llamacpp.zip` ve `cudart.zip` indi,
  henüz açılmadı. İlk iş bu.
- Test için açılan uvicorn (port 8999) kapatıldı; çalışan uygulama/sunucu yok.
- `kurulum.py --kontrol` yeni kod yollarıyla çalıştırıldı ve beklendiği gibi çıktı verdi
  (o sırada Piper/llama.cpp dosyaları henüz inmemişti). `/api/plan`, `/api/durum`,
  `/api/modeller` canlı testte doğrulandı; frontend `node --check` ile geçti.

### İnen dosyalar (hepsi mevcut)

| Yol | Boyut | Ne |
|---|---|---|
| `chatbot\llamacpp.zip` | 369 MB | llama.cpp b13304 Windows CUDA 12.4 (açılacak) |
| `chatbot\cudart.zip` | 373 MB | CUDA runtime DLL'leri (açılacak) |
| `modeller\llm\Qwen3.5-4B-Q4_K_M.gguf` | 2,61 GB | sohbet LLM'i |
| `modeller\piper\tr_TR-fettah-medium.onnx` (+ `.json`) | 60 MB | Piper sesi |
| `modeller\stt\66m\` | ~71 MB | encoder/decoder/joiner.int8.onnx, tokens.txt, config.json, bpe.model |
| `modeller\ema\` | ~42 MB | text.onnx, decoder.onnx, sound.onnx, fp16_sound.onnx, meta.json |
| `modeller\gomme\harrier\` | ~344 MB | model_q4f16.onnx, model_q4f16.onnx_data, tokenizer.json, tokenizer_config.json |
| `modeller\whisper\large-v3-turbo\` | 1,5 GB | Whisper (zaten vardı) |

Ayrıca `.venv` (Python 3.14.7) içinde kurulu: `sherpa-onnx 2.0.4`, `normalizer-tr 0.10.0`,
`onnxruntime 1.32.0` (CPU-only), `tokenizers`, `huggingface-hub`, CUDA pip paketleri
(`nvidia-cublas-cu12 12.9.2.10`, `nvidia-cudnn-cu12 9.29.0.40`, `nvidia-cuda-nvrtc-cu12 12.9.86`),
`ctranslate2.get_cuda_device_count() == 1` (Whisper GPU'da 0,40 sn ölçüldü).

## 2. Sıradaki adımlar (bu sırayla)

Tüm komutlar `C:\Users\ibo\Desktop\yerel-sesli-asistan\chatbot` içinde ve
`$env:PYTHONIOENCODING="utf-8"` ile çalıştırılmalı. Python: `.\.venv\Scripts\python.exe`.

1. **llama.cpp'yi aç ve doğrula.**
   - `llamacpp_yerel.kur()` her iki zip'i de açar; `llama-server.exe` varsa erken döner,
     bu yüzden elle `Expand-Archive` yapma, `kur()`'u çağır:
     ```powershell
     .\.venv\Scripts\python.exe -c "import llamacpp_yerel; print(llamacpp_yerel.kur())"
     ```
   - `llamacpp\llama-server.exe --version` çalıştır; `llamacpp\` içinde `cudart64_12.dll`
     (ve varsa `cublas64_12.dll` vb.) DLL'lerinin olduğunu doğrula.
   - `cudart.zip` / `llamacpp.zip` başarıyla açıldıktan sonra silinebilir (opsiyonel).

2. **LLM'i doğrula.**
   - `llamacpp_yerel` / `llm_llamacpp.py` üzerinden sunucuyu başlat (port **11435**;
     `--jinja --no-webui --parallel 1 --batch-size 512 --ubatch-size 256 --flash-attn on
     --cache-type-k/v q8_0`, tam GPU `-ngl 99` ya da tam CPU `-ngl 0`).
   - `veri\plan.json` / `/api/plan` çıktısında `llm.cihaz == "gpu"`, `ngl == 99` göründüğünü
     kontrol et; `nvidia-smi` ile VRAM kullanımına bak (6 GB kart, bütçe ~4290 MB).
   - `.\.venv\Scripts\python.exe olcum.py llm` ile gecikmeyi ölç → `veri\olcum.json`.
   - `LlamaCpp.akis`'i kısa bir Türkçe soruyla uçtan uca dene: akış, `<think>` filtresi,
     düşünme kapalı (`chat_template_kwargs {"enable_thinking": false}`), cevap metni.

3. **Diğer motorları doğrula ve ölç.**
   - `.\.venv\Scripts\python.exe olcum.py stt tts gomme`
   - `stt.KulakSherpa` (66M): kısa bir sesle `yaziya_dok`; sirke/sessiz sesle deneme.
     Not: 66M CPU'da çalışır (kayıt defterinde `gpu_sn = 0.30`, sherpa-onnx CPU wheel).
   - `tts_ema.EmaSes`: `yukle("cpu")` + `sentezle("Merhaba, bu bir ses denemesi.")`;
     normalizer-tr yolu ve `_basit_normalle` yedeği.
   - `gomme.Harrier`: `gom(["İş yeri eğitimi kaç hafta sürer?", "Staj süresi ne kadar?"])`
     → vektör çıktısı ve benzerlik makul mü.
   - Piper'ı da kısa bir cümleyle dene (`ses.py` / `Agiz`).

4. **Kurulum kontrolünü tekrarla.**
   - `.\.venv\Scripts\python.exe kurulum.py --kontrol`
   - Beklenen: llama.cpp, GGUF, Whisper, Piper, 66M, EMA, Harrier hepsi `[OK]`.
     `embeddinggemma` yalnızca Ollama kuruluysa OK olur; değilse uyarı normaldir
     (harrier seçilebilir). Plan kartı çıktısını gözden geçir.

5. **Uygulamayı uçtan uca çalıştır.**
   - `baslat_konsollu.bat` (geliştirme/test için) ya da `baslat.bat`.
   - Kontrol listesi:
     - sohbet başlat → soru sor → yazılı + sesli cevap, kayıt dosyasına yazım,
     - Ayarlar'da STT motoru Whisper ↔ Türkçe STT 66M geçişi,
     - Ses motoru Piper ↔ EMA geçişi (EMA yüklenemezse Piper'a düşme),
     - Anlam araması embeddinggemma ↔ harrier geçişi (Ollama yoksa harrier),
     - `llm_baglam` (4K/8K/16K) ve `llm_kv_tipi` (q8_0/fp16) değişimi → plan yeniden hesaplanıyor mu,
     - Donanım planı kartı (`/api/plan`, `/api/donanim`, websocket `plan` mesajı) görünüyor mu,
     - VRAM taşması / OOM yok; pencere kapanınca `llama-server.exe` de kapanıyor mu.
   - `_ema_ref` doğrulaması bittikten sonra `chatbot\_ema_ref\` silinebilir.

## 3. Mimari / önemli kararlar (bozmadan devam et)

- **LLM:** llama.cpp (`llamacpp_yerel.py` sunucu yönetimi, `llm_llamacpp.py` istemci).
  `beyin.Ollama` arayüzü `LlamaCpp` adaptörüyle korunuyor; frontend'de bileşen anahtarları
  geriye dönük uyum için `"ollama"`, `"whisper"`, `"piper"` olarak kaldı.
  `llm_motor == "ollama"` seçilirse eski `ollama_yerel.py` / `Ollama` yolu kullanılır.
- **Planlayıcı (`planlayici.py`):** sıralı *tepe* (peak) VRAM analizi. Önce LLM + 10 turluk
  bağlam (8K q8_0'da ~3,35 GB tepe) ayrılır; LLM ya tamamen GPU (`-ngl 99`) ya tamamen CPU
  (`-ngl 0`). Kalan bütçeye bileşenler işlemcide en çok yavaşlatandan başlayarak (kazanç
  sırasıyla) yerleştirilir; eşik **0,15 sn / %30**. Sığmayan CPU/RAM'de kalır.
  Plan her açılışta ve ayar değişiminde `veri\plan.json`'a yazılır; `/api/plan`'dan okunur.
- **STT:** varsayılan `whisper` kalır; 66M seçilirse dosya yoksa Whisper'a düşer. Planlayıcı,
  seçili STT CPU'da ve gecikme ≥ 2 sn ise 66M önerir.
- **EMA:** `tts_ema.py`, ONNX + onnxruntime (torch yok). `sound.onnx` girdileri
  `h, cg, fg, cw, fw, noise`; `text.onnx` `ids`; `decoder.onnx` `z`; hop 1920 @ 48 kHz;
  `CONTEXT=8`, `FIRST_WINDOW=25`, `WINDOW=100`. Normalleştirme `normalizer-tr==0.10.0`,
  yoksa `_basit_normalle`.
- **Harrier (`gomme.py`):** son-token pooling + L2, EOS id `151643` eklenir, sorgu öneki
  `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: `.
  `embeddinggemma` hâlâ Ollama ister.
- **Ollama indirmesi iptal edildi** (~5 GB tasarruf); Ollama yolu sadece eski motor seçilirse.
- **İndirici (`indir.py`):** aynı anda tek süreç; `.part` üzerinden devam eder.
  Not: bir kez aynı komutun iki python süreci (ebeveyn/çocuk) görüldü; indirme bittiyse sorun yok.

## 4. Dosya haritası (bu iş kapsamında yazılan/değişenler)

**Yeni dosyalar**
- `chatbot\indir.py` — kaldığı yerden devam eden indirici + `CATALOG`
- `chatbot\donanim.py` — GPU/RAM/disk ölçümü
- `chatbot\motorlar.py` — model kayıt defteri ve süre tahminleri
- `chatbot\planlayici.py` — VRAM planı + STT önerisi
- `chatbot\llamacpp_yerel.py` — llama-server başlat/durdur
- `chatbot\llm_llamacpp.py` — Ollama uyumlu llama.cpp istemcisi
- `chatbot\stt.py` — `KulakSherpa` (66M) + seçici
- `chatbot\tts_ema.py` — EMA Lightning ONNX
- `chatbot\gomme.py` — harrier ONNX / Ollama yönlendirmesi
- `chatbot\olcum.py` — CPU/GPU gecikme ölçümü → `veri\olcum.json`
- `chatbot\PLAN.md` — uygulama planı (durum güncel)
- `chatbot\veri\donanim.json`, `veri\olcum.json`, `veri\plan.json` — üretilen veriler

**Güncellenenler**
- `chatbot\asistan.py` — LLM/STT/TTS/gomme/plan bağlama, ayar değişince yeniden yükleme, `kapat()`
- `chatbot\ayarlar.py`, `bilgi.py`, `ses.py` (Agiz EMA dalı), `app.py` (`/api/plan`,
  `/api/donanim`, `anlik()` içinde `plan`, `/api/modeller` → `asistan._llm.modeller()`)
- `chatbot\kurulum.py` — `llamacpp_kontrol`, `stt66_kontrol`, `ema_kontrol`,
  `harrier_kontrol`, `plan_kontrol`; paket listesi genişletildi
- `chatbot\static\index.html`, `app.js`, `style.css` (+ plan kartı stilleri)
- `chatbot\requirements.txt` — onnxruntime, sherpa-onnx, normalizer-tr, tokenizers, huggingface-hub
- `chatbot\README.md` — yeni yığına göre baştan güncellendi
- `chatbot\kurulum.bat`, `tasima_paketi.bat` — mesajlar ve `_ema_ref` hariç tutma
- `chatbot\PLAN.md` — durum satırı

**Korunan (eski motor için)**: `chatbot\ollama_yerel.py`, `beyin.py` içindeki `Ollama`.

## 5. Dikkat edilecekler / tuzaklar

- PowerShell ekran çıktısı Türkçe karakterleri bozuk gösterebilir; dosyalar UTF-8, veri doğru.
  Metin içeren komutlarda `$env:PYTHONIOENCODING="utf-8"` kullan.
- `llamacpp_yerel.kur()` `llama-server.exe` varsa erken döner → ilk çağrıyı boş klasörde yap
  ya da iki zip'i bu fonksiyonla aç.
- Aynı anda **tek** `indir.py` süreci çalıştır (artık gerekmiyor, hepsi indi).
- `onnxruntime` CPU-only; EMA ve harrier CPU'da çalışır (tasarım gereği).
- 66M STT kayıt defterinde CPU'ya sabit (`gpu_sn = 0.30`), çünkü yalnızca CPU sherpa-onnx wheel'i var.
- `veri\api_test.log` test sunucusundan kalan log; zararsız.
- İlk açılışta model yükleme birkaç saniye sürer; hata olursa `veri\hata.log`,
  llama.cpp için `veri\llamacpp.log`, kurulum için `veri\kurulum.log`.
- Disk: toplam ~8,2 GB model, ~23 GB boş alan vardı; zip'ler açıldıktan sonra silinebilir.
