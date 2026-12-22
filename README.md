# Yerel Sesli Asistan

Tamamen bu bilgisayarda çalışan, Türkçe sesli sohbet asistanı. **Sohbeti başlat**'a bastığında seni sürekli dinler. Sen konuşup susunca cevabını sesli verir, sonra yeniden dinlemeye geçer. **Durdur**'a basana kadar bu böyle sürer. Bütün soru ve cevaplar sırayla bir kayıt dosyasına yazılır.

Kurulumdan sonra internet kullanmaz ve dışarıya hiçbir veri göndermez. Tek istisna, ayarlardan isteğe bağlı olarak seçilebilen EVREN sesidir (aşağıya bak).

| Parça | Ne kullanılıyor |
|---|---|
| Konuşmanın başlayıp bittiğini anlama | Silero VAD (faster-whisper ile birlikte gelir) |
| Sesi yazıya çevirme | Whisper `large-v3-turbo` (faster-whisper) ya da isteğe bağlı `turkish-stt-66m` (sherpa-onnx) |
| Cevap üretme | llama.cpp üzerinden `Qwen3.5-4B` (Q4_K_M GGUF) |
| Sesli okuma | Piper `tr_TR-fettah-medium` ya da isteğe bağlı EMA Lightning (ONNX); EVREN `voxcpm2` (internet) |
| Bilgi bankası (sık sorulan sorular) | `bilgi\` klasöründeki soru-cevaplar; arama için `embeddinggemma` (Ollama) ya da isteğe bağlı `harrier-oss-v1-0.6b` (yerel ONNX) |
| Donanım planı | Ekran kartı belleğini ölçüp dil modeli + 10 turluk bağlamı ayırır, kalanı bileşenlere paylaştırır |
| Arayüz | FastAPI sunucusu + kendi penceresinde açılan canlı küre |

---

## 1. Kurulum (tek seferlik, internet gerekir)

1. **Python 3.10 ya da üstü (64-bit)** gerekir. `kurulum.bat` önce bilgisayardaki Python'lara bakar (Anaconda dahil). Uygun olan yoksa Python 3.12'yi kendisi kurmayı teklif eder (E'ye basman yeterli). Elle kurmak istersen https://www.python.org/downloads/windows/ adresinden *Windows installer (64-bit)* sürümünü kur ve kurarken *Add python.exe to PATH* kutusunu işaretle. 32-bit ya da 3.9 ve öncesi sürümler olmaz.
2. Bu klasördeki **`kurulum.bat`** dosyasına çift tıkla. Şunları kendisi yapar:
   - `.venv` sanal ortamını oluşturur, paketleri kurar,
   - Whisper modelini indirir (~1,6 GB) → `modeller\whisper\`,
   - Türkçe Piper sesini indirir (~63 MB) → `modeller\piper\`. Ses Hugging Face'teki `rhasspy/piper-voices` deposunun `v1.0.0` sürümünden alınır, çünkü ana daldan kaldırıldı. Olmazsa bir yansıdan dener.
   - llama.cpp'nin Windows CUDA derlemesini (~780 MB) → `llamacpp\` ve `Qwen3.5-4B Q4_K_M` dil modelini (~2,7 GB) → `modeller\llm\`,
   - isteğe bağlı Türkçe STT 66M (~72 MB) → `modeller\stt\66m\`, EMA Lightning sesi (~45 MB) → `modeller\ema\`, `harrier-oss-v1-0.6b` vektör modeli (~353 MB) → `modeller\gomme\harrier\`,
   - bilgi bankası araması için Ollama'daki `embeddinggemma` modelini (~620 MB) indirir (Ollama kuruluysa). İnmezse asistan yine çalışır; istersen harrier modelini seçebilirsin.
   - NVIDIA ekran kartı varsa Whisper'ı onda dener. Gerekirse CUDA kütüphanelerini (~1,2 GB) kurar,
   - ekran kartı belleğini ölçüp donanım planını yazar: dil modeli ve 10 turluk konuşma bağlamı için yer ayırır, kalanı sığan bileşenlere verir,
   - mikrofonu ve hoparlörü kontrol eder.

Ekranda yazan her şey `veri\kurulum.log` dosyasına da kaydedilir. Sonunda "Her şey hazır" yazıyorsa kurulum bitmiştir. Bir şey eksikse ne yapman gerektiğini yazar. Gidermek için `kurulum.bat`'ı tekrar çalıştırman yeterli, inmiş olanları baştan indirmez.

> Ekran kartı şart değil. Modeller hazır eğitilmiş gelir, ama her cevapta çalıştırılmaları gerekir. NVIDIA ekran kartı varsa bunu birkaç kat hızlı yapar, yoksa her şey işlemcide çalışır (cevaplar birkaç saniye daha geç gelir). Program hangisinin olduğunu kendisi anlar.

## 2. Çalıştırma

- **Günlük kullanım:** `baslat.bat`'a çift tıkla. Konsol penceresi açılmaz. llama.cpp sunucusunu (llama-server) kendisi başlatır, pencereyi kapatınca onu da kapatır.
- **Sorun ararken:** `baslat_konsollu.bat` (hatalar konsolda görünür).
- **Sadece kontrol:** `kontrol.bat` (hiçbir şey indirmeden her şeyin yerinde olup olmadığına bakar).

Masaüstüne kısayol için `baslat.bat`'a sağ tıkla, *Gönder* > *Masaüstü (kısayol oluştur)*.

İlk açılışta modeller belleğe yüklenirken sol alttaki noktalar sarı yanar. Hepsi yeşil olunca hazırdır.

### Hız

Konuşman bittikten sonra cevabın başlamasına kadar geçen süre üç parçadan oluşur: konuşmanın bittiğini anlamak için beklenen sessizlik (1 sn), ses tanıma ve dil modelinin ilk cümleyi üretmesi. Ekran kartı yoksa en uzun süren parça ses tanımadır. Kurulum bu yüzden ses tanıma modelini sorar:

| Seçenek | Model | İşlemcide süre (ölçüldü/tahmini) | Not |
|---|---|---|---|
| Hızlı | `small` (~0,5 GB) | 1–2 sn | Türkçede biraz daha sık yanlış duyar |
| Dengeli | `medium` (~1,5 GB) | 3–5 sn | |
| En doğru | `large-v3-turbo` (~1,6 GB) | ~12,5 sn (ölçüldü) | Ekran kartında ~0,4 sn |
| Türkçe 66M | `turkish-stt-66m` (~72 MB) | ~0,3 sn | Çok hızlı, küçük model; Ayarlar > Ses tanıma motoru'ndan seçilir |

Modeli sonradan Ayarlar penceresinden değiştirebilirsin. Seçtiğin model indirilmemişse uygulama eldeki modelle çalışmaya devam eder ve bunu söyler. İndirmek için `kurulum.bat`'ı çalıştırman yeterli.

Dil modeli açılışta ve **Sohbeti başlat**'a basınca önceden hazırlanır, böylece ilk soru beklemez. Uygulama açık olduğu sürece model bellekte kalır, kapatınca bellekten atılır.

### Donanım planı (ekran kartı belleği)

Asistan her açılışta ve ayarlar değiştiğinde kartın boş belleğini ölçer ve şu sırayla yerleştirir:

1. **Dil modeli + 10 turluk konuşma bağlamı** (Qwen3.5-4B Q4_K_M, 8K bağlamda ~3,3 GB). Bu, gecikmeyi en çok belirleyen parçadır; sığmazsa modelin tamamı işlemciye alınır.
2. Kalan belleğe, **işlemcide en çok yavaşlatan bileşenden başlayarak** ses tanıma, seslendirme ve bilgi vektörleri yerleştirilir. Bir bileşeni karta taşımak 0,15 sn'den az kazandırıyorsa işlemcide bırakılır.
3. Sığmayanlar işlemcide/ram'de çalışır; hiçbir şey bozulmaz, yalnızca biraz yavaşlar.

Sonuç Ayarlar > **Donanım ve bellek planı** kartında görünür: hangi bileşen nerede, kaç MB kullanılıyor, ne kadar boş kaldı ve varsa öneriler (ör. ses tanıma işlemcide çok yavaşsa 66M modelini seçmen).

## 3. Kullanım

1. **Sohbeti başlat**'a bas (ya da Boşluk tuşu).
2. Normal konuş. Bitirince kısa bir süre (varsayılan 1 saniye) sus. Asistan bunu konuşmanın bittiği yer sayar.
3. Asistan düşünür, cevabı hem ekrana yazar hem sesli okur, sonra yine seni dinlemeye geçer.
4. İşin bitince **Durdur**'a bas. Bu sohbet kapanır, bir sonraki başlatışta yeni sohbet açılır.

| Küre rengi | Anlamı |
|---|---|
| Soluk turkuaz | Hazır, dinlemiyor |
| Mavi | Dinliyor, konuşmanı bekliyor |
| Pembe-kırmızı | Seni duyuyor (sesine göre dalgalanır) |
| Mor | Anlıyor / düşünüyor |
| Yeşil | Konuşuyor (kendi sesine göre atar) |

- Asistan konuşurken **küreye tıkla** ya da **Esc**'ye bas: susar ve hemen seni dinlemeye döner.
- Asistan konuşurken mikrofonu dinlemez, böylece hoparlörden kendi sesini duyup kendine cevap vermez. Bu yüzden onun sözünü sesle kesemezsin, küreye tıklaman gerekir.
- İstersen alttaki kutuya yazarak da soru sorabilirsin, cevap yine sesli gelir.
- Sağ üstteki balon simgesi bu oturumdaki konuşma dökümünü açar.

### Ad ve hafıza

Asistan şunları kendisi anlayıp kaydeder:

- "Benim adım Merve" → senin adını kaydeder.
- "Senin adın artık Jarvis olsun" → kendi adını değiştirir.
- "Kahveyi sütsüz içerim, aklında tutsun" → kalıcı hafızaya yazar.
- "Yüzde on sekiz KDV ile 2450 kaç eder?" → hesap makinesini kullanır.

Tarih ve saati her zaman bilir. İnternet olmadığı için hava durumu, haber, kur gibi güncel bilgileri bilemez.

## 4. Kayıt dosyası

Her soru-cevap, olduğu anda sırayla şu dosyaya eklenir:

**`kayitlar\sohbet_kaydi.txt`**: Not Defteri ile okunur. Sağ üstteki belge simgesi bu dosyayı açar.

```
============================================================
Sohbet başladı: 30 Kasım 2026 Pazartesi, saat 19:41
============================================================

[1] 19:41:21  SEN: Merhaba, nasılsın?
    19:41:27  ASİSTAN: İyiyim, teşekkür ederim. Sen nasılsın?

[2] 19:41:29  SEN: 23 çarpı 47 kaç eder?
    19:41:35  ASİSTAN: 23 çarpı 47, 1081 eder.

--- Sohbet bitti: 19:45:02 (2 soru-cevap) ---
```

Sıra numarası bütün sohbetler boyunca artar, dosya hiç silinmez, hep sonuna eklenir. Yazıyla sorulanlar `SEN (yazı)`, sözü kesilen cevaplar `[yarıda kesildi]` diye işaretlenir.

Aynı kayıtlar program okusun diye `kayitlar\sohbet_kaydi.jsonl` dosyasına da yazılır (satır başına bir kayıt: `sira`, `oturum`, `soru_zamani`, `cevap_zamani`, `kaynak`, `soru`, `cevap`, `kesildi`, `sure_sn`).

## 5. Ayarlar (sağ üstteki dişli)

| Ayar | Ne işe yarar |
|---|---|
| Asistanın adı / Senin adın | Kalıcı adlar |
| Mikrofon / Hoparlör | Varsayılan dışında bir cihaz seçmek için |
| Konuşman bitti sayılacak sessizlik | Cümle arasında duraklayınca sözün kesiliyorsa artır (ör. 1,5 sn). Daha hızlı cevap istersen azalt. |
| Algılama eşiği | Gürültülü ortamda boşuna tetikleniyorsa artır. Kısık sesle konuşuyorsan azalt. |
| Cevapları sesli oku | Kapalıysa cevap yalnızca yazılı gelir (üstteki hoparlör simgesiyle de değişir) |
| Ses motoru | Piper (hızlı) / EMA Lightning (daha doğal, yerel ONNX) / EVREN voxcpm2 (internet) |
| Konuşma hızı | Seslendirmenin okuma hızı |
| Cevap uzunluğu | Kısa (1-2 cümle) ya da gerektiği kadar |
| Sohbet motoru | llama.cpp (yerel, önerilen) ya da Ollama (eski motor) |
| Dil modeli (Ollama) | Yalnızca Ollama motoru seçiliyse görünür; llama.cpp her zaman `modeller\llm` içindeki GGUF'u kullanır |
| Sohbet bağlamı | 4K / 8K / 16K. 8K, 10 turluk konuşmayı rahat taşır. |
| Bağlam belleği (KV) tipi | q8_0 (az bellek) / fp16 (en doğru, iki kat bellek) |
| Ses tanıma motoru | Whisper / Türkçe STT 66M (çok hızlı) |
| Ses tanıma modeli | Hızlı / Dengeli / En doğru (yukarıdaki Hız bölümüne bak) |
| Ses tanıma nerede çalışsın | Otomatik (plana göre) / ekran kartı / işlemci |
| Bilgi bankası | Sık sorulan soruları kullanmayı açar/kapatır, klasörü açar (bölüm 6) |
| Anlam araması modeli | `embeddinggemma` (Ollama) / `harrier-oss-v1-0.6b` (yerel ONNX, Ollama gerekmez) |
| Donanım ve bellek planı | Hangi bileşen nerede çalışıyor, kaç MB VRAM kullanılıyor, öneriler |
| Hafıza | Asistanın hatırladıkları, × ile silinir |

### EVREN sesi (isteğe bağlı, internet gerekir)

Piper yerine EVREN LLM API'nin `voxcpm2` modeliyle daha doğal bir Türkçe ses kullanılabilir.

1. EVREN platformundaki **API Anahtarları** sayfasından bir anahtar al (`evren_llm_...`).
2. Ayarlar > Cevap > *Ses motoru*: **EVREN voxcpm2**'yi seç.
3. Sesi seç (Deniz, Ece, Emre, Kaan) ve anahtarı yapıştır, **Kaydet**. *Sesi dene* ile dinleyebilirsin.
4. EVREN ilk kullanımda **kullanım şartlarını** onaylamanı isteyebilir. Uygulama bunu bildirir; *Şartları oku*'ya bastığında metni EVREN'den alıp gösterir. Onay yalnızca sen **Okudum, kabul ediyorum**'a basarsan EVREN'e gönderilir. Şartları sonradan Ayarlar'daki *EVREN kullanım şartlarını göster* düğmesiyle de açabilirsin.

Bilmen gerekenler:
- Bu seçenekte **asistanın cevap metinleri** EVREN sunucusuna (`https://evren-llmapi.ssyz.org.tr/v1`) gönderilir. Senin sesin ve soruların gönderilmez.
- İnternet yoksa, anahtar geçersizse ya da sunucu hata verirse uygulama bunu bir kez söyler ve Piper sesiyle devam eder. Bir dakika sonra (anahtar hatasında 10 dakika sonra) EVREN'i yeniden dener. Ayarları değiştirince hemen dener.
- Anahtar yalnızca bu bilgisayarda `veri\ayarlar.json` dosyasında saklanır, arayüze geri gönderilmez. `tasima_paketi.bat` `veri` klasörünü kopyalamadığı için anahtar başka bilgisayara taşınmaz.
- Her cümle ayrı ayrı seslendirilir. İnternet hızına göre ilk sesin gelmesi Piper'dan biraz daha uzun sürebilir.
- Okuma hızı ayarı EVREN'de de geçerlidir.

### EMA Lightning sesi (isteğe bağlı, yerel)

Piper'dan daha doğal bir Türkçe ses, yine bu bilgisayarda üretilir (ONNX, `onnxruntime`).

1. Ayarlar > Cevap > *Ses motoru*: **EMA Lightning**'i seç, **Kaydet**.
2. İlk cümlede model yüklenir (birkaç saniye). Model yüklenemezse asistan bunu söyler ve Piper'a döner.
3. Sayı, tarih, saat ve ölçü birimleri `normalizer-tr` ile okunuşa çevrilir ("2024'te %50" → "iki bin yirmi dörtte yüzde elli").

Dosyalar: `modeller\ema\text.onnx`, `decoder.onnx`, `sound.onnx`, `meta.json`. Yoksa `python indir.py ema` ya da `kurulum.bat`.

## 6. Bilgi bankası (sık sorulan sorular)

Asistan, `bilgi\` klasöründeki soru-cevaplara bakarak cevap verir. İçinde şu an iki dosya var:

- `isletmede_mesleki_egitim_sss.txt`: NEÜ KOSB MYO'nun *İşletmede Mesleki Eğitim — Sıkça Sorulan Sorular* broşürü (31 soru-cevap, not tablosu ve "Önemli" notu ile 33 madde).
- `kosb_myo_web_sitesi.txt`: yüksekokulun web sitesindeki (erbakan.edu.tr/tr/birim/teknik-bilimler-myo ve alt sayfaları) bilgiler, 9 Aralık 2026'da alınıp 57 soru-cevaba dönüştürüldü: kuruluş, bölümler ve programlar, yönetim ve personel, iletişim, yaz stajı, işyeri eğitimi, ders programı, sınavlar, komisyonlar, duyurular, haberler, etkinlikler. Duyuru ve tarih bilgileri zamanla eskir; gerektiğinde dosyayı güncelleyin.

**Model yeniden eğitilmez.** Her soruda şu olur:
1. Soruna en yakın en fazla 3 madde bulunur. Arama iki yoldan yapılır: anlam benzerliği (`embeddinggemma` ya da yerel `harrier-oss-v1-0.6b`) ve kelime eşleşmesi. Böylece "Maaş alacak mıyım?" sorusu "ücret" geçen maddeyle eşleşir; ses tanımanın "iş yer eğitimi" gibi küçük hataları da sorun olmaz.
2. Bulunan maddeler sorunun yanına eklenip dil modeline verilir. Model yalnızca bunlara dayanarak, kendi cümleleriyle cevap verir. Maddelerde olmayan bir şeyi uydurmaz; bilmediğini söyleyip seni bölümdeki İş Yeri Eğitimi Komisyonuna yönlendirir.
3. Selamlaşma, hava durumu gibi konu dışı sohbetlere madde eklenmez, asistan normal sohbet eder.

Konuşma dökümünde her cevabın altında *Bakılan bilgi maddeleri: isletmede_mesleki_egitim_sss 25, 26* gibi bir not çıkar (üzerine gelince maddelerin soruları görünür). Aynı bilgi kayıt dosyasına da yazılır:

```
[2] 14:03:11  SEN: İş yeri eğitiminde sigortam yapılıyor mu?
    14:03:15  ASİSTAN: Evet, iş kazası ve meslek hastalığı sigortanı Meslek Yüksekokulu yaptırıyor.
              (bakılan bilgi maddeleri: isletmede_mesleki_egitim_sss 25)
```

Sol alttaki **Bilgi** noktası durumu gösterir: yeşil *anlam + kelime araması*, sarı *yalnızca kelime araması* (`embeddinggemma` inmemişse; `kurulum.bat` indirir), sönük *kapalı*.

### Soru-cevap eklemek ya da düzeltmek

Ayarlar > Bilgi bankası > **Bilgi klasörünü aç**. Dosyalar Not Defteri ile düzenlenen düz metindir (UTF-8):

```
KAYNAK: Belgenin adı ve tarihi
KONU: Bu dosyanın konusu
YÖNLENDİRME: Cevabı dosyada olmayan sorularda öğrencinin başvuracağı yer

S: Soru cümlesi?
C: Cevap. Birden çok satıra
devam edebilir.

S: Sonraki soru?
C: ...
```

- Maddeler arasına boş satır bırak. `#` ile başlayan satırlar okunmaz.
- Yeni bir konu için klasöre ayrı bir `.txt` dosyası ekleyebilirsin; hepsi birlikte aranır.
- Değişiklikler bir sonraki soruda kendiliğinden okunur. Anlam vektörleri arka planda birkaç saniyede yeniden hesaplanır ve `veri\bilgi_vektorleri.json`'da saklanır.
- Cevap metnini olduğu gibi yaz. Asistan onu kısaltıp kendi cümleleriyle söyler ama anlamını değiştirmez.

### Bilinmesi gerekenler

- Asistan 4B'lik küçük bir model olduğu için uzun ve çok koşullu maddelerde ayrıntı atlayabilir. Önemli kararlarda öğrencinin broşürün kendisine ya da komisyona bakması gerekir.
- Bilgi bankasını kapatmak için Ayarlar > Bilgi bankası'ndaki kutuyu kaldır.
- Günlükte (`veri\hata.log`) her soru için bulunan maddeler ve puanları yazar. Yanlış madde geliyorsa sorunun ve maddenin kelimelerine bakıp maddeyi düzeltmek genellikle yeterlidir.

## 7. Klasör yapısı

```
chatbot\
  kurulum.bat           Tek seferlik kurulum (internet gerekir)
  baslat.bat            Uygulamayı açar (konsolsuz)
  baslat_konsollu.bat   Hata ayıklama için konsollu açar
  kontrol.bat           İndirmeden her şeyi kontrol eder
  tasima_paketi.bat     Başka bilgisayar için gereken her şeyi USB'ye kopyalar
  app.py                Sunucu + pencere
  asistan.py            Sohbet akışı: dinle → yazıya dök → düşün → konuş → kaydet
  ses.py                Mikrofon, konuşma algılama, Whisper, Piper, EMA
  tts_ema.py            EMA Lightning ONNX seslendirici
  stt.py                Türkçe STT 66M (sherpa-onnx) ve Whisper seçici
  beyin.py              Dil modeli istemcisi, sistem mesajı, araçlar
  llm_llamacpp.py       llama-server ile Ollama uyumlu istemci
  llamacpp_yerel.py     llama-server'ı başlatır/durdurur
  gomme.py              harrier ONNX vektörleri ya da Ollama'ya yönlendirme
  donanim.py            Ekran kartı/ram/disk ölçümü
  motorlar.py           Model kataloğu ve süre tahminleri
  planlayici.py         VRAM planı: LLM + 10 tur bağlam, kalanı bileşenlere
  olcum.py              CPU/GPU gecikme ölçümü → veri\olcum.json
  indir.py              Kaldığı yerden devam eden indirici
  kayit.py              Kayıt dosyaları
  ayarlar.py, zaman.py  Ayarlar, hafıza, Türkçe tarih
  bilgi.py              Bilgi bankası araması (kelime + anlam)
  bilgi\                Sık sorulan sorular (.txt), düzenlenebilir
  ollama_yerel.py       (eski motor) Klasördeki Ollama'yı başlatır/durdurur
  kurulum.py            Model indirme ve kontrol
  requirements.txt
  static\               Arayüz (index.html, style.css, app.js), dış bağlantı yok
  modeller\             whisper\, piper\, llm\ (GGUF), stt\66m\, ema\, gomme\harrier\
  llamacpp\             (kurulumda oluşur) llama-server.exe ve DLL'ler
  kayitlar\             (otomatik oluşur) sohbet_kaydi.txt ve .jsonl
  veri\                 (otomatik oluşur) ayarlar.json, hafiza.json, plan.json, olcum.json,
                        donanim.json, hata.log, kurulum.log, llamacpp.log, bilgi_vektorleri.json
```

### Başka bir bilgisayara taşımak (USB)

En kolayı: `tasima_paketi.bat`'ı çalıştır, USB belleğin harfini yaz (ör. `E:\`). Gereken her şeyi kopyalar, kişisel dosyaları ve `.venv`'i atlar. Önce `kurulum.bat`'ın Ollama'yı ve dil modelini klasöre almış olması gerekir.

Elle kopyalamak istersen: klasörün tamamı, **şunlar hariç**:
- `.venv`: Bu bilgisayardaki Python'a bağlıdır, başka bilgisayarda çalışmaz.
- `kayitlar`: Senin konuşmaların.
- `veri`: Senin ayarların ve asistanın hafızası. Kopyalamazsan kurulum, ses tanıma modelini o bilgisayara göre yeniden sorar.

Yeni bilgisayarda klasörü Türkçe karakter içermeyen bir yere koy (ör. `C:\chatbot`) ve `kurulum.bat`'ı bir kez internet açıkken çalıştır. İnternet yalnızca Python paketleri için gerekir. Ses modelleri, Ollama ve dil modeli klasörde olduğu için yeniden inmez. Sonra `baslat.bat`.

Klasörün toplam boyutu yaklaşık 8 GB. `ollama\lib\ollama\cuda_v12` ve `cuda_v13` klasörleri (birlikte ~2,2 GB) yalnızca NVIDIA ekran kartı içindir. Taşıyacağın bilgisayarlarda NVIDIA yoksa bunları kopyalamayabilirsin, Ollama işlemcide çalışır. AMD ekran kartları için Ollama'nın ayrı `ollama-windows-amd64-rocm.zip` paketi gerekir, bu kurulum onu indirmez.

## 8. Tam çevrimdışı olması için

- Arayüzde CDN, yazı tipi indirme ya da dış script yok.
- Whisper, Piper, EMA ve harrier modelleri proje klasöründen yüklenir, `HF_HUB_OFFLINE=1` açıktır.
- Sunucu yalnızca `127.0.0.1`'e bağlanır, ağdaki başka bir cihaz erişemez.
- llama.cpp yalnızca `127.0.0.1:11435`'te çalışır. Bilgisayarda kurulu bir Ollama varsa (11434) ona karışmaz.
- Mikrofon Python tarafında alınır, tarayıcı izni gerekmez.
- Bilgi bankası araması harrier seçiliyse tamamen yereldir; `embeddinggemma` seçiliyse klasördeki Ollama'da yapılır, sorular dışarı gönderilmez.
- Telemetri ve güncelleme kontrolü yok.
- EVREN sesi seçilmedikçe hiçbir şey internete gönderilmez. Seçilirse yalnızca seslendirilecek cevap metinleri gönderilir.

## 9. Bilinen sınırlar

- **4B model:** Qwen3.5-4B'nin Türkçesi iyi ama bilgisi sınırlı, emin olmadığı konuda uydurabilir. Araç komutunu (`ARAC:`) bazen bozabilir.
- **Söz kesme yalnızca tıklamayla:** Asistan konuşurken mikrofon kapalı tutulur (yankı olmasın diye).
- **Düşünürken söylenenler duyulmaz:** Asistan cevap hazırlarken konuşursan o kısım kaybolur. Cevabı bitince yeniden söyle.
- **Yabancı adlar:** Whisper "Jarvis" gibi adları yanlış yazabilir. Adı ayarlardan yazmak en sağlamı.
- İlk soruda modeller belleğe yerleştiği için birkaç saniye beklemek normaldir.
- **llama.cpp kapatma:** Pencere kapatılınca sunucu da kapanır; görev yöneticisinde `llama-server.exe` kalırsa elle kapat.

## 10. Sorun giderme

| Belirti | Çözüm |
|---|---|
| `kurulum.bat` "Uygun Python bulunamadı" diyor | Python 3.12 64-bit kur, *Add to PATH* işaretli olsun |
| Sol altta *Dil modeli* kırmızı | Noktaya tıkla (yeniden dener). Olmazsa `veri\llamacpp.log`'a bak ya da `kurulum.bat`'ı çalıştır. |
| "Dil modeli (GGUF) yok" | `kurulum.bat`'ı internet açıkken çalıştır; `modeller\llm` içine Qwen3.5-4B indirir |
| llama-server başlamıyor, `cudart64_12.dll` hatası | `kurulum.bat`'ı tekrar çalıştır (cudart paketini açar). Ekran kartı yoksa model işlemcide çalışır, yavaş olur. |
| *Ses tanıma* ya da *Ses* kırmızı, "model bulunamadı" | `kurulum.bat`'ı internet açıkken tekrar çalıştır |
| Türkçe ses inmiyor | `veri\kurulum.log`'daki hataya bak. Ekranda yazan iki adresi tarayıcıda açıp indir, dosyalar İndirilenler'de kalsın, `kurulum.bat`'ı tekrar çalıştır. |
| *Mikrofon* kırmızı / "Mikrofon açılamadı" | Windows Ayarlar > Gizlilik ve güvenlik > Mikrofon > *Masaüstü uygulamalarının erişmesine izin ver* açık olsun. Ayarlardan doğru mikrofonu seç. |
| Konuşuyorum ama "Seni duyuyorum" olmuyor | Ayarlardan *Algılama eşiği*ni düşür, mikrofon seviyesini Windows ses ayarlarından yükselt |
| Cümlemin ortasında cevap vermeye başlıyor | *Konuşman bitti sayılacak sessizlik*i 1,5 sn yap |
| Kendi sesine cevap veriyor | Kulaklık kullan ya da hoparlör sesini kıs |
| Ses tanıma çok yavaş | Ayarlar > *Ses tanıma motoru*nu "Türkçe STT 66M" yap (işlemcide bile ~0,3 sn). Whisper'da kalacaksan *Ses tanıma modeli*ni "Hızlı" yap ve `kurulum.bat` ile indir. |
| EMA sesi çalışmıyor, Piper konuşuyor | `modeller\ema` dosyaları eksik olabilir: `python indir.py ema`. Ayrıntı `veri\hata.log`. |
| EVREN sesi gelmiyor, Piper konuşuyor | Ekranda çıkan uyarıya bak: anahtar geçersizse Ayarlar'dan yenisini yapıştır; "ulaşılamadı" diyorsa internet bağlantısını kontrol et. Ayrıntı `veri\hata.log`'da. |
| Seni duymuyor | Sol alttaki *Mikrofon* noktası kırmızıysa mikrofondan ses gelmiyor: kulaklık mikrofonu takılı mı, Ayarlar'da doğru mikrofon seçili mi bak. |
| Pencere açılmıyor | `baslat_konsollu.bat` ile aç, hatayı oku. pywebview çalışmazsa uygulama Edge penceresinde açılır. |
| *Bilgi* noktası sarı | Seçili vektör modeli hazır değil: `embeddinggemma` için `kurulum.bat`, harrier için `python indir.py gomme`. Bu arada kelime aramasıyla çalışır. |
| Donanım planında dil modeli işlemcide görünüyor | Ekran kartı belleği yetmiyor: *Sohbet bağlamı* 8K→4K yap ya da *KV tipi* q8_0 seç. |
| Bilgi bankasındaki bir soruya yanlış ya da genel cevap veriyor | Dökümde *Bakılan bilgi maddeleri* notuna bak. Not yoksa madde bulunamamıştır: soruyu farklı söyle ya da maddenin sorusuna o kelimeleri ekle. |
| Başka bir sorun | Uygulama hataları `veri\hata.log`, kurulum çıktısı `veri\kurulum.log` dosyasında |
