"""Ses tarafı: mikrofon, konuşma algılama (VAD), Whisper (kulak), Piper (ağız)."""
import glob
import io
import json
import logging
import os
import queue
import re
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from ayarlar import PIPER_DIZIN, WHISPER_DIZIN

log = logging.getLogger("asistan.ses")

ORNEK_HIZI = 16000          # Whisper ve Silero 16 kHz ister
CERCEVE = 512               # Silero çerçevesi: 32 ms


class SesHatasi(Exception):
    pass


def yeniden_ornekle(ses: np.ndarray, kaynak: int, hedef: int) -> np.ndarray:
    if kaynak == hedef or len(ses) == 0:
        return ses.astype(np.float32, copy=False)
    oran = kaynak / hedef
    if oran > 1.5:
        # Örtüşmeyi azaltmak için kaba alçak geçiren süzgeç
        k = int(round(oran))
        ses = np.convolve(ses, np.ones(k, dtype=np.float32) / k, mode="same")
    n = int(round(len(ses) * hedef / kaynak))
    x_eski = np.arange(len(ses), dtype=np.float64)
    x_yeni = np.linspace(0, len(ses) - 1, n)
    return np.interp(x_yeni, x_eski, ses).astype(np.float32)


# --------------------------------------------------------------------------- Cihazlar
def cihazlari_listele():
    import sounddevice as sd
    try:
        cihazlar = sd.query_devices()
    except Exception as e:
        raise SesHatasi(f"Ses cihazları okunamadı: {e}") from e
    try:
        v_giris = sd.query_devices(kind="input")
        hostapi = v_giris["hostapi"]
    except Exception:
        v_giris, hostapi = None, None
    try:
        v_cikis = sd.query_devices(kind="output")
    except Exception:
        v_cikis = None
    girisler, cikislar = [], []
    for i, c in enumerate(cihazlar):
        if hostapi is not None and c["hostapi"] != hostapi:
            continue
        ad = c["name"].strip()
        if "Mapper" in ad or "Eşleyicisi" in ad or "Birincil" in ad and "Sürücü" in ad:
            continue
        if c["max_input_channels"] > 0:
            girisler.append({"no": i, "ad": ad})
        if c["max_output_channels"] > 0:
            cikislar.append({"no": i, "ad": ad})
    return {
        "girisler": girisler,
        "cikislar": cikislar,
        "varsayilan_giris": v_giris["name"] if v_giris else None,
        "varsayilan_cikis": v_cikis["name"] if v_cikis else None,
    }


# --------------------------------------------------------------------------- Mikrofon
class Mikrofon:
    """Mikrofonu açık tutar, 16 kHz mono float32 blokları kuyruğa koyar."""

    def __init__(self):
        self.kuyruk = queue.Queue(maxsize=2000)
        self._akis = None
        self._kaynak_hiz = ORNEK_HIZI
        self.ad = ""

    @property
    def acik(self):
        return self._akis is not None

    def ac(self, cihaz=None):
        import sounddevice as sd
        self.kapat()
        son_hata = None
        for hiz in (ORNEK_HIZI, None):
            try:
                if hiz is None:
                    bilgi = sd.query_devices(cihaz, "input") if cihaz is not None \
                        else sd.query_devices(kind="input")
                    hiz = int(bilgi["default_samplerate"])
                self._kaynak_hiz = hiz
                akis = sd.InputStream(
                    samplerate=hiz, channels=1, dtype="float32",
                    blocksize=int(hiz * CERCEVE / ORNEK_HIZI), device=cihaz,
                    callback=self._geri_cagri,
                )
                akis.start()
                self._akis = akis
                self.temizle()
                try:
                    bilgi = sd.query_devices(cihaz, "input") if cihaz is not None \
                        else sd.query_devices(kind="input")
                    self.ad = str(bilgi["name"]).strip()
                except Exception:
                    self.ad = "bilinmeyen cihaz"
                log.info("Mikrofon açıldı: %s (%s Hz, cihaz=%s)", self.ad, hiz,
                         "varsayılan" if cihaz is None else cihaz)
                return
            except Exception as e:
                son_hata = e
                log.warning("Mikrofon %s Hz ile açılamadı: %s", hiz, e)
        raise SesHatasi(
            "Mikrofon açılamadı. Windows Ayarlar > Gizlilik > Mikrofon iznini ve "
            f"mikrofonun takılı olduğunu kontrol et. ({son_hata})")

    def _geri_cagri(self, indata, frames, time_info, status):
        ses = indata[:, 0].copy()
        if self._kaynak_hiz != ORNEK_HIZI:
            ses = yeniden_ornekle(ses, self._kaynak_hiz, ORNEK_HIZI)
        try:
            self.kuyruk.put_nowait(ses)
        except queue.Full:
            try:
                self.kuyruk.get_nowait()
                self.kuyruk.put_nowait(ses)
            except queue.Empty:
                pass

    def oku(self, zaman_asimi=0.1):
        return self.kuyruk.get(timeout=zaman_asimi)

    def temizle(self):
        while True:
            try:
                self.kuyruk.get_nowait()
            except queue.Empty:
                return

    def kapat(self):
        akis, self._akis = self._akis, None
        if akis is not None:
            try:
                akis.stop()
                akis.close()
            except Exception:
                pass
            log.info("Mikrofon kapatıldı")


# --------------------------------------------------------------------------- VAD
class SileroVAD:
    """faster-whisper ile gelen Silero VAD modelini çerçeve çerçeve çalıştırır."""

    def __init__(self):
        import onnxruntime as ort
        from faster_whisper.utils import get_assets_path
        adaylar = sorted(glob.glob(os.path.join(get_assets_path(), "silero*.onnx")))
        if not adaylar:
            raise SesHatasi("Silero VAD modeli bulunamadı")
        secenek = ort.SessionOptions()
        secenek.inter_op_num_threads = 1
        secenek.intra_op_num_threads = 1
        secenek.log_severity_level = 4
        self._oturum = ort.InferenceSession(
            adaylar[-1], providers=["CPUExecutionProvider"], sess_options=secenek)
        adlar = {g.name for g in self._oturum.get_inputs()}
        if {"input", "h", "c"} <= adlar:
            self._tur = "hc"
        elif {"input", "state", "sr"} <= adlar:
            self._tur = "state"
        else:
            raise SesHatasi(f"Tanınmayan Silero modeli: {sorted(adlar)}")
        self.ad = "Silero"
        self.sifirla()

    def sifirla(self):
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._durum = np.zeros((2, 1, 128), dtype=np.float32)
        self._baglam = np.zeros(64, dtype=np.float32)

    def __call__(self, cerceve: np.ndarray) -> float:
        x = np.concatenate([self._baglam, cerceve]).astype(np.float32)[None, :]
        if self._tur == "hc":
            cikti, self._h, self._c = self._oturum.run(
                None, {"input": x, "h": self._h, "c": self._c})
        else:
            cikti, self._durum = self._oturum.run(
                None, {"input": x, "state": self._durum, "sr": np.array(ORNEK_HIZI, dtype=np.int64)})
        self._baglam = cerceve[-64:].astype(np.float32)
        return float(np.asarray(cikti).reshape(-1)[0])


class EnerjiVAD:
    """Silero yüklenemezse kullanılan basit ses yüksekliği tabanlı algılayıcı."""

    def __init__(self):
        self.ad = "Enerji"
        self.sifirla()

    def sifirla(self):
        self._gurultu = 0.004

    def __call__(self, cerceve):
        rms = float(np.sqrt(np.mean(cerceve * cerceve)) + 1e-9)
        if rms < self._gurultu * 2.5:
            self._gurultu = 0.97 * self._gurultu + 0.03 * rms
        self._gurultu = min(max(self._gurultu, 0.0008), 0.05)
        return float(np.clip((rms / self._gurultu - 2.5) / 4.0, 0.0, 1.0))


def vad_olustur():
    try:
        return SileroVAD()
    except Exception as e:
        log.warning("Silero VAD yüklenemedi, enerji tabanlı algılama kullanılacak: %s", e)
        return EnerjiVAD()


class KonusmaAlgilayici:
    """Sürekli gelen sesten konuşmanın başlangıcını ve bitişini bulur.

    besle() şu olayları döndürür:
      ("basladi", None)          konuşma başladı
      ("bitti", np.ndarray)      konuşma bitti, sesin tamamı
      ("iptal", None)            başlayan ses konuşma sayılmayacak kadar kısaydı
    """

    def __init__(self, vad, esik=0.5, sessizlik_sn=1.0, on_tampon_sn=0.5,
                 min_konusma_sn=0.3, max_konusma_sn=28.0):
        self.vad = vad
        self.ayarla(esik, sessizlik_sn)
        self._on_tampon_n = int(on_tampon_sn * ORNEK_HIZI / CERCEVE)
        self._min_konusma_n = max(1, int(min_konusma_sn * ORNEK_HIZI / CERCEVE))
        self._max_n = int(max_konusma_sn * ORNEK_HIZI / CERCEVE)
        self.sifirla()

    def ayarla(self, esik, sessizlik_sn):
        self.esik = float(esik)
        self.alt_esik = max(0.05, self.esik - 0.15)
        self._sessizlik_n = max(3, int(sessizlik_sn * ORNEK_HIZI / CERCEVE))

    def sifirla(self):
        self.vad.sifirla()
        self._artik = np.zeros(0, dtype=np.float32)
        self._onceki = []
        self._kayit = []
        self._konusuyor = False
        self._aday = 0
        self._sessiz = 0
        self._konusma = 0
        self.son_olasilik = 0.0

    @property
    def konusuyor(self):
        return self._konusuyor

    def besle(self, ses: np.ndarray):
        olaylar = []
        veri = np.concatenate([self._artik, ses]) if len(self._artik) else ses
        n = len(veri) // CERCEVE
        self._artik = veri[n * CERCEVE:].copy()
        for i in range(n):
            cerceve = veri[i * CERCEVE:(i + 1) * CERCEVE]
            p = self.vad(cerceve)
            self.son_olasilik = p
            olay = self._isle(cerceve, p)
            if olay:
                olaylar.append(olay)
        return olaylar

    def _isle(self, cerceve, p):
        if not self._konusuyor:
            self._onceki.append(cerceve)
            if len(self._onceki) > self._on_tampon_n:
                self._onceki.pop(0)
            self._aday = self._aday + 1 if p >= self.esik else 0
            if self._aday >= 3:
                self._konusuyor = True
                self._kayit = list(self._onceki)
                self._onceki = []
                self._konusma = self._aday
                self._sessiz = 0
                return ("basladi", None)
            return None

        self._kayit.append(cerceve)
        if p >= self.esik:
            self._konusma += 1
        if p >= self.alt_esik:
            self._sessiz = 0
        else:
            self._sessiz += 1

        bitti = self._sessiz >= self._sessizlik_n
        zorla = len(self._kayit) >= self._max_n
        if not (bitti or zorla):
            return None

        konusma_yeterli = self._konusma >= self._min_konusma_n
        kayit = self._kayit
        if bitti:
            # Sondaki sessizliğin çoğunu at, ~0.3 sn bırak
            birak = int(0.3 * ORNEK_HIZI / CERCEVE)
            kes = max(0, self._sessiz - birak)
            if kes:
                kayit = kayit[:-kes]
        self._konusuyor = False
        self._kayit = []
        self._aday = 0
        self._sessiz = 0
        self._konusma = 0
        self.vad.sifirla()
        if not konusma_yeterli:
            return ("iptal", None)
        return ("bitti", np.concatenate(kayit).astype(np.float32))


# --------------------------------------------------------------------------- Whisper
_DLL_TUTAMACLARI = []


def cuda_dll_yollari():
    """pip ile kurulan NVIDIA kütüphanelerini (cuBLAS, cuDNN) Windows'a tanıt."""
    if os.name != "nt":
        return
    import importlib.util
    for paket in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        try:
            spec = importlib.util.find_spec(paket)
        except (ImportError, ValueError):
            continue
        if not spec or not spec.submodule_search_locations:
            continue
        for kok in spec.submodule_search_locations:
            bin_dizin = os.path.join(kok, "bin")
            if os.path.isdir(bin_dizin) and bin_dizin not in os.environ.get("PATH", ""):
                try:
                    _DLL_TUTAMACLARI.append(os.add_dll_directory(bin_dizin))
                except (OSError, AttributeError):
                    pass
                os.environ["PATH"] = bin_dizin + os.pathsep + os.environ.get("PATH", "")


def whisper_model_yolu(model_adi: str):
    yerel = WHISPER_DIZIN / model_adi
    if (yerel / "model.bin").exists():
        return str(yerel)
    return None


def indirilen_whisper_modelleri():
    from ayarlar import WHISPER_MODELLERI
    return [ad for ad in WHISPER_MODELLERI if whisper_model_yolu(ad)]


def whisper_model_sec(istenen: str):
    """İstenen model indirilmemişse eldeki en doğru modele düşer. (ad, yol) döndürür."""
    yol = whisper_model_yolu(istenen)
    if yol:
        return istenen, yol
    for ad in ("large-v3-turbo", "medium", "small"):
        yol = whisper_model_yolu(ad)
        if yol:
            return ad, yol
    return istenen, None


HALUSINASYONLAR = (
    "altyazı", "altyazi", "alt yazı", "abone ol", "abone olmayı", "izlediğiniz için",
    "izlediginiz icin", "amara.org", "www.", "http", "subtitle", "sesli betimleme",
    "♪", "bir sonraki videoda", "videoyu beğen",
)


def halusinasyon_mu(metin: str) -> bool:
    k = metin.lower()
    if any(h in k for h in HALUSINASYONLAR):
        return True
    harf = sum(ch.isalnum() for ch in k)
    return harf == 0


class Kulak:
    """Whisper ile konuşmayı yazıya döker."""

    def __init__(self):
        self.model = None
        self.cihaz = None
        self.bilgi = ""
        self.model_adi = ""
        self._kilit = threading.Lock()

    def yukle(self, model_adi="large-v3-turbo", tercih="otomatik"):
        cuda_dll_yollari()
        from faster_whisper import WhisperModel
        istenen = model_adi
        model_adi, yol = whisper_model_sec(istenen)
        if yol is None:
            raise SesHatasi(
                f"Whisper modeli ({istenen}) bulunamadı. Bir kez internet açıkken kurulum.bat çalıştır.")
        if model_adi != istenen:
            log.warning("Whisper %s indirilmemiş, %s kullanılıyor", istenen, model_adi)
        denenecek = []
        gpu_sayisi = 0
        if tercih in ("otomatik", "gpu"):
            try:
                import ctranslate2
                gpu_sayisi = ctranslate2.get_cuda_device_count()
            except Exception:
                gpu_sayisi = 0
            if gpu_sayisi > 0:
                denenecek += [("cuda", "int8_float16"), ("cuda", "float16")]
        denenecek.append(("cpu", "int8"))
        son_hata = None
        for cihaz, tip in denenecek:
            try:
                t0 = time.time()
                model = WhisperModel(
                    yol, device=cihaz, compute_type=tip,
                    cpu_threads=max(1, min(8, (os.cpu_count() or 4) - 1)),
                    local_files_only=True,
                )
                # Isınma: CUDA kütüphaneleri ancak ilk çalıştırmada yüklenir, hata burada çıkar.
                parcalar, _ = model.transcribe(
                    np.zeros(ORNEK_HIZI, dtype=np.float32), language="tr", beam_size=1,
                    without_timestamps=True, condition_on_previous_text=False)
                list(parcalar)
                with self._kilit:
                    self.model, self.cihaz = model, cihaz
                    self.model_adi = model_adi
                self.bilgi = "Ekran kartı" if cihaz == "cuda" else "İşlemci"
                log.info("Whisper %s yüklendi: %s/%s (%.1f sn)", model_adi, cihaz, tip, time.time() - t0)
                return self.bilgi
            except Exception as e:
                son_hata = e
                log.warning("Whisper %s/%s ile yüklenemedi: %s", cihaz, tip, e)
        raise SesHatasi(f"Whisper yüklenemedi: {son_hata}")

    def bosalt(self):
        with self._kilit:
            self.model = None
            self.cihaz = None

    def yaziya_dok(self, ses: np.ndarray, ipucu: str = None) -> str:
        with self._kilit:
            model, gpu = self.model, self.cihaz == "cuda"
        if model is None:
            raise SesHatasi("Ses tanıma modeli henüz hazır değil")
        parcalar, _ = model.transcribe(
            ses.astype(np.float32),
            language="tr",
            # İşlemcide açgözlü çözme: ışın aramasına göre belirgin hızlı, kısa cümlelerde fark küçük
            beam_size=5 if gpu else 1,
            best_of=5 if gpu else 1,
            temperature=[0.0, 0.2, 0.4] if gpu else [0.0, 0.4],
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
            hotwords=ipucu or None,
        )
        metinler = []
        for p in parcalar:
            t = p.text.strip()
            if not t or halusinasyon_mu(t):
                continue
            if p.no_speech_prob > 0.75 and p.avg_logprob < -0.8:
                continue
            metinler.append(t)
        return " ".join(metinler).strip()


# --------------------------------------------------------------------------- Piper
# --------------------------------------------------------------------------- EVREN (çevrimiçi TTS)
class EvrenHatasi(Exception):
    def __init__(self, mesaj, kalici=False, sartlar_surumu=None):
        super().__init__(mesaj)
        self.kalici = kalici                  # anahtar hatası gibi, kısa sürede düzelmeyecek hatalar
        self.sartlar_surumu = sartlar_surumu  # kullanım şartlarının onayı bekleniyorsa sürümü


def wav_coz(veri: bytes):
    """WAV baytlarını mono float32 diziye çevirir: (ses, örnekleme hızı).

    Akışla üretilen WAV'larda başlıktaki uzunluk 0 ya da hatalı olabilir; bu durumda
    'data' bölümünün dosya sonuna kadar sürdüğü kabul edilir.
    """
    if len(veri) < 12 or veri[:4] != b"RIFF" or veri[8:12] != b"WAVE":
        raise EvrenHatasi("EVREN beklenmeyen bir ses biçimi döndürdü")
    i, fmt, data = 12, None, None
    while i + 8 <= len(veri):
        kimlik = veri[i:i + 4]
        boy = int.from_bytes(veri[i + 4:i + 8], "little")
        bas = i + 8
        if kimlik == b"fmt ":
            fmt = veri[bas:bas + boy]
        elif kimlik == b"data":
            son = len(veri) if boy in (0, 0xFFFFFFFF) or bas + boy > len(veri) else bas + boy
            data = veri[bas:son]
            break
        i = bas + boy + (boy & 1)
    if fmt is None or data is None or len(fmt) < 16:
        raise EvrenHatasi("EVREN'den gelen WAV dosyası okunamadı")
    kod, kanal, hiz, _, _, bit = struct.unpack("<HHIIHH", fmt[:16])
    if kod == 0xFFFE and len(fmt) >= 26:          # WAVE_FORMAT_EXTENSIBLE: alt biçim
        kod = struct.unpack("<H", fmt[24:26])[0]
    kanal = max(1, kanal)
    ornek = (bit // 8) * kanal
    data = data[:len(data) - len(data) % ornek] if ornek else data
    if kod == 3 and bit == 32:
        ses = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif kod == 3 and bit == 64:
        ses = np.frombuffer(data, dtype="<f8").astype(np.float32)
    elif kod == 1 and bit == 16:
        ses = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif kod == 1 and bit == 32:
        ses = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif kod == 1 and bit == 24:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        tam = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16))
        tam = np.where(tam >= 1 << 23, tam - (1 << 24), tam)
        ses = tam.astype(np.float32) / 8388608.0
    elif kod == 1 and bit == 8:
        ses = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise EvrenHatasi(f"Desteklenmeyen WAV biçimi (kod {kod}, {bit} bit)")
    if kanal > 1:
        ses = ses.reshape(-1, kanal).mean(axis=1)
    return ses.astype(np.float32), int(hiz)


_SSL_BAGLAMI = None


def anahtar_bicimi(anahtar: str) -> str:
    """Anahtarın kendisini değil, yalnızca biçimini anlatır (günlük için)."""
    if not anahtar:
        return "boş"
    ozellik = [f"{len(anahtar)} karakter",
               "evren_llm_ ile başlıyor" if anahtar.startswith("evren_llm_") else "evren_llm_ ile BAŞLAMIYOR"]
    if not anahtar.isascii():
        ozellik.append("ASCII dışı karakter VAR")
    return ", ".join(ozellik)


def guvenli_baglam():
    """Sertifikaları Windows'un kendi doğrulamasıyla (tarayıcılar gibi) denetleyen bağlam.

    Python'un kendi listesi, ara sertifikasını göndermeyen sunucuları ya da kurum ağlarının
    kendi kök sertifikalarını tanımayabilir. Doğrulama hiçbir durumda kapatılmaz.
    """
    global _SSL_BAGLAMI
    if _SSL_BAGLAMI is None:
        try:
            import truststore
            _SSL_BAGLAMI = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            log.info("HTTPS doğrulaması işletim sisteminin sertifika deposuyla yapılıyor (truststore)")
        except Exception as e:
            log.warning("truststore kullanılamadı (%s), Python'un varsayılan doğrulaması kullanılacak", e)
            _SSL_BAGLAMI = ssl.create_default_context()
    return _SSL_BAGLAMI


def evren_sentezle(adres, anahtar, ses_adi, metin, hiz=1.0, zaman_asimi=30):
    """EVREN LLM API'nin OpenAI uyumlu /audio/speech ucuyla seslendirir."""
    govde = {
        "model": "voxcpm2",
        "input": metin[:4096],
        "voice": ses_adi,
        "response_format": "wav",
        "speed": round(min(4.0, max(0.25, float(hiz))), 2),
    }
    istek = urllib.request.Request(
        adres.rstrip("/") + "/audio/speech", data=json.dumps(govde).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {anahtar}",
                 "User-Agent": "yerel-sesli-asistan"})
    try:
        with urllib.request.urlopen(istek, timeout=zaman_asimi, context=guvenli_baglam()) as r:
            veri = r.read()
    except urllib.error.HTTPError as e:
        try:
            ayrinti = e.read()[:400].decode("utf-8", "replace").strip()
            try:                                   # {"error": {"message": ...}} ya da {"detail": ...}
                j = json.loads(ayrinti)
                hata = j.get("error", j.get("detail", j.get("message", ayrinti)))
                if isinstance(hata, dict):
                    hata = hata.get("message") or hata.get("code") or json.dumps(hata, ensure_ascii=False)
                ayrinti = str(hata)
            except ValueError:
                pass
            if anahtar:
                ayrinti = ayrinti.replace(anahtar, "***")
            ayrinti = " ".join(ayrinti.split())[:200]
        except Exception:
            ayrinti = ""
        ek = f" — sunucu: {ayrinti}" if ayrinti else ""
        log.warning("EVREN HTTP %s%s | anahtar biçimi: %s", e.code, ek, anahtar_bicimi(anahtar))
        if e.code == 403 and ("/terms" in ayrinti or "şart" in ayrinti.lower()):
            m = re.search(r'"version"\s*:\s*(\d+)', ayrinti) or re.search(r"\(v(\d+)\)", ayrinti)
            raise EvrenHatasi("EVREN, kullanım şartlarını onaylamanı istiyor", kalici=True,
                              sartlar_surumu=int(m.group(1)) if m else 1)
        if e.code == 401:
            raise EvrenHatasi(f"EVREN API anahtarı reddedildi (401){ek}", kalici=True)
        if e.code == 403:
            raise EvrenHatasi(f"EVREN API anahtarının bu işleme ya da voxcpm2 modeline izni yok (403){ek}",
                              kalici=True)
        if e.code == 429:
            raise EvrenHatasi(f"EVREN istek sınırı aşıldı (429){ek}")
        raise EvrenHatasi(f"EVREN API hatası {e.code}{ek}")
    except (urllib.error.URLError, OSError) as e:
        neden = getattr(e, "reason", e)
        if isinstance(neden, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(neden):
            raise EvrenHatasi(f"EVREN sunucusunun güvenlik sertifikası doğrulanamadı ({neden})")
        raise EvrenHatasi(f"EVREN sunucusuna ulaşılamadı ({neden})")
    return wav_coz(veri)


def _evren_istek(adres, anahtar, yol, govde=None, zaman_asimi=20):
    """EVREN'e basit istek: (durum kodu, gövde baytları)."""
    basliklar = {"Authorization": f"Bearer {anahtar}", "User-Agent": "yerel-sesli-asistan"}
    veri = None
    if govde is not None:
        veri = json.dumps(govde).encode("utf-8")
        basliklar["Content-Type"] = "application/json"
    istek = urllib.request.Request(adres.rstrip("/") + yol, data=veri, headers=basliklar,
                                   method="POST" if govde is not None else "GET")
    try:
        with urllib.request.urlopen(istek, timeout=zaman_asimi, context=guvenli_baglam()) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, OSError) as e:
        raise EvrenHatasi(f"EVREN sunucusuna ulaşılamadı ({getattr(e, 'reason', e)})")


def _kisalt(bayt, anahtar=""):
    metin = bayt.decode("utf-8", "replace") if isinstance(bayt, bytes) else str(bayt)
    if anahtar:
        metin = metin.replace(anahtar, "***")
    return " ".join(metin.split())[:300]


def evren_sartlari_getir(adres, anahtar):
    """Kullanım şartlarının metnini getirir: {"metin": ..., "surum": ... ya da None}."""
    kod, govde = _evren_istek(adres, anahtar, "/terms/text")
    if kod != 200:
        raise EvrenHatasi(f"Şart metni alınamadı ({kod}): {_kisalt(govde, anahtar)}")
    metin = govde.decode("utf-8", "replace")
    surum = None
    try:
        j = json.loads(metin)
        if isinstance(j, dict):
            surum = j.get("version", j.get("surum"))
            metin = next((j[k] for k in ("text", "terms", "content", "metin", "body") if isinstance(j.get(k), str)),
                         json.dumps(j, ensure_ascii=False, indent=2))
        elif isinstance(j, str):
            metin = j
    except ValueError:
        pass
    return {"metin": metin, "surum": surum}


def evren_sartlari_kabul_et(adres, anahtar, surum):
    """Kullanıcının verdiği onayı EVREN'e iletir. Yalnızca kullanıcı düğmeye bastığında çağrılır."""
    kod, govde = _evren_istek(adres, anahtar, "/terms/accept", {"version": int(surum)})
    if kod not in (200, 201, 204):
        raise EvrenHatasi(f"Onay kaydedilemedi ({kod}): {_kisalt(govde, anahtar)}")
    return _kisalt(govde, anahtar)


def piper_ses_dosyasi(ses_adi: str):
    aday = PIPER_DIZIN / f"{ses_adi}.onnx"
    if aday.exists() and (PIPER_DIZIN / f"{ses_adi}.onnx.json").exists():
        return aday
    for yol in sorted(PIPER_DIZIN.glob("tr_TR-*.onnx")):
        if yol.with_suffix(".onnx.json").exists():
            return yol
    return None


class Agiz:
    """Piper ile cümleleri seslendirir ve sırayla çalar.

    İki iş parçacığı vardır: biri sentezler, diğeri çalar; böylece bir cümle
    çalınırken bir sonraki hazırlanır.
    """

    BLOK = 1024

    def __init__(self, olay_bildir):
        self._olay = olay_bildir
        self.ses = None
        self.hiz = 22050
        self.motor = "piper"            # piper | ema | evren
        self.evren = {"adres": "", "anahtar": "", "ses": "deniz"}
        self._evren_ara = 0.0           # bir hatadan sonra bu ana kadar Piper kullan
        self._ema = None                # EMA Lightning (ONNX) — tembel yüklenir
        self._ema_hata = 0.0            # bir hatadan sonra bu ana kadar Piper kullan
        self._ema_kilit = threading.Lock()
        self.hoparlor = None
        self.length_scale = 1.0
        self.etkin = True
        self._nesil = 0
        self._kilit = threading.Lock()
        self._metin_k = queue.Queue()
        self._ses_k = queue.Queue()
        self._bitti = threading.Event()
        self._bitti.set()
        self._son_seviye = 0.0
        threading.Thread(target=self._sentezci, daemon=True, name="piper-sentez").start()
        threading.Thread(target=self._calici, daemon=True, name="piper-calici").start()

    # ---- yükleme
    def yukle(self, ses_adi):
        yol = piper_ses_dosyasi(ses_adi)
        if yol is None:
            raise SesHatasi(
                "Piper Türkçe ses dosyası bulunamadı (modeller\\piper). Bir kez internet açıkken kurulum.bat çalıştır.")
        from piper import PiperVoice
        ses = PiperVoice.load(str(yol), config_path=str(yol) + ".json")
        self.hiz = int(ses.config.sample_rate)
        self.ses = ses
        log.info("Piper sesi yüklendi: %s (%s Hz)", yol.name, self.hiz)
        return yol.stem

    # ---- dış arayüz
    def yeni_tur(self):
        with self._kilit:
            self._nesil += 1
            self._bitti.clear()
            return self._nesil

    def evren_kullanilabilir(self):
        return self.motor == "evren" and bool(self.evren.get("anahtar"))

    def yukle_ema(self):
        """EMA Lightning ONNX modelini yükler (ilk kullanımda kendiliğinden de çağrılır)."""
        if self._ema is not None and self._ema.hazir:
            return self._ema.bilgi
        with self._ema_kilit:
            if self._ema is not None and self._ema.hazir:
                return self._ema.bilgi
            from tts_ema import EmaSes
            motor = EmaSes()
            bilgi = motor.yukle()
            self._ema = motor
            return bilgi

    def hazir_mi(self):
        if self.motor == "ema":
            if self._ema is not None and self._ema.hazir:
                return True
            from tts_ema import var_mi
            return var_mi()
        return self.ses is not None or self.evren_kullanilabilir()

    def evren_ayarla(self, motor, adres, anahtar, ses_adi):
        degisti = (motor, adres, anahtar, ses_adi) != (self.motor, self.evren["adres"],
                                                         self.evren["anahtar"], self.evren["ses"])
        self.motor = motor
        self.evren = {"adres": adres, "anahtar": anahtar, "ses": ses_adi}
        if degisti:
            self._evren_ara = 0.0       # ayar değişince hemen yeniden dene

    def soyle(self, metin: str):
        if not self.etkin or not self.hazir_mi() or not metin.strip():
            return
        self._metin_k.put((self._nesil, metin))

    def tur_sonu(self):
        """Bu turda söylenecek başka cümle kalmadığını bildirir."""
        self._metin_k.put((self._nesil, None))

    @property
    def konusuyor(self):
        return not self._bitti.is_set()

    def bekle(self, zaman_asimi=None) -> bool:
        return self._bitti.wait(zaman_asimi)

    def sustur(self):
        with self._kilit:
            self._nesil += 1
            for k in (self._metin_k, self._ses_k):
                while True:
                    try:
                        k.get_nowait()
                    except queue.Empty:
                        break
            self._bitti.set()

    def test_cal(self, metin="Merhaba, sesim böyle duyuluyor."):
        self.yeni_tur()
        eski = self.etkin
        self.etkin = True
        self.soyle(metin)
        self.etkin = eski
        self.tur_sonu()

    # ---- iç işler
    def _sentezle(self, metin):
        """Cümleyi seslendirir: (ses, örnekleme hızı). EMA/EVREN seçiliyse önce onları dener."""
        if self.motor == "ema" and time.monotonic() >= self._ema_hata:
            try:
                t0 = time.monotonic()
                if self._ema is None or not self._ema.hazir:
                    self.yukle_ema()
                ses, hiz = self._ema.sentezle(metin, hiz=1.0 / max(0.25, self.length_scale))
                if ses is not None and len(ses):
                    log.info("EMA seslendirdi: %d karakter, %.1f sn ses, %.2f sn sürdü",
                             len(metin), len(ses) / max(hiz, 1), time.monotonic() - t0)
                    return np.concatenate([ses, np.zeros(int(hiz * 0.12), dtype=np.float32)]), hiz
                return None, None
            except Exception as e:
                self._ema_hata = time.monotonic() + 60
                log.exception("EMA seslendiremedi")
                yedek = "Piper sesiyle devam ediyorum." if self.ses is not None else "Piper sesi de yok."
                self._olay("hata", mesaj=f"EMA sesi çalışmadı ({e}). {yedek}")
        if self.evren_kullanilabilir() and time.monotonic() >= self._evren_ara:
            try:
                t0 = time.monotonic()
                ses, hiz = evren_sentezle(self.evren["adres"], self.evren["anahtar"], self.evren["ses"],
                                          metin, hiz=1.0 / max(0.25, self.length_scale))
                log.info("EVREN seslendirdi: %d karakter, %.1f sn ses, %.2f sn sürdü",
                         len(metin), len(ses) / max(hiz, 1), time.monotonic() - t0)
                if len(ses):
                    return np.concatenate([ses, np.zeros(int(hiz * 0.12), dtype=np.float32)]), hiz
            except EvrenHatasi as e:
                bekle = 600 if e.kalici else 60
                self._evren_ara = time.monotonic() + bekle
                log.warning("EVREN kullanılamadı (%s); %d sn Piper kullanılacak", e, bekle)
                yedek = "Bu arada Piper sesiyle devam ediyorum." if self.ses is not None \
                    else "Piper sesi de yüklü olmadığı için cevaplar sessiz kalacak."
                if e.sartlar_surumu is not None:
                    self._olay("evren_sartlar", surum=e.sartlar_surumu, mesaj=f"{e}. {yedek}")
                else:
                    self._olay("hata", mesaj=f"{e}. {yedek}")
        if self.ses is None:
            return None, None
        return self._piper_sentezle(metin), self.hiz

    def _piper_sentezle(self, metin):
        try:
            from piper import SynthesisConfig
        except ImportError:
            SynthesisConfig = None
        if SynthesisConfig is not None:
            ayar = SynthesisConfig(length_scale=self.length_scale)
            parcalar = [p.audio_float_array.astype(np.float32) for p in self.ses.synthesize(metin, ayar)]
        else:  # piper-tts 1.2 ve öncesi
            ham = b"".join(self.ses.synthesize_stream_raw(metin, length_scale=self.length_scale))
            parcalar = [np.frombuffer(ham, dtype=np.int16).astype(np.float32) / 32768.0]
        if not parcalar:
            return None
        bosluk = np.zeros(int(self.hiz * 0.12), dtype=np.float32)
        return np.concatenate(parcalar + [bosluk])

    def _sentezci(self):
        while True:
            nesil, metin = self._metin_k.get()
            if nesil != self._nesil:
                continue
            if metin is None:
                self._ses_k.put((nesil, None, None))
                continue
            try:
                ses, hiz = self._sentezle(metin)
            except Exception as e:
                log.exception("Seslendirme hatası")
                self._olay("hata", mesaj=f"Seslendirme hatası: {e}")
                continue
            if ses is not None and nesil == self._nesil:
                self._ses_k.put((nesil, ses, hiz))

    def _akis_ac(self, istenen_hiz):
        import sounddevice as sd
        son_hata = None
        for hiz in (istenen_hiz, None):
            try:
                if hiz is None:
                    bilgi = sd.query_devices(self.hoparlor, "output") if self.hoparlor is not None \
                        else sd.query_devices(kind="output")
                    hiz = int(bilgi["default_samplerate"])
                akis = sd.OutputStream(samplerate=hiz, channels=1, dtype="float32",
                                       device=self.hoparlor, latency="high")
                akis.start()
                return akis, hiz
            except Exception as e:
                son_hata = e
        raise SesHatasi(f"Hoparlör açılamadı: {son_hata}")

    def _seviye(self, deger):
        if abs(deger - self._son_seviye) > 0.02 or deger == 0:
            self._son_seviye = deger
            self._olay("seviye", kaynak="tts", deger=round(deger, 3))

    def _calici(self):
        akis, akis_hiz, akis_nesil = None, None, None

        def kapat(durdur_bekle):
            nonlocal akis
            if akis is None:
                return
            try:
                if durdur_bekle:
                    akis.stop()
                else:
                    akis.abort()
                akis.close()
            except Exception:
                pass
            akis = None

        while True:
            try:
                nesil, ses, ses_hiz = self._ses_k.get(timeout=0.3)
            except queue.Empty:
                if akis is not None and akis_nesil != self._nesil:
                    kapat(False)
                continue
            if nesil != self._nesil:
                continue
            if ses is None:                       # tur bitti
                kapat(True)
                self._seviye(0.0)
                with self._kilit:
                    if nesil == self._nesil:
                        self._bitti.set()
                continue
            try:
                if akis is None or akis_nesil != nesil:
                    kapat(False)
                    akis, akis_hiz = self._akis_ac(ses_hiz)
                    akis_nesil = nesil
                veri = ses if akis_hiz == ses_hiz else yeniden_ornekle(ses, ses_hiz, akis_hiz)
                blok = max(256, int(akis_hiz * 0.046))
                for i in range(0, len(veri), blok):
                    if nesil != self._nesil:
                        kapat(False)
                        self._seviye(0.0)
                        break
                    parca = veri[i:i + blok]
                    akis.write(parca.reshape(-1, 1))
                    rms = float(np.sqrt(np.mean(parca * parca)))
                    self._seviye(min(1.0, rms * 4.5))
            except Exception as e:
                log.exception("Ses çalma hatası")
                kapat(False)
                self._olay("hata", mesaj=str(e))
                with self._kilit:
                    if nesil == self._nesil:
                        self._sustur_ic()

    def _sustur_ic(self):
        self._nesil += 1
        while True:
            try:
                self._ses_k.get_nowait()
            except queue.Empty:
                break
        self._bitti.set()
