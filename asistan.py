"""Sohbet akışını yöneten çekirdek: dinle -> yazıya dök -> düşün -> konuş -> kaydet."""
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime

import numpy as np

from ayarlar import Ayarlar, Hafiza
from beyin import (ARAC_SONRASI, AkisAyiklayici, CumleBolucu, Ollama, OllamaHatasi,
                   ad_kaydedilebilir, ekran_metni, hesapla, konusma_metni, satir_ici_arac,
                   sistem_mesaji)
import llamacpp_yerel
import ollama_yerel
import planlayici
import stt
from bilgi import BILGI_DIZIN, BilgiBankasi
from gomme import Gomme
from kayit import Kayit
from llm_llamacpp import LlamaCpp
from zaman import tarih_saat_metni
from ses import Agiz, KonusmaAlgilayici, Mikrofon, SesHatasi, vad_olustur

log = logging.getLogger("asistan")

DURUM_METNI = {
    "hazir": "Hazır",
    "dinliyor": "Dinliyorum",
    "duyuyor": "Seni duyuyorum",
    "anliyor": "Anlıyorum",
    "dusunuyor": "Düşünüyorum",
    "konusuyor": "Konuşuyorum",
}


class Asistan:
    def __init__(self, ayarlar: Ayarlar, hafiza: Hafiza, yayinla):
        self.ayarlar = ayarlar
        self.hafiza = hafiza
        self._yayinla = yayinla
        self.kayit = Kayit()
        self.plan = None
        self._llm_surec = None            # llama-server'ı biz başlattıysak süreci
        self._ollama_surec = None         # klasördeki Ollama'yı biz başlattıysak süreci
        self.ollama = Ollama(self._ollama_adres)      # embeddinggemma ve eski motor için
        self._llm = self._llm_olustur()               # sohbet motoru (llama.cpp | Ollama)
        self.kulak = stt.olustur(ayarlar["stt_motor"])
        self.agiz = Agiz(self._olay)
        self.agiz.hoparlor = ayarlar["hoparlor"]
        self._ses_motorunu_ayarla()
        self.mikrofon = Mikrofon()
        self.algilayici = None
        self.gom = Gomme(self.ollama)                 # harrier (yerel) | embeddinggemma (Ollama)

        self.durum = "hazir"
        self.dinleme = False
        self.bilesenler = {
            "whisper": {"durum": "bekliyor", "bilgi": ""},
            "piper": {"durum": "bekliyor", "bilgi": ""},
            "ollama": {"durum": "bekliyor", "bilgi": ""},
            "mikrofon": {"durum": "bekliyor", "bilgi": ""},
            "bilgi": {"durum": "bekliyor", "bilgi": ""},
        }
        self.dokum = []
        self.gecmis = []

        self._yazi_k = queue.Queue()
        self._iptal = threading.Event()
        self._oturum_kapat = threading.Event()
        self._kapat = threading.Event()
        self._yoksay_bitis = 0.0
        self._tur_no = 0
        self._son_zamanli = None
        self._son_mik_bildirim = 0.0
        self._mik_izleme_sifirla()
        self._yukleniyor = set()
        self._yukleme_kilit = threading.Lock()
        # Ağır kütüphaneler (faster-whisper, piper, onnxruntime) aynı anda iki iş
        # parçacığında içe aktarılırsa Python kilitlenebilir; modeller sırayla yüklenir.
        self._model_kilidi = threading.Lock()

        # Bilgi bankası (RAG): dosyalar hemen okunur ki sistem talimatı baştan doğru olsun;
        # anlam vektörleri Ollama hazır olunca hesaplanır.
        self.bilgi = BilgiBankasi(self.gom.gom, lambda: self.ayarlar["bilgi_modeli"])
        self._son_bilgi = []
        self._onceki_soru = None
        try:
            self.bilgi.yenile()
        except Exception:
            log.exception("Bilgi dosyaları okunamadı")

        threading.Thread(target=self._isci, daemon=True, name="asistan-isci").start()

    # ------------------------------------------------------------------ olaylar
    def _olay(self, tip, **veri):
        try:
            self._yayinla({"tip": tip, **veri})
        except Exception:
            log.exception("Olay yayınlanamadı")

    def _durum(self, durum):
        if durum != self.durum:
            self.durum = durum
        self._olay("durum", durum=durum, metin=DURUM_METNI.get(durum, durum), dinleme=self.dinleme)

    def _bilesen(self, ad, durum, bilgi=""):
        self.bilesenler[ad] = {"durum": durum, "bilgi": bilgi}
        self._olay("bilesenler", bilesenler=self.bilesenler)

    # ------------------------------------------------------------------ motor seçimi
    def _llm_olustur(self):
        if self.ayarlar["llm_motor"] == "llamacpp":
            return LlamaCpp(lambda: self._llm_adres(),
                            lambda: self.ayarlar["llm_baglam"],
                            lambda: self.ayarlar["llm_kv_tipi"])
        return Ollama(self._ollama_adres)

    def _llm_model(self):
        if self.ayarlar["llm_motor"] == "llamacpp":
            yol = llamacpp_yerel.model_yolu(self.ayarlar["llm_secili"])
            return yol.stem if yol is not None else "yerel-model"
        return self.ayarlar["llm_model"]

    def _llm_durdur(self):
        """Çalışan dil modeli sunucusunu durdurur (llama.cpp ya da Ollama)."""
        if self._llm_surec is not None:
            llamacpp_yerel.durdur(self._llm_surec)
            self._llm_surec = None
        if self._ollama_surec is not None:
            ollama_yerel.durdur(self._ollama_surec)
            self._ollama_surec = None

    def _plani_hesapla(self):
        try:
            self.plan = planlayici.planla(self.ayarlar)
            planlayici.yazdir(self.plan)
            self._olay("plan", plan=self.plan)
        except Exception:
            log.exception("Donanım planı hesaplanamadı")
            self.plan = planlayici.oku()

    def _stt_cihaz(self):
        """Ses tanımanın çalışacağı yer: kullanıcı seçimi varsa o, yoksa planın kararı."""
        tercih = self.ayarlar["whisper_cihaz"]
        if tercih in ("cpu", "gpu"):
            return tercih
        kayit = ((self.plan or {}).get("bilesenler") or {}).get("stt") or {}
        return kayit.get("cihaz") if kayit.get("cihaz") in ("gpu", "cpu") else "otomatik"

    def anlik(self):
        return {
            "tip": "anlik",
            "durum": self.durum,
            "durum_metni": DURUM_METNI.get(self.durum, self.durum),
            "dinleme": self.dinleme,
            "bilesenler": self.bilesenler,
            "ayarlar": self.ayarlar.arayuz_icin(),
            "hafiza": self.hafiza.liste(),
            "dokum": self.dokum[-200:],
            "plan": self.plan,
        }

    # ------------------------------------------------------------------ yükleme
    def _arka_plan(self, ad, is_):
        with self._yukleme_kilit:
            if ad in self._yukleniyor:
                return
            self._yukleniyor.add(ad)

        def calistir():
            try:
                is_()
            except Exception:
                log.exception("%s yüklenirken hata", ad)
            finally:
                with self._yukleme_kilit:
                    self._yukleniyor.discard(ad)

        threading.Thread(target=calistir, daemon=True, name=f"yukle-{ad}").start()

    def hazirla(self):
        def sirayla():
            self._plani_hesapla()
            self._vad_yukle()
            self._piper_yukle()
            self._whisper_yukle()
            if self.ayarlar["tts_motoru"] == "ema":
                self._arka_plan("ema", self._ema_yukle)
        self._arka_plan("modeller", sirayla)
        self._arka_plan("llm", self._llm_ve_bilgi)

    def _llm_ve_bilgi(self):
        self._llm_hazirla()
        self._bilgi_hazirla()

    # eski ad: dışarıdan çağrılabiliyor
    _ollama_ve_bilgi = _llm_ve_bilgi

    def _ema_yukle(self):
        try:
            bilgi = self.agiz.yukle_ema()
            log.info("EMA Lightning hazır: %s", bilgi)
        except Exception:
            log.exception("EMA yüklenemedi")
        self._ses_bileseni()

    def yenile(self):
        """Hatalı bileşenleri yeniden dener."""
        if self.bilesenler["whisper"]["durum"] == "hata":
            self._arka_plan("whisper", lambda: self._whisper_yukle(zorla=True))
        if self.bilesenler["piper"]["durum"] == "hata":
            if self.ayarlar["tts_motoru"] == "ema":
                self._arka_plan("ema", self._ema_yukle)
            else:
                self._arka_plan("piper", self._piper_yukle)
        if self.bilesenler["ollama"]["durum"] != "yukleniyor":
            self._arka_plan("llm", self._llm_ve_bilgi)
        elif self.bilesenler["bilgi"]["durum"] != "yukleniyor":
            self._arka_plan("bilgi", self._bilgi_hazirla)

    def _vad_yukle(self):
        with self._model_kilidi:
            if self.algilayici is not None:
                return
            vad = vad_olustur()
            self.algilayici = KonusmaAlgilayici(
                vad, esik=self.ayarlar["vad_esik"], sessizlik_sn=self.ayarlar["sessizlik_sn"])
        log.info("Konuşma algılayıcı hazır (%s)", vad.ad)

    def _piper_yukle(self):
        self._bilesen("piper", "yukleniyor", "Ses yükleniyor")
        try:
            with self._model_kilidi:
                self._piper_adi = self.agiz.yukle(self.ayarlar["piper_ses"])
            self._piper_hatasi = None
        except Exception as e:
            log.exception("Piper yüklenemedi")
            self._piper_hatasi = str(e)
        self._ses_bileseni()

    def _ses_motorunu_ayarla(self):
        a = self.ayarlar.hepsi()
        self.agiz.evren_ayarla(a["tts_motoru"], a["evren_adres"], a["evren_anahtar"], a["evren_ses"])

    def _ses_bileseni(self):
        """Sol alttaki 'Ses' göstergesi: hangi ses motoru kullanılıyor."""
        piper = getattr(self, "_piper_adi", None)
        hata = getattr(self, "_piper_hatasi", None)
        yedek = f" · yedek Piper {piper}" if piper else " · Piper yedeği yok"
        if self.agiz.evren_kullanilabilir():
            self._bilesen("piper", "hazir",
                          f"EVREN voxcpm2 · {self.ayarlar['evren_ses']} (internet){yedek}")
        elif self.ayarlar["tts_motoru"] == "evren":
            self._bilesen("piper", "hata" if not piper else "hazir",
                          "EVREN seçili ama API anahtarı yok" + (f", Piper {piper} kullanılıyor" if piper else ""))
        elif self.ayarlar["tts_motoru"] == "ema":
            ema = getattr(self.agiz, "_ema", None)
            if ema is not None and ema.hazir:
                self._bilesen("piper", "hazir", f"EMA Lightning · {ema.bilgi}{yedek}")
            elif getattr(self.agiz, "_ema_hata", 0) > 0:
                self._bilesen("piper", "uyari", "EMA çalışmadı, Piper kullanılıyor" + yedek)
            else:
                self._bilesen("piper", "yukleniyor", "EMA Lightning yükleniyor" + yedek)
        elif piper:
            self._bilesen("piper", "hazir", piper)
        elif hata:
            self._bilesen("piper", "hata", hata)

    def _whisper_yukle(self, zorla=False):
        with self._model_kilidi:
            if self.kulak.model is not None and not zorla:
                return
            self._whisper_yukle_ic()

    def _whisper_yukle_ic(self):
        self._bilesen("whisper", "yukleniyor", "Model yükleniyor")
        try:
            self.kulak.bosalt()
            if self.ayarlar["stt_motor"] == "turkish-stt-66m":
                try:
                    bilgi = self.kulak.yukle("turkish-stt-66m", "otomatik")
                    self._bilesen("whisper", "hazir", f"Türkçe STT 66M · {bilgi}")
                    return
                except Exception as e:
                    log.warning("66M STT yüklenemedi (%s); Whisper'a düşülüyor", e)
                    self._olay("bilgi", mesaj=("Türkçe STT 66M yüklenemedi, Whisper kullanılıyor. "
                                               "İndirmek için `python indir.py stt` çalıştır."))
                    self.kulak = stt.olustur("whisper")
            istenen = self.ayarlar["whisper_model"]
            bilgi = self.kulak.yukle(istenen, self._stt_cihaz())
            self._bilesen("whisper", "hazir", f"{self.kulak.model_adi} · {bilgi}")
            if self.kulak.model_adi != istenen:
                self._olay("bilgi", mesaj=(
                    f"Seçtiğin '{istenen}' ses tanıma modeli henüz indirilmemiş, şimdilik "
                    f"'{self.kulak.model_adi}' kullanılıyor. İndirmek için kurulum.bat'ı çalıştır."))
        except Exception as e:
            log.exception("Ses tanıma yüklenemedi")
            self._bilesen("whisper", "hata", str(e))

    def _kulak_degistir(self):
        """STT motoru değiştiğinde yeni motoru kurup modeli yeniden yükler."""
        def is_():
            with self._model_kilidi:
                try:
                    self.kulak.bosalt()
                except Exception:
                    pass
                self.kulak = stt.olustur(self.ayarlar["stt_motor"])
                self._whisper_yukle_ic()
        self._arka_plan("whisper-motor", is_)

    @staticmethod
    def _tasinabilir():
        return ollama_yerel.var_mi()

    def _ollama_adres(self):
        """Klasörde Ollama varsa onun kendi portu, yoksa bilgisayardaki Ollama."""
        return ollama_yerel.ADRES if self._tasinabilir() else self.ayarlar["ollama_adres"]

    def _llm_adres(self):
        if self.ayarlar["llm_motor"] == "llamacpp":
            return llamacpp_yerel.ADRES
        return self._ollama_adres()

    def _llm_konum(self):
        """Dil modelinin nerede çalıştığını kısa bir metinle söyler."""
        if self.ayarlar["llm_motor"] == "llamacpp":
            karar = ((self.plan or {}).get("llm") or {}).get("cihaz")
            if karar == "gpu":
                return "ekran kartı"
            if karar == "hibrit":
                ngl = ((self.plan or {}).get("llm") or {}).get("ngl", 0)
                return f"hibrit (GPU {ngl} katman + CPU)"
            return "işlemci"
        return "klasördeki Ollama" if self._tasinabilir() else "bilgisayardaki Ollama"

    def _llm_baslat(self):
        if self.ayarlar["llm_motor"] == "llamacpp":
            if llamacpp_yerel.calisiyor_mu():
                return True
            ngl = int(((self.plan or {}).get("llm") or {}).get("ngl", 0))
            try:
                self._llm_surec = llamacpp_yerel.baslat(
                    model=llamacpp_yerel.model_yolu(self.ayarlar["llm_secili"]),
                    ctx=self.ayarlar["llm_baglam"],
                    kv_tipi=self.ayarlar["llm_kv_tipi"], ngl=ngl)
                log.info("llama.cpp başlatıldı (port %s, ngl %s)", llamacpp_yerel.PORT, ngl)
                return True
            except Exception as e:
                log.exception("llama.cpp başlatılamadı")
                self._olay("hata", mesaj=f"llama.cpp başlatılamadı: {e}")
                return False
        # ---- Ollama (eski motor)
        if self._tasinabilir():
            try:
                self._ollama_surec = ollama_yerel.baslat()
                log.info("Klasördeki Ollama başlatıldı (port %s)", ollama_yerel.PORT)
                return True
            except OSError:
                log.exception("Klasördeki Ollama başlatılamadı")
                return False
        exe = shutil.which("ollama")
        if not exe and os.name == "nt":
            aday = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
            if os.path.exists(aday):
                exe = aday
        if not exe:
            return False
        try:
            bayrak = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, creationflags=bayrak)
            log.info("Ollama başlatıldı: %s", exe)
            return True
        except OSError:
            log.exception("Ollama başlatılamadı")
            return False

    def _llm_hazirla(self):
        motor = self.ayarlar["llm_motor"]
        ad = "llama.cpp" if motor == "llamacpp" else "Ollama"
        if motor == "llamacpp":
            if not llamacpp_yerel.var_mi():
                self._bilesen("ollama", "hata",
                              "llama.cpp kurulu değil. kurulum.bat'ı internet açıkken çalıştır.")
                return
            if llamacpp_yerel.model_yolu() is None:
                self._bilesen("ollama", "hata",
                              "Dil modeli (GGUF) yok. `python indir.py llm` ya da kurulum.bat.")
                return
        self._bilesen("ollama", "yukleniyor", f"{ad} bağlanıyor")
        liste = None
        baslatildi = False
        for deneme in range(180):
            try:
                liste = self._llm.modeller()
                break
            except OllamaHatasi:
                if not baslatildi:
                    baslatildi = self._llm_baslat()
                    if not baslatildi:
                        break
                if self._kapat.is_set():
                    return
                time.sleep(1)
        if liste is None:
            ayrinti = "veri\\llamacpp.log" if motor == "llamacpp" else "veri\\ollama.log"
            self._bilesen("ollama", "hata", f"{ad} başlamadı (ayrıntı: {ayrinti})")
            return
        model = self._llm_model()
        if not self._llm.model_var_mi(model, liste):
            self._bilesen("ollama", "hata",
                          f"'{model}' modeli yok. kurulum.bat'ı internet açıkken çalıştır.")
            return
        self._bilesen("ollama", "yukleniyor", f"{model} belleğe alınıyor")
        try:
            t0 = time.monotonic()
            self._llm_isit()
            log.info("Dil modeli hazır: %s (%.1f sn, %s, %s)",
                     model, time.monotonic() - t0, ad, self._llm_konum())
            self._bilesen("ollama", "hazir", f"{model} · {ad} · {self._llm_konum()}")
        except Exception as e:
            log.exception("Model ısıtılamadı")
            self._bilesen("ollama", "hata", f"{model} yüklenemedi: {e}")

    # ------------------------------------------------------------------ bilgi bankası
    def _bilgi_hazirla(self, zorla=False):
        """Bilgi dosyalarını okur, anlam vektörlerini hazırlar ve durumu arayüze bildirir."""
        ayar = self.ayarlar.hepsi()
        if not ayar["bilgi_kullan"]:
            self._bilesen("bilgi", "kapali", "Ayarlardan kapatıldı")
            return
        try:
            self.bilgi.yenile(zorla=zorla)
        except Exception as e:
            log.exception("Bilgi dosyaları okunamadı")
            self._bilesen("bilgi", "hata", f"Bilgi dosyaları okunamadı: {e}")
            return
        if self.bilgi.bos_mu():
            self._bilesen("bilgi", "kapali", "bilgi klasöründe soru-cevap dosyası yok")
            return
        n = len(self.bilgi.maddeler)
        model = ayar["bilgi_modeli"]
        if not self.gom.kullanilabilir(model):
            if model.split(":")[0] == "harrier-oss-v1-0.6b":
                neden = "harrier dosyaları eksik (`python indir.py gomme`)"
            elif model.split(":")[0] == "bilge-embedding-1b":
                neden = "Bilge-embedding-1B dosyası eksik (`python indir.py bilge_gomme`)"
            else:
                neden = f"'{model}' modeli yok (kurulum.bat internet açıkken indirir)"
            self.bilgi.anlam_kapat(neden)
            self._bilesen("bilgi", "uyari", f"{n} madde · yalnızca kelime araması ({neden})")
            return
        self._bilesen("bilgi", "yukleniyor", f"{n} madde · anlam araması hazırlanıyor")
        if self.bilgi.vektorleri_hazirla():
            self._bilesen("bilgi", "hazir", f"{n} madde · anlam + kelime araması")
        else:
            self._bilesen("bilgi", "uyari",
                          f"{n} madde · yalnızca kelime araması ({self.bilgi.anlam_hatasi or 'anlam araması yok'})")

    def bilgi_durumu(self):
        d = self.bilgi.durum()
        d.update({"kullan": bool(self.ayarlar["bilgi_kullan"]), "klasor": str(BILGI_DIZIN),
                  "bilesen": self.bilesenler["bilgi"]})
        return d

    def bilgi_yeniden_oku(self):
        self._arka_plan("bilgi", lambda: self._bilgi_hazirla(zorla=True))

    _SORU_KALIBI = re.compile(
        r"\?|\b(m[ıiuü](y[ıiuü]m|s[ıiuü]n|d[ıiuü]r|y[ıiuü]z|s[ıiuü]n[ıiuü]z)?|ne|neden|niye|nasıl|kaç|"
        r"hangi\w*|nere\w*|kim\w*|peki|ya)\b", re.IGNORECASE)

    BILGI_KARAKTER_SINIRI = 1100

    def _bilgi_ara(self, metin, ayar):
        """Soruyla ilgili bilgi maddelerini bulur. Kısa bir devam sorusunda ("peki raporlu olursam?")
        bir şey çıkmazsa önceki soruyla birlikte arar."""
        if not ayar["bilgi_kullan"] or self.bilgi.bos_mu():
            return []
        try:
            if self.bilgi.yenile():          # dosya değiştiyse yeniden okundu; vektörleri arkada hazırla
                self._arka_plan("bilgi", self._bilgi_hazirla)
            t0 = time.monotonic()
            bulunan = self.bilgi.ara(metin)
            devam = False
            if (not bulunan and self._onceki_soru and len(metin.split()) <= 6
                    and self._SORU_KALIBI.search(metin)):
                bulunan = self.bilgi.ara(f"{self._onceki_soru} {metin}", odak=metin)
                devam = bool(bulunan)
            ms = (time.monotonic() - t0) * 1000
        except Exception:
            log.exception("Bilgi bankasında arama yapılamadı")
            return []
        # İşlemcide her token zaman alır: en ilgili madde her zaman eklenir, sonrakiler ancak toplam
        # metin BILGI_KARAKTER_SINIRI'nı aşmıyorsa eklenir (uzun web sitesi maddeleri cevabı yavaşlatıyordu).
        secilen, toplam = [], 0
        for kayit in bulunan:
            m = kayit[0]
            uzunluk = len(m.soru) + len(m.cevap)
            if secilen and toplam + uzunluk > self.BILGI_KARAKTER_SINIRI:
                continue
            secilen.append(kayit)
            toplam += uzunluk
        bulunan = secilen
        if bulunan:
            log.info("Bilgi bankası%s (%.0f ms): %s", " (önceki soruyla)" if devam else "", ms, "; ".join(
                f"{m.no}. {m.soru[:50]} [kelime {bm:.1f}" + (f", anlam {cos:.2f}]" if cos is not None else "]")
                for m, _, bm, cos in bulunan))
        else:
            log.info("Bilgi bankası: ilgili madde yok (%.0f ms)", ms)
        return [m for m, *_ in bulunan]

    @staticmethod
    def _bilgi_blogu(maddeler):
        # Kaynak adı sistem mesajında zaten var; burada tekrarlanmaz (işlemcide her token zaman alır)
        satirlar = ["[Bilgi bankasından ilgili maddeler]"]
        for i, m in enumerate(maddeler, 1):
            satirlar.append(f"({i}) S: {m.soru}\nC: {m.cevap}")
        return "\n".join(satirlar)

    @staticmethod
    def _llm_secenekleri(ayar):
        return {
            "temperature": 0.7,
            "top_p": 0.9,
            "num_ctx": 4096,
            "num_predict": 220 if ayar["cevap_uzunlugu"] == "kisa" else 600,
        }

    def _sistem(self, ayar):
        """Sistem mesajı. Isıtmada ve cevapta birebir aynı olmalı ki Ollama önbelleği kullanılsın."""
        ozet = self.bilgi.sistem_ozeti() if ayar["bilgi_kullan"] else ""
        return {"role": "system", "content": sistem_mesaji(ayar, self.hafiza.liste(), ozet)}

    def _llm_isit(self):
        """Modeli belleğe alır ve sistem mesajını önceden okutur; ilk cevap hızlı gelsin."""
        ayar = self.ayarlar.hepsi()
        mesajlar = [self._sistem(ayar)]
        mesajlar += self.gecmis[-2 * ayar["gecmis_tur"]:]
        mesajlar.append({"role": "user", "content": f"[Şu an: {tarih_saat_metni()}]\nMerhaba"})
        self._llm.isit(self._llm_model(), mesajlar, self._llm_secenekleri(ayar))

    # ------------------------------------------------------------------ dış komutlar
    def baslat(self):
        if self.dinleme:
            return True
        try:
            self.mikrofon.ac(self.ayarlar["mikrofon"])
        except Exception as e:
            self._bilesen("mikrofon", "hata", str(e))
            self._olay("hata", mesaj=str(e))
            return False
        self._bilesen("mikrofon", "hazir", self.mikrofon.ad)
        self._mik_izleme_sifirla()
        if self.algilayici is not None:
            self.algilayici.sifirla()
        self._yoksay_bitis = time.monotonic() + 0.3
        self.dinleme = True
        self._durum("dinliyor")
        if self.kulak.model is None and self.bilesenler["whisper"]["durum"] != "yukleniyor":
            self._arka_plan("whisper", self._whisper_yukle)
        if self.bilesenler["ollama"]["durum"] == "hazir":
            # Uzun süre boşta kaldıysa model bellekten atılmış olabilir; ilk soru beklemesin
            self._arka_plan("ollama-isit", self._llm_isit_sessiz)
        return True

    def _llm_isit_sessiz(self):
        try:
            self._llm_isit()
        except Exception as e:
            log.warning("Dil modeli ısıtılamadı: %s", e)
        if self.ayarlar["bilgi_kullan"]:
            try:
                self.bilgi.isit()
            except Exception as e:
                log.warning("Bilgi bankası modeli ısıtılamadı: %s", e)

    def durdur(self):
        self.dinleme = False
        self.mikrofon.kapat()
        self._bilesen("mikrofon", "bekliyor", "Kapalı")
        self._iptal.set()
        self.agiz.sustur()
        self._oturum_kapat.set()
        self._durum("hazir")

    def sustur(self):
        """Asistanın o anki cevabını keser, dinlemeye devam eder."""
        self._iptal.set()
        self.agiz.sustur()

    def yazi_gonder(self, metin):
        metin = (metin or "").strip()
        if metin:
            self._yazi_k.put(metin[:2000])

    def ses_test(self):
        self.agiz._evren_ara = 0.0          # bir önceki hatadan sonra beklemeden yeniden dene
        self.agiz._ema_hata = 0.0
        self.agiz.length_scale = 1.0 / max(0.5, float(self.ayarlar["konusma_hizi"]))
        if self.ayarlar["tts_motoru"] == "ema" and not self.agiz.hazir_mi():
            self._arka_plan("ema", self._ema_yukle)
        self.agiz.test_cal(f"Merhaba, ben {self.ayarlar['asistan_adi']}. Sesim böyle duyuluyor.")

    def ayarlari_guncelle(self, yeni: dict):
        degisen = self.ayarlar.guncelle(yeni)
        if not degisen:
            return degisen
        if "mikrofon" in degisen and self.dinleme:
            try:
                self.mikrofon.ac(self.ayarlar["mikrofon"])
            except Exception as e:
                self._olay("hata", mesaj=str(e))
        if "hoparlor" in degisen:
            self.agiz.hoparlor = self.ayarlar["hoparlor"]
        if self.algilayici is not None and ({"vad_esik", "sessizlik_sn"} & set(degisen)):
            self.algilayici.ayarla(self.ayarlar["vad_esik"], self.ayarlar["sessizlik_sn"])
        if {"whisper_cihaz", "whisper_model"} & set(degisen):
            self._arka_plan("whisper-yeniden", lambda: self._whisper_yukle(zorla=True))
        if "stt_motor" in degisen:
            self._kulak_degistir()
        if "piper_ses" in degisen:
            self._arka_plan("piper", self._piper_yukle)
        if {"tts_motoru", "evren_adres", "evren_anahtar", "evren_ses"} & set(degisen):
            self._ses_motorunu_ayarla()
            if "tts_motoru" in degisen and self.ayarlar["tts_motoru"] == "ema":
                self._arka_plan("ema", self._ema_yukle)
            self._ses_bileseni()
        llm_degisti = {"llm_motor", "llm_secili", "llm_baglam", "llm_kv_tipi", "llm_model", "ollama_adres"} & set(degisen)
        if llm_degisti:
            # Sunucu ayarları (model, ctx, kv, katman sayısı) ancak yeniden başlatınca uygulanır
            self._llm_durdur()
            self._llm = self._llm_olustur()
            self._plani_hesapla()
            self._arka_plan("llm", self._llm_ve_bilgi)
        elif {"bilgi_kullan", "bilgi_modeli"} & set(degisen):
            self._arka_plan("bilgi", self._bilgi_hazirla)
            self._arka_plan("llm-isit", self._llm_isit_sessiz)
        self._olay("ayarlar", ayarlar=self.ayarlar.arayuz_icin())
        return degisen

    def hafiza_sil(self, sira):
        ok = self.hafiza.sil(sira)
        self._olay("hafiza", liste=self.hafiza.liste())
        return ok

    def kapat(self):
        self.dinleme = False
        self._iptal.set()
        self.agiz.sustur()
        self.mikrofon.kapat()
        self.kayit.oturum_bitir()
        self._kapat.set()
        try:
            self._llm.bosalt(self._llm_model())     # RAM boşalsın
        except Exception:
            pass
        try:
            self.gom.bosalt()
        except Exception:
            pass
        self._llm_durdur()                          # başlattığımız sunucuyu kapat

    # ------------------------------------------------------------------ ana döngü
    def _isci(self):
        while not self._kapat.is_set():
            try:
                if self._oturum_kapat.is_set():
                    self._oturum_kapat.clear()
                    self.kayit.oturum_bitir()
                    self.gecmis = []
                    self._onceki_soru = None

                try:
                    metin = self._yazi_k.get_nowait()
                except queue.Empty:
                    metin = None
                if metin:
                    self._tur(metin=metin, kaynak="yazi")
                    self._dinlemeye_don()
                    continue

                if not self.dinleme or self.algilayici is None:
                    time.sleep(0.05)
                    continue
                try:
                    blok = self.mikrofon.oku(0.05)
                except queue.Empty:
                    continue
                if self.agiz.konusuyor:
                    # Asistan konuşurken kendi sesini duymasın
                    self._yoksay_bitis = time.monotonic() + 0.35
                    continue
                if time.monotonic() < self._yoksay_bitis:
                    continue
                db = self._mik_seviye(blok)
                olaylar = self.algilayici.besle(blok)
                self._mik_izle(db)
                for olay, veri in olaylar:
                    if olay == "basladi":
                        self._durum("duyuyor")
                    elif olay == "iptal":
                        self._durum("dinliyor")
                    elif olay == "bitti":
                        self._mik_seviye(None)
                        self._tur(ses=veri, kaynak="ses")
                        self._dinlemeye_don()
                        break
            except Exception as e:
                log.exception("Ana döngü hatası")
                self._olay("hata", mesaj=f"Beklenmeyen hata: {e}")
                time.sleep(0.5)

    def _dinlemeye_don(self):
        self.mikrofon.temizle()
        if self.algilayici is not None:
            self.algilayici.sifirla()
        # Hoparlörden çıkan sesin yankısını duymamak için kısa bir süre mikrofonu yok say
        self._yoksay_bitis = time.monotonic() + 0.35
        self._durum("dinliyor" if self.dinleme else "hazir")

    def _mik_seviye(self, blok):
        """Arayüze mikrofon seviyesini bildirir, bloğun seviyesini dB olarak döndürür."""
        if blok is None:
            self._olay("seviye", kaynak="mik", deger=0)
            return None
        rms = float(np.sqrt(np.mean(blok * blok)) + 1e-9)
        db = 20 * np.log10(rms)
        simdi = time.monotonic()
        if simdi - self._son_mik_bildirim >= 0.06:
            self._son_mik_bildirim = simdi
            self._olay("seviye", kaynak="mik", deger=round(float(np.clip((db + 55) / 40, 0, 1)), 3))
        return db

    # Bu seviyenin altı "hiç ses yok" sayılır: takılı olmayan jak, kapalı izin ya da sessize alınmış mikrofon.
    SESSIZ_DB = -80.0

    def _mik_izleme_sifirla(self):
        simdi = time.monotonic()
        self._mik_bas = simdi
        self._mik_son_gunluk = simdi
        self._mik_genel_max_db = -200.0
        self._mik_pencere_max_db = -200.0
        self._mik_pencere_max_p = 0.0
        self._mik_uyarildi = False

    def _mik_izle(self, db):
        """Mikrofondan gerçekten ses geliyor mu? Gelmiyorsa kullanıcıyı uyarır; düzenli günlük tutar."""
        if db is None:
            return
        simdi = time.monotonic()
        p = self.algilayici.son_olasilik if self.algilayici is not None else 0.0
        self._mik_genel_max_db = max(self._mik_genel_max_db, db)
        self._mik_pencere_max_db = max(self._mik_pencere_max_db, db)
        self._mik_pencere_max_p = max(self._mik_pencere_max_p, p)

        if not self._mik_uyarildi and simdi - self._mik_bas > 4.0 \
                and self._mik_genel_max_db < self.SESSIZ_DB:
            self._mik_uyarildi = True
            mesaj = (f"Mikrofondan hiç ses gelmiyor ({self.mikrofon.ad}). Kulaklık mikrofonuysa takılı mı? "
                     "Ayarlar > Mikrofon'dan başka bir cihaz seç ya da Windows'ta mikrofon iznini kontrol et.")
            log.warning("Mikrofon sessiz: %s, en yüksek seviye %.0f dB", self.mikrofon.ad, self._mik_genel_max_db)
            self._bilesen("mikrofon", "hata", f"{self.mikrofon.ad}: ses gelmiyor")
            self._olay("hata", mesaj=mesaj)
        elif self._mik_uyarildi and db >= self.SESSIZ_DB:
            self._mik_uyarildi = False
            self._bilesen("mikrofon", "hazir", self.mikrofon.ad)

        if simdi - self._mik_son_gunluk >= 10.0:
            log.info("Mikrofon son 10 sn: en yüksek seviye %.0f dB, en yüksek konuşma olasılığı %.2f (eşik %.2f)",
                     self._mik_pencere_max_db, self._mik_pencere_max_p,
                     self.algilayici.esik if self.algilayici is not None else -1)
            self._mik_son_gunluk = simdi
            self._mik_pencere_max_db = -200.0
            self._mik_pencere_max_p = 0.0

    # ------------------------------------------------------------------ bir tur
    def _whisper_bekle(self):
        if self.kulak.model is not None:
            return True
        if self.bilesenler["whisper"]["durum"] == "hata":
            self._olay("hata", mesaj="Ses tanıma kullanılamıyor: " + self.bilesenler["whisper"]["bilgi"])
            return False
        self._arka_plan("whisper", self._whisper_yukle)
        self._olay("bilgi", mesaj="Ses tanıma modeli yükleniyor, birkaç saniye...")
        bas = time.monotonic()
        while self.kulak.model is None and time.monotonic() - bas < 300:
            if self._iptal.is_set() or self.bilesenler["whisper"]["durum"] == "hata":
                return False
            time.sleep(0.1)
        return self.kulak.model is not None

    def _tur(self, ses=None, metin=None, kaynak="ses"):
        if kaynak == "ses" and not self.dinleme:
            return          # bu arada Durdur'a basıldı
        self._iptal.clear()
        self._son_zamanli = None
        self._son_bilgi = []
        soru_zamani = datetime.now()
        bas = time.monotonic()
        if ses is not None:
            self._durum("anliyor")
            if not self._whisper_bekle():
                return
            try:
                ad = self.ayarlar["asistan_adi"]
                metin = self.kulak.yaziya_dok(ses, ipucu=ad if ad != "Asistan" else None)
            except Exception as e:
                log.exception("Ses tanıma hatası")
                self._olay("hata", mesaj=f"Ses tanıma hatası: {e}")
                return
            log.info("Duyulan (%.1f sn ses, %.1f sn): %s", len(ses) / 16000, time.monotonic() - bas, metin)
            if not metin:
                self._olay("duyulmadi")
                return
            if self._iptal.is_set():
                return

        self._tur_no += 1
        tid = self._tur_no
        oturum = self.kayit.oturum_baslat()
        self._olay("kullanici", id=tid, metin=metin, kaynak=kaynak, oturum=oturum,
                   zaman=soru_zamani.strftime("%H:%M:%S"))
        try:
            cevap, kesildi, hata = self._cevapla(tid, metin)
        except Exception as e:
            log.exception("Cevap üretilirken hata")
            self.agiz.sustur()
            cevap, kesildi, hata = "", False, f"Beklenmeyen hata: {e}"
            self._olay("hata", mesaj=hata)
        cevap_zamani = datetime.now()

        kayit_cevap = cevap if cevap else (f"(hata: {hata})" if hata else "")
        try:
            self.kayit.yaz(metin, kayit_cevap, kaynak, self.ayarlar["asistan_adi"],
                           soru_zamani, cevap_zamani, kesildi=kesildi,
                           sure_sn=time.monotonic() - bas, bilgi=self._son_bilgi)
        except OSError as e:
            log.exception("Kayıt yazılamadı")
            self._olay("hata", mesaj=f"Kayıt dosyasına yazılamadı: {e}")

        if cevap:
            self.gecmis += [{"role": "user", "content": self._son_zamanli or metin},
                            {"role": "assistant", "content": cevap}]
            self.gecmis = self.gecmis[-2 * self.ayarlar["gecmis_tur"]:]
            self._onceki_soru = metin
        self.dokum.append({
            "id": tid, "oturum": oturum, "soru": metin, "cevap": cevap, "hata": hata,
            "kesildi": kesildi, "kaynak": kaynak, "bilgi": self._son_bilgi,
            "zaman": soru_zamani.strftime("%H:%M:%S"),
        })
        self.dokum = self.dokum[-200:]
        self._olay("cevap_bitti", id=tid, metin=cevap, kesildi=kesildi, hata=hata, bilgi=self._son_bilgi,
                   zaman=cevap_zamani.strftime("%H:%M:%S"))

    def _zamanli(self, metin):
        """Kullanıcı mesajının başına o anki tarih ve saati ekler.

        Saat sistem mesajında olsaydı her dakika değişir, Ollama'nın önbelleği bozulur ve
        uzun sistem mesajı işlemcide her seferinde baştan okunurdu (~10 sn).
        """
        self._son_zamanli = f"[Şu an: {tarih_saat_metni()}]\n{metin}"
        return self._son_zamanli

    def _cevapla(self, tid, metin):
        ayar = self.ayarlar.hepsi()
        maddeler = self._bilgi_ara(metin, ayar)
        self._son_bilgi = [{"no": m.no, "dosya": m.dosya, "soru": m.soru} for m in maddeler]
        zamanli = self._zamanli(metin)        # geçmişe bilgi maddeleri olmadan bu yazılır
        if maddeler:
            saat = zamanli.split("\n", 1)[0]
            icerik = f"{saat}\n{self._bilgi_blogu(maddeler)}\n[Kullanıcının mesajı]\n{metin}"
        else:
            icerik = zamanli
        mesajlar = [self._sistem(ayar)]
        mesajlar += self.gecmis[-2 * ayar["gecmis_tur"]:]
        mesajlar.append({"role": "user", "content": icerik})
        secenekler = self._llm_secenekleri(ayar)
        self.agiz.etkin = bool(ayar["sesli_cevap"])
        self.agiz.length_scale = 1.0 / max(0.5, float(ayar["konusma_hizi"]))
        self.agiz.yeni_tur()
        self._durum("dusunuyor")

        sonuc = self._akis_isle(tid, self._llm_model(), mesajlar, secenekler)
        konusulan, araclar, hata = sonuc["metin"], sonuc["araclar"], sonuc["hata"]

        if araclar and not konusulan and not hata and not self._iptal.is_set():
            # Model yalnızca araç çağırdı: aracı çalıştır, sonucu modele verip cevabı al
            sonuclar = [self._arac_calistir(a, p) for a, p in araclar]
            cagri = "\n".join(f"ARAC: {a} {p}" for a, p in araclar)
            mesajlar2 = mesajlar + [
                {"role": "assistant", "content": cagri},
                {"role": "user", "content": ARAC_SONRASI.format(sonuc="; ".join(sonuclar))},
            ]
            self._durum("dusunuyor")
            sonuc2 = self._akis_isle(tid, self._llm_model(), mesajlar2, secenekler)
            konusulan, hata = sonuc2["metin"], sonuc2["hata"]
            for a, p in sonuc2["araclar"]:
                if a != "hesapla":
                    self._arac_calistir(a, p)
            if not konusulan and not hata and not self._iptal.is_set():
                konusulan = ("Sonuç: " + sonuclar[0].split("=", 1)[-1].strip().split(" (")[0]) \
                    if araclar[0][0] == "hesapla" else "Tamam, kaydettim."
                self._olay("cevap_parca", id=tid, metin=konusulan)
                self._cumle_gonder(konusulan)
        elif araclar:
            for a, p in araclar:
                self._arac_calistir(a, p)

        self.agiz.tur_sonu()
        while not self.agiz.bekle(0.1):
            if self._iptal.is_set():
                break
        kesildi = self._iptal.is_set()
        return konusulan, kesildi, hata

    def _cumle_gonder(self, cumle):
        if self.agiz.etkin and self.agiz.hazir_mi():
            if self.durum != "konusuyor":
                self._durum("konusuyor")
            self.agiz.soyle(konusma_metni(cumle))

    def _akis_isle(self, tid, model, mesajlar, secenekler):
        ayiklayici = AkisAyiklayici()
        bolucu = CumleBolucu()
        soylenen = []
        araclar = []
        neden = "stop"
        hata = None

        def cumle_isle(cumle):
            temiz, arac = satir_ici_arac(cumle)
            if arac:
                araclar.append(arac)
            temiz = " ".join(ekran_metni(temiz).split())
            if temiz:
                soylenen.append(temiz)
                self._cumle_gonder(temiz)

        def ilerlet(parca):
            if not parca:
                return
            self._olay("cevap_parca", id=tid, metin=ekran_metni(parca))
            for cumle in bolucu.ekle(parca):
                cumle_isle(cumle)

        try:
            for tip, veri in self._llm.akis(model, mesajlar, secenekler, self._iptal):
                if tip == "parca":
                    ilerlet(ayiklayici.besle(veri))
                elif tip == "son":
                    neden = veri
            ilerlet(ayiklayici.bitir())
            if self.bilesenler["ollama"]["durum"] != "hazir":
                self._bilesen("ollama", "hazir", model)
        except OllamaHatasi as e:
            hata = str(e)
            self._olay("hata", mesaj=hata)
            self._bilesen("ollama", "hata", hata)

        kalan = bolucu.kalan()
        if kalan and neden != "length" and not self._iptal.is_set():
            cumle_isle(kalan)
        araclar += ayiklayici.araclar
        return {"metin": " ".join(soylenen).strip(), "araclar": araclar, "hata": hata, "neden": neden}

    def _arac_calistir(self, ad, parametre):
        log.info("Araç: %s %s", ad, parametre)
        if ad == "hesapla":
            return hesapla(parametre)
        if ad in ("kullanici_adi", "asistan_adi"):
            isim = ad_kaydedilebilir(parametre)
            if not isim:
                return "geçerli bir ad bulunamadı"
            self.ayarlar.guncelle({ad: isim})
            self._olay("ayarlar", ayarlar=self.ayarlar.arayuz_icin())
            if ad == "kullanici_adi":
                return f"kullanıcının adı {isim} olarak kaydedildi"
            return f"senin yeni adın artık {isim}"
        if ad == "hatirla":
            if self.hafiza.ekle(parametre, datetime.now().isoformat(timespec="seconds")):
                self._olay("hafiza", liste=self.hafiza.liste())
                return f"'{parametre}' bilgisi kalıcı hafızaya kaydedildi"
            return "kaydedilecek bilgi boş"
        return "bilinmeyen araç"
