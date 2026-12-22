"""Bilgi bankası (RAG): bilgi klasöründeki soru-cevaplardan soruyla en ilgili olanları bulur.

Dosya biçimi (bilgi\\*.txt):
    KAYNAK: belgenin adı ve tarihi          (isteğe bağlı)
    KONU: bu dosyanın konusu                (isteğe bağlı)
    YÖNLENDİRME: cevabı dosyada olmayan sorularda kullanıcının yönlendirileceği yer (isteğe bağlı)

    S: Soru cümlesi
    C: Cevap metni (birden çok satıra devam edebilir)

    S: ...
Maddeler arasında boş satır bırakılır; "#" ile başlayan satırlar okunmaz.

Arama iki yoldan yapılır ve puanlar birleştirilir:
  - Kelime araması (BM25): Türkçe ekleri kabaca atmak için kelimelerin ilk 5 harfi kullanılır.
  - Anlam araması: Ollama'daki bir embedding modeli (varsayılan: embeddinggemma). Model yoksa
    yalnızca kelime araması kullanılır.
Konuyla ilgisiz sorulara (selamlaşma, hava durumu...) madde eklenmez; eşikler aşağıda.
"""
import hashlib
import json
import logging
import math
import re
import threading
import time
from pathlib import Path

import numpy as np

from ayarlar import KOK, VERI

log = logging.getLogger("asistan.bilgi")

BILGI_DIZIN = KOK / "bilgi"
ONBELLEK = VERI / "bilgi_vektorleri.json"

# Bir madde soruya ancak şu koşullardan biri sağlanırsa eklenir; böylece "nasılsın" gibi
# sohbetlere okul bilgisi karışmaz. Değerler günlükteki puanlara bakılarak ayarlanabilir.
KELIME_ESIGI = 2.5        # ham BM25 puanı: en az bir ayırt edici kelimenin eşleşmesi
EN_FAZLA = 3

# Anlam benzerliğinin eşiği modele göre değiştiği için sabit yazılmaz; vektörler hazırlanırken
# ölçülür: konuyla ilgisiz şu cümlelerin maddelere en yüksek benzerliği "gürültü tavanı" sayılır,
# eşik bunun biraz üstüne konur. Kelime eşleşmesi olan maddeler için eşik ALT_PAY kadar gevşer.
KONU_DISI_ORNEKLER = [
    "Merhaba, nasılsın?", "Bugün hava nasıl?", "Saat kaç?", "Bana bir fıkra anlat.",
    "Teşekkür ederim.", "Adın ne?", "Bugün günlerden ne?", "Çok yoruldum.",
    "Türkiye'nin başkenti neresi?", "Beni duyabiliyor musun?", "Benim adım Ahmet.",
    "Yemek tarifi önerir misin?",
]
ESIK_PAYI = 0.03
ALT_PAY = 0.10
ESIK_SINIRLARI = (0.25, 0.85)

# Bazı embedding modelleri sorgu ve belge için farklı ön ek ister.
_SORGU_ONEKI = {
    "embeddinggemma": "task: search result | query: ",
    "harrier-oss-v1-0.6b": ("Instruct: Given a web search query, retrieve relevant passages "
                            "that answer the query\nQuery: "),
    "bilge-embedding-1b": ("Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları "
                           "getirin\nSorgu: "),
}


def _belge_metni(model, madde):
    if model.split(":")[0] == "embeddinggemma":
        return f"title: {madde.soru} | text: {madde.cevap}"
    return f"{madde.soru}\n{madde.cevap}"


def _sorgu_metni(model, sorgu):
    return _SORGU_ONEKI.get(model.split(":")[0], "") + sorgu


# --------------------------------------------------------------------------- Türkçe sadeleştirme
_KUCUK = str.maketrans("İIÇĞÖŞÜÂÎÛ", "iıçğöşüâîû")
_KATLA = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_DURAK = set("""
ve veya ile bir bu su o da de ki mi mu ne icin gibi ama ancak ya ise olarak olan daha cok en her
hangi nasil neden nicin niye kim kac nerede nereye zaman peki acaba yani sey seyi simdi var yok
ben sen biz siz benim senin bana sana beni seni bizim
miyim misin midir mudur musun muyum miyiz misiniz mıdır midir
olur olursa ederim eder edilir yapar yapilir
merhaba selam tesekkur tesekkurler sagol sagolun lutfen hic iyi degil degilim anlat anlatir misin
""".split())


# Konuşma dilindeki karşılıklar: sorguya eklenir (yalnızca kelime araması için; anlam araması
# bunları zaten tanır). Anahtar, sadeleştirilmiş kelimenin başıdır.
ES_ANLAM = {
    "staj": "is yeri egitimi", "stajy": "is yeri egitimi",
    "maas": "ucret", "para": "ucret", "harcl": "ucret", "odeme": "ucret",
    "sgk": "sigorta", "isver": "isletme is yeri", "firma": "isletme", "fabri": "isletme",
    "sirke": "isletme", "atili": "son verilir", "atar": "son verilir",
    "hasta": "hastalik saglik rapor", "kalir": "basarisiz tekrar", "kalma": "basarisiz tekrar",
    "gecer": "basarili puan", "gecme": "basarili puan", "notum": "basari notu puan",
    "gelme": "devamsizlik", "gitme": "devamsizlik", "yokla": "devam",
    "suruy": "suresi hafta", "surer": "suresi hafta",
}


def _sadele(metin):
    return metin.translate(_KUCUK).lower().translate(_KATLA)


def kelimeler(metin: str, genislet=False):
    """Küçük harfe çevrilmiş, Türkçe harfleri sadeleştirilmiş, durak sözcükleri atılmış kelimeler."""
    liste = [w for w in re.findall(r"[a-z]+|\d+", _sadele(metin))
             if w not in _DURAK and (len(w) > 1 or w.isdigit())]
    if genislet:
        ek = []
        for w in liste:
            for bas, karsilik in ES_ANLAM.items():
                if w.startswith(bas):
                    ek += re.findall(r"[a-z]+", karsilik)
        liste += ek
    return liste


def kokler(metin: str, genislet=False):
    """Kelimelerin ilk 5 harfi: Türkçe ekleri kabaca atar ("sigortam" -> "sigor")."""
    return [w[:5] for w in kelimeler(metin, genislet)]


def kisa_kokler(metin: str, genislet=False):
    """İlk 4 harf ("puanla" ile "puan" eşleşsin); daha gürültülü olduğu için düşük ağırlıkla kullanılır."""
    return [w[:4] for w in kelimeler(metin, genislet) if len(w) >= 4 and not w.isdigit()]


KISA_KOK_AGIRLIGI = 0.35
# En iyi maddeden sonrakiler ancak puanları ona yakınsa eklenir (birleşik puan 0-1 arası);
# böylece aynı konudaki ama soruyla ilgisiz maddeler modelin kafasını karıştırmaz.
GORELI_PAY = 0.35


# --------------------------------------------------------------------------- dosya okuma
class Madde:
    __slots__ = ("no", "dosya", "soru", "cevap", "kaynak")

    def __init__(self, no, dosya, soru, cevap, kaynak):
        self.no, self.dosya, self.soru, self.cevap, self.kaynak = no, dosya, soru, cevap, kaynak

    def ozet(self):
        return {"no": self.no, "dosya": self.dosya, "soru": self.soru}


def _metni_oku(yol: Path):
    """UTF-8 (BOM'lu ya da BOM'suz); olmazsa Türkçe Windows kodlaması (Not Defteri'nde ANSI)."""
    ham = yol.read_bytes()
    try:
        return ham.decode("utf-8-sig")
    except UnicodeDecodeError:
        log.info("%s UTF-8 değil, Windows Türkçe (cp1254) olarak okunuyor", yol.name)
        return ham.decode("cp1254", errors="replace")


def dosya_oku(yol: Path):
    """Bir bilgi dosyasını okur: (maddeler, kaynak, konu, yönlendirme)."""
    kaynak = konu = yonlendirme = ""
    maddeler, soru, cevap, alan = [], None, None, None

    def bitir():
        nonlocal soru, cevap, alan
        if soru and cevap:
            maddeler.append((" ".join(soru.split()), " ".join(cevap.split())))
        soru = cevap = alan = None

    for ham in _metni_oku(yol).splitlines():
        satir = ham.strip()
        if satir.startswith("#"):
            continue
        if not satir:
            bitir()
            continue
        buyuk = satir.upper()
        if buyuk.startswith("KAYNAK:") and soru is None:
            kaynak = satir.split(":", 1)[1].strip()
        elif buyuk.startswith("KONU:") and soru is None:
            konu = satir.split(":", 1)[1].strip()
        elif _sadele(satir).startswith("yonlendirme:") and soru is None:
            yonlendirme = satir.split(":", 1)[1].strip()
        elif buyuk.startswith("S:"):
            bitir()
            soru, alan = satir[2:].strip(), "S"
        elif buyuk.startswith("C:") and soru is not None:
            cevap, alan = satir[2:].strip(), "C"
        elif alan == "S":
            soru += " " + satir
        elif alan == "C":
            cevap += " " + satir
    bitir()
    return maddeler, kaynak, konu, yonlendirme


# --------------------------------------------------------------------------- BM25
class _BM25:
    def __init__(self, belgeler, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.belgeler = [dict() for _ in belgeler]
        self.uzunluk = np.array([len(d) for d in belgeler], dtype=float)
        self.ort = float(self.uzunluk.mean()) if len(belgeler) else 1.0
        sayac = {}
        for i, d in enumerate(belgeler):
            for t in d:
                self.belgeler[i][t] = self.belgeler[i].get(t, 0) + 1
            for t in set(d):
                sayac[t] = sayac.get(t, 0) + 1
        n = len(belgeler)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in sayac.items()}

    def puanla(self, sorgu):
        puan = np.zeros(len(self.belgeler))
        for t in set(sorgu):
            idf = self.idf.get(t)
            if not idf:
                continue
            for i, d in enumerate(self.belgeler):
                f = d.get(t)
                if f:
                    puan[i] += idf * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.uzunluk[i] / self.ort))
        return puan


# --------------------------------------------------------------------------- bilgi bankası
class BilgiBankasi:
    def __init__(self, gomucu, model_getir):
        """gomucu(model, metinler) -> vektör listesi (Ollama /api/embed)."""
        self._gom = gomucu
        self._model_getir = model_getir
        self._kilit = threading.RLock()
        self.maddeler = []
        self.kaynaklar = []      # [(dosya, kaynak, konu, yönlendirme)]
        self._imza = None
        self._bm25 = None
        self._vek = None         # normalize edilmiş (n, d) dizi
        self._vek_model = None
        self.anlam_esigi = None
        self.anlam_hatasi = None

    # ---- dosyalar
    @staticmethod
    def _dosya_imzasi():
        if not BILGI_DIZIN.is_dir():
            return ()
        return tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                            for p in BILGI_DIZIN.glob("*.txt")))

    def yenile(self, zorla=False) -> bool:
        """Dosyalar değiştiyse yeniden okur. Değiştiyse True döndürür."""
        imza = self._dosya_imzasi()
        with self._kilit:
            if imza == self._imza and not zorla:
                return False
            maddeler, kaynaklar = [], []
            for yol in sorted(BILGI_DIZIN.glob("*.txt")) if BILGI_DIZIN.is_dir() else []:
                try:
                    liste, kaynak, konu, yonlendirme = dosya_oku(yol)
                except Exception as e:
                    log.warning("Bilgi dosyası okunamadı: %s (%s)", yol.name, e)
                    continue
                for i, (s, c) in enumerate(liste, 1):
                    maddeler.append(Madde(i, yol.name, s, c, kaynak))
                kaynaklar.append((yol.name, kaynak, konu, yonlendirme))
            self.maddeler = maddeler
            self.kaynaklar = kaynaklar
            self._bm25 = _BM25([kokler(m.soru) * 2 + kokler(m.cevap) for m in maddeler]) if maddeler else None
            self._bm25_kisa = _BM25([kisa_kokler(m.soru) * 2 + kisa_kokler(m.cevap) for m in maddeler]) \
                if maddeler else None
            self._vek = None
            self._vek_model = None
            self.anlam_esigi = None
            self._imza = imza
        log.info("Bilgi bankası: %d dosya, %d madde", len(kaynaklar), len(maddeler))
        return True

    def bos_mu(self):
        return not self.maddeler

    # ---- anlam vektörleri
    def _metin_ozeti(self, model):
        h = hashlib.sha256((model + "|esik-v2").encode())
        for m in self.maddeler:
            h.update(_belge_metni(model, m).encode("utf-8"))
        for o in KONU_DISI_ORNEKLER:
            h.update(o.encode("utf-8"))
        return h.hexdigest()

    def _gom_parcali(self, model, metinler):
        vektorler = []
        for i in range(0, len(metinler), 16):
            vektorler += self._gom(model, metinler[i:i + 16])
        v = np.array(vektorler, dtype=np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    @staticmethod
    def _anahtar(metin):
        return hashlib.sha1(metin.encode("utf-8")).hexdigest()

    def _gom_onbellekli(self, model, metinler, onbellek, sayac):
        """Yalnızca önbellekte olmayan metinleri modele gönderir. Bir bilgi dosyası değişince
        bütün maddeler değil, yalnızca yeni ya da değişen maddeler yeniden hesaplanır."""
        anahtarlar = [self._anahtar(m) for m in metinler]
        eksik = [i for i, a in enumerate(anahtarlar) if a not in onbellek]
        if eksik:
            yeni = self._gom_parcali(model, [metinler[i] for i in eksik])
            for i, v in zip(eksik, yeni):
                onbellek[anahtarlar[i]] = v
            sayac[0] += len(eksik)
        return np.array([onbellek[a] for a in anahtarlar], dtype=np.float32), anahtarlar

    @staticmethod
    def esik_hesapla(maddeler_vek, ilgisiz_vek, soru_vek):
        """Anlam eşiği: ilgisiz cümlelerin maddelere benzerliğinin biraz üstü. Her ilgisiz cümlenin
        en yakın maddeye benzerliği alınır; tek bir rastlantısal eşleşme (ör. "Saat kaç?" ile saat
        yazan bir etkinlik maddesi) eşiği şişirmesin diye bunların en büyüğü değil, %75'lik dilimi
        "gürültü tavanı" sayılır. Madde sayısı arttıkça eşik böylece gereksiz yükselmez. Model ilgili
        ile ilgisizi iyi ayıramıyorsa (maddelerin kendi sorularıyla benzerliği tavana yakınsa) ikisinin
        ortası alınır."""
        tavan = float(np.percentile((ilgisiz_vek @ maddeler_vek.T).max(axis=1), 75))
        kendi = float(np.median(np.sum(soru_vek * maddeler_vek, axis=1)))
        esik = min(tavan + ESIK_PAYI, (tavan + kendi) / 2)
        return float(min(max(esik, ESIK_SINIRLARI[0]), ESIK_SINIRLARI[1])), tavan, kendi

    def vektorleri_hazirla(self):
        """Maddelerin anlam vektörlerini hesaplar (önbellekte varsa oradan alır)."""
        model = self._model_getir()
        with self._kilit:
            maddeler = list(self.maddeler)
        if not maddeler or not model:
            return False
        ozet = self._metin_ozeti(model)
        belge_metinleri = [_belge_metni(model, m) for m in maddeler]
        try:
            veri = json.loads(ONBELLEK.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            veri = {}
        if not isinstance(veri, dict):
            veri = {}
        try:
            if veri.get("ozet") == ozet:
                vek = np.array(veri["vektorler"], dtype=np.float32)
                with self._kilit:
                    self._vek, self._vek_model = vek, model
                    self.anlam_esigi, self.anlam_hatasi = float(veri["esik"]), None
                log.info("Bilgi vektörleri önbellekten alındı (%s, %d madde, eşik %.2f)",
                         model, len(vek), self.anlam_esigi)
                if "metinler" not in veri and len(vek) == len(belge_metinleri):
                    # Eski biçimdeki önbelleğe metin anahtarlarını ekle; sonraki dosya
                    # değişikliğinde bu maddeler yeniden hesaplanmasın.
                    veri["metinler"] = {self._anahtar(t): v for t, v in
                                        zip(belge_metinleri, veri["vektorler"])}
                    try:
                        ONBELLEK.write_text(json.dumps(veri), encoding="utf-8")
                    except OSError:
                        pass
                return True
        except (ValueError, KeyError, TypeError):
            pass
        # Metin bazlı önbellek: değişmeyen maddelerin vektörleri yeniden hesaplanmaz.
        onbellek = {}
        if veri.get("model") == model and isinstance(veri.get("metinler"), dict):
            for a, v in veri["metinler"].items():
                try:
                    onbellek[a] = np.array(v, dtype=np.float32)
                except (ValueError, TypeError):
                    pass
        try:
            t0 = time.monotonic()
            sayac = [0]
            vek, a1 = self._gom_onbellekli(model, belge_metinleri, onbellek, sayac)
            ilgisiz, a2 = self._gom_onbellekli(
                model, [_sorgu_metni(model, o) for o in KONU_DISI_ORNEKLER], onbellek, sayac)
            sorular, a3 = self._gom_onbellekli(
                model, [_sorgu_metni(model, m.soru) for m in maddeler], onbellek, sayac)
            esik, tavan, kendi = self.esik_hesapla(vek, ilgisiz, sorular)
        except Exception as e:
            with self._kilit:
                self._vek, self.anlam_esigi, self.anlam_hatasi = None, None, str(e)
            log.warning("Anlam araması kullanılamıyor (%s); yalnızca kelime araması yapılacak", e)
            return False
        with self._kilit:
            if self._metin_ozeti(model) != ozet:     # bu arada dosya değiştiyse sonucu kullanma
                return False
            self._vek, self._vek_model = vek, model
            self.anlam_esigi, self.anlam_hatasi = esik, None
        log.info("Bilgi vektörleri hesaplandı (%s, %d madde, %d yeni metin, %.1f sn): ilgisiz tavan %.2f, "
                 "kendi sorusu %.2f, eşik %.2f", model, len(vek), sayac[0], time.monotonic() - t0,
                 tavan, kendi, esik)
        try:
            kullanilan = {a: np.round(onbellek[a], 6).tolist() for a in dict.fromkeys(a1 + a2 + a3)}
            ONBELLEK.parent.mkdir(parents=True, exist_ok=True)
            ONBELLEK.write_text(json.dumps({"model": model, "ozet": ozet, "esik": esik,
                                            "tavan": tavan, "kendi": kendi,
                                            "vektorler": np.round(vek, 6).tolist(),
                                            "metinler": kullanilan}), encoding="utf-8")
        except OSError:
            pass
        return True

    def isit(self):
        """Embedding modelini belleğe alır (uzun süre boşta kalınca Ollama onu bellekten atar)."""
        with self._kilit:
            model = self._vek_model if self._vek is not None else None
        if model:
            self._gom(model, [_sorgu_metni(model, "merhaba")])

    def anlam_kapat(self, neden):
        """Anlam aramasını kapatır (model yok, Ollama çalışmıyor...); kelime araması sürer."""
        with self._kilit:
            self._vek, self._vek_model, self.anlam_esigi, self.anlam_hatasi = None, None, None, neden

    # ---- arama
    def _kelime_puani(self, metin):
        return self._bm25.puanla(kokler(metin, genislet=True)) \
            + KISA_KOK_AGIRLIGI * self._bm25_kisa.puanla(kisa_kokler(metin, genislet=True))

    def ara(self, sorgu: str, k: int = EN_FAZLA, odak: str = None):
        """Soruyla ilgili maddeler: [(madde, birleşik puan, kelime puanı, anlam benzerliği|None)].

        odak: sorgu önceki soruyla birleştirilmiş bir devam sorusuysa ("peki raporlu olursam?")
        yeni mesajın kendisi. O zaman yalnızca yeni mesajın kelimelerinden en az biriyle eşleşen
        maddeler alınır; "Bugün hava nasıl?" gibi konu değişikliklerine eski maddeler eklenmez.
        """
        with self._kilit:
            if not self.maddeler or not sorgu.strip():
                return []
            bm = self._kelime_puani(sorgu)
            bm_odak = self._kelime_puani(odak) if odak else None
            vek, model, esik = self._vek, self._vek_model, self.anlam_esigi
            maddeler = self.maddeler
        cos = None
        if vek is not None:
            try:
                q = np.array(self._gom(model, [_sorgu_metni(model, sorgu)])[0], dtype=np.float32)
                q /= np.linalg.norm(q) + 1e-9
                cos = vek @ q
            except Exception as e:
                log.warning("Sorgu vektörü alınamadı (%s); kelime araması kullanılıyor", e)
        bm_n = bm / bm.max() if bm.max() > 0 else bm
        if cos is not None:
            aralik = float(cos.max() - cos.min()) or 1.0
            cos_n = (cos - cos.min()) / aralik
            puan = 0.7 * cos_n + 0.3 * bm_n
        else:
            puan = bm_n
        sira = np.argsort(-puan)
        sonuc = []
        for i in sira[:k]:
            if sonuc and puan[i] < sonuc[0][1] - GORELI_PAY:
                break
            if cos is None:
                uygun = bm[i] >= KELIME_ESIGI
            else:
                uygun = cos[i] >= esik or (bm[i] >= KELIME_ESIGI and cos[i] >= esik - ALT_PAY)
            if bm_odak is not None and bm_odak[i] <= 0:
                uygun = False
            if uygun:
                sonuc.append((maddeler[i], float(puan[i]), float(bm[i]),
                              None if cos is None else float(cos[i])))
        return sonuc

    def durum(self):
        with self._kilit:
            return {
                "madde": len(self.maddeler),
                "dosyalar": [k[0] for k in self.kaynaklar],
                "anlam": self._vek is not None,
                "esik": self.anlam_esigi,
                "model": self._vek_model or self._model_getir(),
                "hata": self.anlam_hatasi,
            }

    def sistem_ozeti(self):
        """Sistem talimatına eklenecek sabit açıklama (dosyalar değişmedikçe aynı kalır)."""
        with self._kilit:
            if not self.maddeler:
                return ""
            satirlar = []
            for dosya, kaynak, konu, yonlendirme in self.kaynaklar:
                parca = konu or dosya
                if kaynak:
                    parca += f" (kaynak: {kaynak})"
                if yonlendirme:
                    parca += f". Cevabı bilgide olmayan sorular için yönlendirilecek yer: {yonlendirme}"
                satirlar.append(f"- {parca}")
            return "\n".join(satirlar)
