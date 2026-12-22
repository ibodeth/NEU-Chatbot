"""EMA Lightning (ONNX) — Türkçe metni 48 kHz sese çevirir.

`ozcancelik/ema-lightning-onnx` ihracının Python portu. Torch gerekmez; üç ONNX grafiği
onnxruntime ile çalışır:

    metin ──text.onnx──► (h, harf süreleri) ──► zaman çizelgesi ──sound.onnx──► latentler
          ──decoder.onnx──► 48 kHz ses

Referans: `export/verify.py` (aynı matematik) ve `ema_lightning/engine.py` (pencereleme).
Sayı, tarih, saat, para, ölçü birimi ve kısaltmaları `normalizer-tr` okunuşa çevirir;
paket yoksa basit bir yedek normalleştirici devreye girer.

Model dosyaları: modeller\\ema\\{text,decoder,sound}.onnx + meta.json
"""
import json
import logging
import re
import unicodedata
from pathlib import Path

import numpy as np

from motorlar import MODEL_DIZIN

log = logging.getLogger("asistan.tts_ema")

EMA_DIZIN = MODEL_DIZIN / "ema"
DOSYALAR = ("text.onnx", "decoder.onnx", "sound.onnx", "meta.json")

# engine.py sabitleri
RATE = 48000
FIRST_WINDOW = 25        # ilk pencere 1 saniye: ilk ses hızlı gelsin
WINDOW = 100             # sonrakiler 4 saniye
CONTEXT = 8              # pencere başına 8 kare pay
MAX_WORD_FRAMES = 250
MAX_FRAMES = 3000


class EmaHatasi(Exception):
    pass


def var_mi() -> bool:
    return all((EMA_DIZIN / ad).exists() for ad in DOSYALAR)


# --------------------------------------------------------------------------- metin ön işleme
TURKISH = frozenset("çğıöşüÇĞİÖŞÜ")
TYPOGRAPHY = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "´": "'", "`": "'", "“": '"', "”": '"',
                            "„": '"', "«": '"', "»": '"', "–": "-", "—": "-", "−": "-", "…": "..."})
UNSAFE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
BLOCK_BYTES = 8 * 1024

_BIRLER = ("sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")
_ONLAR = ("", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan")
_BASAMAK = ("", "bin", "milyon", "milyar", "trilyon")


def _sayi_oku(n: int) -> str:
    """Türkçe sayı okunuşu (0–999 999 999 999 999)."""
    if n == 0:
        return "sıfır"
    if n < 0:
        return "eksi " + _sayi_oku(-n)
    gruplar = []
    while n:
        gruplar.append(n % 1000)
        n //= 1000
    parcalar = []
    for i in range(len(gruplar) - 1, -1, -1):
        g = gruplar[i]
        if not g:
            continue
        if i == 1 and g == 1:
            parcalar.append("bin")
            continue
        uc = []
        yuz, kalan = divmod(g, 100)
        if yuz:
            uc.append("" if yuz == 1 else _BIRLER[yuz])
            uc.append("yüz")
        on, bir = divmod(kalan, 10)
        if on:
            uc.append(_ONLAR[on])
        if bir:
            uc.append(_BIRLER[bir])
        parcalar.append(" ".join(uc) + (" " + _BASAMAK[i] if _BASAMAK[i] else ""))
    return " ".join(p for p in parcalar if p).strip()


def _basit_normalle(metin: str) -> str:
    """normalizer-tr yoksa: sayıları, yüzdeyi ve bazı simgeleri okunuşa çevirir."""
    metin = metin.replace("%", " yüzde ")

    def ondalik(m):
        tam = _sayi_oku(int(m.group(1)))
        kesir = " ".join(_BIRLER[int(d)] for d in m.group(2))
        return f"{tam} virgül {kesir}"

    metin = re.sub(r"\b(\d+),(\d+)\b", ondalik, metin)
    metin = re.sub(r"\b(\d{1,3}(?:\.\d{3})+)\b", lambda m: m.group(1).replace(".", ""), metin)
    metin = re.sub(r"\b(\d+)\b", lambda m: _sayi_oku(int(m.group(1))), metin)
    metin = re.sub(r"\s+", " ", metin)
    return metin.strip()


class Frontend:
    """Yazılı Türkçe → modelin kendi alfabesi."""

    def __init__(self, vocab):
        self.vocab = frozenset(vocab)
        self.normalizer = None
        try:
            from normalizer_tr import Normalizer
            self.normalizer = Normalizer()
        except Exception:
            log.warning("normalizer-tr yok; basit sayı normalleştirici kullanılıyor")

    def __call__(self, metin: str) -> str:
        metin = UNSAFE.sub(" ", metin.encode("utf-8", "ignore").decode("utf-8"))
        if not metin.strip():
            return ""
        return self.alphabet(" ".join(self.spoken(b) for b in self._bloklar(metin)))

    def spoken(self, metin: str) -> str:
        if self.normalizer is None:
            return _basit_normalle(metin)
        try:
            return self.normalizer.normalize(metin, ambiguity_policy="fallback").normalized_text
        except Exception:
            return metin

    def alphabet(self, metin: str) -> str:
        metin = metin.translate(TYPOGRAPHY).replace("İ", "i").replace("I", "ı").lower()
        parcalar = []
        for ch in metin:
            if ch not in TURKISH:
                ch = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
            parcalar.append(ch if ch and all(c in self.vocab for c in ch) else " ")
        return re.sub(r"\s+", " ", "".join(parcalar)).strip()

    @staticmethod
    def _bloklar(metin: str):
        kelimeler, blok, boy = metin.split(), [], 0
        for kelime in kelimeler:
            n = len(kelime.encode("utf-8")) + 1
            if blok and boy + n > BLOCK_BYTES:
                yield " ".join(blok)
                blok, boy = [], 0
            blok.append(kelime)
            boy += n
        if blok:
            yield " ".join(blok)


# --------------------------------------------------------------------------- cümle bölme
LETTERS_PER_SECOND = 18.0
MAX_SECONDS = 10.0
MAX_LETTERS = 250
SENTENCE_PAUSE = 0.25
CLAUSE_PAUSE = 0.12
_CUTS = ((re.compile(r"[.!?]+[\"')]*(?= )"), SENTENCE_PAUSE),
         (re.compile(r"[,;:](?= )"), CLAUSE_PAUSE),
         (re.compile(r"\S(?= )"), CLAUSE_PAUSE))
_LETTER = re.compile(r"[^\W\d_]")


def _bitir(parca: str) -> str:
    if parca.rstrip("\"')")[-1:] in (".", "!", "?"):
        return parca
    return parca.rstrip(",;:- ") + "."


def cumlele(metin: str, hiz: float = 1.0):
    """Metni modele uygun parçalara böler: [(parça, sonrasında sessizlik saniyesi)]."""
    sinir = int(min(MAX_LETTERS, LETTERS_PER_SECOND * MAX_SECONDS * hiz))
    parcalar, kalan = [], metin.strip()
    while kalan:
        kes, dura = len(kalan), 0.0
        if len(kalan) > sinir:
            kes = sinir
            for kalip, ara in _CUTS:
                uclar = [m.end() for m in kalip.finditer(kalan, 0, sinir + 1)]
                if uclar:
                    kes, dura = uclar[-1], ara
                    break
        parca, kalan = kalan[:kes].strip(), kalan[kes:].strip()
        if _LETTER.search(parca):
            parcalar.append((_bitir(parca), dura))
    if parcalar:
        parcalar[-1] = (parcalar[-1][0], 0.0)
    return parcalar


# --------------------------------------------------------------------------- zaman çizelgesi
def _kelime_konumlari(metin: str):
    """Harflerin kelime numarası (cw) ve kelimenin ilk harfinin sırası (wstart)."""
    baslar = [i for i, ch in enumerate(metin) if ch != " " and (i == 0 or metin[i - 1] == " ")] or [0]
    sinirlar = [0] + baslar[1:] + [len(metin)]
    cw, wstart = [], []
    for w, (a, b) in enumerate(zip(sinirlar, sinirlar[1:])):
        cw += [w] * (b - a)
        wstart += [a] * (b - a)
    return np.asarray(cw, dtype=np.int64), np.asarray(wstart, dtype=np.int64)


def _zaman_cizelgesi(cw, wstart, dur, hiz):
    """verify.py'deki plan(): kare/kelime çizelgesi ve hizalayıcı konumları."""
    dur = np.asarray(dur, dtype=np.float32) / float(hiz)
    n_kelime = int(cw[-1]) + 1
    sayilar = np.zeros(n_kelime, dtype=np.float64)
    np.add.at(sayilar, cw, dur)
    sayilar = np.clip(np.round(sayilar), 1, MAX_WORD_FRAMES).astype(np.int64)
    kare = min(int(sayilar.sum()), MAX_FRAMES)
    fw = np.repeat(np.arange(n_kelime, dtype=np.int64), sayilar)[:kare]
    baslangic = np.cumsum(sayilar) - sayilar
    fp = ((np.arange(kare) - baslangic[fw]) / sayilar[fw]).astype(np.float32)

    c = np.maximum(dur, 1e-4).astype(np.float32)
    biten = np.cumsum(c)
    once = biten - c
    toplam = np.zeros(n_kelime, dtype=np.float32)
    np.add.at(toplam, cw, c)
    cp = np.clip((biten - once[wstart] - 0.5 * c) / np.maximum(toplam[cw], 1e-8), 0, 1)

    uzunluk = np.maximum(np.bincount(cw, minlength=n_kelime).astype(np.float32), 1)
    ofset = np.cumsum(uzunluk) - uzunluk
    cg = (ofset[cw] + cp * uzunluk[cw]).astype(np.float32)
    fg = (ofset[fw] + fp * uzunluk[fw]).astype(np.float32)
    return fw, cg, fg, kare


def _pencereler(kare, ilk=FIRST_WINDOW):
    bas, sonuc = 0, []
    while bas < kare:
        son = min(kare, bas + (ilk if bas == 0 else WINDOW))
        sonuc.append((bas, son))
        bas = son
    return sonuc


# --------------------------------------------------------------------------- motor
class EmaSes:
    """EMA Lightning ONNX hattı. Tek iş parçacığında (kilitli) çalışır."""

    motor = "ema"

    def __init__(self):
        import threading
        self._kilit = threading.Lock()
        self.meta = None
        self.stoi = {}
        self.frontend = None
        self.text = None
        self.sound = None
        self.decoder = None
        self.cihaz = None
        self.bilgi = ""

    @property
    def hazir(self):
        return self.text is not None and self.sound is not None and self.decoder is not None

    def yukle(self, tercih="otomatik"):
        eksik = [ad for ad in DOSYALAR if not (EMA_DIZIN / ad).exists()]
        if eksik:
            raise EmaHatasi("EMA dosyaları eksik (" + ", ".join(eksik) +
                            "). Bir kez internet açıkken `python indir.py ema` çalıştır.")
        import onnxruntime as ort
        self.meta = json.loads((EMA_DIZIN / "meta.json").read_text(encoding="utf-8"))
        self.stoi = {ch: i for i, ch in enumerate(self.meta["vocab"])}
        self.frontend = Frontend(self.meta["vocab"])

        secenekler = ort.SessionOptions()
        secenekler.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        secenekler.intra_op_num_threads = max(1, min(4, (__import__("os").cpu_count() or 4) - 1))
        saglayicilar = ["CPUExecutionProvider"]
        if tercih == "gpu":
            mevcut = set(ort.get_available_providers())
            if "CUDAExecutionProvider" in mevcut:
                saglayicilar = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                log.info("CUDAExecutionProvider yok; EMA işlemcide çalışacak")

        def ac(ad):
            yol = str(EMA_DIZIN / ad)
            s = ort.InferenceSession(yol, secenekler, providers=saglayicilar)
            return s

        self.text = ac("text.onnx")
        self.sound = ac("sound.onnx")
        self.decoder = ac("decoder.onnx")
        self.cihaz = "gpu" if saglayicilar[0] == "CUDAExecutionProvider" else "cpu"
        # Isınma: oturum ilk çalıştırmada daha yavaş
        try:
            self._coz("Merhaba.")
        except Exception:
            log.exception("EMA ısınma denemesi başarısız")
        self.bilgi = "Ekran kartı" if self.cihaz == "gpu" else "İşlemci"
        log.info("EMA Lightning yüklendi (%s)", self.bilgi)
        return self.bilgi

    def bosalt(self):
        with self._kilit:
            self.text = self.sound = self.decoder = None
            self.cihaz = None

    def sentezle(self, metin: str, hiz: float = 1.0):
        """Metni 48 kHz mono float32 sese çevirir: (ses, RATE). Sessiz metinde (None, None)."""
        with self._kilit:
            if not self.hazir:
                raise EmaHatasi("EMA modeli yüklenmedi")
            temiz = self.frontend(metin or "")
            if not temiz:
                return None, None
            parcalar = cumlele(temiz, hiz)
            sesler = []
            seed = int(np.random.default_rng().integers(0, 2 ** 31))
            for i, (parca, dura) in enumerate(parcalar):
                sesler.append(self._coz(parca, hiz, (seed * 1_000_003 + i) % 2 ** 62))
                if dura:
                    sesler.append(np.zeros(int(RATE * dura), dtype=np.float32))
            if not sesler:
                return None, None
            return np.concatenate(sesler).astype(np.float32), RATE

    # ---- iç
    def _coz(self, metin: str, hiz: float = 1.0, seed: int = 0):
        """Tek parçayı (cümle bölmesinden geçmiş) seslendirir."""
        if not metin:
            return np.zeros(0, dtype=np.float32)
        ids = np.asarray([[self.stoi.get(ch, 1) for ch in metin]], dtype=np.int64)
        cw, wstart = _kelime_konumlari(metin)
        cikti = self._calistir(self.text, {"ids": ids, "mask": np.ones_like(ids, dtype=bool)})
        h, dur = cikti[0], cikti[1]
        fw, cg, fg, kare = _zaman_cizelgesi(cw, wstart, dur[0], hiz)
        gurultu = np.random.default_rng(seed).standard_normal(
            (1, len(self.meta["times"]), kare, int(self.meta["latent_dim"])), dtype=np.float32)
        lat = self._calistir(self.sound, {
            "h": h, "cg": cg[None], "fg": fg[None],
            "cw": cw[None], "fw": fw[None], "noise": gurultu,
        })[0]
        sesler = []
        for s, e in _pencereler(kare):
            a, b = max(0, s - CONTEXT), min(kare, e + CONTEXT)
            z = np.ascontiguousarray(lat[:, a:b].transpose(0, 2, 1))
            (ses,) = self._calistir(self.decoder, {"z": z})[:1]
            sesler.append(ses[0, (s - a) * int(self.meta["hop"]):(e - a) * int(self.meta["hop"])])
        return np.concatenate(sesler) if sesler else np.zeros(0, dtype=np.float32)

    @staticmethod
    def _calistir(oturum, girdiler):
        """Oturuma yalnızca tanıdığı girdileri ver; adlar sürüme göre değişebilir."""
        adlar = {g.name for g in oturum.get_inputs()}
        veri = {}
        for ad in adlar:
            if ad in girdiler:
                veri[ad] = girdiler[ad]
                continue
            anahtar = ad.lower()
            for aday, deger in girdiler.items():
                if aday.lower() in anahtar:
                    veri[ad] = deger
                    break
            else:
                raise EmaHatasi(f"tanınmayan ONNX girdisi: {ad}")
        return oturum.run(None, veri)


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    metin = " ".join(sys.argv[1:]) or "Merhaba, bu ses yerel olarak üretiliyor ve çok hızlı çalışıyor."
    ses_motoru = EmaSes()
    print("bilgi:", ses_motoru.yukle())
    t0 = __import__("time").monotonic()
    ses, hiz = ses_motoru.sentezle(metin)
    sure = __import__("time").monotonic() - t0
    print(f"{len(ses) / hiz:.2f} sn ses, {sure:.2f} sn sürdü ({len(ses) / hiz / max(sure, 1e-6):.1f}x)")
    cikti = Path("veri") / "ema_ornek.wav"
    cikti.parent.mkdir(parents=True, exist_ok=True)
    import wave
    with wave.open(str(cikti), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(hiz)
        w.writeframes((np.clip(ses, -1, 1) * 32767).astype("<i2").tobytes())
    print("yazıldı:", cikti)
