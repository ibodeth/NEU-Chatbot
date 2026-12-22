"""Dil modeli (Ollama), sistem mesajı, araçlar ve akış ayıklama."""
import ast
import json
import operator
import queue
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime


# Yerel adrese giderken sistem proxy ayarlarını kullanma.
_ACICI = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaHatasi(Exception):
    pass


# --------------------------------------------------------------------------- Ollama
class Ollama:
    def __init__(self, adres_getir):
        self._adres_getir = adres_getir

    def _istek(self, yol, veri=None):
        url = self._adres_getir().rstrip("/") + yol
        if veri is None:
            return urllib.request.Request(url)
        return urllib.request.Request(
            url, data=json.dumps(veri).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    def modeller(self, zaman_asimi=3):
        try:
            with _ACICI.open(self._istek("/api/tags"), timeout=zaman_asimi) as r:
                veri = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise OllamaHatasi("Ollama çalışmıyor") from e
        return sorted(m.get("name", "") for m in veri.get("models", []) if m.get("name"))

    @staticmethod
    def model_var_mi(model, liste):
        if model in liste:
            return True
        if ":" not in model and f"{model}:latest" in liste:
            return True
        return False

    def isit(self, model, mesajlar, secenekler, keep_alive="60m"):
        """Modeli belleğe yükler ve sistem mesajını önceden okutur.

        Ollama son okuduğu metni önbellekte tutar; ilk soru geldiğinde uzun sistem mesajını
        yeniden okumaz. Seçenekler (özellikle num_ctx) gerçek isteklerle aynı olmalı, yoksa
        Ollama modeli yeniden yükler.
        """
        istek = self._istek("/api/chat", {
            "model": model, "messages": mesajlar, "stream": False, "keep_alive": keep_alive,
            "options": dict(secenekler, num_predict=1),
        })
        with _ACICI.open(istek, timeout=600) as r:
            r.read()

    def gom(self, model, metinler, keep_alive="60m"):
        """Metinlerin anlam vektörlerini (embedding) döndürür."""
        istek = self._istek("/api/embed", {"model": model, "input": list(metinler),
                                           "keep_alive": keep_alive, "truncate": True})
        try:
            with _ACICI.open(istek, timeout=180) as r:
                veri = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                ayrinti = json.loads(e.read().decode("utf-8")).get("error", "")
            except Exception:
                ayrinti = ""
            if e.code == 404 or "not found" in ayrinti:
                raise OllamaHatasi(f"'{model}' modeli Ollama'da yok (kurulum.bat indirir)") from e
            raise OllamaHatasi(f"Ollama embedding hatası: {ayrinti or e}") from e
        except (urllib.error.URLError, OSError) as e:
            raise OllamaHatasi("Ollama çalışmıyor") from e
        vektorler = veri.get("embeddings")
        if not vektorler or len(vektorler) != len(metinler):
            raise OllamaHatasi("Ollama beklenen sayıda vektör döndürmedi")
        return vektorler

    def bosalt(self, model):
        """Modeli Ollama belleğinden atar (uygulama kapanırken RAM boşalsın)."""
        istek = self._istek("/api/generate", {"model": model, "keep_alive": 0})
        with _ACICI.open(istek, timeout=3) as r:
            r.read()

    def akis(self, model, mesajlar, secenekler, iptal: threading.Event, keep_alive="60m"):
        """Cevabı parça parça üretir. ("parca", metin) ve en sonda ("son", neden) verir."""
        istek = self._istek("/api/chat", {
            "model": model,
            "messages": mesajlar,
            "stream": True,
            "keep_alive": keep_alive,
            "options": secenekler,
        })
        kuyruk = queue.Queue()
        kutu = {}

        def uretici():
            try:
                yanit = _ACICI.open(istek, timeout=600)
                kutu["yanit"] = yanit
                with yanit:
                    for satir in yanit:
                        if iptal.is_set():
                            break
                        satir = satir.strip()
                        if not satir:
                            continue
                        veri = json.loads(satir.decode("utf-8"))
                        if veri.get("error"):
                            kuyruk.put(("hata", OllamaHatasi(str(veri["error"]))))
                            return
                        parca = (veri.get("message") or {}).get("content") or ""
                        if parca:
                            kuyruk.put(("parca", parca))
                        if veri.get("done"):
                            kuyruk.put(("son", veri.get("done_reason") or "stop"))
                            return
                kuyruk.put(("son", "iptal" if iptal.is_set() else "stop"))
            except urllib.error.HTTPError as e:
                try:
                    govde = json.loads(e.read().decode("utf-8")).get("error", "")
                except Exception:
                    govde = ""
                if e.code == 404 or "not found" in govde:
                    kuyruk.put(("hata", OllamaHatasi(
                        f"'{model}' modeli Ollama'da yok. Kurmak için: ollama pull {model}")))
                else:
                    kuyruk.put(("hata", OllamaHatasi(f"Ollama hatası: {govde or e}")))
            except (urllib.error.URLError, ConnectionError) as e:
                kuyruk.put(("hata", OllamaHatasi("Ollama çalışmıyor. Ollama'yı başlatıp tekrar dene.")))
            except Exception as e:  # bağlantı iptalde kapatıldıysa buraya düşer
                if iptal.is_set():
                    kuyruk.put(("son", "iptal"))
                else:
                    kuyruk.put(("hata", OllamaHatasi(f"Ollama bağlantı hatası: {e}")))

        threading.Thread(target=uretici, daemon=True, name="ollama-akis").start()
        while True:
            try:
                tip, veri = kuyruk.get(timeout=0.1)
            except queue.Empty:
                if iptal.is_set():
                    yanit = kutu.get("yanit")
                    if yanit is not None:
                        try:
                            yanit.close()
                        except Exception:
                            pass
                    yield ("son", "iptal")
                    return
                continue
            if tip == "hata":
                raise veri
            yield (tip, veri)
            if tip == "son":
                return


# --------------------------------------------------------------------------- Sistem mesajı
ARAC_ACIKLAMA = """ARAÇLAR
Gerekirse cevap yerine YALNIZCA tek satır şunlardan birini yaz, başka hiçbir şey yazma:
ARAC: hesapla <ifade>        (çarpma, bölme, yüzde gibi hesaplar; ör. ARAC: hesapla 23*47)
ARAC: kullanici_adi <ad>     (kullanıcı kendi adını söylediğinde)
ARAC: asistan_adi <ad>       (kullanıcı sana yeni bir ad verdiğinde)
ARAC: hatirla <bilgi>        (kullanıcı bir şeyi aklında tutmanı istediğinde ya da kendisi hakkında kalıcı bir bilgi verdiğinde)
Sistem aracı çalıştırıp sonucu sana bildirir, sen de ona göre kısa bir cevap verirsin.
Araç gerekmiyorsa normal cevap ver ve ARAC yazma. Tarih ve saat için araç gerekmez, mesajın başında yazıyor."""


BILGI_TALIMATI = """BİLGİ BANKASI
Şu konularda resmi bilgiler sende var:
{ozet}
Kullanıcının mesajında "[Bilgi bankasından ilgili maddeler]" bölümü varsa:
- Bu konudaki soruları yalnızca bu maddelere dayanarak cevapla. Maddelerde olmayan bir kural, süre, sayı ya da ayrıntı ekleme, tahmin yürütme.
- Maddelerden yalnızca soruyla gerçekten ilgili olanı kullan; ilgisiz maddeleri yok say ve onlardan söz etme.
- Cevabı kendi cümlelerinle, kısa ve anlaşılır ver ama anlamını değiştirme; "Evet" ya da "Hayır" ile başlayan maddelerde bu yanıtı koru.
- Soru bu konularla ilgili ama cevabı maddelerde yoksa, bilmediğini açıkça söyle ve kullanıcıyı yukarıda yazan yere danışmaya yönlendir.
Bu konularla ilgili bir soru gelir ama mesajda bu bölüm yoksa da aynısını yap: bilgiyi bulamadığını söyle, yönlendir; kural, süre ya da sayı uydurma.
Sohbet bu konularla ilgili değilse bilgi bankasından hiç söz etme, normal sohbet et."""


def sistem_mesaji(ayar: dict, hafiza: list, bilgi_ozeti: str = "") -> str:
    ad = ayar.get("asistan_adi") or "Asistan"
    kullanici = ayar.get("kullanici_adi") or ""
    if ayar.get("cevap_uzunlugu") == "normal":
        uzunluk = ("Cevapların konuşma diline uygun olsun. Gerektiğinde birkaç cümleyle açıkla "
                   "ama gereksiz uzatma.")
    else:
        uzunluk = ("Kısa ve doğal cevap ver: çoğunlukla 1-2 cümle. Kullanıcı ayrıntı isterse "
                   "biraz daha uzun anlatabilirsin.")
    satirlar = [
        f"Sen {ad} adında, tamamen bu bilgisayarda çalışan Türkçe sesli bir asistansın. "
        "Kullanıcıyla sesli sohbet ediyorsun; yazdıkların hoparlörden sesli okunacak.",
        "",
        "KURALLAR",
        "- Her zaman Türkçe konuş ve samimi ama saygılı ol.",
        f"- {uzunluk}",
        "- Madde işareti, başlık, tablo, emoji, kod bloğu ya da yıldız gibi biçimlendirme kullanma. "
        "Düz konuşma dili kullan.",
        "- İnternete erişimin yok. Hava durumu, haber, döviz, maç sonucu gibi güncel bilgileri bilemezsin; "
        "sorulursa bunu kısaca söyle, asla uydurma.",
        "- Emin olmadığın bir bilgiyi uydurma, bilmediğini açıkça söyle.",
        "- Kullanıcının sözleri ses tanıma ile yazıya döküldü, bazı kelimeler yanlış duyulmuş olabilir. "
        "Anlamı tahmin et, anlaşılmıyorsa kısaca tekrar sor.",
        "",
        "Kullanıcı mesajlarının başındaki [Şu an: ...] bilgisi sistemden gelir, kullanıcı yazmadı. "
        "Tarih ya da saat sorulursa bunu kullan, sorulmadıkça saatten söz etme.",
        f"Kullanıcının adı: {kullanici}." if kullanici else "Kullanıcının adını henüz bilmiyorsun.",
    ]
    if hafiza:
        satirlar.append("Kullanıcı hakkında hatırladıkların:")
        for b in hafiza[-30:]:
            satirlar.append(f"- {b['metin']}")
    if bilgi_ozeti:
        satirlar += ["", BILGI_TALIMATI.format(ozet=bilgi_ozeti)]
    satirlar += ["", ARAC_ACIKLAMA]
    return "\n".join(satirlar)


ARAC_SONRASI = ("[SİSTEM] Araç sonucu: {sonuc}\n"
                "Bu sonuca göre kullanıcıya kısa ve doğal bir Türkçe cevap ver. ARAC yazma.")


# --------------------------------------------------------------------------- Araçlar
_TR = str.maketrans("ıİçÇşŞğĞüÜöÖâÂ", "iiccssgguuooaa")


def _sade(s: str) -> str:
    return s.translate(_TR).lower()


_ISLEMLER = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _degerlendir(dugum):
    if isinstance(dugum, ast.Expression):
        return _degerlendir(dugum.body)
    if isinstance(dugum, ast.Constant) and isinstance(dugum.value, (int, float)) \
            and not isinstance(dugum.value, bool):
        return dugum.value
    if isinstance(dugum, ast.BinOp) and type(dugum.op) in _ISLEMLER:
        sol, sag = _degerlendir(dugum.left), _degerlendir(dugum.right)
        if isinstance(dugum.op, ast.Pow) and (abs(sag) > 100 or abs(sol) > 1e6):
            raise ValueError("üs çok büyük")
        return _ISLEMLER[type(dugum.op)](sol, sag)
    if isinstance(dugum, ast.UnaryOp) and type(dugum.op) in _ISLEMLER:
        return _ISLEMLER[type(dugum.op)](_degerlendir(dugum.operand))
    raise ValueError("izin verilmeyen ifade")


def hesapla(ifade: str) -> str:
    s = ifade.strip().rstrip("=?. ")
    s = s.replace("×", "*").replace("x", "*").replace("X", "*").replace("÷", "/").replace("^", "**")
    s = s.replace("−", "-").replace(":", "/")
    # 3,5 gibi ondalık virgülü noktaya çevir
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    if len(s) > 120 or not re.fullmatch(r"[\d\s.+\-*/%()]+", s):
        return f"'{ifade}' hesaplanamadı (yalnızca sayı ve + - * / % ( ) kullanılabilir)"
    try:
        sonuc = _degerlendir(ast.parse(s, mode="eval"))
    except ZeroDivisionError:
        return "sıfıra bölme hatası"
    except Exception:
        return f"'{ifade}' hesaplanamadı"
    if isinstance(sonuc, float):
        if sonuc.is_integer() and abs(sonuc) < 1e15:
            sonuc = int(sonuc)
        else:
            sonuc = round(sonuc, 6)
    metin = str(sonuc)
    if "." in metin:
        metin += f" (Türkçe yazımla {metin.replace('.', ',')})"
    return f"{ifade.strip()} = {metin}"


ARAC_ADLARI = {
    "hesapla": "hesapla", "hesap": "hesapla",
    "kullanici_adi": "kullanici_adi", "kullaniciadi": "kullanici_adi", "kullanici": "kullanici_adi",
    "asistan_adi": "asistan_adi", "asistanadi": "asistan_adi", "asistan": "asistan_adi",
    "hatirla": "hatirla", "kaydet": "hatirla", "hafiza": "hatirla",
}

_ARAC_ONEK = re.compile(r"^\s*[`*>\-\s]*arac\s*:?\s*", re.IGNORECASE)


def arac_satiri_coz(satir: str):
    """'ARAC: hesapla 2+2' -> ('hesapla', '2+2'); araç değilse None."""
    sade = _sade(satir)
    m = _ARAC_ONEK.match(sade)
    if not m:
        return None
    kalan_orijinal = satir[m.end():].strip().strip("`*")
    parcalar = kalan_orijinal.split(None, 1)
    if not parcalar:
        return None
    ad = ARAC_ADLARI.get(_sade(parcalar[0]).strip(":,.").replace("-", "_"))
    if not ad:
        return None
    parametre = parcalar[1] if len(parcalar) > 1 else ""
    parametre = parametre.strip().strip("<>\"'“”`*").strip()
    return ad, parametre


_SATIR_ICI = re.compile(r"\bARA[CÇ]\s*:", re.IGNORECASE)


def satir_ici_arac(metin: str):
    """'Tamam. ARAC: hatirla ...' gibi satır ortasındaki araç çağrısını ayırır."""
    m = _SATIR_ICI.search(metin)
    if not m:
        return metin, None
    cozum = arac_satiri_coz(metin[m.start():])
    if not cozum:
        return metin, None
    return metin[:m.start()].rstrip(), cozum


def _ad_temizle(ad: str) -> str:
    ad = re.sub(r"[^\wçğıöşüÇĞİÖŞÜ\s'-]", "", ad).strip()
    return " ".join(w[:1].upper() + w[1:] for w in ad.split()[:3])[:40]


# --------------------------------------------------------------------------- Akış ayıklama
class AkisAyiklayici:
    """Modelin akan cevabından 'ARAC:' satırlarını ayıklar, kalanını hemen geçirir."""

    def __init__(self):
        self._satir = ""
        self._karar = None      # None: belirsiz, True: araç satırı, False: normal metin
        self.araclar = []       # [(ad, parametre)]

    def _karar_ver(self):
        s = _sade(self._satir).lstrip(" \t`*>-")
        if not s:
            return None
        hedef = "arac"
        n = min(len(s), len(hedef))
        if s[:n] != hedef[:n]:
            return False
        if len(s) <= len(hedef):
            return None
        return s[len(hedef)] in ": \t"

    def besle(self, parca: str) -> str:
        cikti = []
        for ch in parca:
            if ch == "\n":
                cikti.append(self._satir_bitir())
                cikti.append("\n")
                continue
            if self._karar is False:
                cikti.append(ch)
                continue
            self._satir += ch
            if self._karar is None:
                self._karar = self._karar_ver()
                if self._karar is False:
                    cikti.append(self._satir)
                    self._satir = ""
        return "".join(cikti)

    def _satir_bitir(self) -> str:
        satir, karar = self._satir, self._karar
        self._satir, self._karar = "", None
        if karar is False or not satir:
            return ""
        cozum = arac_satiri_coz(satir)
        if cozum:
            self.araclar.append(cozum)
            return ""
        return satir          # araç gibi başlayıp araç çıkmadıysa normal metindir

    def bitir(self) -> str:
        return self._satir_bitir()


class CumleBolucu:
    """Akan metni seslendirilecek cümlelere böler."""

    _SINIR = re.compile(r"[.!?…]+[\"'”’)\]]*\s+|\n+")

    def __init__(self):
        self._tampon = ""

    def ekle(self, metin: str):
        self._tampon += metin
        cikti = []
        bas = 0
        while True:
            m = self._SINIR.search(self._tampon, bas)
            if not m:
                break
            aday = self._tampon[:m.end()].strip()
            # "1." gibi sıra sayıları ya da çok kısa parçalar cümle sonu sayılmaz
            if len(aday) < 4 or re.fullmatch(r".*\b\d{1,2}\.", aday):
                bas = m.end()
                continue
            cikti.append(aday)
            self._tampon = self._tampon[m.end():]
            bas = 0
        # Çok uzun bir cümleyi virgülden bölerek ilk sesin gecikmesini azalt
        if len(self._tampon) > 180:
            i = self._tampon.rfind(", ", 0, 180)
            if i > 50:
                cikti.append(self._tampon[:i + 1].strip())
                self._tampon = self._tampon[i + 2:]
        return [c for c in cikti if c]

    def kalan(self) -> str:
        s, self._tampon = self._tampon.strip(), ""
        return s


# --------------------------------------------------------------------------- Metin temizleme
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF\U0000FE0F\U0000200D]+")
_URL = re.compile(r"https?://\S+|www\.\S+")


def ekran_metni(metin: str) -> str:
    """Ekranda gösterilecek metin: markdown işaretleri ve emojiler atılır."""
    metin = _EMOJI.sub("", metin)
    metin = re.sub(r"\*\*|__|`+|^#+\s*", "", metin, flags=re.MULTILINE)
    metin = re.sub(r"(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", metin)
    metin = re.sub(r"^\s*[-•*]\s+", "", metin, flags=re.MULTILINE)
    return metin


def konusma_metni(metin: str) -> str:
    """Seslendirilecek metin."""
    metin = ekran_metni(metin)
    metin = _URL.sub("bağlantı", metin)
    metin = re.sub(r"%\s?(\d+(?:[.,]\d+)?)", r"yüzde \1", metin)
    metin = re.sub(r"(\d)\s?°C", r"\1 derece", metin)
    metin = metin.replace("°", " derece").replace("&", " ve ")
    metin = re.sub(r"[#*_~|<>\[\]{}]", " ", metin)
    return " ".join(metin.split())


def ad_kaydedilebilir(ad: str) -> str:
    return _ad_temizle(ad)


def simdi():
    return datetime.now()
