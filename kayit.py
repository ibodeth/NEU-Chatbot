"""Tüm soru ve cevapları sırayla dosyaya yazar.

kayitlar/sohbet_kaydi.txt    -> okunması kolay döküm (Not Defteri ile açılır)
kayitlar/sohbet_kaydi.jsonl  -> aynı kayıtlar, satır başına bir JSON (programlar için)
"""
import json
import threading
from datetime import datetime

from ayarlar import KAYITLAR
from zaman import tarih_saat_metni

TXT = KAYITLAR / "sohbet_kaydi.txt"
JSONL = KAYITLAR / "sohbet_kaydi.jsonl"


def tr_buyuk(metin: str) -> str:
    return metin.replace("i", "İ").replace("ı", "I").upper()


def _satir_sayisi(yol):
    try:
        with open(yol, "rb") as f:
            return sum(1 for satir in f if satir.strip())
    except OSError:
        return 0


def bilgi_etiketi(bilgi):
    """Madde listesini kısa yazıya çevirir: "isletmede_mesleki_egitim_sss 25, 26; kosb_myo_web_sitesi 20"."""
    dosyalar = []
    for b in bilgi:
        if b["dosya"] not in dosyalar:
            dosyalar.append(b["dosya"])
    return "; ".join(f'{d.rsplit(".", 1)[0]} ' + ", ".join(str(b["no"]) for b in bilgi if b["dosya"] == d)
                     for d in dosyalar)


class Kayit:
    def __init__(self):
        KAYITLAR.mkdir(parents=True, exist_ok=True)
        self._kilit = threading.Lock()
        self._sira = _satir_sayisi(JSONL)   # dosyadaki son sıra numarası
        self._oturum_id = None
        self._oturum_baslik_yazildi = False
        self._oturum_tur = 0

    @property
    def oturum_acik(self):
        return self._oturum_id is not None

    def oturum_baslat(self):
        with self._kilit:
            if self._oturum_id is None:
                self._oturum_id = datetime.now().strftime("%Y%m%d-%H%M%S")
                self._oturum_baslik_yazildi = False
                self._oturum_tur = 0
            return self._oturum_id

    def oturum_bitir(self):
        with self._kilit:
            if self._oturum_id is None:
                return
            if self._oturum_baslik_yazildi:
                simdi = datetime.now()
                self._txt_ekle(
                    f"--- Sohbet bitti: {simdi:%H:%M:%S} "
                    f"({self._oturum_tur} soru-cevap) ---\n\n"
                )
            self._oturum_id = None
            self._oturum_baslik_yazildi = False

    def yaz(self, soru, cevap, kaynak, asistan_adi, soru_zamani, cevap_zamani,
            kesildi=False, sure_sn=None, bilgi=None):
        """Bir soru-cevap çiftini iki dosyaya da sırayla ekler.

        bilgi: cevap için bakılan bilgi bankası maddeleri [{"no", "dosya", "soru"}].
        """
        with self._kilit:
            if self._oturum_id is None:
                self._oturum_id = datetime.now().strftime("%Y%m%d-%H%M%S")
                self._oturum_baslik_yazildi = False
                self._oturum_tur = 0
            if not self._oturum_baslik_yazildi:
                cizgi = "=" * 60
                self._txt_ekle(
                    f"{cizgi}\nSohbet başladı: {tarih_saat_metni(soru_zamani)}\n{cizgi}\n\n"
                )
                self._oturum_baslik_yazildi = True

            self._sira += 1
            self._oturum_tur += 1
            cevap_metni = cevap.strip() if cevap.strip() else "(cevap yok)"
            if kesildi:
                cevap_metni += "  [yarıda kesildi]"
            etiket = "SEN (yazı)" if kaynak == "yazi" else "SEN"
            girinti = " " * (len(str(self._sira)) + 3)
            bilgi_satiri = ""
            if bilgi:
                bilgi_satiri = f"{girinti}          (bakılan bilgi maddeleri: {bilgi_etiketi(bilgi)})\n"
            self._txt_ekle(
                f"[{self._sira}] {soru_zamani:%H:%M:%S}  {etiket}: {soru.strip()}\n"
                f"{girinti}{cevap_zamani:%H:%M:%S}  {tr_buyuk(asistan_adi)}: {cevap_metni}\n"
                f"{bilgi_satiri}\n"
            )
            kayit = {
                "sira": self._sira,
                "oturum": self._oturum_id,
                "soru_zamani": soru_zamani.isoformat(timespec="seconds"),
                "cevap_zamani": cevap_zamani.isoformat(timespec="seconds"),
                "kaynak": kaynak,
                "soru": soru.strip(),
                "cevap": cevap.strip(),
                "kesildi": bool(kesildi),
            }
            if sure_sn is not None:
                kayit["sure_sn"] = round(float(sure_sn), 2)
            if bilgi:
                kayit["bilgi"] = [{"dosya": b["dosya"], "no": b["no"]} for b in bilgi]
            with open(JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
            return self._sira

    @staticmethod
    def _txt_ekle(metin):
        with open(TXT, "a", encoding="utf-8") as f:
            f.write(metin)
