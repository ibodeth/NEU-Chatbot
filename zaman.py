"""Bilgisayarın dil ayarından bağımsız Türkçe tarih/saat metinleri."""
from datetime import datetime

AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
         "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]


def tarih_saat_metni(z: datetime = None) -> str:
    z = z or datetime.now()
    return f"{z.day} {AYLAR[z.month - 1]} {z.year} {GUNLER[z.weekday()]}, saat {z:%H:%M}"
