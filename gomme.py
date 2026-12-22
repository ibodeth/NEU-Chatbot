"""Anlam vektörleri (embedding): Ollama'daki embeddinggemma, yerel harrier-oss-v1-0.6b (ONNX)
ya da TÜBİTAK Bilge-embedding-1B (llama.cpp GGUF).

`bilgi.BilgiBankasi` bir `gomucu(model, metinler)` işlevi bekler. `Gomme` sınıfı seçilen modele
göre ilgili motora yönlendirir; sorgu/doküman ön ekleri `bilgi.py` tarafında uygulanır:
  - harrier: `Instruct: ... Query: `
  - bilge-embedding-1b: `Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: `

Dosyalar:
  - modeller\\gomme\\harrier\\model_q4f16.onnx (+ .onnx_data) ve tokenizer.json
  - modeller\\gomme\\bilge\\Bilge-embedding-1B-Q8_0.gguf (veya Q4_K_M / BF16 vb.)
"""
import json
import logging
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from ayarlar import VERI
from motorlar import MODEL_DIZIN

log = logging.getLogger("asistan.gomme")

HARRIER_DIZIN = MODEL_DIZIN / "gomme" / "harrier"
HARRIER_AD = "harrier-oss-v1-0.6b"
BILGE_DIZIN = MODEL_DIZIN / "gomme" / "bilge"
BILGE_AD = "bilge-embedding-1b"
BILGE_PORT = 11436
BILGE_ADRES = f"http://127.0.0.1:{BILGE_PORT}"
EOS_ID = 151643
_ACICI = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class GommeHatasi(Exception):
    pass


def harrier_var_mi() -> bool:
    return ((HARRIER_DIZIN / "model_q4f16.onnx").exists()
            and (HARRIER_DIZIN / "model_q4f16.onnx_data").exists()
            and (HARRIER_DIZIN / "tokenizer.json").exists())


def bilge_model_yolu():
    """modeller\\gomme\\bilge içindeki ilk uygun .gguf dosyası."""
    if not BILGE_DIZIN.is_dir():
        return None
    adaylar = sorted(BILGE_DIZIN.glob("*.gguf"), key=lambda p: p.stat().st_size, reverse=True)
    return adaylar[0] if adaylar else None


def bilge_var_mi() -> bool:
    return bilge_model_yolu() is not None


class BilgeGomme:
    """TÜBİTAK Bilge-embedding-1B (GGUF): llama-server --embedding üzerinde çalışır."""

    def __init__(self, port=BILGE_PORT):
        self._kilit = threading.Lock()
        self._port = port
        self._adres = f"http://127.0.0.1:{port}"
        self._surec = None
        self._gunluk = None
        self.cihaz = None
        self.bilgi = ""

    @property
    def hazir(self):
        return self._calisiyor_mu(1)

    def _calisiyor_mu(self, timeout=2):
        try:
            with _ACICI.open(self._adres + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def yukle(self, tercih="cpu", bekle_sn=90):
        with self._kilit:
            model = bilge_model_yolu()
            if model is None:
                raise GommeHatasi("Bilge-embedding-1B dosyası yok (modeller\\gomme\\bilge).")
            import llamacpp_yerel
            exe = llamacpp_yerel.exe_yolu()
            if exe is None:
                raise GommeHatasi("llama-server.exe bulunamadı.")
            if self._calisiyor_mu(1):
                self.cihaz = tercih
                self.bilgi = f"{model.stem} · {'Ekran kartı' if self.cihaz == 'gpu' else 'İşlemci'}"
                return self.bilgi
            self._durdur_ic()
            llamacpp_yerel._dll_yollari()
            VERI.mkdir(parents=True, exist_ok=True)
            self._gunluk = open(VERI / "bilge_gomme.log", "ab")
            ngl = 99 if tercih == "gpu" else 0
            komut = [
                str(exe), "--model", str(model), "--host", "127.0.0.1", "--port", str(self._port),
                "--embedding", "--ctx-size", "2048", "--batch-size", "512", "--ubatch-size", "512",
                "--n-gpu-layers", str(ngl), "--no-webui",
            ]
            if ngl == 0:
                komut += ["--threads", str(max(1, (os.cpu_count() or 4) - 1))]
            self._surec = subprocess.Popen(
                komut, cwd=str(exe.parent), env=dict(os.environ),
                stdin=subprocess.DEVNULL, stdout=self._gunluk, stderr=self._gunluk,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            t0 = time.monotonic()
            while time.monotonic() - t0 < bekle_sn:
                if self._surec.poll() is not None:
                    raise GommeHatasi(
                        f"Bilge embedding sunucusu kapandı (kod {self._surec.returncode}). "
                        f"Ayrıntı: veri\\bilge_gomme.log")
                if self._calisiyor_mu(1):
                    self.cihaz = "gpu" if ngl > 0 else "cpu"
                    self.bilgi = f"{model.stem} · {'Ekran kartı' if self.cihaz == 'gpu' else 'İşlemci'}"
                    log.info("Bilge-embedding-1B yüklendi: %s (port %d)", self.bilgi, self._port)
                    return self.bilgi
                time.sleep(0.3)
            self._durdur_ic()
            raise GommeHatasi(f"Bilge-embedding-1B {bekle_sn} sn içinde hazır olmadı.")

    def _durdur_ic(self):
        if self._surec is not None and self._surec.poll() is None:
            try:
                self._surec.terminate()
                self._surec.wait(timeout=6)
            except Exception:
                try:
                    self._surec.kill()
                except Exception:
                    pass
        self._surec = None
        if self._gunluk is not None:
            try:
                self._gunluk.close()
            except Exception:
                pass
            self._gunluk = None

    def bosalt(self):
        with self._kilit:
            self._durdur_ic()

    def gom(self, metinler):
        if not metinler:
            return []
        if not self._calisiyor_mu(1):
            self.yukle(self.cihaz or "cpu")
        govde = json.dumps({"input": [str(m) for m in metinler]}).encode("utf-8")
        istek = urllib.request.Request(
            self._adres + "/v1/embeddings", data=govde,
            headers={"Content-Type": "application/json"})
        try:
            with _ACICI.open(istek, timeout=180) as r:
                veri = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise GommeHatasi(f"Bilge-embedding-1B hatası: {e}") from e
        sirali = sorted(veri.get("data", []), key=lambda d: d.get("index", 0))
        vektorler = [d.get("embedding") for d in sirali]
        if len(vektorler) != len(metinler) or any(v is None for v in vektorler):
            raise GommeHatasi("Bilge-embedding-1B beklenen sayıda vektör döndürmedi")
        arr = np.asarray(vektorler, dtype=np.float32)
        norm = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
        return (arr / norm).astype(np.float32).tolist()


class Harrier:
    """harrier-oss-v1-0.6b ONNX: metin listesi -> 1024 boyutlu birim vektörler."""

    def __init__(self):
        self._kilit = threading.Lock()
        self._oturum = None
        self._tok = None
        self._girdi_adlari = []
        self._son_ad = None
        self.cihaz = None
        self.bilgi = ""

    @property
    def hazir(self):
        return self._oturum is not None

    def _eksik(self):
        eksik = []
        for ad in ("model_q4f16.onnx", "model_q4f16.onnx_data", "tokenizer.json"):
            if not (HARRIER_DIZIN / ad).exists():
                eksik.append(ad)
        return eksik

    def yukle(self, tercih="cpu"):
        eksik = self._eksik()
        if eksik:
            raise GommeHatasi("harrier dosyaları eksik (" + ", ".join(eksik) +
                              "). Bir kez internet açıkken `python indir.py gomme` çalıştır.")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(HARRIER_DIZIN / "tokenizer.json"))
        try:
            self._tok.no_padding()
            self._tok.no_truncation()
        except Exception:
            pass

        secenekler = ort.SessionOptions()
        secenekler.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        secenekler.intra_op_num_threads = max(1, min(4, (__import__("os").cpu_count() or 4) - 1))
        saglayici = ["CPUExecutionProvider"]
        if tercih == "gpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            saglayici = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._oturum = ort.InferenceSession(str(HARRIER_DIZIN / "model_q4f16.onnx"),
                                            secenekler, providers=saglayici)
        self._girdi_adlari = [g.name for g in self._oturum.get_inputs()]
        ciktilar = [c.name for c in self._oturum.get_outputs()]
        self._son_ad = ciktilar[0]
        self.cihaz = "gpu" if saglayici[0] == "CUDAExecutionProvider" else "cpu"
        self.bilgi = f"{HARRIER_DIZIN.name} · {'Ekran kartı' if self.cihaz == 'gpu' else 'İşlemci'}"
        try:
            self.gom(["merhaba"])
        except Exception:
            log.exception("harrier ısınma denemesi başarısız")
        log.info("harrier yüklendi: %s (girdiler: %s)", self.bilgi, ", ".join(self._girdi_adlari))
        return self.bilgi

    def bosalt(self):
        with self._kilit:
            self._oturum = None
            self._tok = None

    def gom(self, metinler):
        with self._kilit:
            if self._oturum is None:
                raise GommeHatasi("harrier modeli yüklenmedi")
            satirlar = [self._tok.encode(str(m)).ids + [EOS_ID] for m in metinler]
            if not satirlar:
                return []
            en_uzun = max(len(s) for s in satirlar)
            ids = np.full((len(satirlar), en_uzun), EOS_ID, dtype=np.int64)   # sağ dolgu
            maske = np.zeros((len(satirlar), en_uzun), dtype=np.int64)
            for i, s in enumerate(satirlar):
                ids[i, :len(s)] = s
                maske[i, :len(s)] = 1
            girdi = {"input_ids": ids, "attention_mask": maske}
            if "position_ids" in self._girdi_adlari:
                girdi["position_ids"] = np.arange(en_uzun, dtype=np.int64)[None].repeat(len(satirlar), 0)
            girdi = {k: v for k, v in girdi.items() if k in self._girdi_adlari}
            if "input_ids" not in girdi:
                raise GommeHatasi("harrier ONNX'inde input_ids girdisi yok")
            cikti = self._oturum.run(None, girdi)[0]
            if cikti.ndim == 3:                     # (n, L, d): son gerçek belirteci al
                son = maske.sum(axis=1) - 1
                vektorler = cikti[np.arange(len(satirlar)), son]
            else:                                   # (n, d): model zaten havuzlamış
                vektorler = cikti
        vektorler = np.asarray(vektorler, dtype=np.float32)
        norm = np.linalg.norm(vektorler, axis=1, keepdims=True) + 1e-9
        return (vektorler / norm).astype(np.float32).tolist()


class Gomme:
    """Bilgi bankasının beklediği `gom(model, metinler)` arayüzü: seçilen modele yönlendirir."""

    def __init__(self, ollama):
        self._ollama = ollama
        self._harrier = None
        self._bilge = None
        self._kilit = threading.Lock()

    @staticmethod
    def _harrier_mu(model: str) -> bool:
        return (model or "").split(":")[0] == HARRIER_AD

    @staticmethod
    def _bilge_mi(model: str) -> bool:
        return (model or "").split(":")[0] == BILGE_AD

    def harrier_yukle(self, tercih="cpu"):
        if self._harrier is not None and self._harrier.hazir:
            return self._harrier.bilgi
        with self._kilit:
            if self._harrier is None:
                self._harrier = Harrier()
            return self._harrier.yukle(tercih)

    def bilge_yukle(self, tercih="cpu"):
        if self._bilge is not None and self._bilge.hazir:
            return self._bilge.bilgi
        with self._kilit:
            if self._bilge is None:
                self._bilge = BilgeGomme()
            return self._bilge.yukle(tercih)

    def bosalt(self):
        with self._kilit:
            if self._bilge is not None:
                self._bilge.bosalt()
            if self._harrier is not None:
                self._harrier.bosalt()

    def kullanilabilir(self, model: str) -> bool:
        if self._harrier_mu(model):
            return harrier_var_mi()
        if self._bilge_mi(model):
            return bilge_var_mi()
        try:
            return __import__("beyin").Ollama.model_var_mi(model, self._ollama.modeller())
        except Exception:
            return False

    def gom(self, model, metinler):
        if self._harrier_mu(model):
            if self._harrier is None or not self._harrier.hazir:
                self.harrier_yukle()
            return self._harrier.gom(metinler)
        if self._bilge_mi(model):
            if self._bilge is None or not self._bilge.hazir:
                self.bilge_yukle()
            return self._bilge.gom(metinler)
        return self._ollama.gom(model, metinler)

    def bilgi(self, model: str) -> str:
        if self._harrier_mu(model):
            if self._harrier is not None and self._harrier.hazir:
                return self._harrier.bilgi
            return "harrier (yerel, hazır değil)"
        if self._bilge_mi(model):
            if self._bilge is not None and self._bilge.hazir:
                return self._bilge.bilgi
            return "Bilge-embedding-1B (yerel, hazır değil)"
        return "Ollama"


if __name__ == "__main__":
    import sys
    import time
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    h = Harrier()
    print(h.yukle())
    ornekler = ["İş yeri eğitimi kaç hafta sürer?",
                "Staj süresi ne kadar?",
                "Bugün hava çok güzel."]
    t0 = time.monotonic()
    v = np.array(h.gom(ornekler), dtype=np.float32)
    print("boyut:", v.shape, "süre: %.2f sn" % (time.monotonic() - t0))
    print("benzerlikler:", (v[:1] @ v.T).round(3).tolist())
