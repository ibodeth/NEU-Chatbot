"""llama.cpp (llama-server) istemcisi.

beyin.Ollama ile aynı arayüzü sunar (modeller, model_var_mi, isit, gom, bosalt, akis);
böylece asistan akışı motor değiştiğinde bozulmaz. Sunucu OpenAI uyumlu uçlar verir.
"""
import json
import queue
import threading
import time
import urllib.error
import urllib.request

from beyin import OllamaHatasi

_ACICI = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _DusunceAyiklayici:
    """Qwen'in <think>...</think> bloğunu akıştan çıkarır (sesli asistan sessiz düşünmeli)."""

    def __init__(self):
        self._tampon = ""
        self._icinde = False

    def besle(self, parca: str) -> str:
        s = self._tampon + parca
        self._tampon = ""
        cikti = []
        while s:
            if self._icinde:
                i = s.find("</think>")
                if i < 0:
                    self._tampon = s[-8:] if len(s) > 8 else s
                    return "".join(cikti)
                s = s[i + len("</think>"):]
                self._icinde = False
                continue
            i = s.find("<think>")
            if i < 0:
                # etiketin yarısı gelmiş olabilir
                for n in range(7, 0, -1):
                    if s.endswith("<think>"[:n]):
                        cikti.append(s[:-n])
                        self._tampon = s[-n:]
                        return "".join(cikti)
                cikti.append(s)
                return "".join(cikti)
            cikti.append(s[:i])
            s = s[i + len("<think>"):]
            self._icinde = True
        return "".join(cikti)


class LlamaCpp:
    motor = "llamacpp"

    def __init__(self, adres_getir, ctx_getir=None, kv_getir=None):
        self._adres_getir = adres_getir
        self._ctx_getir = ctx_getir or (lambda: 8192)
        self._kv_getir = kv_getir or (lambda: "q8_0")

    # ------------------------------------------------------------------ yardımcı
    def _url(self, yol):
        return self._adres_getir().rstrip("/") + yol

    def _istek(self, yol, veri):
        return urllib.request.Request(
            self._url(yol), data=json.dumps(veri).encode("utf-8"),
            headers={"Content-Type": "application/json"})

    @staticmethod
    def _model_adi(veri):
        return veri.get("id") or veri.get("model") or ""

    # ------------------------------------------------------------------ Ollama arayüzü
    def modeller(self, zaman_asimi=3):
        try:
            with _ACICI.open(self._url("/v1/models"), timeout=zaman_asimi) as r:
                veri = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise OllamaHatasi("llama.cpp çalışmıyor") from e
        adlar = [self._model_adi(m) for m in veri.get("data", []) if self._model_adi(m)]
        return sorted(adlar) or ["yerel-model"]

    @staticmethod
    def model_var_mi(model, liste):
        if model in liste:
            return True
        return len(liste) == 1            # tek modelli sunucu: istenen tek model odur

    def isit(self, model, mesajlar, secenekler, keep_alive=None):
        istek = self._istek("/v1/chat/completions", {
            "model": model, "messages": mesajlar, "stream": False,
            "max_tokens": 1, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        })
        with _ACICI.open(istek, timeout=900) as r:
            r.read()

    def gom(self, model, metinler, keep_alive=None):
        istek = self._istek("/v1/embeddings", {"model": model, "input": list(metinler)})
        try:
            with _ACICI.open(istek, timeout=180) as r:
                veri = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise OllamaHatasi(f"llama.cpp embedding hatası ({e.code})") from e
        except (urllib.error.URLError, OSError) as e:
            raise OllamaHatasi("llama.cpp çalışmıyor") from e
        vektorler = [d.get("embedding") for d in veri.get("data", [])]
        if not vektorler or len(vektorler) != len(metinler) or any(v is None for v in vektorler):
            raise OllamaHatasi("llama.cpp beklenen sayıda vektör döndürmedi")
        return vektorler

    def bosalt(self, model):
        """llama-server modeli bellekte tutar; uygulama kapanırken süreç durdurulur."""

    def akis(self, model, mesajlar, secenekler, iptal: threading.Event, keep_alive=None):
        secenekler = secenekler or {}
        govde = {
            "model": model,
            "messages": mesajlar,
            "stream": True,
            "temperature": secenekler.get("temperature", 0.7),
            "top_p": secenekler.get("top_p", 0.9),
            "max_tokens": secenekler.get("num_predict", 220),
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        kuyruk = queue.Queue()
        kutu = {}

        def uretici():
            try:
                yanit = _ACICI.open(self._istek("/v1/chat/completions", govde), timeout=900)
                kutu["yanit"] = yanit
                ayikla = _DusunceAyiklayici()
                neden = "stop"
                with yanit:
                    for satir in yanit:
                        if iptal.is_set():
                            break
                        satir = satir.strip()
                        if not satir or not satir.startswith(b"data:"):
                            continue
                        govde_s = satir[5:].strip()
                        if govde_s == b"[DONE]":
                            break
                        try:
                            veri = json.loads(govde_s.decode("utf-8"))
                        except ValueError:
                            continue
                        if veri.get("error"):
                            kuyruk.put(("hata", OllamaHatasi(str(veri["error"]))))
                            return
                        secim = (veri.get("choices") or [{}])[0]
                        parca = (secim.get("delta") or {}).get("content") or ""
                        if parca:
                            temiz = ayikla.besle(parca)
                            if temiz:
                                kuyruk.put(("parca", temiz))
                        if secim.get("finish_reason"):
                            neden = secim["finish_reason"]
                kalan = ayikla.besle("")
                if kalan and not iptal.is_set():
                    kuyruk.put(("parca", kalan))
                kuyruk.put(("son", "iptal" if iptal.is_set() else neden))
            except urllib.error.HTTPError as e:
                try:
                    govde_s = e.read().decode("utf-8", "replace")[:300]
                except Exception:
                    govde_s = ""
                kuyruk.put(("hata", OllamaHatasi(f"llama.cpp hatası ({e.code}): {govde_s}")))
            except (urllib.error.URLError, ConnectionError) as e:
                kuyruk.put(("hata", OllamaHatasi(f"llama.cpp sunucusuna ulaşılamadı: {e}")))
            except Exception as e:
                if iptal.is_set():
                    kuyruk.put(("son", "iptal"))
                else:
                    kuyruk.put(("hata", OllamaHatasi(f"llama.cpp bağlantı hatası: {e}")))

        threading.Thread(target=uretici, daemon=True, name="llamacpp-akis").start()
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


def bekle(hazir_fn, saniye=120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < saniye:
        if hazir_fn():
            return True
        time.sleep(0.5)
    return False
