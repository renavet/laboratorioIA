"""Fase 6: interfaccia unica verso i modelli linguistici.

Ogni modello ha `chiedi(messaggi, temperatura) -> testo`, dove messaggi è una lista di
(ruolo, testo) con ruolo "utente" o "modello", e tiene il conto di chiamate, token e secondi.

- Gemini: API REST di Google (chiave nella variabile d'ambiente GEMINI_API_KEY). Solo libreria standard.
- Groq e Mistral (Fase 9e): API compatibili con quella di OpenAI (GROQ_API_KEY, MISTRAL_API_KEY; modello in
  GROQ_MODEL / MISTRAL_MODEL).
- Finto: risposte preparate, per i test (nessuna rete).
"""
from __future__ import annotations

import json
import os
import sys
import re
import time
import urllib.error
import urllib.request


class QuotaEsaurita(RuntimeError):
    """La quota giornaliera del modello è finita: inutile aspettare ore, la corsa va interrotta."""


ATTESA_MASSIMA = 900  # secondi: un'attesa più lunga chiesta dal server vuol dire quota giornaliera finita


class Modello:
    def __init__(self):
        self.chiamate = 0
        self.token_ingresso = 0
        self.token_uscita = 0
        self.secondi = 0.0

    def conti(self) -> dict:
        return {"chiamate": self.chiamate, "token_ingresso": self.token_ingresso,
                "token_uscita": self.token_uscita, "secondi": round(self.secondi, 1),
                "errori": getattr(self, "errori", 0)}


class Finto(Modello):
    """Restituisce in ordine le risposte date (l'ultima si ripete). Ricorda i prompt ricevuti."""

    def __init__(self, risposte):
        super().__init__()
        self.risposte = list(risposte)
        self.ricevuti = []

    def chiedi(self, messaggi, temperatura=0.0):
        self.ricevuti.append(messaggi)
        self.chiamate += 1
        i = min(self.chiamate - 1, len(self.risposte) - 1)
        r = self.risposte[i]
        return r(messaggi) if callable(r) else r


def _diario(riga):
    """Righe di servizio su stderr (si vedono nel log di GitHub Actions); GEMINI_DIARIO=0 le spegne."""
    if os.environ.get("GEMINI_DIARIO", "1") != "0":
        print(time.strftime("%H:%M:%S"), riga, file=sys.stderr, flush=True)


class Gemini(Modello):
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"

    def __init__(self, modello=None, chiave=None, intervallo=None, tentativi=8):
        super().__init__()
        self.modello = modello or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.chiave = chiave or os.environ["GEMINI_API_KEY"]
        self.intervallo = float(intervallo if intervallo is not None else os.environ.get("GEMINI_INTERVALLO", "5"))
        self.tentativi = tentativi
        self._ultima = 0.0

    def chiedi(self, messaggi, temperatura=0.0):
        corpo = {"contents": [{"role": "user" if r == "utente" else "model", "parts": [{"text": t}]}
                              for r, t in messaggi],
                 "generationConfig": {"temperature": temperatura}}
        dati = json.dumps(corpo).encode()
        attesa = 10.0
        for tentativo in range(self.tentativi):
            pausa = self._ultima + self.intervallo - time.time()
            if pausa > 0:
                time.sleep(pausa)
            t0 = time.time()
            self._ultima = t0
            req = urllib.request.Request(self.URL.format(self.modello), data=dati, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "x-goog-api-key": self.chiave})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    risposta = json.loads(r.read())
            except urllib.error.HTTPError as e:
                testo = e.read().decode(errors="replace")
                self.errori = getattr(self, "errori", 0) + 1
                _diario(f"Gemini {e.code} dopo {time.time() - t0:.0f} s: {' '.join(testo.split())[:1500]}")
                if e.code in (429, 500, 502, 503, 504) and tentativo < self.tentativi - 1:
                    m = re.search(r'"retryDelay":\s*"(\d+)', testo)
                    ritardo = float(m.group(1)) if m else 0
                    if e.code == 429 and ("PerDay" in testo or ritardo > ATTESA_MASSIMA):
                        raise QuotaEsaurita(f"quota giornaliera esaurita: {' '.join(testo.split())[:500]}") from None
                    time.sleep(max(attesa, float(m.group(1)) + 1 if m else 0))
                    attesa = min(attesa * 2, 300)
                    continue
                raise RuntimeError(f"Gemini {e.code}: {testo[:500]}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                self.errori = getattr(self, "errori", 0) + 1
                _diario(f"Gemini irraggiungibile: {e}")
                if tentativo < self.tentativi - 1:
                    time.sleep(attesa)
                    attesa = min(attesa * 2, 300)
                    continue
                raise RuntimeError(f"Gemini irraggiungibile: {e}") from None
            self.secondi += time.time() - t0
            self.chiamate += 1
            uso = risposta.get("usageMetadata", {})
            self.token_ingresso += uso.get("promptTokenCount", 0)
            self.token_uscita += uso.get("candidatesTokenCount", 0) + uso.get("thoughtsTokenCount", 0)
            _diario(f"chiamata {self.chiamate}: {time.time() - t0:.0f} s, token {uso.get('promptTokenCount', 0)} + "
                    f"{uso.get('candidatesTokenCount', 0)} (pensiero {uso.get('thoughtsTokenCount', 0)})")
            try:
                parti = risposta["candidates"][0]["content"]["parts"]
            except (KeyError, IndexError):
                return ""
            return "".join(p.get("text", "") for p in parti if not p.get("thought"))
        raise RuntimeError("Gemini: troppi tentativi")


class CompatibileOpenAI(Modello):
    """Chat completions in stile OpenAI (Groq, Mistral). Un 429 che parla di limite giornaliero ferma la corsa."""
    URL = ""
    CHIAVE = ""
    VAR_MODELLO, MODELLO = "", ""

    def __init__(self, modello=None, chiave=None, intervallo=None, tentativi=8):
        super().__init__()
        self.modello = modello or os.environ.get(self.VAR_MODELLO, self.MODELLO)
        self.chiave = chiave or os.environ[self.CHIAVE]
        self.intervallo = float(intervallo if intervallo is not None else os.environ.get("LLM_INTERVALLO", "5"))
        self.tentativi = tentativi
        self._ultima = 0.0

    def chiedi(self, messaggi, temperatura=0.0):
        corpo = {"model": self.modello, "temperature": temperatura,
                 "messages": [{"role": "user" if r == "utente" else "assistant", "content": t} for r, t in messaggi]}
        dati = json.dumps(corpo).encode()
        attesa = 10.0
        for tentativo in range(self.tentativi):
            pausa = self._ultima + self.intervallo - time.time()
            if pausa > 0:
                time.sleep(pausa)
            t0 = time.time()
            self._ultima = t0
            req = urllib.request.Request(self.URL, data=dati, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {self.chiave}"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    risposta = json.loads(r.read())
            except urllib.error.HTTPError as e:
                testo = e.read().decode(errors="replace")
                self.errori = getattr(self, "errori", 0) + 1
                nome = type(self).__name__
                _diario(f"{nome} {e.code} dopo {time.time() - t0:.0f} s: {' '.join(testo.split())[:1500]}")
                if e.code in (429, 500, 502, 503, 504) and tentativo < self.tentativi - 1:
                    ritardo = float(e.headers.get("retry-after") or 0)
                    if e.code == 429 and ("per day" in testo.lower() or ritardo > ATTESA_MASSIMA):
                        raise QuotaEsaurita(f"quota giornaliera esaurita: {' '.join(testo.split())[:500]}") from None
                    time.sleep(max(attesa, ritardo + 1))
                    attesa = min(attesa * 2, 300)
                    continue
                raise RuntimeError(f"{nome} {e.code}: {testo[:500]}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                self.errori = getattr(self, "errori", 0) + 1
                _diario(f"{type(self).__name__} irraggiungibile: {e}")
                if tentativo < self.tentativi - 1:
                    time.sleep(attesa)
                    attesa = min(attesa * 2, 300)
                    continue
                raise RuntimeError(f"{type(self).__name__} irraggiungibile: {e}") from None
            self.secondi += time.time() - t0
            self.chiamate += 1
            uso = risposta.get("usage", {})
            self.token_ingresso += uso.get("prompt_tokens", 0)
            self.token_uscita += uso.get("completion_tokens", 0)
            _diario(f"chiamata {self.chiamate}: {time.time() - t0:.0f} s, token {uso.get('prompt_tokens', 0)} + "
                    f"{uso.get('completion_tokens', 0)}")
            try:
                return risposta["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError):
                return ""
        raise RuntimeError(f"{type(self).__name__}: troppi tentativi")


class Groq(CompatibileOpenAI):
    URL = "https://api.groq.com/openai/v1/chat/completions"
    CHIAVE, VAR_MODELLO, MODELLO = "GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-120b"


class Mistral(CompatibileOpenAI):
    URL = "https://api.mistral.ai/v1/chat/completions"
    CHIAVE, VAR_MODELLO, MODELLO = "MISTRAL_API_KEY", "MISTRAL_MODEL", "mistral-medium-latest"


def crea(nome: str, **kw) -> Modello:
    if nome == "gemini":
        return Gemini(**kw)
    if nome == "groq":
        return Groq(**kw)
    if nome == "mistral":
        return Mistral(**kw)
    raise ValueError(f"modello linguistico sconosciuto: {nome!r}")
