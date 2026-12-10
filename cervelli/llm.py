"""Cervello 4 (Fase 6): un modello linguistico scrive le regole del mondo come codice Python.

Il modello vede le transizioni come disegni ASCII (nessuna feature scelta da noi) e scrive
`step(griglia, tasca, azione) -> (griglia, tasca)`. Il codice gira nel recinto (recinto.py) e vale
solo se spiega TUTTE le transizioni viste; altrimenti si rimandano al modello fino a 5 controesempi,
per al massimo 3 giri di correzione.

Insieme di programmi: fino a `n_programmi` programmi diversi che spiegano tutti i dati. Previsione =
maggioranza, incertezza = 1 - quota della risposta più frequente (come comitato, alberi e reti).
Il modello si chiama solo quando serve: per la prima stesura (dopo `prime` transizioni), quando un
programma viene smentito e ne restano troppo pochi, e mai oltre `max_chiamate` chiamate per corsa.

Simboli anonimi (esperimento 6b): gli oggetti diventano lettere senza significato e la tasca un
"contatore"; il prompt non dice cosa sono.
"""
from __future__ import annotations

import random
import re

from mondo import AZIONI, Stato, disegna

from recinto import Programma

from .base import Transizione, WorldModel

NOMI = {"#": "muro", ".": "vuoto", "A": "agente", "B": "blocco", "K": "chiave", "D": "porta"}
ANONIMI = {"#": "X", ".": ".", "A": "P", "B": "Q", "K": "M", "D": "Z"}
MAX_ESEMPI, MAX_CONTROESEMPI, MAX_CORREZIONI = 30, 5, 3

ISTRUZIONI = """Stai studiando un piccolo mondo a griglia che cambia in risposta a delle azioni. Non conosci le regole:
devi scoprirle dagli esempi osservati.

{legenda}
La griglia è una lista di stringhe, una per riga, dall'alto verso il basso. Le azioni sono "su" (verso la riga
precedente), "giu" (verso la riga successiva), "sinistra" e "destra". {nome_tasca} è un numero intero.

Scrivi in Python una funzione

    def step(griglia, {var_tasca}, azione):
        ...
        return nuova_griglia, {var_nuova}

che, data la griglia prima della mossa, {art_tasca} e l'azione, restituisce la griglia dopo la mossa e {art_nuova}.
La funzione deve spiegare TUTTI gli esempi qui sotto e deve valere per griglie di qualsiasi dimensione.
Usa solo la libreria standard. Rispondi con un solo riquadro ```python``` che contiene il codice."""

LEGENDA_NOMI = """Simboli: "#" muro, "." casella vuota, "A" agente, "B" blocco, "K" chiave, "D" porta.
La tasca dell'agente conta le chiavi che ha con sé."""
LEGENDA_ANONIMA = """Simboli che compaiono nella griglia: "X", ".", "P", "Q", "M", "Z". Non sai cosa rappresentano.
Lo stato comprende anche un contatore."""


def _estrai_codice(testo: str) -> str:
    blocchi = re.findall(r"```(?:python|py)?\s*\n(.*?)```", testo, re.S)
    if blocchi:
        return blocchi[-1]
    return testo if "def step" in testo else ""


MAX_MEMO = 20000  # stati ricordati con le previsioni dei programmi


class CervelloLLM(WorldModel):
    def __init__(self, seme: int = 0, modello=None, anonimi: bool = False, n_programmi: int = 3,
                 prime: int = 20, max_chiamate: int = 60):
        self.rng = random.Random(seme)
        self.modello = modello
        self.anonimi = anonimi
        self.mappa = ANONIMI if anonimi else {c: c for c in NOMI}
        self.inversa = {v: k for k, v in self.mappa.items()}
        self.n_programmi = n_programmi
        self.prime = prime
        self.max_chiamate = max_chiamate
        self.osservati: dict[tuple, Transizione] = {}  # caso distinto -> transizione
        self.programmi: list[Programma] = []
        self.versione = 0
        self.stesure = 0       # codici ricevuti dal modello
        self.scartate = 0      # codici che alla prima verifica non spiegavano tutti i dati
        self.passo = 0
        self.eventi = []       # (passo, cosa, dettagli)
        self._memo = {}

    # ------------------------------------------------------------ codifica
    def _righe(self, stato: Stato) -> tuple:
        testo = disegna(stato).split("\n")
        righe = [r for r in testo if not r.startswith("tasca:")]
        return tuple("".join(self.mappa[c] for c in r) for r in righe)

    def _caso(self, stato: Stato, azione: str) -> tuple:
        return (self._righe(stato), stato.tasca, azione)

    def _stato_da(self, prima: Stato, righe, tasca):
        """Lo Stato descritto dalle righe prodotte da un programma; None se non è valido."""
        try:
            if len(righe) != prima.altezza or any(len(r) != prima.larghezza for r in righe) or tasca < 0:
                return None
            muri, blocchi, chiavi, porte, agenti = set(), set(), set(), set(), []
            for y, r in enumerate(righe):
                for x, c in enumerate(r):
                    c = self.inversa.get(c)
                    if c is None:
                        return None
                    {"#": muri, "B": blocchi, "K": chiavi, "D": porte}.get(c, set()).add((x, y)) if c in "#BKD" else None
                    if c == "A":
                        agenti.append((x, y))
            if len(agenti) != 1:
                return None
            return Stato(prima.larghezza, prima.altezza, agenti[0], frozenset(muri), frozenset(blocchi),
                         frozenset(chiavi), frozenset(porte), int(tasca))
        except Exception:
            return None

    # ------------------------------------------------------------ prompt
    def _testo_transizione(self, t: Transizione, i: int) -> str:
        nome = "contatore" if self.anonimi else "tasca"
        return (f"Esempio {i}: azione = {t.azione}, {nome} prima = {t.prima.tasca}\nprima:\n"
                + "\n".join(self._righe(t.prima)) + f"\ndopo ({nome} = {t.dopo.tasca}):\n"
                + "\n".join(self._righe(t.dopo)))

    def _istruzioni(self) -> str:
        if self.anonimi:
            return ISTRUZIONI.format(legenda=LEGENDA_ANONIMA, nome_tasca="Il contatore", var_tasca="contatore",
                                     var_nuova="nuovo_contatore", art_tasca="il contatore",
                                     art_nuova="il nuovo contatore")
        return ISTRUZIONI.format(legenda=LEGENDA_NOMI, nome_tasca="La tasca", var_tasca="tasca",
                                 var_nuova="nuova_tasca", art_tasca="la tasca", art_nuova="la nuova tasca")

    def _scegli_esempi(self, primi: list[Transizione]) -> list[Transizione]:
        """Fino a MAX_ESEMPI transizioni distinte: prima quelle date, poi le altre a turno tra gruppi
        con 'firme' diverse (l'agente si è mosso? quante caselle sono cambiate? la tasca è cambiata?).
        La firma è generica: non usa le feature del simbolico."""
        scelte = list(primi)[:MAX_ESEMPI]
        gruppi: dict[tuple, list] = {}
        for t in self.osservati.values():
            if t in scelte:
                continue
            prima, dopo = self._righe(t.prima), self._righe(t.dopo)
            cambiate = sum(a != b for r1, r2 in zip(prima, dopo) for a, b in zip(r1, r2))
            firma = (t.prima.agente != t.dopo.agente, cambiate, t.dopo.tasca - t.prima.tasca)
            gruppi.setdefault(firma, []).append(t)
        liste = [self.rng.sample(v, len(v)) for _, v in sorted(gruppi.items(), key=lambda kv: str(kv[0]))]
        while len(scelte) < MAX_ESEMPI and any(liste):
            for lista in liste:
                if lista and len(scelte) < MAX_ESEMPI:
                    scelte.append(lista.pop())
        return scelte

    def _controesempi(self, programma: Programma) -> list[tuple[Transizione, str]]:
        """Le transizioni viste che il programma sbaglia, con la sua previsione (testo)."""
        casi = list(self.osservati)
        risultati = programma.esegui(casi)
        sbagliati = []
        for caso, r in zip(casi, risultati):
            t = self.osservati[caso]
            if r is None:
                sbagliati.append((t, "un errore (eccezione, tempo scaduto o risultato non valido)"))
            elif self._stato_da(t.prima, r[0], r[1]) != t.dopo:
                nome = "contatore" if self.anonimi else "tasca"
                sbagliati.append((t, "\n" + "\n".join(r[0]) + f"\n({nome} = {r[1]})"))
        return sbagliati

    # ------------------------------------------------------------ dialogo col modello
    def _chiama(self, messaggi, temperatura):
        if self.modello is None or self.modello.chiamate >= self.max_chiamate:
            return None
        return self.modello.chiedi(messaggi, temperatura)

    def _stesura(self, temperatura: float, primi: list[Transizione], base: Programma | None = None):
        """Chiede un programma (o la correzione di `base`) e lo corregge finché spiega tutti i dati.
        Restituisce il Programma valido oppure None."""
        esempi = self._scegli_esempi(primi)
        prompt = self._istruzioni() + "\n\n" + "\n\n".join(self._testo_transizione(t, i + 1) for i, t in enumerate(esempi))
        messaggi = [("utente", prompt)]
        if base is not None:
            messaggi += [("modello", f"```python\n{base.codice}\n```")]
            messaggi += [("utente", self._testo_correzione(self._controesempi(base)))]
        for giro in range(MAX_CORREZIONI + 1):
            risposta = self._chiama(messaggi, temperatura)
            if risposta is None:
                return None
            codice = _estrai_codice(risposta)
            self.stesure += 1
            p = Programma(codice)
            sbagliati = self._controesempi(p) if p.valido else [(None, p.errore)]
            if giro == 0 and sbagliati:
                self.scartate += 1
            if not sbagliati:
                return p
            p.chiudi()
            if giro == MAX_CORREZIONI:
                return None
            messaggi += [("modello", f"```python\n{codice}\n```"), ("utente", self._testo_correzione(sbagliati))]
        return None

    def _testo_correzione(self, sbagliati) -> str:
        if sbagliati and sbagliati[0][0] is None:
            return (f"Il codice non si può eseguire: {sbagliati[0][1]}\n"
                    "Correggi e rispondi di nuovo con un solo riquadro ```python```.")
        righe = [f"La tua funzione sbaglia {len(sbagliati)} delle {len(self.osservati)} transizioni osservate. Alcune:"]
        for i, (t, previsto) in enumerate(sbagliati[:MAX_CONTROESEMPI]):
            righe.append(self._testo_transizione(t, i + 1) + f"\nla tua funzione invece dà: {previsto}")
        righe.append("Correggi la funzione perché spieghi tutte le transizioni. Rispondi con un solo riquadro ```python```.")
        return "\n\n".join(righe)

    def _completa_insieme(self, nuove: list[Transizione]):
        """Porta l'insieme di programmi alla dimensione voluta, chiamando il modello solo se serve."""
        if len(self.osservati) < self.prime:
            return
        cambiato = False
        if not self.programmi:
            p = self._stesura(0.2, nuove, base=getattr(self, "_ultimo_smentito", None))
            if p is not None:
                self.programmi.append(p)
                self.eventi.append((self.passo, "programma", self.modello.chiamate if self.modello else 0))
                cambiato = True
        tentativi = 0
        while self.programmi and len(self.programmi) < self.n_programmi and tentativi < self.n_programmi:
            tentativi += 1
            p = self._stesura(1.0, nuove)
            if p is None:
                break
            if all(p.codice != q.codice for q in self.programmi):
                self.programmi.append(p)
                cambiato = True
        # se il modello non ha dato abbastanza programmi diversi non si insiste: si riprova solo
        # quando un programma viene smentito
        self._saturo = bool(self.programmi) and len(self.programmi) < self.n_programmi
        if cambiato:
            self.versione += 1
            self._memo = {}

    # ------------------------------------------------------------ interfaccia dei cervelli
    def update(self, transizioni: list[Transizione]) -> None:
        nuove = []
        for t in transizioni:
            self.passo += 1
            caso = self._caso(t.prima, t.azione)
            if caso not in self.osservati:
                self.osservati[caso] = t
                nuove.append(t)
        if not nuove:
            return
        if self.programmi:
            casi = [self._caso(t.prima, t.azione) for t in nuove]
            rimasti = []
            for p in self.programmi:
                ris = p.esegui(casi)
                if all(r is not None and self._stato_da(t.prima, r[0], r[1]) == t.dopo for t, r in zip(nuove, ris)):
                    rimasti.append(p)
                else:
                    if getattr(self, "_ultimo_smentito", None) is not None:
                        self._ultimo_smentito.chiudi()
                    self._ultimo_smentito = p
            if len(rimasti) != len(self.programmi):
                self.eventi.append((self.passo, "smentiti", len(self.programmi) - len(rimasti)))
                self.programmi = rimasti
                self._saturo = False
                self.versione += 1
                self._memo = {}
        # si richiama il modello se non c'è nessun programma, o se ne è rimasto uno solo (serve il disaccordo)
        if not self.programmi or (len(self.programmi) < min(2, self.n_programmi)
                                  and not getattr(self, "_saturo", False)):
            self._completa_insieme(nuove)

    def _voti(self, stato: Stato):
        """Per ciascuna azione: lista delle previsioni (Stato o None) dei programmi."""
        k = (stato, self.versione)
        v = self._memo.get(k)
        if v is None:
            self.precalcola([stato])
            v = self._memo[k]
        return v

    def precalcola(self, stati) -> None:
        nuovi = list(dict.fromkeys(s for s in stati if (s, self.versione) not in self._memo))
        if not nuovi:
            return
        if len(self._memo) + len(nuovi) > MAX_MEMO:  # la pianificazione visita moltissimi stati: si svuota
            self._memo = {}
        casi = [self._caso(s, a) for s in nuovi for a in AZIONI]
        per_programma = [p.esegui(casi) for p in self.programmi]
        for i, s in enumerate(nuovi):
            voti = {}
            for j, a in enumerate(AZIONI):
                voti[a] = [None if r[i * 4 + j] is None else self._stato_da(s, *r[i * 4 + j]) for r in per_programma]
            self._memo[(s, self.versione)] = voti

    def _decidi(self, stato, azione):
        voti = [v for v in self._voti(stato)[azione]]
        conti = {}
        for v in voti:
            if v is not None:
                conti[v] = conti.get(v, 0) + 1
        return voti, conti

    def predict(self, stato: Stato, azione: str) -> Stato:
        if not self.programmi:
            return stato
        _, conti = self._decidi(stato, azione)
        if not conti:
            return stato
        return max(conti.items(), key=lambda kv: kv[1])[0]

    def uncertainty(self, stato: Stato, azione: str) -> float:
        if not self.programmi:
            return 1.0
        voti, conti = self._decidi(stato, azione)
        return 1 - (max(conti.values()) if conti else 0) / len(voti)

    def successori_ottimisti(self, stato: Stato, azione: str, ignoto: bool = False) -> list[Stato]:
        if not self.programmi:
            return [stato]
        _, conti = self._decidi(stato, azione)
        ordinati = [s for s, _ in sorted(conti.items(), key=lambda kv: -kv[1])]
        return ordinati or [stato]

    def chiudi(self):
        for p in self.programmi:
            p.chiudi()

    def codici(self) -> list[str]:
        return [p.codice for p in self.programmi]
