"""Fase 9e: un modello linguistico scrive le regole di Craftax come codice Python.

Il modello vede gli esempi come testo (la stessa situazione del simbolico 9: azione, casella bersaglio,
inventario a livelli 0-3, tavolo e fornace nelle 8 caselle attorno, dorme) e scrive
`esito(azione, davanti, inventario, tavolo_vicino, fornace_vicina, dorme) -> lista di cambiamenti`.
Il codice gira nel recinto della Fase 6 (processo separato con limiti di tempo e memoria).

Il cervello impara passivamente: l'esperimento chiama `controlla()` a passi fissi; se il programma in uso
sbaglia più di TOLLERANZA delle situazioni viste, si chiede un programma nuovo (o la correzione di quello in uso)
con fino a MAX_CORREZIONI giri di controesempi. Una situazione vista con più esiti (caso) è spiegata se il
programma dà uno di quelli.

Nomi anonimi: blocchi, creature, oggetti, azioni ed eventi diventano sigle mescolate col seme ("b7", "o3",
"a12", "evento 2"); restano le parole di struttura ("bersaglio ->", "+1", "si sposta").
"""
from __future__ import annotations

import os
import random
import re
from collections import Counter

from recinto import Programma

from .ponte import AZIONI, CARATTERISTICHE, DAVANTI, DORME, FORNACE, N_OGGETTI, OGGETTI, TAVOLO

MAX_ESEMPI, MAX_CONTROESEMPI, MAX_CORREZIONI = 60, 8, 2
TOLLERANZA = 0.01  # quota di situazioni viste che il programma può sbagliare (al minimo 2)
EVENTI = ("beve", "mangia", "muore")
WORKER9 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recinto9_worker.py")


class Programma9(Programma):
    worker = WORKER9

    def esegui(self, casi):
        """casi: (azione, davanti, inventario dict, tavolo, fornace, dorme). Restituisce tuple di esiti o None."""
        if not self.valido:
            return [None] * len(casi)
        out = []
        for i in range(0, len(casi), 500):
            pezzo = casi[i:i + 500]
            r = self._chiedi({"casi": [list(c) for c in pezzo]}, self.limite_lotto)
            if r is None:
                self._avvia()
                out += [None] * len(pezzo)
                continue
            out += [None if isinstance(x, dict) else tuple(x) for x in r["risultati"]]
        return out


class Nomi:
    """Traduzione tra i nomi veri e quelli mostrati al modello (uguali, o sigle anonime)."""

    def __init__(self, anonimi: bool, seme: int = 0):
        self.anonimi = anonimi
        rng = random.Random(1000 + seme)

        def sigle(nomi, lettera):
            k = list(range(1, len(nomi) + 1))
            rng.shuffle(k)
            return {n: f"{lettera}{i}" for n, i in zip(nomi, k)}

        if anonimi:
            self.davanti = sigle(DAVANTI, "b")
            self.oggetti = sigle(OGGETTI, "o")
            self.azioni = sigle(AZIONI, "a")
            self.eventi = sigle(EVENTI, "evento ")
        else:
            self.davanti = {n: n for n in DAVANTI}
            self.oggetti = {n: n for n in OGGETTI}
            self.azioni = {n: n for n in AZIONI}
            self.eventi = {n: n for n in EVENTI}
        self._inv_davanti = {v: k for k, v in self.davanti.items()}
        self._inv_oggetti = {v: k for k, v in self.oggetti.items()}
        self._inv_eventi = {v: k for k, v in self.eventi.items()}

    def caso(self, sit, a) -> tuple:
        inv = {self.oggetti[OGGETTI[i]]: int(sit[1 + i]) for i in range(N_OGGETTI) if sit[1 + i]}
        return (self.azioni[AZIONI[a]], self.davanti[DAVANTI[sit[0]]], inv, bool(sit[TAVOLO]), bool(sit[FORNACE]),
                bool(sit[DORME]))

    def esito_mostrato(self, esito) -> list[str]:
        out = []
        for x in esito:
            if x.startswith("bersaglio -> "):
                out.append("bersaglio -> " + self.davanti[x[len("bersaglio -> "):]])
            elif x in self.eventi:
                out.append(self.eventi[x])
            elif x == "si sposta":
                out.append(x)
            else:
                nome, n = x.rsplit(" ", 1)
                out.append(f"{self.oggetti[nome]} {n}")
        return sorted(out)

    def esito_vero(self, mostrato) -> tuple | None:
        """Dal testo del programma all'esito vero; None se contiene qualcosa che non esiste."""
        out = []
        for x in mostrato:
            x = " ".join(str(x).split())
            if x.startswith("bersaglio -> "):
                b = self._inv_davanti.get(x[len("bersaglio -> "):])
                if b is None:
                    return None
                out.append("bersaglio -> " + b)
            elif x in self._inv_eventi:
                out.append(self._inv_eventi[x])
            elif x == "si sposta":
                out.append(x)
            else:
                m = re.fullmatch(r"(.+) ([+-]\d+)", x)
                if not m or m.group(1) not in self._inv_oggetti:
                    return None
                out.append(f"{self._inv_oggetti[m.group(1)]} {m.group(2)}")
        return tuple(sorted(out))


ISTRUZIONI = """Stai studiando un mondo 2D a caselle {tipo}. Un agente agisce e il mondo cambia; non conosci le regole:
devi scoprirle dagli esempi.

Ogni esempio dice: l'azione dell'agente; cosa c'è nella casella su cui agisce ("davanti": per i movimenti è la
casella verso cui si muove, per le altre azioni quella che guarda); l'inventario (solo le voci non nulle;
le quantità sono 1, 2, oppure 3 che vuol dire "3 o più"); se nelle 8 caselle attorno all'agente c'è {cosa_t} e
{cosa_f}; se l'agente {dorme}. Poi cosa è cambiato, come lista di stringhe:
- "si sposta": l'agente si è spostato;
- "bersaglio -> X": la casella davanti è diventata X;
- "OGGETTO +n" / "OGGETTO -n": l'inventario è cambiato;
- {eventi}.
La lista vuota vuol dire che non è cambiato nulla di tutto questo.

Valori possibili. Azioni: {azioni}. Davanti: {davanti}. Oggetti: {oggetti}.

Scrivi in Python una funzione

    def esito(azione, davanti, inventario, {firma}):
        ...
        return lista_di_stringhe

dove inventario è un dizionario {{oggetto: quantità}} (le voci assenti valgono 0) e gli altri argomenti
sono stringhe e booleani come negli esempi. La funzione deve spiegare gli esempi; per le situazioni mai viste
fai l'ipotesi più ragionevole. Usa solo la libreria standard. Rispondi con un solo riquadro ```python```."""


def _estrai_codice(testo: str) -> str:
    blocchi = re.findall(r"```(?:python|py)?\s*\n(.*?)```", testo, re.S)
    if blocchi:
        return blocchi[-1]
    return testo if "def esito" in testo else ""


class CervelloLLM9:
    def __init__(self, seme: int = 0, modello=None, anonimi: bool = False, max_chiamate: int = 18):
        self.rng = random.Random(seme)
        self.modello = modello
        self.anonimi = anonimi
        self.nomi = Nomi(anonimi, seme)
        self.max_chiamate = max_chiamate
        self.visti: dict[tuple, Counter] = {}  # (situazione, azione) -> Counter degli esiti
        self.programma: Programma9 | None = None
        self.versione = 0
        self.passo = 0
        self.stesure = self.scartate = 0
        self.eventi = []   # (passo, cosa, dettagli)
        self._memo: dict[tuple, tuple] = {}

    # ------------------------------------------------------------ dati
    def update(self, trii) -> None:
        for sit, a, e in trii:
            self.passo += 1
            self.visti.setdefault((sit, a), Counter())[e] += 1

    def _istruzioni(self) -> str:
        n = self.nomi
        if self.anonimi:
            return ISTRUZIONI.format(tipo="(le cose hanno sigle senza significato)", cosa_t="la cosa t",
                                     cosa_f="la cosa f", dorme="è nello stato d", firma="t, f, d",
                                     eventi='"' + '", "'.join(sorted(n.eventi.values())) + '": tre eventi',
                                     azioni=", ".join(sorted(n.azioni.values(), key=lambda x: int(x[1:]))),
                                     davanti=", ".join(sorted(n.davanti.values(), key=lambda x: int(x[1:]))),
                                     oggetti=", ".join(sorted(n.oggetti.values(), key=lambda x: int(x[1:]))))
        return ISTRUZIONI.format(tipo="simile a Minecraft", cosa_t="un tavolo da lavoro", cosa_f="una fornace",
                                 dorme="dorme", firma="tavolo_vicino, fornace_vicina, dorme", eventi='"beve", "mangia", "muore"', azioni=", ".join(AZIONI),
                                 davanti=", ".join(DAVANTI), oggetti=", ".join(OGGETTI))

    def _testo_caso(self, sit, a, esito, i=None) -> str:
        az, dav, inv, t, f, d = self.nomi.caso(sit, a)
        nt, nf, nd = ("t", "f", "d") if self.anonimi else ("tavolo_vicino", "fornace_vicina", "dorme")
        testa = f"Esempio {i}: " if i is not None else ""
        return (f"{testa}azione={az!r}, davanti={dav!r}, inventario={inv}, {nt}={t}, {nf}={f}, {nd}={d} "
                f"-> {self.nomi.esito_mostrato(esito)}")

    def _scegli_esempi(self) -> list[tuple]:
        """Fino a MAX_ESEMPI (situazione, azione, esito), a turno tra i gruppi (azione, esito): ogni esito
        diverso compare almeno una volta (se ci stanno), i gruppi rari per primi."""
        gruppi: dict[tuple, list] = {}
        for (s, a), c in self.visti.items():
            e = c.most_common(1)[0][0]
            gruppi.setdefault((a, e), []).append((s, a, e))
        liste = [self.rng.sample(v, len(v)) for _, v in sorted(gruppi.items(), key=lambda kv: (len(kv[1]),
                                                                                                 str(kv[0])))]
        scelte = []
        while len(scelte) < MAX_ESEMPI and any(liste):
            for L in liste:
                if L and len(scelte) < MAX_ESEMPI:
                    scelte.append(L.pop())
        return scelte

    # ------------------------------------------------------------ verifica
    def _previsioni_programma(self, programma, chiavi) -> list:
        ris = programma.esegui([self.nomi.caso(s, a) for s, a in chiavi])
        return [None if r is None else self.nomi.esito_vero(r) for r in ris]

    def sbagliati(self, programma) -> list[tuple]:
        chiavi = list(self.visti)
        pre = self._previsioni_programma(programma, chiavi)
        return [(k, p) for k, p in zip(chiavi, pre) if p is None or p not in self.visti[k]]

    def _soglia(self) -> int:
        return max(2, int(TOLLERANZA * len(self.visti)))

    def _testo_correzione(self, sbagliati, errore=None) -> str:
        if errore:
            return f"Il codice non si può eseguire: {errore}\nCorreggi e rispondi con un solo riquadro ```python```."
        righe = [f"La tua funzione sbaglia {len(sbagliati)} delle {len(self.visti)} situazioni osservate. Alcune:"]
        for i, ((s, a), p) in enumerate(self.rng.sample(sbagliati, min(MAX_CONTROESEMPI, len(sbagliati)))):
            vero = self.visti[(s, a)].most_common(1)[0][0]
            data = "un errore o un risultato non valido" if p is None else str(self.nomi.esito_mostrato(p))
            righe.append(self._testo_caso(s, a, vero, i + 1) + f"\n   la tua funzione invece dà: {data}")
        righe.append("Correggi la funzione perché spieghi le situazioni osservate. Rispondi con un solo riquadro "
                     "```python```.")
        return "\n\n".join(righe)

    def _chiama(self, messaggi, temperatura):
        if self.modello is None or self.modello.chiamate >= self.max_chiamate:
            return None
        return self.modello.chiedi(messaggi, temperatura)

    # ------------------------------------------------------------ il ciclo
    def controlla(self) -> str:
        """Al passo di controllo: tiene il programma se spiega i dati (entro la tolleranza), altrimenti ne chiede
        uno nuovo o la correzione. Restituisce cosa è successo."""
        if not self.visti:
            return "niente dati"
        if self.programma is not None:
            sb = self.sbagliati(self.programma)
            if len(sb) <= self._soglia():
                return "tenuto"
            messaggi = [("utente", self._prompt()), ("modello", f"```python\n{self.programma.codice}\n```"),
                        ("utente", self._testo_correzione(sb))]
        else:
            messaggi = [("utente", self._prompt())]
        migliore = (None, None)  # (programma, errori): se nessuno è entro la tolleranza si tiene il migliore
        for giro in range(MAX_CORREZIONI + 1):
            risposta = self._chiama(messaggi, 0.2)
            if risposta is None:
                break
            codice = _estrai_codice(risposta)
            self.stesure += 1
            p = Programma9(codice)
            sb = self.sbagliati(p) if p.valido else None
            if sb is not None and (migliore[1] is None or len(sb) < migliore[1]):
                if migliore[0] is not None and migliore[0] is not self.programma:
                    migliore[0].chiudi()
                migliore = (p, len(sb))
            if sb is not None and len(sb) <= self._soglia():
                break
            if giro == 0:
                self.scartate += 1
            messaggi += [("modello", f"```python\n{codice}\n```"),
                         ("utente", self._testo_correzione(sb or [], None if sb is not None else p.errore))]
        p, err = migliore
        vecchi = len(self.sbagliati(self.programma)) if self.programma is not None else None
        if p is not None and (vecchi is None or err < vecchi):
            if self.programma is not None:
                self.programma.chiudi()
            self.programma = p
            self.versione += 1
            self._memo = {}
            self.eventi.append((self.passo, "programma", err, self.modello.chiamate if self.modello else 0))
            return f"nuovo programma ({err} errori su {len(self.visti)})"
        self.eventi.append((self.passo, "nessun miglioramento", err, self.modello.chiamate if self.modello else 0))
        return "nessun miglioramento"

    def _prompt(self) -> str:
        return self._istruzioni() + "\n\n" + "\n".join(self._testo_caso(s, a, e, i + 1)
                                                         for i, (s, a, e) in enumerate(self._scegli_esempi()))

    # ------------------------------------------------------------ previsioni
    def prevedi_molti(self, sits, a) -> list:
        if self.programma is None:
            return [()] * len(sits)
        mancano = [s for s in dict.fromkeys(sits) if (s, a, self.versione) not in self._memo]
        if mancano:
            if len(self._memo) > 200_000:
                self._memo = {}
            for s, p in zip(mancano, self._previsioni_programma(self.programma, [(s, a) for s in mancano])):
                self._memo[(s, a, self.versione)] = p if p is not None else ()
        return [self._memo[(s, a, self.versione)] for s in sits]

    def predict(self, sit, a):
        return self.prevedi_molti([sit], a)[0]

    def codice(self) -> str | None:
        return self.programma.codice if self.programma else None

    def chiudi(self):
        if self.programma is not None:
            self.programma.chiudi()


assert CARATTERISTICHE[0] == "davanti"
