"""Fase 6: il codice scritto dal modello linguistico gira in un processo separato (recinto_worker.py),
con limiti di tempo e memoria. Se il programma va in errore, non termina o restituisce qualcosa di
sbagliato, la previsione vale None (cioè: sbagliata)."""
from __future__ import annotations

import json
import os
import select
import subprocess
import sys

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recinto_worker.py")


class Programma:
    """Un programma `step(griglia, tasca, azione) -> (griglia, tasca)` in esecuzione nel recinto."""

    worker = WORKER  # la Fase 9e usa un altro processo (fase9/recinto9_worker.py)

    def __init__(self, codice: str, limite_lotto: float = 60.0):
        self.codice = codice
        self.limite_lotto = limite_lotto
        self.errore = None
        self._p = None
        self._avvia()

    def _avvia(self):
        self.chiudi()
        self._p = subprocess.Popen([sys.executable, "-I", self.worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, env={"PATH": os.environ.get("PATH", "")})
        r = self._chiedi({"codice": self.codice}, 10)
        if r is None or not r.get("ok"):
            self.errore = (r or {}).get("errore", "il programma non si carica")

    def _chiedi(self, richiesta, limite):
        try:
            self._p.stdin.write(json.dumps(richiesta) + "\n")
            self._p.stdin.flush()
            pronti, _, _ = select.select([self._p.stdout], [], [], limite)
            if not pronti:
                raise TimeoutError
            riga = self._p.stdout.readline()
            return json.loads(riga) if riga else None
        except (TimeoutError, BrokenPipeError, ValueError, OSError):
            self._p.kill()
            return None

    @property
    def valido(self) -> bool:
        return self.errore is None

    def esegui(self, casi):
        """casi: lista di (righe della griglia, tasca, azione). Restituisce (righe, tasca) o None per caso."""
        if not self.valido:
            return [None] * len(casi)
        out = []
        for i in range(0, len(casi), 500):
            pezzo = casi[i:i + 500]
            r = self._chiedi({"casi": [list(c) for c in pezzo]}, self.limite_lotto)
            if r is None:  # processo bloccato o morto: lo si riavvia e il lotto conta come sbagliato
                self._avvia()
                out += [None] * len(pezzo)
                continue
            out += [None if isinstance(x, dict) else (tuple(x[0]), x[1]) for x in r["risultati"]]
        return out

    def chiudi(self):
        if self._p is not None:
            try:
                self._p.kill()
                self._p.wait(timeout=5)
            except Exception:
                pass
            self._p = None

    def __del__(self):
        self.chiudi()

    def __getstate__(self):  # per copy.deepcopy nei compiti: si copia il codice, non il processo
        return {"codice": self.codice, "limite_lotto": self.limite_lotto}

    def __setstate__(self, s):
        self.__init__(s["codice"], s["limite_lotto"])
