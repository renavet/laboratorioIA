"""Processo separato che esegue il codice scritto dal modello linguistico (Fase 6).

Legge richieste JSON, una per riga, da stdin e risponde una riga JSON su stdout:
  {"codice": "..."}                        -> {"ok": true} oppure {"ok": false, "errore": "..."}
  {"casi": [[griglia, tasca, azione], ...]} -> {"risultati": [[griglia, tasca] oppure {"errore": "..."}, ...]}
Ogni caso ha un limite di tempo; il processo ha limiti di memoria e di CPU fissati all'avvio.
"""
import json
import signal
import sys

try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
except Exception:  # pragma: no cover - non disponibile su tutti i sistemi
    pass

LIMITE_CASO = 1  # secondi


class Scaduto(Exception):
    pass


def _allarme(*_):
    raise Scaduto()


signal.signal(signal.SIGALRM, _allarme)
step = None
for riga in sys.stdin:
    richiesta = json.loads(riga)
    if "codice" in richiesta:
        spazio = {"__name__": "programma"}
        try:
            signal.alarm(5)
            exec(compile(richiesta["codice"], "programma", "exec"), spazio)
            signal.alarm(0)
            step = spazio.get("step")
            risposta = {"ok": callable(step)} if callable(step) else {"ok": False, "errore": "manca la funzione step"}
        except BaseException as e:  # noqa: BLE001 - qualunque errore del codice generato
            signal.alarm(0)
            step = None
            risposta = {"ok": False, "errore": f"{type(e).__name__}: {e}"[:300]}
    else:
        risultati = []
        for griglia, tasca, azione in richiesta["casi"]:
            try:
                signal.alarm(LIMITE_CASO)
                g, t = step(list(griglia), tasca, azione)
                signal.alarm(0)
                g = [str(r) for r in g]
                risultati.append([g, int(t)])
            except BaseException as e:  # noqa: BLE001
                signal.alarm(0)
                risultati.append({"errore": f"{type(e).__name__}: {e}"[:200]})
        risposta = {"risultati": risultati}
    sys.stdout.write(json.dumps(risposta) + "\n")
    sys.stdout.flush()
