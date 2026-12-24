"""Processo separato che esegue il codice scritto dal modello linguistico (Fase 9e).

Come recinto_worker.py della Fase 6, ma la funzione è
  esito(azione, davanti, inventario, tavolo_vicino, fornace_vicina, dorme) -> lista di stringhe
  {"codice": "..."}                                     -> {"ok": true} oppure {"ok": false, "errore": "..."}
  {"casi": [[azione, davanti, inventario, tavolo, fornace, dorme], ...]} -> {"risultati": [lista | {"errore"}]}
"""
import json
import signal
import sys

try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
except Exception:  # pragma: no cover
    pass

LIMITE_CASO = 1


class Scaduto(Exception):
    pass


def _allarme(*_):
    raise Scaduto()


signal.signal(signal.SIGALRM, _allarme)
funzione = None
for riga in sys.stdin:
    richiesta = json.loads(riga)
    if "codice" in richiesta:
        spazio = {"__name__": "programma"}
        try:
            signal.alarm(5)
            exec(compile(richiesta["codice"], "programma", "exec"), spazio)
            signal.alarm(0)
            funzione = spazio.get("esito")
            risposta = {"ok": True} if callable(funzione) else {"ok": False, "errore": "manca la funzione esito"}
        except BaseException as e:  # noqa: BLE001
            signal.alarm(0)
            funzione = None
            risposta = {"ok": False, "errore": f"{type(e).__name__}: {e}"[:300]}
    else:
        risultati = []
        for azione, davanti, inventario, tavolo, fornace, dorme in richiesta["casi"]:
            try:
                signal.alarm(LIMITE_CASO)
                r = funzione(azione, davanti, dict(inventario), tavolo, fornace, dorme)
                signal.alarm(0)
                if isinstance(r, str):
                    r = [r] if r else []
                risultati.append(sorted(str(x) for x in (r or [])))
            except BaseException as e:  # noqa: BLE001
                signal.alarm(0)
                risultati.append({"errore": f"{type(e).__name__}: {e}"[:200]})
        risposta = {"risultati": risultati}
    sys.stdout.write(json.dumps(risposta) + "\n")
    sys.stdout.flush()
