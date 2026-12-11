"""Test 45-54 della Fase 6: il cervello che fa scrivere le regole a un modello linguistico.
Nessun modello vero: si usa modelli_linguistici.Finto con risposte preparate."""
import random

from mondo import AZIONI, da_testo, genera_livello, step

from cervelli.base import Transizione
from cervelli.llm import CervelloLLM, _estrai_codice
from compiti import esegui, genera_compiti
from misura2 import accuratezza2, insieme_di_test2
from modelli_linguistici import Finto
from pianifica import CuriositaPianificata
from recinto import Programma

INSIEME = insieme_di_test2(0)[0]

GIUSTO = '''
def step(griglia, tasca, azione):
    g = [list(r) for r in griglia]
    for y, r in enumerate(g):
        if "A" in r:
            x = r.index("A")
            ay = y
    dx, dy = {"su": (0, -1), "giu": (0, 1), "sinistra": (-1, 0), "destra": (1, 0)}[azione]
    def cella(x, y):
        if 0 <= y < len(g) and 0 <= x < len(g[y]):
            return g[y][x]
        return "#"
    x1, y1, x2, y2 = x + dx, ay + dy, x + 2 * dx, ay + 2 * dy
    c = cella(x1, y1)
    if c == "." or (c == "B" and cella(x2, y2) == ".") or c == "K" or (c == "D" and tasca > 0):
        if c == "B":
            g[y2][x2] = "B"
        if c == "K":
            tasca += 1
        if c == "D":
            tasca -= 1
        g[ay][x] = "."
        g[y1][x1] = "A"
    return ["".join(r) for r in g], tasca
'''
SOLO_MOVIMENTO = '''
def step(griglia, tasca, azione):
    g = [list(r) for r in griglia]
    for y, r in enumerate(g):
        if "A" in r:
            x, ay = r.index("A"), y
    dx, dy = {"su": (0, -1), "giu": (0, 1), "sinistra": (-1, 0), "destra": (1, 0)}[azione]
    if g[ay + dy][x + dx] == ".":
        g[ay][x], g[ay + dy][x + dx] = ".", "A"
    return ["".join(r) for r in g], tasca
'''
ANONIMO = GIUSTO.replace('"A"', '"P"').replace('"B"', '"Q"').replace('"K"', '"M"').replace('"D"', '"Z"').replace('"#"', '"X"')


def blocco(codice):
    return f"Ecco il codice:\n```python\n{codice}\n```\n"


def test_45_recinto_esegue_e_ferma():
    p = Programma(GIUSTO)
    assert p.valido
    s = da_testo("####\n#AK#\n####")
    r = p.esegui([(("####", "#AK#", "####"), 0, "destra")])
    assert r == [(("####", "#.A#", "####"), 1)]
    ciclo = Programma("def step(g, t, a):\n    while True:\n        pass\n")
    assert ciclo.esegui([(("#A#",), 0, "su")]) == [None]
    assert ciclo.esegui([(("#A#",), 0, "su")]) == [None]  # il processo resta utilizzabile
    rotto = Programma("def step(g, t, a)\n    return g, t\n")
    assert not rotto.valido and rotto.esegui([(("#A#",), 0, "su")]) == [None]
    errore = Programma("def step(g, t, a):\n    return 1 / 0\n")
    assert errore.valido and errore.esegui([(("#A#",), 0, "su")]) == [None]
    assert _estrai_codice("bla\n```python\nx = 1\n```\naltro\n```python\ndef step(): pass\n```") == "def step(): pass\n"


def _esplora(c, passi, seme=0):
    rng = random.Random(seme)
    s = genera_livello(rng, max_chiavi=2, max_porte=2)
    for i in range(passi):
        if i % 50 == 0:
            s = genera_livello(rng, max_chiavi=2, max_porte=2)
        a = rng.choice(AZIONI)
        dopo = step(s, a)
        c.update([Transizione(s, a, dopo)])
        s = dopo


def test_46_codice_giusto_accettato_e_al_100():
    m = Finto([blocco(GIUSTO)])
    c = CervelloLLM(0, m, n_programmi=1)
    assert c.uncertainty(INSIEME[0].prima, INSIEME[0].azione) == 1.0
    _esplora(c, 19)
    assert m.chiamate == 0  # prima delle 20 transizioni non si chiama il modello
    _esplora(c, 30, seme=1)
    assert m.chiamate == 1 and c.stesure == 1 and c.scartate == 0
    assert accuratezza2(c, INSIEME)[0] == 1.0
    assert accuratezza2(c, insieme_di_test2(0, larghezza=12, altezza=12)[0])[0] == 1.0


def test_47_controesempi_e_correzione():
    m = Finto([blocco(SOLO_MOVIMENTO), blocco(GIUSTO)])
    c = CervelloLLM(0, m, n_programmi=1)
    _esplora(c, 100)
    assert c.scartate == 1 and c.stesure == 2 and len(c.programmi) == 1
    seconda = m.ricevuti[1]
    assert seconda[-1][0] == "utente" and "la tua funzione invece dà" in seconda[-1][1]
    assert seconda[-1][1].count("Esempio ") <= 5


def test_48_programma_smentito_e_richiamata():
    m = Finto([blocco(SOLO_MOVIMENTO), blocco(SOLO_MOVIMENTO), blocco(SOLO_MOVIMENTO), blocco(SOLO_MOVIMENTO),
               blocco(GIUSTO)])
    c = CervelloLLM(0, m, n_programmi=1, prime=3)
    # tre transizioni di solo movimento: il programma sbagliato viene accettato
    s = da_testo("#######\n#A....#\n#######")
    for _ in range(3):
        d = step(s, "destra")
        c.update([Transizione(s, "destra", d)])
        s = d
    assert len(c.programmi) == 1 and m.chiamate == 1
    # una spinta lo smentisce: si richiama il modello con il controesempio
    s = da_testo("#######\n#AB...#\n#######")
    c.update([Transizione(s, "destra", step(s, "destra"))])
    assert any(e[1] == "smentiti" for e in c.eventi)
    assert len(c.programmi) == 1 and "B" in c.programmi[0].codice


def test_49_simboli_anonimi():
    m = Finto([blocco(ANONIMO)])
    c = CervelloLLM(0, m, anonimi=True, n_programmi=1)
    _esplora(c, 60)
    prompt = m.ricevuti[0][0][1]
    for parola in ("chiave", "porta", "blocco", "muro", "tasca", "agente", '"K"', '"D"', '"B"', '"#"'):
        assert parola not in prompt
    assert accuratezza2(c, INSIEME)[0] == 1.0


def test_50_insieme_e_incertezza():
    m = Finto([blocco(GIUSTO), blocco(SOLO_MOVIMENTO), blocco(GIUSTO.replace("tasca += 1", "tasca += 1  # raccoglie"))])
    c = CervelloLLM(0, m, n_programmi=3, prime=3)
    s = da_testo("#######\n#A....#\n#######")
    for _ in range(3):
        d = step(s, "destra")
        c.update([Transizione(s, "destra", d)])
        s = d
    assert len(c.programmi) == 3
    spinta = da_testo("#######\n#AB...#\n#######")
    assert abs(c.uncertainty(spinta, "destra") - 1 / 3) < 1e-9
    assert c.predict(spinta, "destra") == step(spinta, "destra")
    assert len(c.successori_ottimisti(spinta, "destra")) == 2
    assert c.uncertainty(s, "sinistra") == 0


def test_51_budget_di_chiamate():
    m = Finto([blocco(SOLO_MOVIMENTO)])
    c = CervelloLLM(0, m, n_programmi=1, max_chiamate=4)
    _esplora(c, 300)
    assert m.chiamate == 4 and not c.programmi


def test_52_pianificatore_e_compiti():
    m = Finto([blocco(GIUSTO)])
    c = CervelloLLM(0, m, n_programmi=2)
    _esplora(c, 40)
    for k, compito in enumerate(genera_compiti(1, per_tipo=2)):
        r = esegui(compito, c, "ripianifica", random.Random(k))
        assert r["successo"] and r["passi"] == compito["ottimo"]
        assert esegui(compito, c, "ottimista", random.Random(k))["successo"]
    rng = random.Random(0)
    c = CervelloLLM(0, Finto([blocco(GIUSTO)]), n_programmi=2)
    scegli = CuriositaPianificata()
    s = genera_livello(rng, max_chiavi=2, max_porte=2)
    for _ in range(60):
        a = scegli(s, c, rng)
        d = step(s, a)
        c.update([Transizione(s, a, d)])
        s = d


def test_53_programmi_uguali_non_esauriscono_le_chiamate():
    """Se il modello risponde sempre con lo stesso codice giusto, non si continua a chiamarlo."""
    m = Finto(["```python\n" + GIUSTO + "\n```"])
    c = CervelloLLM(0, m)
    stato = genera_livello(random.Random(0), max_chiavi=2, max_porte=2)
    rng = random.Random(0)
    for _ in range(400):
        a = rng.choice(AZIONI)
        nuovo = step(stato, a)
        c.update([Transizione(stato, a, nuovo)])
        stato = nuovo
    assert len(c.programmi) == 1
    assert m.chiamate <= 4
    c.chiudi()


def test_54_quota_giornaliera_interrompe_subito(monkeypatch):
    """Un 429 con quota giornaliera non fa aspettare ore: solleva QuotaEsaurita."""
    import io
    import urllib.error

    import modelli_linguistici as ml
    corpo = ('{"error": {"code": 429, "message": "Quota exceeded for metric: '
             'generate_content_free_tier_requests, limit: 250", "details": [{"violations": [{"quotaId": '
             '"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}, {"retryDelay": "30000s"}]}}')

    def finto_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, io.BytesIO(corpo.encode()))

    monkeypatch.setattr(ml.urllib.request, "urlopen", finto_urlopen)
    monkeypatch.setattr(ml.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError(f"attesa di {s} s")))
    g = ml.Gemini(modello="x", chiave="k", intervallo=0)
    try:
        g.chiedi([("utente", "ciao")])
    except ml.QuotaEsaurita:
        pass
    else:
        raise AssertionError("doveva sollevare QuotaEsaurita")
