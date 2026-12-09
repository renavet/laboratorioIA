"""Test 8-11 della Fase 1: misura, cervello simbolico e curiosità.

Ogni test dice nel docstring quale errore cattura.
"""
import random

import pytest

from mondo import AZIONI, BLOCCO, MURO, VUOTO, Stato, da_testo, genera_livello, step

from cervelli.base import NULLA, SI_MUOVE_AGENTE, SI_MUOVONO_ENTRAMBI, Transizione, esito, situazione
from cervelli.simbolico import (DEFAULT_VERO, INDICE, REGOLA_VERA, SITUAZIONI, CervelloSimbolico,
                                comportamento, tutti_i_comportamenti)
from esplorazione import scegli_casuale, scegli_curiosa
from misura import accuratezza, insieme_di_test

COMPORTAMENTO_VERO = comportamento(REGOLA_VERA, DEFAULT_VERO)


@pytest.fixture(scope="module")
def insieme():
    return insieme_di_test(seme=0)


def test_linguaggio_descrive_il_mondo(insieme):
    """La regola vera scritta nel linguaggio delle ipotesi prevede esattamente ciò che fa mondo.step."""
    for t in insieme:
        assert COMPORTAMENTO_VERO[INDICE[situazione(t.prima, t.azione)]] == esito(t)


def test_8_insieme_di_test_completo_e_separato(insieme):
    """Protegge dal misurare la cosa sbagliata: ogni situazione ≥20 volte, livelli mai usati esplorando."""
    conteggi = {s: 0 for s in SITUAZIONI}
    for t in insieme:
        conteggi[situazione(t.prima, t.azione)] += 1
    assert all(c >= 20 for c in conteggi.values()), conteggi

    def pianta(s):
        return (s.muri, s.blocchi)

    piante_test = {pianta(t.prima) for t in insieme}
    for seme in range(10):
        rng = random.Random(seme)  # così l'esplorazione genera i suoi livelli
        for _ in range(40):
            assert pianta(genera_livello(rng)) not in piante_test


@pytest.mark.parametrize("seme", range(5))
def test_9_viste_tutte_le_situazioni_accuratezza_100(insieme, seme):
    """Il mondo è deterministico: viste tutte le 9 situazioni, ogni errore è un errore di logica."""
    c = CervelloSimbolico(seme)
    una_per_situazione = {}
    for t in insieme:
        una_per_situazione.setdefault(situazione(t.prima, t.azione), t)
    c.update(list(una_per_situazione.values()))
    assert len(c.spazio) == 1
    totale, per_sit = accuratezza(c, insieme)
    assert totale == 1.0
    assert all(v == 1.0 for v in per_sit.values())


@pytest.mark.parametrize("strategia", [scegli_casuale, scegli_curiosa])
def test_10_spazio_delle_versioni_mai_vuoto(strategia):
    """Se si svuota, la regola vera non è esprimibile nel linguaggio: errore nel linguaggio o nel mondo."""
    rng = random.Random(3)
    c = CervelloSimbolico(3)
    s = genera_livello(rng)
    for passo in range(600):
        if passo % 50 == 0:
            s = genera_livello(rng)
        a = strategia(s, c, rng)
        dopo = step(s, a)
        c.update([Transizione(s, a, dopo)])
        assert c.spazio, f"spazio vuoto al passo {passo}"
        assert COMPORTAMENTO_VERO in c.spazio
        s = dopo


def test_11_la_curiosita_spinge_il_blocco():
    """La curiosità va dove il cervello non sa: visto solo il vuoto, sceglie di spingere."""
    s = da_testo("""
        #######
        #.....#
        #.....#
        #..AB.#
        #.....#
        #.....#
        #######
    """)
    c = CervelloSimbolico(0)
    # ha visto solo movimenti nel vuoto
    for a in ("su", "giu", "sinistra"):
        c.update([Transizione(s, a, step(s, a))])
    assert c.uncertainty(s, "destra") > 0
    assert all(c.uncertainty(s, a) == 0 for a in ("su", "giu", "sinistra"))
    rng = random.Random(0)
    for _ in range(20):
        assert scegli_curiosa(s, c, rng, epsilon=0.0) == "destra"


def test_regola_vera_esprimibile_e_minima_sotto_tre_regole():
    """La regola vera deve stare nello spazio iniziale, altrimenti l'esperimento non ha senso."""
    assert COMPORTAMENTO_VERO in tutti_i_comportamenti()


def test_pareggi_riproducibili_con_il_seme():
    """La scelta tra ipotesi ugualmente corte dipende solo dal seme (decisione 8 dic 2026)."""
    s = da_testo("""
        ######
        #AB..#
        ######
    """)
    t = Transizione(s, "destra", step(s, "destra"))
    scelte = []
    for _ in range(2):
        c = CervelloSimbolico(11)
        c.update([t])
        scelte.append(c.ipotesi_scelta())
    assert scelte[0] == scelte[1]


def test_previsione_3_sovragenerale_possibile():
    """Controllo di sanità della previsione 3: visto solo un blocco spinto con successo,
    l'ipotesi più corta prevede che anche due blocchi in fila si muovano."""
    s = da_testo("""
        ######
        #AB..#
        ######
    """)
    c = CervelloSimbolico(0)
    c.update([Transizione(s, "destra", step(s, "destra"))])
    assert c.predici_esito((BLOCCO, BLOCCO)) == SI_MUOVONO_ENTRAMBI
