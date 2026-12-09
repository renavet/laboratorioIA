"""Test 18-21 della Fase 2: ricerca, comitato, insieme di test e curiosità."""
import itertools
import random

import pytest

from mondo import BLOCCO, CHIAVE, MURO, PORTA, VUOTO, da_testo, genera_livello, step

from cervelli.base import Transizione, esito, situazione2
from cervelli.simbolico import INDICE as INDICE1, REGOLA_VERA, DEFAULT_VERO, SITUAZIONI as SIT1, comportamento, tutti_i_comportamenti
from cervelli.simbolico2 import FASE1, FASE2, CervelloSimbolico2, cerca
from esplorazione import scegli_curiosa
from misura2 import TIPI, accuratezza2, insieme_di_test2, tipo


@pytest.fixture(scope="module")
def insieme2():
    return insieme_di_test2(seme=0)


def test_20_insieme_di_test_completo_per_tipo(insieme2):
    """Come il test 8: ogni situazione possibile almeno 20 volte, e tutti i tipi presenti."""
    insieme, mancanti = insieme2
    conteggi = {}
    for t in insieme:
        s = situazione2(t.prima, t.azione)
        conteggi[s] = conteggi.get(s, 0) + 1
    assert all(c >= 20 for c in conteggi.values())
    assert {tipo(s) for s in conteggi} == set(TIPI)
    assert len(conteggi) + len(mancanti) <= 50


def test_18_regola_vera_trovata_dopo_aver_visto_tutto(insieme2):
    """Viste tutte le situazioni, il comitato ha un solo comportamento ed è quello del mondo."""
    insieme, _ = insieme2
    c = CervelloSimbolico2(0)
    c.update(insieme)
    assert c.certo
    totale, per_tipo = accuratezza2(c, insieme)
    assert totale == 1.0, per_tipo


@pytest.mark.parametrize("seme", range(30))
def test_19_ricerca_uguale_a_enumerazione_nella_fase_1(seme):
    """La ricerca nuova, nel linguaggio della Fase 1, trova le stesse ipotesi minime dell'enumerazione."""
    rng = random.Random(seme)
    vero = comportamento(REGOLA_VERA, DEFAULT_VERO)
    k = rng.randint(1, 9)
    osservate = rng.sample(range(9), k)
    oss_nuovo = {FASE1.indice[SIT1[i]]: FASE1.esiti.index(vero[i]) for i in osservate}
    nuovi = cerca(FASE1, oss_nuovo, extra=0)
    minimo = min(nuovi.values())
    nuovi_min = {tuple(FASE1.esiti[e] for e in b) for b in nuovi}
    tutti = tutti_i_comportamenti()
    compat = {b: l for b, l in tutti.items() if all(b[i] == vero[i] for i in osservate)}
    m_vecchio = min(compat.values())
    vecchi_min = {b for b, l in compat.items() if l == m_vecchio}
    # stesso ordine delle situazioni nei due linguaggi
    assert [FASE1.situazioni[i] for i in range(9)] == list(SIT1)
    assert minimo == m_vecchio
    assert nuovi_min == vecchi_min


def test_21_con_la_chiave_la_curiosita_va_alla_porta():
    """La curiosità va dove il cervello non sa: ha visto porte chiuse senza chiave, ora ha la chiave."""
    s = da_testo("""
        #######
        #.....#
        #.....#
        #..AD.#
        #.....#
        #.....#
        #######
        tasca: 1
    """)
    c = CervelloSimbolico2(0)
    senza = da_testo("""
        #######
        #.....#
        #.....#
        #..AD.#
        #.....#
        #.....#
        #######
    """)
    c.update([Transizione(senza, "destra", step(senza, "destra"))])
    for a in ("su", "giu", "sinistra"):
        c.update([Transizione(s, a, step(s, a))])
    assert c.uncertainty(s, "destra") > 0
    assert all(c.uncertainty(s, a) == 0 for a in ("su", "giu", "sinistra"))
    rng = random.Random(0)
    assert all(scegli_curiosa(s, c, rng, epsilon=0.0) == "destra" for _ in range(20))


def test_previsione_2_porta_come_muro():
    """Sanità della previsione 2: viste solo porte chiuse senza chiave, l'ipotesi più corta dice
    che anche con la chiave non succede nulla."""
    s = da_testo("""
        #####
        #AD.#
        #####
    """)
    c = CervelloSimbolico2(0)
    c.update([Transizione(s, "destra", step(s, "destra"))])
    assert c.predici_esito((PORTA, VUOTO, True)) == "nulla"


def test_spazio_mai_vuoto_esplorando():
    """Come il test 10: la ricerca trova sempre almeno un'ipotesi, e il comitato non è mai vuoto."""
    rng = random.Random(4)
    c = CervelloSimbolico2(4)
    s = genera_livello(rng, max_chiavi=2, max_porte=2)
    for passo in range(500):
        if passo % 50 == 0:
            s = genera_livello(rng, max_chiavi=2, max_porte=2)
        a = scegli_curiosa(s, c, rng)
        dopo = step(s, a)
        c.update([Transizione(s, a, dopo)])
        assert c.comitato
        s = dopo
