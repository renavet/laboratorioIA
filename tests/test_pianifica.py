"""Test 22-28 della Fase 3: pianificatore, curiosità che pianifica, compiti."""
import copy
import random

import pytest

from mondo import AZIONI, da_testo, step

from cervelli.base import Transizione
from cervelli.simbolico2 import CervelloSimbolico2
from compiti import TIPI_COMPITO, esegui, genera_compiti, tipo_compito
from esplorazione import scegli_curiosa
from pianifica import CuriositaPianificata, bfs, piano_verso, piano_verso_incertezza


def segui(s, piano, modello=step):
    for a in piano:
        s = modello(s, a)
    return s


def test_22_percorso_piu_corto_con_modello_vero():
    """Verifica la BFS senza errori del modello di mezzo: lunghezza nota in un piccolo labirinto."""
    s = da_testo("""
        #######
        #A#...#
        #.#.#.#
        #...#.#
        #######
    """)
    piano = piano_verso(s, step, (5, 3))
    assert len(piano) == 10
    assert segui(s, piano).agente == (5, 3)


def test_23_usa_spinte_chiavi_e_porte_quando_servono():
    """Le mosse 'strane' sono le prime che un pianificatore sbaglia."""
    spinta = da_testo("""
        ######
        #AB..#
        ######
    """)
    assert piano_verso(spinta, step, (3, 1)) == ["destra", "destra"]
    porta = da_testo("""
        #######
        #K#...#
        #A#.#.#
        #.D.#.#
        #######
    """)
    piano = piano_verso(porta, step, (5, 3))
    assert piano is not None and piano[0] == "su"  # prima la chiave
    assert segui(porta, piano).agente == (5, 3)


def test_24_irraggiungibile_restituisce_none():
    """Distingue 'impossibile' da un piano qualsiasi."""
    s = da_testo("""
        #######
        #A#...#
        #.#...#
        #######
    """)
    assert piano_verso(s, step, (4, 1)) is None
    assert bfs(s, step, lambda t: t.agente == (1, 1)) == []


def test_25_la_bfs_non_modifica_stato_ne_cervello():
    """Come il test 7: niente effetti nascosti."""
    s = da_testo("""
        ######
        #AB.K#
        #..D.#
        ######
    """)
    c = CervelloSimbolico2(0)
    c.update([Transizione(s, "giu", step(s, "giu"))])
    prima_s, prima_c = copy.deepcopy(s), (dict(c.osservati), list(c.comitato), c._scelto)
    piano_verso(s, c.predict, (3, 2))
    piano_verso_incertezza(s, c)
    assert s == prima_s and (dict(c.osservati), list(c.comitato), c._scelto) == prima_c


def test_26_la_curiosita_pianificata_raggiunge_l_incertezza_lontana():
    """A un passo non c'è nulla di incerto; a cinque passi c'è un blocco mai spinto."""
    s = da_testo("""
        #########
        #A......#
        #.......#
        #.....B.#
        #.......#
        #########
    """)
    c = CervelloSimbolico2(0)
    # ha visto movimenti nel vuoto e muri, mai un blocco
    for stato, a in ((s, "destra"), (s, "giu"), (s, "su"), (s, "sinistra")):
        c.update([Transizione(stato, a, step(stato, a))])
    vuoto_a_muro = da_testo("""
        #####
        #.A.#
        #####
    """)
    for a in AZIONI:
        c.update([Transizione(vuoto_a_muro, a, step(vuoto_a_muro, a))])
    assert all(c.uncertainty(s, a) == 0 for a in AZIONI)
    piano = piano_verso_incertezza(s, c)
    assert piano is not None and len(piano) >= 4
    fine = segui(s, piano[:-1], c.predict)
    assert c.uncertainty(fine, piano[-1]) > 0
    scegli = CuriositaPianificata(epsilon=0.0)
    rng = random.Random(0)
    # la curiosa a un passo invece sceglie a caso: nessuna azione incerta
    assert scegli(s, c, rng) == piano[0]


def test_27_ripianificare_supera_il_pessimismo():
    """Con un modello che crede la chiave un ostacolo, l'esecuzione ripianificata si sblocca."""
    s = da_testo("""
        #######
        #K#...#
        #A#.#.#
        #.D.#.#
        #######
    """)
    c = CervelloSimbolico2(0)
    muro = da_testo("""
        #####
        #A#.#
        #...#
        #####
    """)
    vuoto = da_testo("""
        #####
        #A..#
        #####
    """)
    c.update([Transizione(muro, "destra", step(muro, "destra")), Transizione(vuoto, "destra", step(vuoto, "destra"))])
    assert c.predici_esito(("chiave", "muro", False)) == "nulla"  # pessimista
    compito = {"stato": s, "obiettivo": (5, 3), "tipo": "porta", "ottimo": len(piano_verso(s, step, (5, 3)))}
    assert not esegui(compito, c, "aperto", random.Random(0))["successo"]
    successi = sum(esegui(compito, c, "ripianifica", random.Random(k))["successo"] for k in range(20))
    assert successi >= 10


def test_28_compiti_raggiungibili_e_del_tipo_dichiarato():
    """Non misurare la cosa sbagliata: ogni compito è raggiungibile e del tipo dichiarato."""
    compiti = genera_compiti(0, per_tipo=5)
    assert {c["tipo"] for c in compiti} == set(TIPI_COMPITO)
    for c in compiti:
        assert tipo_compito(c["stato"], c["obiettivo"]) == (c["tipo"], c["ottimo"])
        assert 6 <= c["ottimo"] <= 20


def test_modello_vero_risolve_tutti_i_compiti():
    """Con il modello vero (un cervello che ha visto tutto) l'esecuzione riesce sempre."""
    from misura2 import insieme_di_test2
    c = CervelloSimbolico2(0)
    c.update(insieme_di_test2(0)[0])
    for k, compito in enumerate(genera_compiti(1, per_tipo=4)):
        r = esegui(compito, c, "aperto", random.Random(k))
        assert r["successo"] and r["passi"] == compito["ottimo"]


def _cervello_pessimista():
    """Ha visto solo un muro e una casella vuota: crede che chiavi e porte siano ostacoli."""
    c = CervelloSimbolico2(0)
    muro = da_testo("""
        #####
        #A#.#
        #...#
        #####
    """)
    vuoto = da_testo("""
        #####
        #A..#
        #####
    """)
    c.update([Transizione(muro, "destra", step(muro, "destra")), Transizione(vuoto, "destra", step(vuoto, "destra"))])
    return c


def test_29_l_ottimismo_sull_ignoto_attraversa_chiave_e_porta():
    """Il pianificatore ottimista sull'ignoto trova subito un piano e riesce in tutti i casi."""
    s = da_testo("""
        #######
        #K#...#
        #A#.#.#
        #.D.#.#
        #######
    """)
    c = _cervello_pessimista()
    compito = {"stato": s, "obiettivo": (5, 3), "tipo": "porta", "ottimo": len(piano_verso(s, step, (5, 3)))}
    for k in range(20):
        r = esegui(compito, c, "ottimista-ignoto", random.Random(k))
        assert r["successo"] and not r["impossibile_iniziale"]
    assert c.predici_esito(("chiave", "muro", False)) == "nulla"  # il cervello di partenza non cambia


def test_30_l_ottimismo_non_tocca_cio_che_e_stato_osservato():
    """Dove una situazione è stata vista, l'unico esito possibile è quello visto; altrove il primo
    esito possibile è quello del cervello, e l'ottimismo sull'ignoto ammette tutti gli esiti."""
    from misura2 import insieme_di_test2
    insieme = insieme_di_test2(0)[0]
    c = CervelloSimbolico2(3)
    c.update(insieme[:40])
    for i, sit in enumerate(c.lingua.situazioni):
        for ignoto in (False, True):
            possibili = c.esiti_possibili(sit, ignoto)
            assert possibili[0] == c.predici_esito(sit)
            if i in c.osservati:
                assert possibili == [c.predici_esito(sit)]
            elif ignoto:
                assert sorted(possibili) == sorted(c.lingua.esiti)
            else:
                assert set(possibili) == {c.lingua.esiti[b[i]] for b in c.comitato}
    for t in insieme[:300]:
        assert c.predict(t.prima, t.azione) in c.successori_ottimisti(t.prima, t.azione)
