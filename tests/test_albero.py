"""Test 31-36 della Fase 4: il cervello ad albero di decisione."""
import random

from mondo import AZIONI, da_testo, genera_livello, step

from cervelli.albero import CervelloAlbero
from cervelli.base import Transizione
from compiti import esegui, genera_compiti
from misura2 import accuratezza2, insieme_di_test2
from pianifica import CuriositaPianificata

INSIEME = insieme_di_test2(0)[0]


def test_31_con_tutte_le_situazioni_arriva_al_100():
    for f in ("giuste", "ricche"):
        c = CervelloAlbero(0, f)
        c.update(INSIEME)
        assert accuratezza2(c, INSIEME)[0] == 1.0


def test_32_le_feature_povere_non_arrivano_al_100():
    """Senza 'dietro' le spinte non si possono imparare: il limite è nelle feature, non nei dati."""
    c = CervelloAlbero(0, "povere")
    c.update(INSIEME)
    c.update(insieme_di_test2(1)[0])
    assert accuratezza2(c, INSIEME)[0] < 1.0


def test_33_incertezza_del_bagging():
    vuoto = da_testo("""
        ######
        #A...#
        ######
    """)
    muro = da_testo("""
        ####
        #A##
        ####
    """)
    blocco = da_testo("""
        ######
        #AB..#
        ######
    """)
    c = CervelloAlbero(0)
    assert c.uncertainty(vuoto, "destra") == 1.0  # nessun dato: tutto incerto
    tr = [Transizione(vuoto, "destra", step(vuoto, "destra")), Transizione(muro, "destra", step(muro, "destra"))]
    c.update(tr * 20)
    assert c.uncertainty(vuoto, "destra") == 0 and c.uncertainty(muro, "destra") == 0
    c.update([Transizione(blocco, "destra", step(blocco, "destra"))])  # vista una volta in mezzo a 40
    assert c.uncertainty(blocco, "destra") > 0
    assert c.predict(blocco, "destra") == step(blocco, "destra")


def test_34_riproducibile_e_senza_effetti_collaterali():
    def corsa(seme):
        rng = random.Random(seme)
        c = CervelloAlbero(seme)
        s = genera_livello(rng, max_chiavi=2, max_porte=2)
        for _ in range(200):
            a = rng.choice(AZIONI)
            prima = s
            c.predict(s, a)
            assert s == prima
            dopo = step(s, a)
            c.update([Transizione(s, a, dopo)])
            s = dopo
        return [c.predict(t.prima, t.azione) for t in INSIEME[:300]], [c.uncertainty(t.prima, t.azione) for t in INSIEME[:300]]
    assert corsa(5) == corsa(5)


def test_35_pianificatore_e_compiti_funzionano_con_l_albero():
    c = CervelloAlbero(0)
    c.update(INSIEME)
    for k, compito in enumerate(genera_compiti(1, per_tipo=3)):
        r = esegui(compito, c, "aperto", random.Random(k))
        assert r["successo"] and r["passi"] == compito["ottimo"]
        assert esegui(compito, c, "ottimista", random.Random(k))["successo"]
    rng = random.Random(0)
    c = CervelloAlbero(0)
    scegli = CuriositaPianificata()
    s = genera_livello(rng, max_chiavi=2, max_porte=2)
    for _ in range(100):
        a = scegli(s, c, rng)
        dopo = step(s, a)
        c.update([Transizione(s, a, dopo)])
        s = dopo


def test_36_nessun_riaddestramento_per_righe_gia_note_e_sicure():
    c = CervelloAlbero(0)
    c.update(INSIEME)
    albero, insieme = c.principale, c.insieme
    certe = [t for t in INSIEME if c.uncertainty(t.prima, t.azione) == 0]
    assert certe
    c.update(certe[:50])
    assert c.principale is albero and c.insieme is insieme
