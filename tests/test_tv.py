"""Test 55-62 della Fase 7: la TV rumorosa."""
import random

from mondo import TV, cella, da_testo, disegna, genera_livello, step, step7

from cervelli.base import CAMBIA_CANALE, NULLA, Transizione, applica, esito, situazione2
from cervelli.simbolico7 import CASUALE, CervelloSimbolico7
from curiosita7 import CuriositaErrore

LIV = """
######
#.AT.#
#.B..#
######
"""


def test_55_tv_nel_disegno_e_ostacolo():
    s = da_testo(LIV + "canale: 1")
    assert cella(s, (3, 1)) == TV and s.canale == 1
    assert disegna(da_testo(disegna(s))) == disegna(s)
    assert step(s, "destra") == s                      # nel passo deterministico è un muro
    t = da_testo("######\n#.ABT#\n######")
    assert step(t, "destra") == t                      # un blocco non entra nella TV


def test_56_step7_rumore_forte_e_raro():
    s = da_testo(LIV)
    rng = random.Random(0)
    esiti = [step7(s, "destra", rng).canale for _ in range(400)]
    assert 150 < sum(esiti) < 250                      # metà e metà
    assert all(step7(s, "destra", rng).agente == s.agente for _ in range(20))
    cambi = sum(step7(s, "destra", rng, "raro") != s for _ in range(1000))
    assert 140 < cambi < 260                           # circa il 20%
    assert step7(s, "sinistra", rng) == step(s, "sinistra")


def test_57_generatore_senza_tv_invariato():
    for seme in range(20):
        a = genera_livello(random.Random(seme), max_chiavi=2, max_porte=2)
        b = genera_livello(random.Random(seme), max_chiavi=2, max_porte=2, tv=0)
        assert a == b and not a.tv
        c = genera_livello(random.Random(seme), max_chiavi=2, max_porte=2, tv=1)
        assert len(c.tv) == 1 and not (c.tv & (c.muri | c.blocchi | c.chiavi | c.porte | {c.agente}))


def test_58_esito_e_applica_del_canale():
    s = da_testo(LIV)
    t = da_testo(LIV + "canale: 1")
    assert esito(Transizione(s, "destra", t)) == CAMBIA_CANALE
    assert esito(Transizione(s, "destra", s)) == NULLA
    assert applica(s, "destra", CAMBIA_CANALE) == t
    assert applica(s, "sinistra", CAMBIA_CANALE) == s   # senza TV davanti non succede nulla
    assert applica(s, "sinistra", "agente").tv == s.tv  # le TV restano negli stati previsti


def _spingi(c, volte, rng, rumore="forte"):
    s = da_testo(LIV)
    for _ in range(volte):
        d = step7(s, "destra", rng, rumore)
        c.update([Transizione(s, "destra", d)])
        s = d
    return s


def test_59_cervello_con_caso_segna_la_tv_casuale():
    c = CervelloSimbolico7(0, caso=True)
    _spingi(c, 30, random.Random(1))
    sit = situazione2(da_testo(LIV), "destra")
    assert c.casuale(sit)
    assert c.uncertainty(da_testo(LIV), "destra") == 0  # il caso non è ignoranza
    s = da_testo(LIV)
    c.update([Transizione(s, "sinistra", step(s, "sinistra")), Transizione(s, "su", step(s, "su"))])
    assert not c.casuale(situazione2(s, "sinistra")) and not c.casuale(situazione2(s, "su"))


def test_60_cervello_deterministico_insegue_il_rumore():
    c = CervelloSimbolico7(0, caso=False)
    _spingi(c, 30, random.Random(1))
    assert c.cambi >= 5                                # l'ipotesi scelta cambia a ogni sorpresa
    assert not c.casuale(situazione2(da_testo(LIV), "destra"))
    assert c.uncertainty(da_testo(LIV), "destra") == 0  # l'esito visto per ultimo mette tutti d'accordo


def test_61_rumore_raro_previsto_con_l_esito_piu_frequente():
    c = CervelloSimbolico7(0, caso=True)
    _spingi(c, 60, random.Random(2), "raro")
    s = da_testo(LIV)
    assert c.casuale(situazione2(s, "destra"))
    assert c.predict(s, "destra") == s                 # più spesso non succede nulla


def test_62_curiosita_a_errore_resta_alta_alla_tv():
    c = CuriositaErrore(CervelloSimbolico7(0, caso=True))
    s = da_testo(LIV)
    assert c.uncertainty(s, "destra") == 1.0           # mai vista
    _spingi(c, 40, random.Random(3))
    assert c.uncertainty(s, "destra") > 0.3            # il rumore non si impara
    rng = random.Random(4)
    for _ in range(10):
        d = step7(s, "sinistra", rng)
        c.update([Transizione(s, "sinistra", d)])
    assert c.uncertainty(s, "sinistra") < 0.3          # la regola vera sì
