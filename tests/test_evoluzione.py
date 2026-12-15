"""Test 63-70 della Fase 8: famiglia di mondi, primitive, idoneità e ricerca."""
import random

from mondo import da_testo, genera_livello, step

from evoluzione8 import Contatore, aggiunta_golosa, esaustiva, evolvi, incrocia, muta, ricerca_casuale, specie
from mondi8 import ESITI_8, MONDI, SCIVOLA, SPINGE_DUE, TIRA, step8
from primitive8 import (CASELLE, DAVANTI, DIETRO, DIREZIONE, IDEALE, N_PRIMITIVE, NOSTRE_TRE, TASCA,
                        TRE_AVANTI, ALLE_SPALLE, colonne, grezze, insieme_di_test, nome, registra)


def test_63_regole_nuove_dei_mondi():
    s = da_testo("########\n#AB....#\n########")
    dopo, e = step8(s, "destra", "ghiaccio")
    assert e == SCIVOLA and dopo.blocchi == {(6, 1)} and dopo.agente == (2, 1)
    t = da_testo("#######\n#ABB..#\n#######")
    dopo, e = step8(t, "destra", "treno")
    assert e == SPINGE_DUE and dopo.blocchi == {(3, 1), (4, 1)} and dopo.agente == (2, 1)
    assert step8(t, "destra", "base")[1] != SPINGE_DUE
    c = da_testo("######\n#.BA.#\n######")
    dopo, e = step8(c, "destra", "calamita")
    assert e == TIRA and dopo.blocchi == {(3, 1)} and dopo.agente == (4, 1)


def test_64_base_coincide_con_la_fase_2():
    rng = random.Random(3)
    for _ in range(30):
        s = genera_livello(rng, max_chiavi=2, max_porte=2)
        for a in ("su", "giu", "sinistra", "destra"):
            assert step8(s, a, "base")[0] == step(s, a)


def test_65_chiave_pesante_e_porte_verticali():
    s = da_testo("######\n#AB..#\n######\ntasca: 1")
    assert step8(s, "destra", "chiave pesante")[0] == s
    assert step8(s, "destra", "base")[0] != s
    p = da_testo("#####\n#AD.#\n#...#\n#####\ntasca: 1")
    assert step8(p, "destra", "porte verticali")[0] == p
    assert step8(p, "destra", "base")[0] != p


def test_66_primitive_orientate_con_la_mossa():
    assert N_PRIMITIVE == 31 and len(CASELLE) == 29
    assert nome(DAVANTI) == "1 avanti" and nome(DIETRO) == "2 avanti" and nome(TASCA) == "tasca"
    assert nome(TRE_AVANTI) == "3 avanti" and nome(ALLE_SPALLE) == "1 indietro"
    s = da_testo("#######\n#.AB..#\n#######")
    g = grezze(s, "destra")
    h = grezze(da_testo("#######\n#..BA.#\n#######"), "sinistra")
    assert g[DAVANTI] == h[DAVANTI] and g[DIETRO] == h[DIETRO] and g[ALLE_SPALLE] == h[ALLE_SPALLE]
    assert g[DIREZIONE] == 0 and grezze(s, "su")[DIREZIONE] == 1
    assert len(colonne({DAVANTI, TASCA})) == 6


def test_67_registrazione_e_test_ripetibili():
    x1, y1 = registra("treno", 4, 200)
    x2, y2 = registra("treno", 4, 200)
    assert (x1 == x2).all() and (y1 == y2).all() and x1.shape == (200, 5 * 29 + 2)
    xt, yt, gr = insieme_di_test("calamita", per_gruppo=10, max_livelli=200)
    assert len(xt) == len(yt) == len(gr) and ESITI_8.index(TIRA) in set(yt)


def _finta(insieme):
    """Idoneità finta: premia l'ideale, penalizza le primitive in più."""
    return len(insieme & IDEALE) - 0.1 * len(insieme - IDEALE)


def test_68_mutazioni_incrocio_specie():
    rng = random.Random(0)
    a = frozenset({1, 2, 3})
    for _ in range(50):
        m = muta(a, rng)
        assert m != a and all(0 <= p < N_PRIMITIVE for p in m)
    b = frozenset({3, 4})
    for _ in range(20):
        assert {3} <= incrocia(a, b, rng) <= a | b
    assert specie([a, frozenset({1, 2}), frozenset({20, 21})]) == [0, 0, 1]


def test_69_ricerche_trovano_l_ideale_con_idoneita_finta():
    assert aggiunta_golosa(_finta).scelto == IDEALE
    for con_specie in (True, False):
        c = evolvi(_finta, 1, con_specie=con_specie, popolazione=16, generazioni=40)
        assert c.migliore[0] == IDEALE
        assert len(c.storia) == len(c.visti) and c.storia == sorted(c.storia)
    r = ricerca_casuale(_finta, 0, valutazioni=50)
    assert len(r.visti) == 50


def test_70_esaustiva_conta_tutti_gli_insiemi():
    c = esaustiva(_finta, 2)
    assert len(c.visti) == 1 + N_PRIMITIVE + N_PRIMITIVE * (N_PRIMITIVE - 1) // 2
    assert len(c.migliore[0]) == 2 and c.migliore[0] <= IDEALE
    conta = Contatore(_finta)
    conta({1}), conta({1}), conta({2})
    assert len(conta.storia) == 2


# ------------------------------------------------------------------ 8e: pavimento colorato
from mondi8 import passa_ponte  # noqa: E402
from primitive8 import COPPIA_PONTE, N_PRIMITIVE_8E, TERNA_PONTE, P, pavimento_casuale  # noqa: E402


def test_71_ponte_dipende_dalla_coppia_di_colori():
    s = da_testo("#####\n#...#\n#.A.#\n#...#\n#####")
    x, y = s.agente
    for sx_, dx_, ag, atteso2, atteso3 in ((0, 0, 0, False, False), (1, 0, 0, True, True),
                                          (0, 1, 1, True, False), (1, 1, 1, False, True)):
        pav = {(x, y - 1): sx_, (x, y + 1): dx_, (x, y): ag}   # muovendo a destra: sinistra è su
        assert passa_ponte(pav, s, "destra", tre=False) == atteso2
        assert passa_ponte(pav, s, "destra", tre=True) == atteso3
        dopo, _ = step8(s, "destra", "ponte", pav)
        assert (dopo.agente != s.agente) == atteso2
    assert step8(s, "destra", "base", {})[0].agente != s.agente   # nei mondi della 8a i colori non contano


def test_72_primitive_colore_e_registrazione():
    assert N_PRIMITIVE_8E == 61 and nome(P["colore 1 a sinistra"]) == "colore 1 a sinistra"
    assert len(COPPIA_PONTE) == 2 and len(TERNA_PONTE) == 3 and nome(max(TERNA_PONTE)) == "colore dell'agente"
    x8, y8 = registra("base", 3, 300)
    xe, ye = registra("base", 3, 300, colori=True)
    assert (x8 == xe[:, :x8.shape[1]]).all() and (y8 == ye).all()     # stessi livelli e mosse
    assert xe.shape[1] == x8.shape[1] + 30
    assert colonne({P["colore dell'agente"]}) == [x8.shape[1] + 29]
    s = genera_livello(random.Random(1), max_chiavi=2, max_porte=2)
    pav = pavimento_casuale(random.Random(2), s)
    assert len(grezze(s, "su", pav)) == 61 and len(grezze(s, "su")) == 31


def _finta_coppia(insieme):
    """Parità: la coppia {40, 41} vale solo intera."""
    return 1.0 + 3.0 * ({40, 41} <= insieme) - 0.01 * len(insieme)


class _Menu61:
    n_primitive = 61

    def __call__(self, insieme):
        return _finta_coppia(frozenset(insieme))


def test_73_golosa_a_coppie_trova_la_parita():
    v = _Menu61()
    assert not {40, 41} <= aggiunta_golosa(v).scelto
    assert aggiunta_golosa(v, coppie=True).scelto == {40, 41}
    c = evolvi(v, 0, popolazione=8, generazioni=3)
    assert all(p < 61 for s in c.visti for p in s) and any(p >= 31 for s in c.visti for p in s)
    assert [m[0] for m in c.miglioramenti] == sorted(m[0] for m in c.miglioramenti)
