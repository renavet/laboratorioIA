"""Test 74-88 della Fase 9: il ponte verso Craftax, i cervelli 9, gli agenti e le primitive della 9c.

I test 74-76 usano Craftax (JAX): se il pacchetto non c'è vengono saltati.
"""
import random
from collections import Counter

import numpy as np
import pytest

from fase9.cervelli9 import CervelloAlbero9, CervelloSimbolico9, _Dati, _lunghezza_dati
from fase9.ponte import AZIONI, CARATTERISTICHE, DAVANTI, DORME, FORNACE, N_CAR, OGGETTI, SI_SPOSTA, TAVOLO

A = {n: i for i, n in enumerate(AZIONI)}
LEGNO = 1 + OGGETTI.index("legno")


def sit(davanti="erba", tavolo=0, fornace=0, dorme=0, **inv):
    s = [0] * N_CAR
    s[0] = DAVANTI.index(davanti)
    for k, v in inv.items():
        s[1 + OGGETTI.index(k.replace("_", " "))] = v
    s[TAVOLO], s[FORNACE], s[DORME] = tavolo, fornace, dorme
    return tuple(s)


PICCONE = ("legno -1", "piccone di legno +1")


def test_74_prove_costruite_seguono_le_regole_del_mondo():
    pytest.importorskip("craftax")
    from fase9.ponte import prove_costruite
    prove = {(s, a): c for s, a, c in prove_costruite()}
    assert 8000 < len(prove) <= 14 * 4 * 12 * 14
    albero = prove[(sit("albero"), A["fai"])]
    assert albero == Counter({("bersaglio -> erba", "legno +1"): 8})
    assert prove[(sit("pietra"), A["fai"])] == Counter({(): 8})  # senza piccone la pietra non si rompe
    assert prove[(sit("erba"), A["destra"])] == Counter({(SI_SPOSTA,): 8})
    assert prove[(sit("acqua"), A["fai"])] == Counter({("beve",): 8})
    s = sit("erba", tavolo=1, legno=1)
    assert prove[(s, A["crea piccone di legno"])] == Counter({PICCONE: 8})
    assert prove[(sit("erba", legno=1), A["crea piccone di legno"])] == Counter({(): 8})  # niente tavolo
    erba = prove[(sit("erba"), A["fai"])]
    assert set(erba) <= {(), ("piantina +1",)}


def test_75_mondo_passo_e_situazione():
    pytest.importorskip("craftax")
    from fase9.ponte import Mondo9
    m = Mondo9(3)
    r = random.Random(3)
    visti = Counter()
    for _ in range(400):
        p = m.passo(r.randrange(len(AZIONI)))
        assert len(p.situazione) == N_CAR and p.traguardi.shape == (22,)
        if p.situazione[DORME]:
            assert SI_SPOSTA not in p.esito  # chi dorme non si muove
        visti[p.esito] += 1
    assert visti[(SI_SPOSTA,)] > 50 and visti[()] > 50


def test_76_lunghezza_in_bit():
    X = np.array([[0], [1], [1]])
    y = np.array([0, 1, 0])
    w = np.array([5.0, 1.0, 1.0])
    celle, bit = _lunghezza_dati(X, y, w, (0,))
    assert celle == 2 and bit == pytest.approx(2.0)  # casella 1: un esito su due, 1 bit a volta
    celle, bit = _lunghezza_dati(X, y, w, ())
    assert celle == 1 and bit > 2.0


def test_77_simbolico_trova_tavolo_e_legno():
    cs = CervelloSimbolico9(0)
    a = A["crea piccone di legno"]
    dati = []
    for legno in (0, 1, 2):
        for tavolo in (0, 1):
            for pietra in (0, 1):
                e = PICCONE if legno and tavolo else ()
                dati += [(sit(tavolo=tavolo, legno=legno, pietra=pietra), a, e)] * 3
    cs.update(dati)
    m = cs.modelli[a]
    assert m.forma == "piatta"
    assert {CARATTERISTICHE[i] for i in m.tabelle[None].S} == {"legno", "tavolo"}
    assert cs.predict(sit(tavolo=1, legno=2, pietra=1), a) == PICCONE
    assert not cs.casuale(sit(tavolo=1, legno=1), a)


def test_78_simbolico_separa_per_bersaglio_e_riconosce_il_caso():
    cs = CervelloSimbolico9(1)
    a = A["fai"]
    rng = random.Random(0)
    dati = []
    for _ in range(200):
        piccone = rng.randrange(2)
        dati.append((sit("albero", piccone_di_legno=piccone), a, ("bersaglio -> erba", "legno +1")))
        dati.append((sit("pietra", piccone_di_legno=piccone), a,
                     ("bersaglio -> sentiero", "pietra +1") if piccone else ()))
        dati.append((sit("erba", piccone_di_legno=piccone), a, ("piantina +1",) if rng.random() < 0.1 else ()))
    cs.update(dati)
    assert cs.casuale(sit("erba"), a) and cs.predict(sit("erba"), a) == ()
    assert cs.predict(sit("albero", piccone_di_legno=1), a) == ("bersaglio -> erba", "legno +1")
    assert cs.predict(sit("pietra", piccone_di_legno=1), a) == ("bersaglio -> sentiero", "pietra +1")
    assert cs.predict(sit("pietra"), a) == ()
    assert cs.uncertainty(sit("albero"), a) == 0.0


def test_79_simbolico_ripiega_su_combinazioni_mai_viste():
    cs = CervelloSimbolico9(2)
    a = A["crea piccone di legno"]
    cs.update([(sit(tavolo=1, legno=1), a, PICCONE)] * 3 + [(sit(tavolo=0, legno=1), a, ())] * 3 +
              [(sit(tavolo=1, legno=0), a, ())] * 3 + [(sit(tavolo=0, legno=0), a, ())] * 3)
    assert cs.predict(sit(tavolo=1, legno=3), a) in (PICCONE, ())  # legno 3 mai visto: ripiego, nessun errore
    assert cs.uncertainty(sit(tavolo=1, legno=3), a) > 0


def test_80_albero_impara_e_generalizza_le_soglie():
    ca = CervelloAlbero9(0)
    a = A["crea piccone di legno"]
    dati = [(sit(tavolo=t, legno=l), a, PICCONE if l and t else ()) for l in (0, 1, 2) for t in (0, 1)] * 2
    ca.update(dati)
    assert ca.predict(sit(tavolo=1, legno=3), a) == PICCONE  # soglia "legno > 0.5": vale anche per 3
    assert ca.predict(sit(tavolo=0, legno=3), a) == ()


# --- 9b: agenti ---

from fase9.agenti9 import (AgentePianificatore, Memoria, inventario_dopo, livelli, situazione as sit_agente)
from fase9.ponte import BLOCCHI, Osservazione, VISTA, MUORE


def _oss(pos, direzione=2, inventario=(0,) * 12, blocchi=None):
    b = np.full(VISTA, BLOCCHI.index("erba")) if blocchi is None else blocchi
    return Osservazione(pos, direzione, inventario, False, b, np.full(VISTA, -1))


def test_81_inventario_dopo_e_livelli():
    liv = livelli((5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    assert liv[0] == 3
    assert inventario_dopo(liv, ("legno -1", "piccone di legno +1"))[:7] == (2, 0, 0, 0, 0, 0, 1)
    assert inventario_dopo((0,) * 12, ("bersaglio -> erba", "legno +1"))[0] == 1


def test_82_memoria_ricorda_e_vede_il_tavolo():
    m = Memoria()
    b = np.full(VISTA, BLOCCHI.index("erba"))
    b[2, 3] = BLOCCHI.index("tavolo")  # in alto a sinistra in diagonale rispetto al centro (3, 4)
    m.aggiorna(_oss((10, 10), blocchi=b))
    assert m.blocco((9, 9)) == BLOCCHI.index("tavolo") and m.blocco((40, 40)) == -1
    assert m.vicino((10, 10), BLOCCHI.index("tavolo")) == 1 and m.vicino((12, 12), BLOCCHI.index("tavolo")) == 0


class _CervelloFinto:
    """Si muove su erba e sabbia, la lava uccide; incertezza 1 solo per "fai" davanti all'albero."""

    def predict(self, sit, a):
        nome = DAVANTI[sit[0]]
        if a in (1, 2, 3, 4):
            if nome == "lava":
                return (MUORE, SI_SPOSTA)
            return (SI_SPOSTA,) if nome in ("erba", "sabbia") else ()
        return ()

    def uncertainty(self, sit, a):
        return 1.0 if (a == A["fai"] and DAVANTI[sit[0]] == "albero") else 0.0


def test_83_pianificatore_va_all_albero_evitando_la_lava():
    b = np.full(VISTA, BLOCCHI.index("erba"))
    b[3, 5] = BLOCCHI.index("lava")    # subito a destra
    b[3, 7] = BLOCCHI.index("albero")  # tre caselle a destra
    ag = AgentePianificatore(_CervelloFinto(), 0)
    oss = _oss((20, 20), direzione=2, blocchi=b)
    azioni = []
    pos, d = (20, 20), 2
    for _ in range(12):
        a = ag.scegli(oss)
        azioni.append(a)
        if a in (1, 2, 3, 4):
            from fase9.agenti9 import DIREZIONI
            dr, dc = DIREZIONI[a]
            t = (pos[0] + dr, pos[1] + dc)
            assert ag.memoria.blocco(t) != BLOCCHI.index("lava")  # mai dentro la lava
            if ag.memoria.blocco(t) == BLOCCHI.index("erba"):
                pos = t
            d = a
            # la finestra si sposta con l'agente: la ricalcoliamo dalla memoria
            r0, c0 = pos[0] - 3, pos[1] - 4
            nb = np.array([[ag.memoria.blocco((r0 + i, c0 + j)) for j in range(9)] for i in range(7)])
            nb[nb < 0] = BLOCCHI.index("erba")
            oss = _oss(pos, direzione=d, blocchi=nb)
        else:
            break
    assert azioni[-1] == A["fai"]
    dr, dc = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}[d]
    assert ag.memoria.blocco((pos[0] + dr, pos[1] + dc)) == BLOCCHI.index("albero")


# --- 9b-bis ---

def test_84_coppie_mai_viste_rendono_incerti():
    cs = CervelloSimbolico9(0, coppie=True)
    a = A["crea piccone di legno"]
    cs.update([(sit(legno=1), a, ())] * 3 + [(sit(tavolo=1), a, ())] * 3 + [(sit(), a, ())] * 3)
    assert cs.uncertainty(sit(legno=1), a) == 0.0
    assert cs.uncertainty(sit(legno=1, tavolo=1), a) >= 0.5   # legno e tavolo mai visti insieme
    senza = CervelloSimbolico9(0)
    senza.update([(sit(legno=1), a, ())] * 3 + [(sit(tavolo=1), a, ())] * 3 + [(sit(), a, ())] * 3)
    assert senza.uncertainty(sit(legno=1, tavolo=1), a) < 0.5


class _CervelloRicette:
    """"fai" sull'albero dà legno; crea piccone è incerto solo con legno in tasca."""

    def predict(self, sit, a):
        if a in (1, 2, 3, 4):
            return (SI_SPOSTA,) if DAVANTI[sit[0]] == "erba" else ()
        if a == A["fai"] and DAVANTI[sit[0]] == "albero":
            return ("bersaglio -> erba", "legno +1")
        return ()

    def uncertainty(self, sit, a):
        return 1.0 if (a == A["crea piccone di legno"] and sit[LEGNO] > 0) else 0.0


def test_85_catene_raccoglie_legno_per_arrivare_all_ignoto():
    from fase9.agenti9 import AgenteCatene
    b = np.full(VISTA, BLOCCHI.index("erba"))
    b[3, 6] = BLOCCHI.index("albero")  # due caselle a destra
    ag = AgenteCatene(_CervelloRicette(), 0)
    piano = ag._pianifica(_oss((20, 20), direzione=1, blocchi=b)) if not ag.memoria.aggiorna(
        _oss((20, 20), direzione=1, blocchi=b)) else None
    assert piano[-1] == A["fai"] and ag.catene == 1
    assert all(x in (1, 2, 3, 4) for x in piano[:-1])


# --- 9c: primitive candidate e idoneità ---

def test_86_primitive_calcolate_dalla_finestra():
    from fase9.ponte import BLOCCHI, CREATURE, VISTA
    from fase9.primitive9 import N_PRIMITIVE, NOMI, NOSTRE, calcola, vicine
    bl = np.full((1,) + VISTA, BLOCCHI.index("erba"))
    cr = np.full((1,) + VISTA, -1)
    bl[0, 3, 5] = BLOCCHI.index("albero")       # a destra dell'agente (centro 3,4)
    bl[0, 1, 2] = BLOCCHI.index("tavolo")       # a 2 caselle
    cr[0, 4, 4] = CREATURE.index("mucca")       # sotto
    inv = np.zeros((1, 12), dtype=int)
    inv[0, 0] = 5
    p = calcola(bl, cr, [2], inv, [0], [(9, 5, 5, 9)], [1.0], [A["fai"]])[0]
    assert len(p) == N_PRIMITIVE == len(NOMI)
    nome = {n: p[i] for i, n in enumerate(NOMI)}
    assert DAVANTI[nome["bersaglio"]] == "albero" and nome["legno"] == 3
    assert nome["tavolo entro 1"] == 0 and nome["tavolo entro 2"] == 1 and nome["tavolo entro 3"] == 1
    assert nome["mucca entro 1"] == 1 and nome["luce"] == 2
    assert DAVANTI[nome["casella +1,+0"]] == "mucca"
    # il bersaglio di un movimento è nella direzione del movimento, non in quella guardata
    giu = calcola(bl, cr, [2], inv, [0], [(9, 5, 5, 9)], [1.0], [A["giù"]])[0]
    assert DAVANTI[giu[0]] == "mucca"
    assert len(NOSTRE) == 16 and NOMI.index("tavolo entro 2") in vicine(NOMI.index("tavolo entro 1"))


def _dati_finti(n=600, seme=0):
    """Mondo finto: 'crea piccone di legno' riesce se c'è legno e un tavolo entro 1; il resto non fa nulla."""
    from fase9.primitive9 import N_PRIMITIVE, NOMI
    rng = np.random.default_rng(seme)
    prim = rng.integers(0, 2, size=(n, N_PRIMITIVE)).astype(np.int16)
    prim[:, 0] = DAVANTI.index("erba")
    az = rng.choice([A["crea piccone di legno"], A["fermo"]], size=n)
    t1 = NOMI.index("tavolo entro 1")
    ok = (az == A["crea piccone di legno"]) & (prim[:, 1] > 0) & (prim[:, t1] == 1)
    esiti = [("legno -1", "piccone di legno +1") if o else () for o in ok]
    return prim, az, esiti


def test_87_idoneita_premia_tavolo_entro_1():
    from fase9.primitive9 import NOMI, Valutatore9
    prim, az, esiti = _dati_finti()
    pt, at, ep = _dati_finti(400, seme=1)
    conteggi = [Counter([e]) for e in ep]
    v = Valutatore9((prim, az, esiti), (pt, at, conteggi), punti=(200, 600))
    giusto = frozenset({1, NOMI.index("tavolo entro 1")})
    assert v(giusto) > v(frozenset({1, NOMI.index("tavolo entro 2")})) + 0.1
    assert v(giusto) > v(frozenset({1})) + 0.1
    assert v(frozenset()) == pytest.approx(0.5)  # sempre "nulla": metà dell'accuratezza bilanciata


def test_88_golosa_trova_la_coppia():
    from fase9.primitive9 import NOMI, Valutatore9, aggiunta_golosa9
    prim, az, esiti = _dati_finti()
    pt, at, ep = _dati_finti(400, seme=1)
    v = Valutatore9((prim, az, esiti), (pt, at, [Counter([e]) for e in ep]), punti=(600,))
    g = aggiunta_golosa9(v)
    assert {1, NOMI.index("tavolo entro 1")} <= set(g.scelto)
    assert v(g.scelto) > 0.95


def test_89_traguardi_associa_esito_e_ignora_morte():
    from fase9.agenti9 import AgenteTraguardi
    from fase9.ponte import Passo
    ag = AgenteTraguardi(CervelloSimbolico9(0, coppie=True), 0)
    t0 = np.zeros(22, dtype=bool)
    t1 = t0.copy(); t1[0] = True
    ag.dopo(Passo(sit("albero"), A["fai"], ("bersaglio -> erba", "legno +1"), False, t1))
    assert ag.premi == {(A["fai"], ("bersaglio -> erba", "legno +1")): {0}}
    t2 = t1.copy(); t2[15] = True
    ag.dopo(Passo(sit("erba"), A["piazza pietra"], ("muore",), True, t2))
    assert len(ag.premi) == 1 and ag.fatti is None  # la morte non si associa; episodio nuovo


# --- 9e: l'LLM scrive le regole ---

def test_90_nomi_anonimi_vanno_e_tornano():
    from fase9.llm9 import Nomi
    for anonimi in (False, True):
        n = Nomi(anonimi, seme=3)
        e = ("bersaglio -> tavolo", "legno -2")
        mostrato = n.esito_mostrato(e)
        assert n.esito_vero(mostrato) == tuple(sorted(e))
        assert n.esito_vero(["si sposta", n.eventi["beve"]]) == ("beve", "si sposta")
        assert n.esito_vero(["bersaglio -> qualcosa che non esiste"]) is None
        caso = n.caso(sit("albero", tavolo=1, legno=2), A["fai"])
        assert (caso[0] == "fai") != anonimi and ("albero" in caso[1]) != anonimi
    assert "tavolo" not in Nomi(True, 3).esito_mostrato(("bersaglio -> tavolo",))[0]


def test_91_llm_tiene_il_programma_che_spiega_i_dati():
    from fase9.llm9 import CervelloLLM9
    from modelli_linguistici import Finto
    codice = '''```python
def esito(azione, davanti, inventario, tavolo_vicino, fornace_vicina, dorme):
    if azione == "crea piccone di legno" and tavolo_vicino and inventario.get("legno", 0) >= 1:
        return ["legno -1", "piccone di legno +1"]
    return []
```'''
    m = Finto(["niente codice", codice])
    c = CervelloLLM9(0, m)
    c.update([(sit(tavolo=1, legno=1), A["crea piccone di legno"], ("legno -1", "piccone di legno +1")),
              (sit(legno=1), A["crea piccone di legno"], ()), (sit(), A["fermo"], ())])
    assert c.controlla().startswith("nuovo programma (0 errori")
    assert m.chiamate == 2  # la prima risposta senza codice viene corretta
    assert c.controlla() == "tenuto" and m.chiamate == 2
    assert c.predict(sit(tavolo=1, legno=3), A["crea piccone di legno"]) == ("legno -1", "piccone di legno +1")
    c.chiudi()
