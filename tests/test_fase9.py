"""Test 74-80 della Fase 9: il ponte verso Craftax e i cervelli 9.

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
