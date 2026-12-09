"""Test 37-44 della Fase 5: il cervello a reti neurali (insieme di 5 reti)."""
import random

import numpy as np
import pytest

from mondo import AZIONI, da_testo, genera_livello, step

from cervelli import reti
from cervelli.base import ESITI_2, Transizione
from cervelli.reti import CervelloReti, InsiemePreparato, _Reti, accuratezza_rapida, finestra, griglia
from compiti import esegui, genera_compiti
from misura2 import accuratezza2, insieme_di_test2
from pianifica import CuriositaPianificata

INSIEME = insieme_di_test2(0)[0]

STANZA = da_testo("""
    #######
    #A.B..#
    #..K..#
    #...D.#
    #######
""")


def test_37_codifica_finestra_e_griglia():
    f = finestra(STANZA)
    assert f.shape == (4, 7, 7)
    c = 3  # centro = agente in (1, 1)
    assert f[:, c, c].sum() == 0                     # la casella dell'agente è vuota
    assert f[0, c, c - 1] == 1 and f[0, c - 1, c] == 1  # muri a sinistra e sopra
    assert f[0, 0, 0] == 1                           # fuori griglia = muro
    assert f[1, c, c + 2] == 1                       # blocco in (3, 1)
    assert f[2, c + 1, c + 2] == 1                   # chiave in (3, 2)
    assert f[3, c + 2, c + 3] == 1                   # porta in (4, 3)
    assert (f.sum(axis=0) <= 1).all()
    g = griglia(STANZA)
    assert g.shape == (5, 5, 7) and g[4, 1, 1] == 1 and g[4].sum() == 1


@pytest.mark.parametrize("arch", reti.ARCHITETTURE)
def test_38_forme_e_gradiente(arch):
    """Le uscite hanno la forma giusta e il gradiente scritto a mano coincide con quello numerico."""
    forma = (5, 8, 8) if arch == "griglia" else (4, 7, 7)
    rng = np.random.default_rng(0)
    r = _Reti(arch, rng, 2, forma)
    for k in r.p:
        r.p[k] = r.p[k].astype(np.float64)
    img = (rng.random((2, 3) + forma) < 0.3).astype(np.float64)
    ext = rng.random((2, 3, 5))
    y = rng.integers(0, len(ESITI_2), (2, 3))
    assert r.avanti(img, ext).shape == (2, 3, len(ESITI_2))
    # il calcolo per le 4 azioni insieme dà gli stessi numeri del calcolo normale
    ext4 = rng.random((3, 4, 5))
    a = r.avanti_4azioni(img[0], ext4)
    b = r.avanti(np.broadcast_to(np.repeat(img[0], 4, axis=0), (2, 12) + forma),
                 np.broadcast_to(ext4.reshape(12, 5), (2, 12, 5))).reshape(2, 3, 4, len(ESITI_2))
    assert a.shape == (2, 3, 4, len(ESITI_2)) and np.allclose(a, b)
    _, g = r.gradiente(img, ext, y)
    for k in r.p:
        for _ in range(3):
            i = tuple(rng.integers(0, s) for s in r.p[k].shape)
            vecchio = r.p[k][i]
            r.p[k][i] = vecchio + 1e-6
            piu = r.gradiente(img, ext, y)[0].sum()
            r.p[k][i] = vecchio - 1e-6
            meno = r.gradiente(img, ext, y)[0].sum()
            r.p[k][i] = vecchio
            num = (piu - meno) / 2e-6
            assert abs(num - g[k][i]) <= 1e-5 * (abs(num) + abs(g[k][i])) + 1e-9


def test_39_incertezza_1_prima_dei_dati_e_addestramento_ogni_10():
    c = CervelloReti(0, "mlp")
    assert all(c.uncertainty(STANZA, a) == 1.0 for a in AZIONI)
    tr = [Transizione(t.prima, t.azione, t.dopo) for t in INSIEME[:9]]
    c.update(tr)
    assert c.addestramenti == 0 and c.uncertainty(STANZA, "destra") == 1.0
    c.update(INSIEME[9:25])
    assert c.addestramenti == 2 and c.nuove == 5


def test_40_riproducibile_e_senza_effetti_collaterali():
    def corsa(seme):
        rng = random.Random(seme)
        c = CervelloReti(seme, "cnn")
        s = genera_livello(rng, max_chiavi=2, max_porte=2)
        for _ in range(60):
            a = rng.choice(AZIONI)
            prima, pesi = s, {k: v.copy() for k, v in c.reti.p.items()}
            c.predict(s, a)
            c.uncertainty(s, a)
            assert s == prima and all((c.reti.p[k] == pesi[k]).all() for k in pesi)
            dopo = step(s, a)
            c.update([Transizione(s, a, dopo)])
            s = dopo
        return ([c.predict(t.prima, t.azione) for t in INSIEME[:200]],
                [c.uncertainty(t.prima, t.azione) for t in INSIEME[:200]])
    assert corsa(3) == corsa(3)
    assert corsa(3) != corsa(4)


def test_41_accuratezza_rapida_uguale_ad_accuratezza2():
    c = CervelloReti(0, "mlp")
    c.update(INSIEME[::7])
    prep = InsiemePreparato(INSIEME)
    assert accuratezza_rapida(c, prep) == pytest.approx(accuratezza2(c, INSIEME))
    g = CervelloReti(0, "griglia")
    g.update(INSIEME[::7])
    assert accuratezza_rapida(g, InsiemePreparato(INSIEME, griglia_intera=True)) == pytest.approx(accuratezza2(g, INSIEME))


def test_42_con_tutti_i_dati_e_abbastanza_addestramento_arriva_al_100():
    """Prova di capacità: le reti riescono a imparare (anche a memoria) tutto l'insieme di test."""
    c = CervelloReti(0, "mlp")
    c.update(INSIEME + insieme_di_test2(1)[0])
    c.addestra(3000)
    assert accuratezza2(c, INSIEME)[0] == 1.0
    assert max(c.uncertainty(t.prima, t.azione) for t in INSIEME) <= 0.2


def test_43_ottimista_sull_ensemble():
    c = CervelloReti(0, "mlp")
    c.update(INSIEME[::5])
    for t in INSIEME[:100]:
        succ = c.successori_ottimisti(t.prima, t.azione)
        assert succ[0] == c.predict(t.prima, t.azione)
        assert len(succ) == len(set(succ))
        if c.uncertainty(t.prima, t.azione) == 0:
            assert len(succ) == 1


def test_44_pianificatore_e_compiti_funzionano_con_le_reti():
    c = CervelloReti(0, "mlp")
    c.update(INSIEME + insieme_di_test2(1)[0])
    c.addestra(3000)
    # Le reti non generalizzano perfettamente fuori dai dati: qui si controlla che tutto giri e che
    # l'ottimista sull'ensemble riesca almeno in metà dei compiti.
    riusciti = 0
    compiti = genera_compiti(1, per_tipo=2)
    for k, compito in enumerate(compiti):
        r = esegui(compito, c, "ripianifica", random.Random(k))
        assert set(r) == {"successo", "passi", "impossibile_iniziale"}
        riusciti += esegui(compito, c, "ottimista", random.Random(k))["successo"]
    assert riusciti >= len(compiti) / 2
    rng = random.Random(0)
    c = CervelloReti(0, "cnn")
    scegli = CuriositaPianificata()
    s = genera_livello(rng, max_chiavi=2, max_porte=2)
    for _ in range(40):
        a = scegli(s, c, rng)
        dopo = step(s, a)
        c.update([Transizione(s, a, dopo)])
        s = dopo
