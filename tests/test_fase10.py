"""Test 92-100 della Fase 10: il mondo simulato con le regole di Minecraft, il cervello "almeno k", l'agente."""
import random

from fase10 import mondo10 as M
from fase10.agenti10 import AGENTI, Curioso10
from fase10.cervelli10 import CervelloSoglie, consumi

A = {n: i for i, n in enumerate(M.AZIONI)}


def prova(davanti="aria", mano="vuota", tavolo=False, fornace=False, azione="scava", **inv):
    q = {k.replace("_", " "): v for k, v in inv.items()}
    return M._prova(M.Mondo10(0), davanti, M.MANI.index(mano), q, tavolo, fornace, A[azione])


def test_92_scavare_dipende_dall_attrezzo_in_mano():
    assert prova("tronco")[2] == ("tronco +1", "tronco -> aria")
    assert prova("pietra")[2] == ("pietra -> aria",)  # si rompe, ma il materiale è perso
    assert prova("pietra", piccone_di_legno=1)[2] == ("pietra -> aria",)  # averlo non basta
    assert prova("pietra", "piccone di legno")[2] == ("pietra -> aria", "pietrisco +1")
    assert prova("minerale di ferro", "piccone di legno")[2] == ("minerale di ferro -> aria",)
    assert "diamante +1" in prova("minerale di diamante", "piccone di ferro")[2]
    assert prova("roccia madre", "piccone di diamante")[2] == ()


def test_93_ricette_con_quantita_e_tavolo():
    p = "crea piccone di legno"
    assert prova(azione=p, tavolo=True, assi=3, bastoni=2)[2] == ("assi -3", "bastoni -2", "piccone di legno +1")
    assert prova(azione=p, tavolo=False, assi=3, bastoni=2)[2] == ()
    assert prova(azione=p, tavolo=True, assi=2, bastoni=2)[2] == ()
    assert prova(azione="crea fornace", tavolo=True, pietrisco=7)[2] == ()
    assert prova(azione="crea fornace", tavolo=True, pietrisco=8)[2] == ("fornace +1", "pietrisco -8")
    assert prova(azione="fondi ferro", fornace=True, ferro_grezzo=1, carbone=1)[2] == (
        "carbone -1", "ferro grezzo -1", "lingotto di ferro +1")


def test_94_attrezzo_si_consuma():
    m = M.Mondo10(0)
    m.inv["piccone di legno"], m.mano = 1, 1
    for i in range(M.DATI["durata"]["wooden_pickaxe"]):
        m.mappa[m.bersaglio(M.SCAVA)] = "pietra"
        e = m.passo(M.SCAVA).esito
    assert "piccone di legno -1" in e and m.mano == 0


def test_95_stesso_seme_stessa_arena():
    assert M.arena(5) == M.arena(5) != M.arena(6)
    m, n = M.Mondo10(3), M.Mondo10(3)
    r = random.Random(0)
    for _ in range(600):
        a = r.randrange(M.N_AZIONI)
        assert m.passo(a) == n.passo(a)


def test_96_le_prove_seguono_i_requisiti_veri():
    for s, a, e in M.prove_costruite():
        if a in M.CREA or a == M.FONDI:
            q, tav, forn = M.serve(a)
            ok = all(s[2 + M.OGGETTI.index(o)] >= k for o, k in q.items())
            assert bool(e) == (ok and s[M.TAVOLO] >= tav and s[M.FORNACE] >= forn)


def test_97_il_cervello_trova_la_ricetta():
    c = CervelloSoglie()
    a = A["crea piccone di legno"]
    casi = [(True, 1, 2), (True, 3, 0), (False, 8, 8), (True, 5, 4)]
    for t, assi, bastoni in casi:
        c.update([prova(azione="crea piccone di legno", tavolo=t, assi=assi, bastoni=bastoni)])
    (ctx, req, e), = c.regole(a)
    assert ctx == {} and req == {2 + M.OGGETTI.index("assi"): 3, 2 + M.OGGETTI.index("bastoni"): 2, M.TAVOLO: 1}
    s, _, vero = prova(azione="crea piccone di legno", tavolo=True, assi=3, bastoni=2)
    assert c.predict(s, a) == vero
    s, _, _ = prova(azione="crea piccone di legno", tavolo=True, assi=2, bastoni=2)
    assert c.predict(s, a) == ()


def test_98_la_mano_conta_solo_dove_serve():
    c = CervelloSoglie()
    for b in ("terra", "sabbia", "tronco", "pietra", "minerale di carbone"):
        for mano in ("vuota", "piccone di legno", "piccone di pietra"):
            for _ in range(2):
                c.update([prova(b, mano)])
    ctx = [r[0] for r in c.regole(M.SCAVA)]
    assert {0: M.BLOCCHI.index("terra")} in ctx  # per la terra la mano non conta
    assert {0: M.BLOCCHI.index("pietra"), 1: 0} in ctx  # per la pietra sì
    s, a, e = prova("pietra", "piccone di pietra")
    assert c.predict(s, a) == e
    assert consumi(("assi -3", "bastoni -2")) == {M.OGGETTI.index("assi"): 3, M.OGGETTI.index("bastoni"): 2}


def test_99_l_agente_curioso_arriva_al_piccone_di_pietra():
    m, c = M.Mondo10(1), CervelloSoglie()
    g, oss = Curioso10(c, 1), m.osserva()
    visti = set()
    for _ in range(2500):
        p = m.passo(g.scegli(oss))
        c.update([(p.situazione, p.azione, p.esito)])
        g.dopo(p)
        visti |= p.traguardi
        oss = p.oss
    assert "ottieni piccone di pietra" in visti
    assert set(AGENTI) == {"casuale", "curiosa"}


def test_100_un_eccezione_rara_si_ricontrolla():
    for ricontrolla, atteso in ((True, 1.0), (False, 0.0)):
        c = CervelloSoglie(ricontrolla)
        for mano in ("vuota", "piccone di legno", "piccone di pietra"):
            c.update([prova("minerale di diamante", mano)])
        s, a, e = prova("minerale di diamante", "piccone di ferro")
        c.update([(s, a, e)])  # il primo diamante
        assert c.predict(s, a) != e  # la regola più corta lo ignora
        assert c.uncertainty(s, a) == atteso
    c = CervelloSoglie()
    c.update([prova("minerale di diamante", m) for m in ("vuota", "piccone di legno", "piccone di pietra")])
    c.update([(s, a, e)] * 2)
    assert c.predict(s, a) == e
