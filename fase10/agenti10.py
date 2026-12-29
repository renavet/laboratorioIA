"""Fase 10: gli agenti.

- Casuale10: azioni a caso.
- Curioso10, guidato dal cervello "almeno k":
  1. se da qualche parte raggiungibile c'è qualcosa di incerto (almeno SOGLIA), ci va e lo prova;
  2. altrimenti sceglie una meta "avere almeno k di X" (o "tavolo vicino"), quella raggiunta meno volte, e ragiona
     all'indietro sulle regole imparate: quale azione dà X? che cosa le manca? E così via, fino a un'azione che si
     può fare subito. È possibile perché le regole hanno soglie: con le tabelle non si saprebbe quanto serve;
  3. se per una meta manca un blocco che non si vede, o nessuna meta è raggiungibile, va verso le caselle mai viste.
  Conoscenza di base dichiarata: "aria -> tavolo" rende vero "tavolo vicino" (idem fornace), e ciò che un esito
  aggiunge o toglie all'inventario ("assi +4").
"""
from __future__ import annotations

import random
from collections import Counter, deque

from . import mondo10 as M

SOGLIA, LAMBDA = 0.3, 0.005
LIVELLI = (1, 2, 3, 4, 8)
P_POCO_INCERTO = 0.1
PAZIENZA = 120       # passi dedicati al massimo a una meta
MAX_PROFONDITA = 9
ARIA = M.BLOCCHI.index("aria")
STAZIONI = {M.TAVOLO: "tavolo", M.FORNACE: "fornace"}


class Casuale10:
    nome = "casuale"

    def __init__(self, cervello, seme):
        self.rng = random.Random(seme)

    def scegli(self, oss):
        return self.rng.randrange(M.N_AZIONI)

    def dopo(self, passo):
        pass


def guadagni(esito) -> dict:
    """{oggetto: quantità aggiunta} di un esito."""
    out = {}
    for parte in esito:
        nome, _, n = parte.rpartition(" ")
        if n.startswith("+") and nome in M.OGGETTI:
            out[nome] = int(n)
    return out


class Curioso10:
    nome = "curiosa"

    def __init__(self, cervello, seme):
        self.c, self.rng = cervello, random.Random(seme)
        self.raggiunte = Counter()   # (caratteristica, livello) -> volte scelta come meta
        self.tentativi = Counter()   # (situazione, azione) provate per curiosità
        self.conteggi = Counter()    # quante volte si è deciso per curiosità, meta, esplorazione
        self._nuovo()

    def _nuovo(self):
        self.mappa, self.piano, self.meta, self.scadenza = {}, [], None, 0
        self.piazzati = set()  # blocchi messi dall'agente: riprenderli non fa guadagnare nulla

    def dopo(self, passo):
        self.tentativi[(passo.situazione, passo.azione)] += 1
        if passo.azione in M.PIAZZA and passo.esito:
            d = M.DIREZIONI[passo.oss.direzione]
            self.piazzati.add((passo.oss.pos[0] + d[0], passo.oss.pos[1] + d[1]))
        if passo.fine:
            self._nuovo()
        elif passo.azione in M.MOVIMENTI and self.piano and M.SI_SPOSTA not in passo.esito \
                and self.c.predict(passo.situazione, passo.azione) == ():
            pass  # girarsi verso un ostacolo è previsto
        elif not passo.esito and passo.azione not in M.MOVIMENTI:
            self.piano = []

    # --- mappa ---
    def _vicino(self, cella, nome):
        b = M.BLOCCHI.index(nome)
        return int(any(max(abs(p[0] - cella[0]), abs(p[1] - cella[1])) <= M.PORTATA for p in self.dove.get(b, ())))

    def _raggiungibili(self, oss):
        """{(r, c, d): distanza} e predecessori, camminando dove il cervello prevede che ci si sposti."""
        liv = tuple(oss.inventario)
        passa = {(a, b): M.SI_SPOSTA in self.c.predict(M.situazione(b, oss.mano, liv, 0, 0), a)
                 for a in M.DIREZIONI for b in range(len(M.BLOCCHI))}
        inizio = oss.pos + (oss.direzione,)
        dist, prec, coda = {inizio: 0}, {}, deque([inizio])
        while coda:
            st = coda.popleft()
            r, c, _ = st
            for a, (dr, dc) in M.DIREZIONI.items():
                t = (r + dr, c + dc)
                b = self.mappa.get(t)
                if b is None:
                    continue
                n = t + (a,) if passa[(a, b)] else (r, c, a)
                if n not in dist:
                    dist[n], prec[n] = dist[st] + 1, (st, a)
                    coda.append(n)
        return dist, prec

    def _strada(self, st):
        out = []
        while st in self.prec:
            st, a = self.prec[st]
            out.append(a)
        return out[::-1]

    # --- decisione ---
    def scegli(self, oss):
        for p, b in oss.vista.items():
            self.mappa[p] = b
        if not self.piano:
            self.piano = self._pianifica(oss)
        self.scadenza -= 1
        return self.piano.pop(0)

    def _pianifica(self, oss):
        self.oss = oss
        self.dove = {}
        for p, b in self.mappa.items():
            self.dove.setdefault(b, []).append(p)
        self.dist, self.prec = self._raggiungibili(oss)
        self.chiavi_naturali = {}  # come chiavi, senza i blocchi piazzati dall'agente
        self.chiavi = {}  # (davanti, tavolo, fornace) -> stato più vicino
        vic = {}
        for st, k in self.dist.items():  # in ordine di distanza
            cella = st[:2]
            if cella not in vic:
                vic[cella] = (self._vicino(cella, "tavolo"), self._vicino(cella, "fornace"))
            d = M.DIREZIONI[st[2]]
            t = (cella[0] + d[0], cella[1] + d[1])
            b = self.mappa.get(t)
            if b is not None:
                if t not in self.piazzati:
                    self.chiavi_naturali.setdefault((b,) + vic[cella], st)
                self.chiavi.setdefault((b,) + vic[cella], st)
        return (self._curiosita() or self._verso_meta() or self._esplora()
                or [self.rng.randrange(M.N_AZIONI)])

    def _mani(self):
        """{mano: azioni per averla} tra quelle possibili ora secondo il cervello."""
        o = self.oss
        out = {o.mano: []}
        sit = M.situazione(ARIA, o.mano, o.inventario, 0, 0)
        for a in range(M.N_AZIONI):
            for parte in self.c.predict(sit, a):
                if parte.startswith("in mano "):
                    out.setdefault(M.MANI.index(parte[8:]), [a])
        return out

    def _curiosita(self):
        o = self.oss
        # ogni tanto vale la pena provare anche ciò che è solo un po' incerto (terne mai viste)
        migliore, scelta = (0.0 if self.rng.random() < P_POCO_INCERTO else SOGLIA), None
        for mano, prima in self._mani().items():
            for (b, t, f), st in self.chiavi.items():
                sit = M.situazione(b, mano, o.inventario, t, f)
                for a in range(M.N_AZIONI):
                    if a in M.MOVIMENTI and a != st[2]:
                        continue
                    v = (self.c.uncertainty(sit, a) / (1 + self.tentativi[(sit, a)])
                         - LAMBDA * (self.dist[st] + len(prima)))
                    if v > migliore + 1e-12:
                        migliore, scelta = v, (st, prima, a)
        if scelta is None:
            return None
        self.conteggi["curiosità"] += 1
        st, prima, a = scelta
        return self._strada(st) + prima + [a]

    def _ha(self, j, k) -> bool:
        if j in STAZIONI:
            nome = STAZIONI[j]
            return bool(self._vicino(self.oss.pos, nome))
        return self.oss.inventario[j - 2] >= k

    def _verso_meta(self):
        if self.meta is not None and not self._ha(*self.meta) and self.scadenza > 0:
            p = self._ottieni(*self.meta, frozenset())
            if p:
                return p[1]
        self.meta = None
        possibili = [(j, k) for j in range(2, M.N_CAR) for k in ((1,) if j in STAZIONI else LIVELLI)
                     if not self._ha(j, k)]
        self.rng.shuffle(possibili)
        possibili.sort(key=lambda m: self.raggiunte[m])
        for m in possibili:
            self.manca_blocco = False
            p = self._ottieni(*m, frozenset())
            if p is None and self.manca_blocco:  # si saprebbe come fare, ma non si vede il blocco che serve
                p = self._esplora()
                if p:
                    return p
                continue
            if p:
                self.raggiunte[m] += 1
                self.meta, self.scadenza = m, PAZIENZA
                self.conteggi["mete"] += 1
                return p[1]
        return None

    def _ottieni(self, j, k, in_corso):
        """(costo stimato, prossime azioni) per arrivare ad avere almeno k della caratteristica j, o None."""
        if (j in in_corso) or len(in_corso) > MAX_PROFONDITA:
            return None
        in_corso = in_corso | {j}
        opzioni = []
        if j in STAZIONI:
            nome = STAZIONI[j]
            for (b, t, f), st in self.chiavi.items():
                if (t if j == M.TAVOLO else f) and self.dist[st] > 0:
                    opzioni.append((self.dist[st], self._strada(st)))
            if opzioni:
                return min(opzioni)
            voluto = lambda e: f"aria -> {nome}" in e
        else:
            voluto = lambda e: M.OGGETTI[j - 2] in guadagni(e)
        for a in range(M.N_AZIONI):
            for ctx, req, e in self.c.regole(a):
                if not voluto(e):
                    continue
                p = self._prepara(a, ctx, req, in_corso)
                if p:
                    manca = 1 if j in STAZIONI else k - self.oss.inventario[j - 2]
                    volte = 1 if j in STAZIONI else -(-manca // guadagni(e)[M.OGGETTI[j - 2]])
                    opzioni.append((p[0] * volte, p[1]))
        return min(opzioni) if opzioni else None

    def _prepara(self, a, ctx, req, in_corso):
        """(costo, prossime azioni) per eseguire l'azione a nel contesto ctx con i requisiti req, o None."""
        o = self.oss
        costo, prossime = 0, None
        mancano = [(j, k) for j, k in req.items() if not self._ha(j, k)]
        for j, k in sorted(mancano, key=lambda x: x[0] in STAZIONI):  # tavolo e fornace per ultimi
            p = self._ottieni(j, k, in_corso)
            if p is None:
                return None
            costo += p[0]
            prossime = prossime or p[1]
        mano = ctx.get(1, o.mano)
        prima = []
        if mano != o.mano:
            prima = self._mani().get(mano)
            if prima is None:  # l'attrezzo non c'è ancora
                nome = M.MANI[mano]
                if not mano:
                    return None
                p = self._ottieni(2 + M.OGGETTI.index(nome), 1, in_corso)
                if p is None:
                    return None
                costo += p[0]
                prossime = prossime or p[1]
                prima = []
        strada = []
        if 0 in ctx:
            serve_t, serve_f = M.TAVOLO in req, M.FORNACE in req
            stati = self.chiavi if a != M.SCAVA else self.chiavi_naturali
            st = [s for (b, t, f), s in stati.items()
                  if b == ctx[0] and (t or not serve_t) and (f or not serve_f)]
            if not st:
                self.manca_blocco = True
                return None
            s = min(st, key=self.dist.get)
            costo += self.dist[s]
            strada = self._strada(s)
        return costo + len(prima) + 1, prossime or strada + prima + [a]

    def _esplora(self):
        """Verso la casella raggiungibile più vicina da cui si vedrebbe qualcosa di nuovo."""
        R = M.RAGGIO
        for st in self.dist:  # in ordine di distanza
            r, c = max(R, min(M.LATO - 1 - R, st[0])), max(R, min(M.LATO - 1 - R, st[1]))
            if (r, c) == st[:2] and any((r + i, c + j) not in self.mappa for i in (-R, 0, R) for j in (-R, 0, R)):
                self.conteggi["esplorazioni"] += 1
                return self._strada(st) or None
        return None


AGENTI = {"casuale": Casuale10, "curiosa": Curioso10}
