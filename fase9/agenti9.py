"""Fase 9b: gli agenti che scelgono cosa provare in Craftax.

- Memoria: la mappa di ciò che l'agente ha visto (finestra 7x9 a ogni passo), -1 dove non sa. In un mondo
  nuovo (dopo la morte) la mappa riparte vuota; il cervello no.
- AgenteCasuale: azioni a caso (come nella 9a).
- AgenteCuriosoLocale: tra le 17 azioni sceglie quella su cui il comitato del cervello è meno d'accordo,
  guardando solo dove si trova (curiosità della Fase 1).
- AgentePianificatore: sulla mappa ricordata cerca la coppia (casella da guardare, azione) che vale di più,
  ci va con il percorso più breve e la prova (curiosità che pianifica, Fase 3).
  Valore = incertezza del cervello + GAMMA x novità, meno LAMBDA x distanza, diviso (1 + tentativi già fatti
  nella stessa situazione). Novità: se il cervello prevede che l'azione cambi l'inventario, la massima
  incertezza delle azioni "crea" e "piazza" con l'inventario nuovo (così raccogliere ha valore finché
  apre ricette ignote). Una situazione mai vista ha incertezza piena (ottimismo verso l'ignoto).
  Il percorso si cerca sugli stati (casella, direzione): un movimento verso una casella che il cervello
  prevede attraversabile sposta l'agente, verso le altre lo gira soltanto. Si evitano le mosse che il
  cervello prevede mortali e le caselle mai viste. Se nulla vale almeno SOGLIA, va verso la casella
  attraversabile più vicina al confine del conosciuto; se non c'è, fa un'azione a caso.
"""
from __future__ import annotations

import random
from collections import Counter, deque

import numpy as np

from .ponte import (AZIONI, BLOCCHI, DAVANTI, MAX_LIVELLO, MOVIMENTI, MUORE, N_AZIONI, OGGETTI, SI_SPOSTA,
                    VISTA, Osservazione)

DIREZIONI = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}  # come DIRECTIONS di Craftax
VICINI8 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
LATO = 64
TAVOLO_B, FORNACE_B, FUORI_B, ERBA_B = (BLOCCHI.index(n) for n in ("tavolo", "fornace", "fuori mappa", "erba"))
AZIONI_RICETTE = tuple(range(7, 17))  # piazza e crea
GAMMA, LAMBDA, SOGLIA = 0.5, 0.01, 0.1


class Memoria:
    def __init__(self):
        self.mappa = np.full((LATO, LATO), -1, dtype=np.int64)
        self.oss: Osservazione | None = None

    def aggiorna(self, oss: Osservazione):
        self.oss = oss
        r0, c0 = oss.pos[0] - VISTA[0] // 2, oss.pos[1] - VISTA[1] // 2
        for i in range(VISTA[0]):
            for j in range(VISTA[1]):
                r, c = r0 + i, c0 + j
                if 0 <= r < LATO and 0 <= c < LATO:
                    self.mappa[r, c] = oss.blocchi[i, j]

    def blocco(self, cella) -> int:
        r, c = cella
        if not (0 <= r < LATO and 0 <= c < LATO):
            return FUORI_B
        return int(self.mappa[r, c])

    def cosa(self, cella) -> int:
        """Ciò che c'è nella casella per il cervello: la creatura se la si vede ora, altrimenti il blocco."""
        o = self.oss
        i, j = cella[0] - o.pos[0] + VISTA[0] // 2, cella[1] - o.pos[1] + VISTA[1] // 2
        if 0 <= i < VISTA[0] and 0 <= j < VISTA[1] and o.creature[i, j] >= 0:
            return len(BLOCCHI) + int(o.creature[i, j])
        return self.blocco(cella)

    def vicino(self, cella, tipo) -> int:
        return int(any(self.blocco((cella[0] + dr, cella[1] + dc)) == tipo for dr, dc in VICINI8))


def livelli(inventario) -> tuple:
    return tuple(min(x, MAX_LIVELLO) for x in inventario)


def situazione(davanti, liv, tavolo, fornace, dorme=0) -> tuple:
    return (davanti,) + tuple(liv) + (tavolo, fornace, dorme)


def inventario_dopo(liv, esito) -> tuple:
    """I livelli d'inventario dopo un esito previsto ("legno +1"...)."""
    nuovo = list(liv)
    for parte in esito:
        for i, nome in enumerate(OGGETTI):
            if parte.startswith(nome + " ") and parte[len(nome) + 1:].lstrip("+-").isdigit():
                nuovo[i] = max(0, min(MAX_LIVELLO, nuovo[i] + int(parte[len(nome) + 1:])))
    return tuple(nuovo)


class AgenteCasuale:
    nome = "casuale"

    def __init__(self, cervello, seme):
        self.rng = random.Random(seme)

    def nuovo_mondo(self):
        pass

    def scegli(self, oss: Osservazione) -> int:
        return self.rng.randrange(N_AZIONI)

    def dopo(self, passo):
        pass


class _Curioso:
    def __init__(self, cervello, seme):
        self.cervello = cervello
        self.rng = random.Random(seme)
        self.memoria = Memoria()
        self.tentativi = Counter()  # (situazione, azione) -> volte provata

    def nuovo_mondo(self):
        self.memoria = Memoria()

    def valore(self, sit, a) -> float:
        return self.cervello.uncertainty(sit, a) / (1 + self.tentativi[(sit, a)])

    def dopo(self, passo):
        self.tentativi[(passo.situazione, passo.azione)] += 1

    def sit_azione(self, oss, a) -> tuple:
        m = self.memoria
        d = a if a in MOVIMENTI else oss.direzione
        dr, dc = DIREZIONI[d]
        t = (oss.pos[0] + dr, oss.pos[1] + dc)
        return situazione(m.cosa(t), livelli(oss.inventario), m.vicino(oss.pos, TAVOLO_B),
                          m.vicino(oss.pos, FORNACE_B), int(oss.dorme))


class AgenteCuriosoLocale(_Curioso):
    nome = "curiosa locale"

    def scegli(self, oss: Osservazione) -> int:
        self.memoria.aggiorna(oss)
        valori = [(self.valore(self.sit_azione(oss, a), a), a) for a in range(N_AZIONI)]
        migliore = max(v for v, _ in valori)
        if migliore < SOGLIA:
            return self.rng.randrange(N_AZIONI)
        return self.rng.choice([a for v, a in valori if v == migliore])


class AgentePianificatore(_Curioso):
    nome = "pianificata"

    def __init__(self, cervello, seme):
        super().__init__(cervello, seme)
        self.piano: list[int] = []
        self.atteso = None  # (posizione, direzione) attese dopo il prossimo movimento del piano
        self.ripianificazioni = 0
        self.esplorazioni = 0

    def nuovo_mondo(self):
        super().nuovo_mondo()
        self.piano, self.atteso = [], None

    def dopo(self, passo):
        super().dopo(passo)
        if passo.fine:
            self.piano, self.atteso = [], None

    def _attraversabili(self, liv, dorme) -> dict:
        """{(movimento, cosa nella casella): (si attraversa?, si muore?)} secondo il cervello. Ogni movimento
        usa le regole imparate per sé: se si usasse la stessa regola per tutti, un errore su "su" non
        correggerebbe mai la previsione usata per pianificare "su"."""
        out = {}
        for a in DIREZIONI:
            for b in range(len(DAVANTI)):
                e = self.cervello.predict(situazione(b, liv, 0, 0, dorme), a)
                out[(a, b)] = (SI_SPOSTA in e and MUORE not in e, MUORE in e)
        return out

    def _bfs(self, oss, passa):
        """Distanze e predecessori sugli stati (r, c, d) raggiungibili."""
        m = self.memoria
        inizio = (oss.pos[0], oss.pos[1], oss.direzione)
        dist = {inizio: 0}
        prec = {}
        coda = deque([inizio])
        while coda:
            r, c, d = st = coda.popleft()
            for a, (dr, dc) in DIREZIONI.items():
                t = (r + dr, c + dc)
                if not (0 <= t[0] < LATO and 0 <= t[1] < LATO):
                    continue
                b = m.cosa(t)  # le creature visibili ora contano, quelle lontane no
                if b < 0:
                    continue  # mai vista: non ci si pianifica
                si, muore = passa[(a, b)]
                if muore:
                    continue
                nuovo = (t[0], t[1], a) if si else (r, c, a)
                if nuovo not in dist:
                    dist[nuovo] = dist[st] + 1
                    prec[nuovo] = (st, a)
                    coda.append(nuovo)
        return dist, prec

    def _valori(self, liv, dorme, chiavi) -> dict:
        """{(b, tavolo, fornace, azione): valore senza distanza} per le chiavi richieste."""
        out = {}
        for b, tav, forn in chiavi:
            for a in range(1, N_AZIONI):
                if a in MOVIMENTI:
                    continue  # i movimenti si valutano a parte (dipendono dalla direzione)
                sit = situazione(b, liv, tav, forn, dorme)
                out[(b, tav, forn, a)] = self.valore(sit, a) + GAMMA * self._novita(sit, a, liv, tav, forn, dorme)
        return out

    def _novita(self, sit, a, liv, tav, forn, dorme) -> float:
        liv2 = inventario_dopo(liv, self.cervello.predict(sit, a))
        if liv2 == liv:
            return 0.0
        return max(self.cervello.uncertainty(situazione(ERBA_B, liv2, tav, forn, dorme), a2)
                   for a2 in AZIONI_RICETTE)

    def _ricostruisci(self, prec, st) -> list[int]:
        azioni = []
        while st in prec:
            st, a = prec[st]
            azioni.append(a)
        return azioni[::-1]

    def _pianifica(self, oss):
        self.ripianificazioni += 1
        m = self.memoria
        liv, dorme = livelli(oss.inventario), int(oss.dorme)
        passa = self._attraversabili(liv, dorme)
        dist, prec = self._bfs(oss, passa)
        # chiavi (cosa davanti, tavolo, fornace) per ogni stato raggiungibile
        stati = {}
        for (r, c, d), k in dist.items():
            dr, dc = DIREZIONI[d]
            t = (r + dr, c + dc)
            b = m.cosa(t) if (r, c) == oss.pos else m.blocco(t)
            if b < 0:
                continue
            chiave = (b, m.vicino((r, c), TAVOLO_B), m.vicino((r, c), FORNACE_B))
            stati[(r, c, d)] = (chiave, k)
        valori = self._valori(liv, dorme, {ch for ch, _ in stati.values()})
        migliore, scelta = SOGLIA, None
        for st, ((b, tav, forn), k) in stati.items():
            for a in range(1, N_AZIONI):
                if a in MOVIMENTI:
                    if a != st[2]:
                        continue
                    v = self.valore(situazione(b, liv, tav, forn, dorme), a)
                else:
                    v = valori[(b, tav, forn, a)]
                v -= LAMBDA * k
                if v > migliore + 1e-12:
                    migliore, scelta = v, (st, a)
        if scelta is not None:
            st, a = scelta
            return self._ricostruisci(prec, st) + [a]
        # niente di interessante: verso il confine del conosciuto
        self.esplorazioni += 1
        confine = None
        for (r, c, d), k in sorted(dist.items(), key=lambda kv: kv[1]):
            if any(m.blocco((r + dr, c + dc)) == -1 for dr, dc in DIREZIONI.values()):
                confine = (r, c, d)
                break
        if confine is None or confine == (oss.pos[0], oss.pos[1], oss.direzione):
            return [self.rng.randrange(N_AZIONI)]
        return self._ricostruisci(prec, confine)

    def scegli(self, oss: Osservazione) -> int:
        self.memoria.aggiorna(oss)
        if self.atteso is not None and self.atteso != (oss.pos, oss.direzione):
            self.piano = []  # qualcosa è andato diversamente (una creatura in mezzo...): si ripianifica
        if not self.piano:
            self.piano = self._pianifica(oss)
        a = self.piano.pop(0)
        self.atteso = None
        if a in MOVIMENTI and self.piano:
            dr, dc = DIREZIONI[a]
            t = (oss.pos[0] + dr, oss.pos[1] + dc)
            si, _ = self._attraversabili(livelli(oss.inventario), int(oss.dorme))[(a, self.memoria.cosa(t))]
            self.atteso = ((t if si else oss.pos), a)
        return a


AGENTI = {"casuale": AgenteCasuale, "curiosa locale": AgenteCuriosoLocale, "pianificata": AgentePianificatore}


# --- 9b-bis: catene attraverso l'inventario e bisogni ---

AZIONI_CREA = tuple(range(11, 17))
AZIONI_FAI_PIAZZA = (5, 7, 8, 9, 10)
FAI, DORMI = AZIONI.index("fai"), AZIONI.index("dormi")
SALUTE, CIBO, ACQUA, ENERGIA = range(4)
SOGLIA_BISOGNO = 4     # sotto questo livello (su 9) l'agente va a bere o a mangiare
SOGLIA_SONNO = 2       # sotto questo livello di energia dorme
MAX_PROFONDITA, MAX_STATI = 10, 5000


class AgenteCatene(AgentePianificatore):
    """La pianificata della 9b più due pezzi:

    1. Bisogni (conoscenza di base dichiarata, come la fame): con acqua o cibo sotto SOGLIA_BISOGNO va dove il
       cervello prevede "beve" o "mangia" e lo fa; con energia sotto SOGLIA_SONNO dorme.
    2. Catene: se nulla di incerto è raggiungibile subito, cerca nel modello la catena più corta di azioni
       "fai", "piazza", "crea" che porta a una situazione incerta, attraverso l'inventario. Lo stato astratto
       è (livelli d'inventario, c'è un tavolo, c'è una fornace); le azioni possibili sono quelle sulle cose che
       si vedono sulla mappa raggiungibile (più il tavolo e la fornace appena piazzati); l'effetto è l'esito
       previsto dal cervello. Si esegue solo la prima azione della catena, poi si ripianifica.
    """
    nome = "catene"

    def __init__(self, cervello, seme):
        super().__init__(cervello, seme)
        self.catene = 0
        self.bisogni = 0
        self.obiettivo = None  # (situazione, azione) che il piano in corso vuole provare

    def scegli(self, oss):
        if not self.piano:
            self.obiettivo = None
        a = super().scegli(oss)
        if not self.piano and self.obiettivo is not None:
            # ultima azione del piano: conta come tentativo anche se nel frattempo la situazione è cambiata
            # (una creatura che si sposta): senza questo l'agente riprova all'infinito la stessa situazione
            self.tentativi[self.obiettivo] += 1
            self.obiettivo = None
        return a

    def _valori(self, liv, dorme, chiavi) -> dict:
        out = {}
        for b, tav, forn in chiavi:
            for a in AZIONI_FAI_PIAZZA + AZIONI_CREA + (DORMI,):
                out[(b, tav, forn, a)] = self.valore(situazione(b, liv, tav, forn, dorme), a)
        return out

    def _stati(self, oss, dist):
        m = self.memoria
        stati = {}
        for (r, c, d), k in dist.items():
            dr, dc = DIREZIONI[d]
            t = (r + dr, c + dc)
            b = m.cosa(t) if (r, c) == oss.pos else m.blocco(t)
            if b < 0:
                continue
            stati[(r, c, d)] = ((b, m.vicino((r, c), TAVOLO_B), m.vicino((r, c), FORNACE_B)), k)
        return stati

    def _verso(self, stati, prec, condizione, a):
        """Piano verso lo stato più vicino la cui chiave soddisfa `condizione`, poi l'azione a."""
        migliori = [(k, st) for st, (ch, k) in stati.items() if condizione(ch)]
        if not migliori:
            return None
        _, st = min(migliori)
        return self._ricostruisci(prec, st) + [a]

    def _cerca_effetto(self, liv, dorme, chiavi, effetto):
        """(b, tav, forn, a) raggiungibili il cui esito previsto contiene `effetto`."""
        out = []
        for b, tav, forn in chiavi:
            sit = situazione(b, liv, tav, forn, dorme)
            if effetto in self.cervello.predict(sit, FAI):
                out.append((b, tav, forn))
        return out

    def _catena(self, liv, dorme, chiavi, meta=None):
        """Prima azione (chiave, azione) della catena più corta verso una situazione incerta, o None.
        `meta(situazione, azione)`: se data, la catena cerca quella invece dell'incerto (9d), anche al primo passo."""
        tipi = {b for b, _, _ in chiavi}
        tav0 = int(any(t for _, t, _ in chiavi))
        forn0 = int(any(f for _, _, f in chiavi))

        def operazioni(stato):
            lv, tav, forn = stato
            ops = []
            for b in tipi:
                for a in AZIONI_FAI_PIAZZA:
                    ops.append(((b, 0, 0), a))
            for t in range(tav + 1):
                for f in range(forn + 1):
                    for a in AZIONI_CREA:
                        ops.append(((ERBA_B, t, f), a))
            return ops

        inizio = (liv, tav0, forn0)
        visti = {inizio: None}
        coda = deque([(inizio, 0)])
        while coda and len(visti) < MAX_STATI:
            stato, prof = coda.popleft()
            lv, tav, forn = stato
            for (b, t, f), a in operazioni(stato):
                sit = situazione(b, lv, t, f, dorme)
                trovata = meta(sit, a) if meta else (prof > 0 and self.valore(sit, a) >= SOGLIA)
                if trovata:
                    # trovata: risale alla prima operazione
                    s = stato
                    primo = ((b, t, f), a)
                    while visti[s] is not None:
                        s, primo = visti[s]
                    return primo
                if prof >= MAX_PROFONDITA:
                    continue
                e = self.cervello.predict(sit, a)
                lv2 = inventario_dopo(lv, e)
                tav2 = int(tav or "bersaglio -> tavolo" in e)
                forn2 = int(forn or "bersaglio -> fornace" in e)
                nuovo = (lv2, tav2, forn2)
                if nuovo not in visti:
                    visti[nuovo] = (stato, ((b, t, f), a))
                    coda.append((nuovo, prof + 1))
        return None

    def _piano_catena(self, liv, dorme, stati, prec, chiavi, meta=None):
        """Piano verso la prima azione della catena (verso l'incerto, o verso `meta`), o None."""
        primo = self._catena(liv, dorme, chiavi, meta)
        if primo is None:
            return None
        (b, t, f), a = primo
        if a in AZIONI_CREA:
            cond = lambda ch: ch[1] >= t and ch[2] >= f
        else:
            cond = lambda ch: ch[0] == b
        return self._verso(stati, prec, cond, a)

    def _traguardi(self, oss, liv, dorme, stati, prec, chiavi):
        return None

    def _pianifica(self, oss):
        self.ripianificazioni += 1
        m = self.memoria
        liv, dorme = livelli(oss.inventario), int(oss.dorme)
        passa = self._attraversabili(liv, dorme)
        dist, prec = self._bfs(oss, passa)
        stati = self._stati(oss, dist)
        chiavi = {ch for ch, _ in stati.values()}
        # 1. bisogni
        if not dorme:
            if oss.bisogni[ENERGIA] < SOGLIA_SONNO:
                self.bisogni += 1
                return [DORMI]
            for indice, effetto in ((ACQUA, "beve"), (CIBO, "mangia")):
                if oss.bisogni[indice] < SOGLIA_BISOGNO:
                    buone = set(self._cerca_effetto(liv, dorme, chiavi, effetto))
                    piano = self._verso(stati, prec, lambda ch: ch in buone, FAI)
                    if piano:
                        self.bisogni += 1
                        return piano
        # 1b. traguardi (solo l'agente della 9d)
        piano = self._traguardi(oss, liv, dorme, stati, prec, chiavi)
        if piano:
            return piano
        # 2. qualcosa di incerto raggiungibile subito (come la 9b, senza novità)
        valori = self._valori(liv, dorme, chiavi)
        migliore, scelta = SOGLIA, None
        for st, ((b, tav, forn), k) in stati.items():
            for a in range(1, N_AZIONI):
                if a in MOVIMENTI:
                    if a != st[2]:
                        continue
                    v = self.valore(situazione(b, liv, tav, forn, dorme), a)
                elif (b, tav, forn, a) in valori:
                    v = valori[(b, tav, forn, a)]
                else:
                    continue
                v -= LAMBDA * k
                if v > migliore + 1e-12:
                    migliore, scelta = v, (st, a)
        if scelta is not None:
            st, a = scelta
            (b, tav, forn), _ = stati[st]
            self.obiettivo = (situazione(b, liv, tav, forn, dorme), a)
            return self._ricostruisci(prec, st) + [a]
        # 3. catena attraverso l'inventario
        piano = self._piano_catena(liv, dorme, stati, prec, chiavi)
        if piano:
            self.catene += 1
            return piano
        # 4. esplorare
        self.esplorazioni += 1
        confine = None
        for (r, c, d), k in sorted(dist.items(), key=lambda kv: kv[1]):
            if any(m.blocco((r + dr, c + dc)) == -1 for dr, dc in DIREZIONI.values()):
                confine = (r, c, d)
                break
        if confine is None or confine == (oss.pos[0], oss.pos[1], oss.direzione):
            return [self.rng.randrange(N_AZIONI)]
        return self._ricostruisci(prec, confine)


AGENTI["catene"] = AgenteCatene
AGENTI["catene senza coppie"] = AgenteCatene  # stesso agente, cervello senza ottimismo sulle coppie


# --- 9d: usare il modello per i traguardi ---

ESITI_VUOTI = frozenset([(), (SI_SPOSTA,)])


class AgenteTraguardi(AgenteCatene):
    """L'agente a catene che punta anche ai traguardi. Quando un passo sblocca un traguardo (la ricompensa di
    Craftax), ricorda (azione, esito) di quel passo, salvo gli esiti vuoti e la morte. Poi, dopo i bisogni e prima della
    curiosità: se un'azione raggiungibile ha un esito previsto legato a un traguardo non ancora preso in questo
    episodio, ci va; altrimenti cerca nel modello una catena attraverso l'inventario che porti a un tale esito.
    Se non trova nulla fa come l'agente a catene."""
    nome = "traguardi"

    def __init__(self, cervello, seme):
        super().__init__(cervello, seme)
        self.premi: dict[tuple, set] = {}  # (azione, esito) -> traguardi sbloccati da quel passo
        self.fatti = None                  # traguardi già presi in questo episodio (vettore booleano)
        self.mete = 0                      # piani verso un traguardo
        self.meta_in_corso = None          # (situazione, azione) del traguardo verso cui si va
        self.fallimenti = Counter()        # mete provate senza traguardo: dopo 2 si lasciano stare

    def dopo(self, passo):
        super().dopo(passo)
        ora = np.asarray(passo.traguardi, dtype=bool)
        prima = self.fatti if self.fatti is not None else np.zeros_like(ora)
        nuovi = np.flatnonzero(ora & ~prima)
        if len(nuovi) and passo.esito not in ESITI_VUOTI and MUORE not in passo.esito:
            self.premi.setdefault((passo.azione, passo.esito), set()).update(int(k) for k in nuovi)
        if self.meta_in_corso is not None and passo.azione == self.meta_in_corso[1] and not self.piano:
            if len(nuovi):
                self.fallimenti.pop(self.meta_in_corso, None)
            else:
                self.fallimenti[self.meta_in_corso] += 1
            self.meta_in_corso = None
        self.fatti = None if passo.fine else ora

    def _premia(self, sit, a) -> bool:
        if self.fallimenti[(sit, a)] >= 2:
            return False
        k = self.premi.get((a, self.cervello.predict(sit, a)))
        if not k:
            return False
        return self.fatti is None or any(not self.fatti[j] for j in k)

    def _traguardi(self, oss, liv, dorme, stati, prec, chiavi):
        if not self.premi:
            return None
        azioni = {a for a, _ in self.premi}
        migliori = []
        for st, ((b, tav, forn), k) in stati.items():
            for a in azioni:
                if a in MOVIMENTI and a != st[2]:
                    continue
                if self._premia(situazione(b, liv, tav, forn, dorme), a):
                    migliori.append((k, st, a))
        if migliori:
            k, st, a = min(migliori)
            self.mete += 1
            (b, tav, forn), _ = stati[st]
            self.meta_in_corso = (situazione(b, liv, tav, forn, dorme), a)
            return self._ricostruisci(prec, st) + [a]
        piano = self._piano_catena(liv, dorme, stati, prec, chiavi, meta=self._premia)
        if piano:
            self.mete += 1
        return piano


AGENTI["traguardi"] = AgenteTraguardi
