"""Cervello 3 (Fase 5): un insieme di 5 reti neurali che prevede l'esito della mossa.

Nessuna feature scelta da noi: la rete vede le caselle intorno all'agente (o tutta la griglia),
l'azione e la tasca, e deve scoprire da sola quali caselle contano.

Ingressi (tutti 0/1):
- 'mlp' e 'cnn': finestra 7x7 centrata sull'agente, 4 strati (muro, blocco, chiave, porta; fuori
  dalla griglia vale muro). Non ruotata nella direzione della mossa.
- 'griglia': tutta la griglia (8x8) con 5 strati: i 4 di sopra più la posizione dell'agente.
- sempre in più: azione (4 numeri, uno acceso) e tasca (0/1).

Reti:
- 'mlp': ingresso appiattito -> 64 -> 64 -> 5 esiti (ReLU).
- 'cnn': conv 3x3 da 16 filtri -> conv 3x3 da 16 filtri (bordo 0, ReLU) -> appiattito + azione + tasca
  -> 64 -> 5.
- 'griglia': come 'mlp' sulla griglia intera.

Insieme: 5 reti uguali con pesi iniziali diversi, ognuna addestrata su lotti estratti a modo suo.
Previsione: voto di maggioranza (pareggio: probabilità media più alta). Incertezza: 1 - quota del
voto più frequente; 1.0 finché non c'è stato nessun addestramento.
Addestramento: ogni 10 transizioni nuove, 20 passi di Adam (lotti da 64, con ripetizione) su tutte le
transizioni viste finora.

Scritto in numpy (PyTorch non era installabile nel nostro ambiente di prova e per reti così piccole
numpy è anche più veloce: niente costo fisso per chiamata). Le 5 reti sono impilate e calcolate
insieme; le previsioni si fanno per le 4 azioni di uno stato in una volta sola e si ricordano
finché le reti non cambiano.
"""
from __future__ import annotations

import numpy as np

from mondo import AZIONI, Stato

from .base import ESITI_2, Transizione, WorldModel, applica, esito

N_RETI, OGNI, PASSI_ADAM, LOTTO = 5, 10, 20, 64
LR, B1, B2, EPS = 1e-3, 0.9, 0.999, 1e-8
LATO, RAGGIO = 7, 3
N_ESITI = len(ESITI_2)
ARCHITETTURE = ("mlp", "cnn", "griglia")


# ---------------------------------------------------------------- codifica degli stati

def finestra(stato: Stato) -> np.ndarray:
    """(4, 7, 7) uint8: muro, blocco, chiave, porta intorno all'agente; fuori griglia = muro."""
    f = np.zeros((4, LATO, LATO), dtype=np.uint8)
    ax, ay = stato.agente
    for j in range(LATO):
        y = ay + j - RAGGIO
        for i in range(LATO):
            x = ax + i - RAGGIO
            p = (x, y)
            if not (0 <= x < stato.larghezza and 0 <= y < stato.altezza) or p in stato.muri:
                f[0, j, i] = 1
            elif p in stato.blocchi:
                f[1, j, i] = 1
            elif p in stato.chiavi:
                f[2, j, i] = 1
            elif p in stato.porte:
                f[3, j, i] = 1
    return f


def griglia(stato: Stato) -> np.ndarray:
    """(5, altezza, larghezza) uint8: muro, blocco, chiave, porta, agente."""
    g = np.zeros((5, stato.altezza, stato.larghezza), dtype=np.uint8)
    for k, insieme in enumerate((stato.muri, stato.blocchi, stato.chiavi, stato.porte, (stato.agente,))):
        for x, y in insieme:
            g[k, y, x] = 1
    return g


def extra(azione: str, tasca: int) -> np.ndarray:
    e = np.zeros(len(AZIONI) + 1, dtype=np.float32)
    e[AZIONI.index(azione)] = 1
    e[-1] = float(tasca > 0)
    return e


# ---------------------------------------------------------------- strati (5 reti impilate)

def _im2col(x):
    """x (N, 7, 7, C) (canali in fondo) -> (N*49, 9*C), convoluzione 3x3 con bordo di zeri."""
    n, c = x.shape[0], x.shape[3]
    p = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = np.stack([p[:, dy:dy + LATO, dx:dx + LATO, :] for dy in range(3) for dx in range(3)], axis=3)
    return cols.reshape(n * LATO * LATO, 9 * c)


def _col2im(g, n, c):
    """Inversa (sommando) di _im2col: (N*49, 9*C) -> (N, 7, 7, C)."""
    g = g.reshape(n, LATO, LATO, 9, c)
    p = np.zeros((n, LATO + 2, LATO + 2, c), dtype=g.dtype)
    k = 0
    for dy in range(3):
        for dx in range(3):
            p[:, dy:dy + LATO, dx:dx + LATO, :] += g[:, :, :, k, :]
            k += 1
    return p[:, 1:-1, 1:-1, :]


def _he(rng, e, fan_in, fan_out):
    return (rng.standard_normal((e, fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(np.float32)


class _Reti:
    """Parametri e calcoli delle E reti. `parti` è (immagine (E,B,...) o None, extra (E,B,5))."""

    def __init__(self, arch: str, rng: np.random.Generator, e: int = N_RETI, forma=(4, LATO, LATO)):
        self.arch, self.e = arch, e
        ne = len(AZIONI) + 1
        if arch == "cnn":
            c = forma[0]
            self.p = {"k1": _he(rng, e, c * 9, 16), "c1": np.zeros((e, 1, 16), np.float32),
                      "k2": _he(rng, e, 16 * 9, 16), "c2": np.zeros((e, 1, 16), np.float32),
                      "w3": _he(rng, e, 16 * LATO * LATO + ne, 64), "b3": np.zeros((e, 1, 64), np.float32),
                      "w4": _he(rng, e, 64, N_ESITI), "b4": np.zeros((e, 1, N_ESITI), np.float32)}
        else:
            d = int(np.prod(forma)) + ne
            self.p = {"w1": _he(rng, e, d, 64), "b1": np.zeros((e, 1, 64), np.float32),
                      "w2": _he(rng, e, 64, 64), "b2": np.zeros((e, 1, 64), np.float32),
                      "w3": _he(rng, e, 64, N_ESITI), "b3": np.zeros((e, 1, N_ESITI), np.float32)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def n_pesi(self) -> int:
        return sum(v[0].size for v in self.p.values())

    # --- calcolo in avanti; con cache=True tiene ciò che serve per il gradiente
    def avanti(self, img, ext, cache=False):
        """img (E,B,C,H,W) float32, ext (E,B,5) -> logit (E,B,5)."""
        p, e, b = self.p, img.shape[0], img.shape[1]
        mem = {}
        if self.arch == "cnn":
            c = img.shape[2]
            x0 = _im2col(img.reshape(e * b, c, LATO, LATO).transpose(0, 2, 3, 1)).reshape(e, b * LATO * LATO, c * 9)
            a1 = np.maximum(x0 @ p["k1"] + p["c1"], 0)                    # (E, B*49, 16)
            x1 = _im2col(a1.reshape(e * b, LATO, LATO, 16)).reshape(e, b * LATO * LATO, 16 * 9)
            a2 = np.maximum(x1 @ p["k2"] + p["c2"], 0)                    # (E, B*49, 16)
            f = np.concatenate([a2.reshape(e, b, LATO * LATO * 16), ext], axis=2)
            a3 = np.maximum(f @ p["w3"] + p["b3"], 0)
            out = a3 @ p["w4"] + p["b4"]
            if cache:
                mem = dict(x0=x0, a1=a1, x1=x1, a2=a2, f=f, a3=a3, b=b, c=c)
        else:
            x = np.concatenate([img.reshape(e, b, -1), ext], axis=2)
            a1 = np.maximum(x @ p["w1"] + p["b1"], 0)
            a2 = np.maximum(a1 @ p["w2"] + p["b2"], 0)
            out = a2 @ p["w3"] + p["b3"]
            if cache:
                mem = dict(x=x, a1=a1, a2=a2)
        return (out, mem) if cache else out

    def avanti_4azioni(self, img, ext):
        """Come `avanti`, ma la parte che dipende solo dall'immagine si calcola una volta per tutte le
        azioni. img (N, C, H, W) uguale per tutte le reti, ext (N, A, 5) -> logit (E, N, A, 5)."""
        p, e, n = self.p, self.e, img.shape[0]
        if self.arch == "cnn":
            c = img.shape[1]
            x0 = _im2col(img.transpose(0, 2, 3, 1))                        # (N*49, 9*C)
            a1 = np.maximum(x0 @ p["k1"] + p["c1"], 0)                    # (E, N*49, 16)
            x1 = _im2col(a1.reshape(e * n, LATO, LATO, 16)).reshape(e, n * LATO * LATO, 16 * 9)
            a2 = np.maximum(x1 @ p["k2"] + p["c2"], 0)
            d = LATO * LATO * 16
            parte = a2.reshape(e, n, d) @ p["w3"][:, :d]                    # (E, N, 64)
            h = np.maximum(parte[:, :, None, :] + np.einsum("nak,ekh->enah", ext, p["w3"][:, d:])
                           + p["b3"][:, :, None, :], 0)
            return h @ p["w4"][:, None] + p["b4"][:, :, None, :]
        d = int(np.prod(img.shape[1:]))
        parte = img.reshape(n, d) @ p["w1"][:, :d]                          # (E, N, 64)
        a1 = np.maximum(parte[:, :, None, :] + np.einsum("nak,ekh->enah", ext, p["w1"][:, d:])
                        + p["b1"][:, :, None, :], 0)
        a2 = np.maximum(a1 @ p["w2"][:, None] + p["b2"][:, :, None, :], 0)
        return a2 @ p["w3"][:, None] + p["b3"][:, :, None, :]

    def gradiente(self, img, ext, y):
        """Perdita (entropia incrociata media, per rete) e gradienti. y (E,B) int."""
        out, m = self.avanti(img, ext, cache=True)
        e, b = y.shape
        z = out - out.max(axis=2, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(axis=2, keepdims=True)
        idx = (np.arange(e)[:, None], np.arange(b)[None, :], y)
        perdita = -np.log(pr[idx] + 1e-12).mean(axis=1)
        d = pr.copy()
        d[idx] -= 1
        d /= b
        p, g = self.p, {}
        T = lambda a: a.transpose(0, 2, 1)
        if self.arch == "cnn":
            g["w4"], g["b4"] = T(m["a3"]) @ d, d.sum(axis=1, keepdims=True)
            d3 = (d @ T(p["w4"])) * (m["a3"] > 0)
            g["w3"], g["b3"] = T(m["f"]) @ d3, d3.sum(axis=1, keepdims=True)
            df = d3 @ T(p["w3"])
            d2 = df[:, :, :LATO * LATO * 16].reshape(e, b * LATO * LATO, 16) * (m["a2"] > 0)
            g["k2"], g["c2"] = T(m["x1"]) @ d2, d2.sum(axis=1, keepdims=True)
            dx1 = (d2 @ T(p["k2"])).reshape(e * b * LATO * LATO, 16 * 9)
            dh1 = _col2im(dx1, e * b, 16)                                  # (E*B, 7, 7, 16)
            da1 = dh1.reshape(e, b * LATO * LATO, 16) * (m["a1"] > 0)
            g["k1"], g["c1"] = T(m["x0"]) @ da1, da1.sum(axis=1, keepdims=True)
        else:
            g["w3"], g["b3"] = T(m["a2"]) @ d, d.sum(axis=1, keepdims=True)
            d2 = (d @ T(p["w3"])) * (m["a2"] > 0)
            g["w2"], g["b2"] = T(m["a1"]) @ d2, d2.sum(axis=1, keepdims=True)
            d1 = (d2 @ T(p["w2"])) * (m["a1"] > 0)
            g["w1"], g["b1"] = T(m["x"]) @ d1, d1.sum(axis=1, keepdims=True)
        return perdita, g

    def adam(self, g):
        self.t += 1
        c1, c2 = 1 - B1 ** self.t, 1 - B2 ** self.t
        for k in self.p:
            self.m[k] = B1 * self.m[k] + (1 - B1) * g[k]
            self.v[k] = B2 * self.v[k] + (1 - B2) * g[k] * g[k]
            self.p[k] -= (LR * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + EPS)).astype(np.float32)


# ---------------------------------------------------------------- il cervello

class CervelloReti(WorldModel):
    def __init__(self, seme: int = 0, arch: str = "cnn", n_reti: int = N_RETI, forma_griglia=(8, 8)):
        if arch not in ARCHITETTURE:
            raise ValueError(f"architettura sconosciuta: {arch!r}")
        self.seme, self.arch = seme, arch
        self.rng = np.random.default_rng(seme)
        forma = (5,) + tuple(forma_griglia) if arch == "griglia" else (4, LATO, LATO)
        self.forma = forma
        self.reti = _Reti(arch, self.rng, n_reti, forma)
        self.img = np.zeros((0,) + forma, dtype=np.uint8)
        self.ext = np.zeros((0, len(AZIONI) + 1), dtype=np.float32)
        self.y = np.zeros(0, dtype=np.int64)
        self.osservati: dict[bytes, int] = {}  # ingresso distinto -> esito (cambia quando il cervello impara)
        self.nuove = 0
        self.addestramenti = 0
        self._memo: dict = {}

    # --- codifica
    def _immagine(self, stato: Stato) -> np.ndarray:
        return griglia(stato) if self.arch == "griglia" else finestra(stato)

    # --- apprendimento
    def update(self, transizioni: list[Transizione]) -> None:
        if not transizioni:
            return
        imgs = np.stack([self._immagine(t.prima) for t in transizioni])
        exts = np.stack([extra(t.azione, t.prima.tasca) for t in transizioni])
        ys = np.array([ESITI_2.index(esito(t)) for t in transizioni], dtype=np.int64)
        for im, ex, yy in zip(imgs, exts, ys):
            self.osservati[im.tobytes() + ex.tobytes()] = int(yy)
        self.img = np.concatenate([self.img, imgs])
        self.ext = np.concatenate([self.ext, exts])
        self.y = np.concatenate([self.y, ys])
        self.nuove += len(transizioni)
        while self.nuove >= OGNI:
            self.nuove -= OGNI
            self.addestra(PASSI_ADAM)

    def addestra(self, passi: int) -> float:
        """`passi` passi di Adam su lotti estratti (con ripetizione) da tutte le transizioni viste.
        Restituisce la perdita media dell'ultimo passo."""
        n = len(self.y)
        if n == 0:
            return float("nan")
        e = self.reti.e
        perdita = None
        for _ in range(passi):
            idx = self.rng.integers(0, n, size=(e, LOTTO))
            perdita, g = self.reti.gradiente(self.img[idx].astype(np.float32), self.ext[idx], self.y[idx])
            self.reti.adam(g)
        self.addestramenti += 1
        self._memo = {}
        return float(perdita.mean())

    # --- previsione: le 4 azioni di uno stato in una volta, ricordate finché le reti non cambiano
    def _voti_immagini(self, imgs: np.ndarray, tasche: np.ndarray):
        """imgs (N, ...) uint8, tasche (N,) -> voti (N, 4 azioni, E) e prob. medie (N, 4, 5)."""
        n, a = len(imgs), len(AZIONI)
        ext = np.zeros((n, a, len(AZIONI) + 1), dtype=np.float32)
        ext[:, :, :a] = np.eye(a, dtype=np.float32)
        ext[:, :, -1] = tasche.astype(np.float32)[:, None]
        out = self.reti.avanti_4azioni(imgs.astype(np.float32), ext)     # (E, N, 4, 5)
        z = np.exp(out - out.max(axis=3, keepdims=True))
        pr = (z / z.sum(axis=3, keepdims=True)).mean(axis=0)
        voti = out.argmax(axis=3).transpose(1, 2, 0)
        return voti, pr

    @staticmethod
    def _decidi(voti, pr):
        """Per ogni (stato, azione): esito scelto, incertezza, insieme degli esiti votati."""
        conti = np.zeros(voti.shape[:2] + (N_ESITI,), dtype=np.int64)
        for k in range(voti.shape[2]):
            np.add.at(conti, (np.arange(voti.shape[0])[:, None], np.arange(voti.shape[1])[None, :], voti[:, :, k]), 1)
        massimo = conti.max(axis=2)
        punteggio = np.where(conti == massimo[..., None], pr, -1.0)
        scelto = punteggio.argmax(axis=2)
        incertezza = 1 - massimo / voti.shape[2]
        return scelto, incertezza, conti

    def _chiave(self, img, tasca):
        return img.tobytes() + (b"1" if tasca > 0 else b"0")

    def _info(self, stato: Stato):
        img = self._immagine(stato)
        k = self._chiave(img, stato.tasca)
        r = self._memo.get(k)
        if r is None:
            voti, pr = self._voti_immagini(img[None], np.array([stato.tasca > 0]))
            scelto, inc, conti = self._decidi(voti, pr)
            r = self._memo[k] = (scelto[0], inc[0], conti[0])
        return r

    def precalcola(self, stati: list[Stato]) -> None:
        """Riempie la memoria delle previsioni per molti stati in un colpo (per misurare l'accuratezza)."""
        nuovi, chiavi, visti = [], [], set()
        for s in stati:
            img = self._immagine(s)
            k = self._chiave(img, s.tasca)
            if k not in self._memo and k not in visti:
                visti.add(k)
                nuovi.append((img, s.tasca > 0))
                chiavi.append(k)
        for i in range(0, len(nuovi), 512):
            pezzo = nuovi[i:i + 512]
            voti, pr = self._voti_immagini(np.stack([p[0] for p in pezzo]), np.array([p[1] for p in pezzo]))
            scelto, inc, conti = self._decidi(voti, pr)
            for j, k in enumerate(chiavi[i:i + 512]):
                self._memo[k] = (scelto[j], inc[j], conti[j])

    def esito_previsto(self, stato: Stato, azione: str) -> str:
        return ESITI_2[int(self._info(stato)[0][AZIONI.index(azione)])]

    def predict(self, stato: Stato, azione: str) -> Stato:
        return applica(stato, azione, self.esito_previsto(stato, azione))

    def uncertainty(self, stato: Stato, azione: str) -> float:
        if self.addestramenti == 0:
            return 1.0
        return float(self._info(stato)[1][AZIONI.index(azione)])

    def successori_ottimisti(self, stato: Stato, azione: str, ignoto: bool = False) -> list[Stato]:
        """Ottimista sull'ensemble: gli esiti votati da almeno una rete, il più votato per primo.
        `ignoto` (ogni esito nelle situazioni mai viste) non ha un equivalente alla pari per le reti:
        qui vuol dire 'ogni esito finché non c'è stato addestramento'."""
        scelto, _, conti = self._info(stato)
        i = AZIONI.index(azione)
        esiti = [int(scelto[i])]
        if ignoto and self.addestramenti == 0:
            esiti += [j for j in range(N_ESITI) if j != esiti[0]]
        else:
            esiti += [j for j in np.argsort(-conti[i], kind="stable") if conti[i][j] > 0 and j != esiti[0]]
        visti = []
        for e in esiti:
            t = applica(stato, azione, ESITI_2[e])
            if t not in visti:
                visti.append(t)
        return visti


# ---------------------------------------------------------------- misura veloce (stessi numeri di accuratezza2)

class InsiemePreparato:
    """L'insieme di test codificato una volta sola. `giusti[i, e]` è vero se applicare l'esito e
    dà lo stato vero: così l'accuratezza coincide con quella di misura2.accuratezza2."""

    def __init__(self, insieme, griglia_intera: bool = False):
        from misura2 import tipo
        from .base import situazione2
        cod = griglia if griglia_intera else finestra
        self.img = np.stack([cod(t.prima) for t in insieme])
        self.tasca = np.array([t.prima.tasca > 0 for t in insieme])
        self.azione = np.array([AZIONI.index(t.azione) for t in insieme])
        self.giusti = np.array([[applica(t.prima, t.azione, e) == t.dopo for e in ESITI_2] for t in insieme])
        self.tipi = [tipo(situazione2(t.prima, t.azione)) for t in insieme]


def accuratezza_rapida(cervello: CervelloReti, prep: InsiemePreparato):
    """(totale, {tipo: accuratezza}), come accuratezza2 ma in blocco."""
    scelti = []
    for i in range(0, len(prep.img), 512):
        voti, pr = cervello._voti_immagini(prep.img[i:i + 512], prep.tasca[i:i + 512])
        scelti.append(CervelloReti._decidi(voti, pr)[0])
    scelto = np.concatenate(scelti)[np.arange(len(prep.img)), prep.azione]
    ok = prep.giusti[np.arange(len(prep.img)), scelto]
    per_tipo: dict[str, list] = {}
    for t, v in zip(prep.tipi, ok):
        per_tipo.setdefault(t, []).append(bool(v))
    return float(ok.mean()), {k: sum(v) / len(v) for k, v in per_tipo.items()}
