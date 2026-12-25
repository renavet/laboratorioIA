"""Fase 9: il ponte tra Craftax Classic e i nostri cervelli.

Il traduttore trasforma ogni passo di Craftax in (situazione, azione, esito), come nella griglia.

Situazione (conoscenza di base dichiarata, come nella Fase 2), tutta dentro ciò che l'agente vede:
- `davanti`: cosa c'è nella casella bersaglio (la casella verso cui si muove, oppure quella che guarda
  per "fai", "piazza", "crea"...): il blocco, oppure la creatura se ce n'è una;
- le 12 voci d'inventario contate 0, 1, 2, 3 (3 = tre o più);
- `tavolo` e `fornace`: se ce n'è uno nelle 8 caselle attorno all'agente;
- `dorme`: se l'agente sta dormendo (mentre dorme le azioni non hanno effetto: senza saperlo ogni regola
  sembrerebbe avere eccezioni a caso).

Esito: una tupla ordinata di cambiamenti, vuota se non cambia nulla:
- "si sposta";
- "bersaglio -> X": la casella bersaglio diventa X;
- "legno +1", "pietra -1"...: cambi d'inventario;
- "beve", "mangia": acqua o cibo salgono;
- "muore": la salute passa in un colpo da almeno 5 a zero, cioè una morte improvvisa causata dall'azione
  (la lava). Le morti lente, per fame o per gli zombie, non dipendono dall'ultima azione e restano fuori:
  contate come esito avrebbero reso "casuali" tutte le azioni (dalla 9b-bis; nella 9b contava ogni morte).
Salute, energia, luce e il passare del tempo restano fuori (sono il "rumore di fondo" del mondo).

Per velocità passo e traduzione sono un'unica funzione JAX compilata: dal mondo escono solo pochi numeri.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

AZIONI = ("fermo", "sinistra", "destra", "su", "giù", "fai", "dormi", "piazza pietra", "piazza tavolo",
          "piazza fornace", "piazza piantina", "crea piccone di legno", "crea piccone di pietra",
          "crea piccone di ferro", "crea spada di legno", "crea spada di pietra", "crea spada di ferro")
N_AZIONI = len(AZIONI)
MOVIMENTI = frozenset(range(1, 5))

BLOCCHI = ("non valido", "fuori mappa", "erba", "acqua", "pietra", "albero", "legno", "sentiero", "carbone",
           "ferro", "diamante", "tavolo", "fornace", "sabbia", "lava", "pianta", "pianta matura")
CREATURE = ("zombie", "mucca", "scheletro", "freccia")
DAVANTI = BLOCCHI + CREATURE  # indice 17 + k = creatura k
OGGETTI = ("legno", "pietra", "carbone", "ferro", "diamante", "piantina", "piccone di legno",
           "piccone di pietra", "piccone di ferro", "spada di legno", "spada di pietra", "spada di ferro")
N_OGGETTI = len(OGGETTI)
MAX_LIVELLO = 3

# Le caratteristiche della situazione, nell'ordine della tupla.
CARATTERISTICHE = ("davanti",) + OGGETTI + ("tavolo", "fornace", "dorme")
N_CAR = len(CARATTERISTICHE)
TAVOLO, FORNACE, DORME = N_CAR - 3, N_CAR - 2, N_CAR - 1

# I 22 traguardi di Craftax Classic, nell'ordine del vettore `achievements`.
TRAGUARDI = ("raccogli legno", "piazza tavolo", "mangia mucca", "raccogli piantina", "bevi",
             "piccone di legno", "spada di legno", "pianta piantina", "sconfiggi zombie", "raccogli pietra",
             "piazza pietra", "mangia pianta", "sconfiggi scheletro", "piccone di pietra", "spada di pietra",
             "svegliati", "piazza fornace", "raccogli carbone", "raccogli ferro", "raccogli diamante",
             "piccone di ferro", "spada di ferro")

SI_SPOSTA = "si sposta"
BEVE, MANGIA, MUORE = "beve", "mangia", "muore"
VISTA = (7, 9)  # righe x colonne della finestra che l'agente vede (OBS_DIM di Craftax Classic)
NULLA = "nulla"


def nome_esito(e: tuple) -> str:
    return ", ".join(e) if e else NULLA


class Passo(NamedTuple):
    situazione: tuple  # (davanti, 12 livelli d'inventario, tavolo, fornace, dorme), interi
    azione: int
    esito: tuple       # tupla ordinata di stringhe
    fine: bool         # l'episodio è finito (morte o tempo): il passo dopo è in un mondo nuovo
    traguardi: np.ndarray  # traguardi raggiunti finora nell'episodio (22 booleani), dopo il passo
    oss: "Osservazione | None" = None  # ciò che l'agente vede dopo il passo (nel mondo nuovo, se è finito)


class Osservazione(NamedTuple):
    """Ciò che l'agente sa dopo un passo: posizione e direzione (come contare i propri passi), inventario
    (livelli 0-3 e quantità vere), se dorme, e la finestra 7x9 di blocchi e creature (-1 = nessuna)."""
    pos: tuple
    direzione: int
    inventario: tuple
    dorme: bool
    blocchi: np.ndarray   # VISTA, indici in BLOCCHI; centrata sull'agente
    creature: np.ndarray  # VISTA, -1 oppure indice in CREATURE
    bisogni: tuple = (9, 9, 9, 9)  # salute, cibo, acqua, energia (0-9), come li mostra Craftax (9b-bis)
    luce: float = 1.0  # 1 di giorno, verso 0 di notte (9c)


def situazione_testo(sit: tuple) -> str:
    parti = [f"davanti {DAVANTI[sit[0]]}"]
    parti += [f"{OGGETTI[i]} {'3+' if v >= MAX_LIVELLO else v}" for i, v in enumerate(sit[1:1 + N_OGGETTI]) if v]
    if sit[TAVOLO]:
        parti.append("tavolo vicino")
    if sit[FORNACE]:
        parti.append("fornace vicina")
    if sit[DORME]:
        parti.append("dorme")
    return ", ".join(parti)


def _esito_da_numeri(azione: int, v: np.ndarray) -> tuple:
    """v = vettore uscito dalla funzione compilata (vedi _costruisci)."""
    cambi = []
    if v[0]:
        cambi.append(SI_SPOSTA)
    elif v[1] != v[2]:
        cambi.append(f"bersaglio -> {BLOCCHI[int(v[2])]}")
    inv_prima, inv_dopo = v[3:3 + N_OGGETTI], v[3 + N_OGGETTI:3 + 2 * N_OGGETTI]
    for i in range(N_OGGETTI):
        d = int(inv_dopo[i]) - int(inv_prima[i])
        if d:
            cambi.append(f"{OGGETTI[i]} {d:+d}")
    k = 3 + 2 * N_OGGETTI
    if v[k + 1] > v[k]:
        cambi.append(BEVE)
    if v[k + 3] > v[k + 2]:
        cambi.append(MANGIA)
    if v[k + 4]:
        cambi.append(MUORE)
    return tuple(sorted(cambi))


_COMPILATE = {}


def _costruisci():
    """Compila una volta le funzioni JAX: passo+traduzione, reset, e la situazione di uno stato."""
    if _COMPILATE:
        return _COMPILATE
    import jax
    import jax.numpy as jnp
    from craftax.craftax_classic.constants import CLOSE_BLOCKS, DIRECTIONS, BlockType
    from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset
    from craftax.craftax_classic.game_logic import craftax_step, is_game_over
    from craftax.craftax_classic.world_gen import generate_world

    env = CraftaxClassicSymbolicEnvNoAutoReset()
    params, static = env.default_params, env.static_env_params

    def inventario(s):
        i = s.inventory
        return jnp.array([i.wood, i.stone, i.coal, i.iron, i.diamond, i.sapling, i.wood_pickaxe,
                          i.stone_pickaxe, i.iron_pickaxe, i.wood_sword, i.stone_sword, i.iron_sword],
                         dtype=jnp.int32)

    def bersaglio(s, azione):
        d = jnp.where((azione >= 1) & (azione <= 4), azione, s.player_direction)
        return s.player_position + DIRECTIONS[d]

    def blocco(s, pos):
        dentro = (pos[0] >= 0) & (pos[0] < s.map.shape[0]) & (pos[1] >= 0) & (pos[1] < s.map.shape[1])
        p = jnp.clip(pos, 0, jnp.array(s.map.shape) - 1)
        return jnp.where(dentro, s.map[p[0], p[1]], BlockType.OUT_OF_BOUNDS.value)

    def creatura(s, pos):
        """-1 se nessuna, altrimenti indice in CREATURE."""
        out = jnp.int32(-1)
        for k, m in enumerate((s.zombies, s.cows, s.skeletons, s.arrows)):
            c = jnp.any(m.mask & jnp.all(m.position == pos, axis=-1))
            out = jnp.where((out < 0) & c, k, out)
        return out

    def vicino(s, tipo):
        tot = jnp.int32(0)
        for j in range(CLOSE_BLOCKS.shape[0]):
            tot = tot + (blocco(s, s.player_position + CLOSE_BLOCKS[j]) == tipo)
        return tot > 0

    def situazione(s, azione):
        pos = bersaglio(s, azione)
        c = creatura(s, pos)
        davanti = jnp.where(c >= 0, len(BLOCCHI) + c, blocco(s, pos))
        inv = jnp.minimum(inventario(s), MAX_LIVELLO)
        return jnp.concatenate([davanti[None], inv, vicino(s, BlockType.CRAFTING_TABLE.value)[None],
                                vicino(s, BlockType.FURNACE.value)[None],
                                jnp.asarray(s.is_sleeping)[None]]).astype(jnp.int32)

    def passo(chiave, s, azione):
        sit = situazione(s, azione)
        pos = bersaglio(s, azione)
        b_prima = blocco(s, pos)
        inv_prima = inventario(s)
        nuovo, _ = craftax_step(chiave, s, azione, params, static)
        fine = is_game_over(nuovo, params)
        v = jnp.concatenate([
            jnp.any(nuovo.player_position != s.player_position)[None].astype(jnp.int32),
            b_prima[None], blocco(nuovo, pos)[None], inv_prima, inventario(nuovo),
            jnp.array([s.player_drink, nuovo.player_drink, s.player_food, nuovo.player_food], dtype=jnp.int32),
            ((s.player_health >= 5) & (nuovo.player_health <= 0))[None].astype(jnp.int32),
            fine[None].astype(jnp.int32)]).astype(jnp.int32)
        return nuovo, sit, v, nuovo.achievements

    def osserva(s):
        """Posizione, direzione, inventario, sonno e finestra VISTA di blocchi e creature."""
        r, c = VISTA[0] // 2, VISTA[1] // 2
        mappa = jnp.pad(s.map, ((r, r), (c, c)), constant_values=BlockType.OUT_OF_BOUNDS.value)
        blocchi = jax.lax.dynamic_slice(mappa, (s.player_position[0], s.player_position[1]), VISTA)
        cr = jnp.full(s.map.shape, -1, dtype=jnp.int32)
        for k, m in enumerate((s.zombies, s.cows, s.skeletons, s.arrows)):
            p = jnp.where(m.mask[:, None], m.position, -1000)  # fuori mappa: scartate da mode="drop"
            cr = cr.at[p[:, 0], p[:, 1]].set(k, mode="drop")
        cr = jnp.pad(cr, ((r, r), (c, c)), constant_values=-1)
        creature = jax.lax.dynamic_slice(cr, (s.player_position[0], s.player_position[1]), VISTA)
        dati = jnp.concatenate([s.player_position, jnp.asarray(s.player_direction)[None], inventario(s),
                                jnp.asarray(s.is_sleeping)[None].astype(jnp.int32),
                                jnp.array([s.player_health, s.player_food, s.player_drink, s.player_energy],
                                          dtype=jnp.int32),
                                jnp.round(100 * s.light_level)[None].astype(jnp.int32)]).astype(jnp.int32)
        return dati, blocchi.astype(jnp.int32), creature

    _COMPILATE.update(
        passo=jax.jit(passo),
        reset=jax.jit(lambda chiave: generate_world(chiave, params, static)),
        situazione=jax.jit(situazione),
        osserva=jax.jit(osserva),
        jax=jax, jnp=jnp, BlockType=BlockType, CLOSE_BLOCKS=CLOSE_BLOCKS, DIRECTIONS=DIRECTIONS)
    return _COMPILATE


def _osservazione(dati, blocchi, creature) -> Osservazione:
    dati = np.asarray(dati)
    inv = tuple(int(x) for x in dati[3:3 + N_OGGETTI])
    k = 4 + N_OGGETTI
    return Osservazione((int(dati[0]), int(dati[1])), int(dati[2]), inv, bool(dati[3 + N_OGGETTI]),
                        np.asarray(blocchi), np.asarray(creature), tuple(int(x) for x in dati[k:k + 4]),
                        float(dati[k + 4]) / 100)


class Mondo9:
    """Craftax Classic visto dai nostri cervelli. Alla fine di un episodio riparte da un mondo nuovo.
    Con vista=True ogni passo porta anche l'osservazione (serve agli agenti della 9b)."""

    def __init__(self, seme: int, vista: bool = False):
        c = _costruisci()
        self._c = c
        self.vista = vista
        self.chiave = c["jax"].random.PRNGKey(seme)
        self.episodi = 0
        self._nuovo_mondo()

    def _nuovo_mondo(self):
        self.chiave, k = self._c["jax"].random.split(self.chiave)
        self.stato = self._c["reset"](k)
        self.episodi += 1

    def passo(self, azione: int) -> Passo:
        self.chiave, k = self._c["jax"].random.split(self.chiave)
        self.stato, sit, v, trag = self._c["passo"](k, self.stato, azione)
        sit, v, trag = np.asarray(sit), np.asarray(v), np.asarray(trag)
        p = Passo(tuple(int(x) for x in sit), azione, _esito_da_numeri(azione, v), bool(v[-1]), trag)
        if p.fine:
            self._nuovo_mondo()
        if self.vista:
            p = p._replace(oss=self.osserva())
        return p

    def osserva(self) -> Osservazione:
        return _osservazione(*self._c["osserva"](self.stato))


# --- prove costruite: la griglia fissa della misura "regole" ---

# Inventari tipici delle tappe, più due con oggetti a caso (per controllare che l'irrilevante resti tale).
PROFILI = {
    "vuoto": {},
    "1 legno": {"legno": 1},
    "2 legni": {"legno": 2},
    "legno e pietra": {"legno": 3, "pietra": 1},
    "piccone di legno": {"legno": 3, "piccone di legno": 1},
    "piccone di legno e pietra": {"legno": 3, "pietra": 3, "piccone di legno": 1},
    "piccone di pietra": {"legno": 3, "pietra": 3, "carbone": 1, "piccone di legno": 1, "piccone di pietra": 1},
    "materiali per il ferro": {"legno": 3, "pietra": 3, "carbone": 2, "ferro": 2, "piccone di legno": 1,
                               "piccone di pietra": 1},
    "piccone di ferro": {"legno": 1, "pietra": 1, "carbone": 1, "ferro": 1, "piccone di legno": 1,
                         "piccone di pietra": 1, "piccone di ferro": 1},
    "piantina": {"piantina": 1},
    "misto A": {"pietra": 2, "diamante": 1, "spada di legno": 1},
    "misto B": {"legno": 1, "carbone": 3, "piantina": 2, "spada di pietra": 1},
}
BERSAGLI_PROVA = ("erba", "sabbia", "sentiero", "acqua", "pietra", "albero", "carbone", "ferro", "diamante",
                  "tavolo", "fornace", "lava", "pianta", "pianta matura")
VICINI = ((False, False), (True, False), (False, True), (True, True))
RIPETIZIONI = 8  # ogni prova si ripete con 8 chiavi casuali: se gli esiti differiscono, la prova è casuale


def prove_costruite(seme: int = 12345):
    """Lista di (situazione, azione, Counter degli esiti) costruita facendo agire il mondo vero in stati
    preparati: l'agente su erba, guarda a destra la casella bersaglio, nessuna creatura vicina, tavolo e
    fornace (se richiesti) nelle caselle diagonali dietro di lui, salute ed energia piene, cibo e acqua a metà
    (così "beve" e "mangia" si vedono), di giorno."""
    from collections import Counter

    c = _costruisci()
    jax, jnp, BT = c["jax"], c["jnp"], c["BlockType"]
    base = c["reset"](jax.random.PRNGKey(seme))
    pos = np.array([32, 32])
    campi_inv = ("wood", "stone", "coal", "iron", "diamond", "sapling", "wood_pickaxe", "stone_pickaxe",
                 "iron_pickaxe", "wood_sword", "stone_sword", "iron_sword")
    morte = lambda m: m.replace(mask=jnp.zeros_like(m.mask))
    base = base.replace(zombies=morte(base.zombies), cows=morte(base.cows), skeletons=morte(base.skeletons),
                        arrows=morte(base.arrows), player_position=jnp.array(pos), player_direction=2,
                        player_health=9, player_food=5, player_drink=5, player_energy=9, is_sleeping=False,
                        light_level=1.0, growing_plants_mask=jnp.zeros_like(base.growing_plants_mask))
    m = np.asarray(base.map).copy()
    m[pos[0] - 3:pos[0] + 4, pos[1] - 3:pos[1] + 4] = BT.GRASS.value
    mappa_erba = m
    azioni_prova = [a for a in range(N_AZIONI) if a not in MOVIMENTI or a == 2]  # dei movimenti, verso il bersaglio
    az = jnp.repeat(jnp.array(azioni_prova, dtype=jnp.int32), RIPETIZIONI)
    molti = jax.jit(jax.vmap(c["passo"], in_axes=(0, None, 0)))
    prove = {}
    k = jax.random.PRNGKey(seme + 1)
    for nome_b in BERSAGLI_PROVA:
        b = BLOCCHI.index(nome_b)
        for tav, forn in VICINI:
            mm = mappa_erba.copy()
            mm[pos[0], pos[1] + 1] = b
            if tav:
                mm[pos[0] - 1, pos[1] - 1] = BT.CRAFTING_TABLE.value
            if forn:
                mm[pos[0] + 1, pos[1] - 1] = BT.FURNACE.value
            for prof in PROFILI.values():
                inv = base.inventory.replace(**{campi_inv[OGGETTI.index(n)]: v for n, v in prof.items()})
                s = base.replace(map=jnp.array(mm), inventory=inv)
                k, kk = jax.random.split(k)
                _, sits, vs, _ = molti(jax.random.split(kk, len(az)), s, az)
                sits, vs = np.asarray(sits), np.asarray(vs)
                for j, a in enumerate(azioni_prova):
                    cont = Counter()
                    for r in range(RIPETIZIONI):
                        cont[_esito_da_numeri(a, vs[j * RIPETIZIONI + r])] += 1
                    # bersaglio tavolo/fornace: la stessa situazione nasce da più preparazioni, si uniscono
                    prove.setdefault((tuple(int(x) for x in sits[j * RIPETIZIONI]), a), Counter()).update(cont)
    return [(s, a, c) for (s, a), c in prove.items()]
