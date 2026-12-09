"""Compiti dell'esperimento 3b: raggiungere una casella obiettivo, e come eseguirli.

Tipo di compito, deciso con il modello vero:
- "strada libera": il percorso più corto non sposta blocchi, non raccoglie chiavi, non apre porte;
- "spinta": serve spostare almeno un blocco ma nessuna porta;
- "porta": serve aprire una porta.
"""
from __future__ import annotations

import copy
import random

from mondo import AZIONI, genera_livello, step

from cervelli.base import Transizione
from pianifica import bfs, bfs_ottimista, piano_verso

PARAM = {"max_chiavi": 2, "max_porte": 2}
TIPI_COMPITO = ("strada libera", "spinta", "porta")


def _ristretto(vieta_spinte: bool, vieta_porte: bool):
    """Il modello vero, ma con alcune mosse vietate (diventano 'nulla')."""
    def modello(s, a):
        t = step(s, a)
        if vieta_spinte and (t.blocchi != s.blocchi or t.chiavi != s.chiavi):
            return s
        if vieta_porte and t.porte != s.porte:
            return s
        return t
    return modello


def distanze(stato, modello, max_prof: int = 20) -> dict:
    """Per ogni casella, il numero minimo di passi per portarci l'agente nel modello (BFS completa)."""
    from collections import deque
    dist = {stato.agente: 0}
    visti = {stato}
    coda = deque([(stato, 0)])
    while coda:
        s, d = coda.popleft()
        if d == max_prof:
            continue
        for a in AZIONI:
            t = modello(s, a)
            if t in visti:
                continue
            visti.add(t)
            dist.setdefault(t.agente, d + 1)
            coda.append((t, d + 1))
    return dist


def tipi_del_livello(stato, max_prof: int = 20) -> dict:
    """{casella: (tipo, lunghezza ottima)} per tutte le caselle raggiungibili."""
    vero = distanze(stato, step, max_prof)
    libera = distanze(stato, _ristretto(True, True), max_prof)
    senza_porte = distanze(stato, _ristretto(False, True), max_prof)
    tipi = {}
    for pos, n in vero.items():
        if libera.get(pos) == n:
            tipi[pos] = ("strada libera", n)
        elif senza_porte.get(pos) == n:
            tipi[pos] = ("spinta", n)
        else:
            tipi[pos] = ("porta", n)
    return tipi


def tipo_compito(stato, pos):
    """(tipo, lunghezza ottima) oppure None se irraggiungibile entro 20 passi."""
    return tipi_del_livello(stato).get(pos)


def genera_compiti(seme: int, per_tipo: int = 10, dist=(6, 20), max_livelli: int = 2000):
    """per_tipo compiti di ciascun tipo, da livelli generati con il seme 'compiti-<seme>'.
    Al massimo un compito per livello, così i compiti sono vari."""
    rng = random.Random(f"compiti-{seme}")
    compiti = {t: [] for t in TIPI_COMPITO}
    for _ in range(max_livelli):
        s = genera_livello(rng, **PARAM)
        candidati = sorted((p, tn) for p, tn in tipi_del_livello(s).items()
                           if dist[0] <= tn[1] <= dist[1] and len(compiti[tn[0]]) < per_tipo)
        if candidati:
            # preferisce i tipi rari, poi sceglie a caso
            raro = min(TIPI_COMPITO, key=lambda t: (len(compiti[t]), t))
            scelti = [c for c in candidati if c[1][0] == raro] or candidati
            pos, (t, n) = rng.choice(scelti)
            compiti[t].append({"stato": s, "obiettivo": pos, "tipo": t, "ottimo": n})
        if all(len(v) >= per_tipo for v in compiti.values()):
            break
    return [c for v in compiti.values() for c in v]


NODI_ESECUZIONE = 20000


MODI_OTTIMISTI = ("ottimista", "ottimista-ignoto")


def esegui(compito, cervello, modo: str, rng: random.Random):
    """Esegue un compito con un modello appreso.
    modo: 'aperto', 'ripianifica', oppure (sempre ripianificando)
      'ottimista': pianifica come se valesse l'esito più comodo tra quelli del comitato;
      'ottimista-ignoto': in più, nelle situazioni mai viste, qualunque esito.

    Il cervello viene copiato: il compito non cambia il cervello di partenza.
    Ripianifica alla sorpresa (il mondo fa altro dal previsto) e, se non c'è piano, a ogni passo in cui
    il modello è cambiato; altrimenti fa un passo a caso per imparare qualcosa.
    Restituisce {"successo", "passi", "impossibile_iniziale"}.
    """
    c = copy.deepcopy(cervello)
    s, pos = compito["stato"], compito["obiettivo"]
    limite = 2 * compito["ottimo"] + 10
    arrivato = lambda t: t.agente == pos
    prepara = getattr(c, "precalcola", None)  # Fase 5: previsioni in blocco per le reti

    def pianifica(stato):
        """Lista di (azione, stato atteso) oppure None."""
        if modo in MODI_OTTIMISTI:
            ignoto = modo == "ottimista-ignoto"
            return bfs_ottimista(stato, lambda st, a: c.successori_ottimisti(st, a, ignoto), arrivato,
                                 max_nodi=NODI_ESECUZIONE, prepara=prepara)
        piano = bfs(stato, c.predict, arrivato, max_nodi=NODI_ESECUZIONE, prepara=prepara)
        if piano is None:
            return None
        out = []
        for a in piano:
            stato = c.predict(stato, a)
            out.append((a, stato))
        return out

    piano = pianifica(s)
    impossibile = piano is None
    if impossibile and modo == "aperto":
        return {"successo": False, "passi": 0, "impossibile_iniziale": True}
    versione = len(c.osservati)
    passi = 0
    while passi < limite and s.agente != pos:
        if piano:
            a, previsto = piano.pop(0)
        elif modo == "aperto":
            break
        else:
            a = rng.choice(AZIONI)
            previsto = None if modo in MODI_OTTIMISTI and step(s, a) in c.successori_ottimisti(
                s, a, modo == "ottimista-ignoto") else c.predict(s, a)
        dopo = step(s, a)
        passi += 1
        if modo != "aperto":
            c.update([Transizione(s, a, dopo)])
            if (previsto is not None and dopo != previsto) or (piano is None and len(c.osservati) != versione):
                piano = pianifica(dopo)
                versione = len(c.osservati)
        s = dopo
    return {"successo": s.agente == pos, "passi": passi, "impossibile_iniziale": impossibile}
