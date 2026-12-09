# Specifica: `mondo.py` (Fase 1)

Questo file è il compito per il modello locale. Scrivi **un solo file**, `mondo.py`, in Python 3.10+,
usando solo la libreria standard. Il file deve far passare tutti i test in `tests/test_mondo.py`
(`python -m pytest tests/test_mondo.py`). Non modificare i test.

## Il mondo in breve

Una griglia rettangolare. Ogni casella è vuota, un muro o un blocco. C'è un solo agente.
Il bordo esterno della griglia è sempre fatto di muri. L'agente sceglie una di quattro azioni
e il mondo cambia secondo tre regole (sotto).

## Coordinate e direzioni

- Una posizione è una tupla `(x, y)` di interi. `x` è la colonna (0 a sinistra), `y` è la riga
  (0 in alto). Quindi `y` cresce **verso il basso**.
- Costanti richieste, con questi nomi e valori esatti:

```python
VUOTO = "vuoto"
MURO = "muro"
BLOCCO = "blocco"

AZIONI = ("su", "giu", "sinistra", "destra")
DIREZIONI = {
    "su": (0, -1),
    "giu": (0, 1),
    "sinistra": (-1, 0),
    "destra": (1, 0),
}
```

## Lo stato

```python
@dataclass(frozen=True)
class Stato:
    larghezza: int
    altezza: int
    agente: tuple[int, int]
    muri: frozenset[tuple[int, int]]     # include sempre tutto il bordo
    blocchi: frozenset[tuple[int, int]]
```

Vincoli che uno `Stato` valido rispetta sempre:
- tutte le caselle del bordo (`x == 0`, `y == 0`, `x == larghezza-1`, `y == altezza-1`) sono in `muri`;
- `agente`, i muri e i blocchi non si sovrappongono mai;
- tutte le posizioni sono dentro la griglia.

## Funzioni richieste

### `cella(stato, pos) -> str`
Restituisce `MURO`, `BLOCCO` o `VUOTO` per la posizione `pos`.
**Una posizione fuori dalla griglia vale `MURO`.** (Serve perché il cervello guarda anche la casella
dopo quella davanti, che può cadere fuori se l'agente è accanto al bordo.)
La casella dell'agente vale `VUOTO`.

### `step(stato, azione) -> Stato`
Restituisce un **nuovo** `Stato`. Non deve mai modificare quello ricevuto.
Sia `d = DIREZIONI[azione]`, `davanti = agente + d`, `dietro = agente + 2d`.

1. Se `davanti` è vuoto: l'agente si sposta su `davanti`.
2. Se `davanti` è un muro: non cambia nulla.
3. Se `davanti` è un blocco:
   - se `dietro` è vuoto: il blocco va su `dietro` e l'agente su `davanti`;
   - altrimenti (muro o altro blocco): non cambia nulla. **Non si spinge mai più di un blocco.**

Un'azione che non è in `AZIONI` solleva `ValueError`.

### `da_testo(testo) -> Stato`
Costruisce uno stato da un disegno. Caratteri: `#` muro, `.` vuoto, `A` agente, `B` blocco.
Le righe vuote all'inizio e alla fine e gli spazi a inizio e fine riga si ignorano.
Solleva `ValueError` se: le righe hanno lunghezze diverse, non c'è esattamente una `A`,
il bordo non è tutto `#`, o compare un carattere diverso da quei quattro.

### `disegna(stato) -> str`
L'inverso di `da_testo`: una riga di testo per ogni riga della griglia, unite da `"\n"`,
senza newline finale. Deve valere `da_testo(disegna(s)) == s` per ogni stato valido.

Esempio:
```
#######
#.....#
#.AB..#
#..#..#
#######
```

### `genera_livello(rng, larghezza=8, altezza=8, densita_muri=0.10, densita_blocchi=0.15) -> Stato`
Genera un livello casuale. `rng` è un `random.Random`; usa **solo** quello per il caso
(niente `random.random()` globale), così lo stesso seme dà sempre lo stesso livello.

- Il bordo è fatto di muri.
- Le caselle interne sono `(larghezza-2) * (altezza-2)`.
- Numero di muri interni: `round(densita_muri * interne)`. Numero di blocchi: `round(densita_blocchi * interne)`.
- Scegli muri interni, blocchi e agente su caselle interne tutte diverse (per esempio con `rng.sample`
  su una lista ordinata delle caselle interne).
- Se muri + blocchi + agente superano le caselle interne, solleva `ValueError`.

Non serve garantire che il livello sia "risolvibile": nella Fase 1 non c'è un obiettivo.

## Cosa NON fare

- Nessuna dipendenza esterna (niente numpy).
- Niente stato globale, niente stampa a schermo.
- Non aggiungere regole (chiavi, porte, ghiaccio): arrivano nella Fase 2.
