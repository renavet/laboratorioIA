# Laboratorio in miniatura

Un mondo a griglia (muri, blocchi, chiavi, porte) in cui diversi "cervelli" imparano le regole agendo:
cervello simbolico, albero di decisione, reti neurali (insieme di 5 reti, Fase 5),
un modello linguistico che scrive le regole come codice Python (Fase 6, `cervelli/llm.py`, Gemini).

- `mondo.py`: il mondo. `cervelli/`: i cervelli. `pianifica.py`, `compiti.py`: pianificazione e compiti.
- `esperimenti/`: gli esperimenti di ogni fase. `tests/`: i test (`python -m pytest -q`).

Esperimento 5 su GitHub Actions: Actions -> esperimento5 -> Run workflow. I risultati uniti si
scaricano dall'artefatto `esperimento5-completo`.

Esperimento 6 (Fase 6): serve il segreto del repository `GEMINI_API_KEY`. Actions -> esperimento6 -> Run workflow;
risultati nell'artefatto `esperimento6-completo`. Il codice scritto dal modello gira in un processo separato
con limiti di tempo e memoria (`recinto.py`).

Esperimento 7 (Fase 7, TV rumorosa: `mondo.step7`, `cervelli/simbolico7.py`, `curiosita7.py`): Actions -> esperimento7
-> Run workflow; risultati nell'artefatto `esperimento7-completo`.

Esperimento 8 (Fase 8, evoluzione delle primitive: `mondi8.py`, `primitive8.py`, `evoluzione8.py`): Actions ->
esperimento8 -> Run workflow (una replica per macchina); risultati nell'artefatto `esperimento8-completo`.
Esperimento 8e (pavimento colorato, regole che dipendono da due o tre colori insieme): Actions -> esperimento8e.

Fase 9 (Craftax Classic, cartella `fase9/`): `ponte.py` traduce ogni passo di Craftax in situazione ed esito
(e costruisce la griglia fissa di prove), `cervelli9.py` contiene il simbolico 9 (tabelle minime in bit, con
esito "casuale") e l'albero 9. Esperimento 9a (esplorazione casuale): Actions -> esperimento9a; risultati
nell'artefatto `esperimento9a-completo`. Serve `pip install craftax==1.7.0` (JAX, gira su CPU).
Esperimento 9b (curiosità e pianificazione: `fase9/agenti9.py` con mappa ricordata, agente curioso locale e
agente che pianifica): Actions -> esperimento9b; risultati nell'artefatto `esperimento9b-completo`.
Esperimento 9c (la macchina sceglie cosa guardare: `fase9/primitive9.py` con 125 primitive candidate, golosa ed
evoluzione senza specie sui dati dell'agente a catene): Actions -> esperimento9c; artefatto `esperimento9c-completo`.
Esperimento 9d (usare il modello per i traguardi: `agenti9.AgenteTraguardi`): Actions -> esperimento9d;
artefatto `esperimento9d-completo` (si unisce con `fase9.unisci9b`).
Esperimento 9e (l'LLM scrive le regole come codice, nomi veri e anonimi: `fase9/llm9.py`): workflow giornaliero
esperimento9e a puntate con le quote gratuite (segreti GEMINI_API_KEY, GROQ_API_KEY, MISTRAL_API_KEY); semi nel ramo
`risultati-fase9e`.

Fase 10 (Minecraft, cartella `fase10/`): `mondo10.py` è un'arena simulata con ricette, attrezzi e durata presi da
minecraft-data 1.21.4 (`dati_1.21.4.json`); `cervelli10.py` impara regole «almeno k»; `agenti10.py` contiene l'agente
curioso che ragiona all'indietro. Esperimento 10a: Actions -> esperimento10a; artefatto `esperimento10a-completo`.
`ponte10.py` e `ponte_js/` (`npm install`) portano la stessa arena dentro Minecraft con Mineflayer (10b).
