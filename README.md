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
