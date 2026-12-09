# Specifica: `esperimenti/grafico1.py` (compito per il modello locale)

Scrivi un solo file Python, `esperimenti/grafico1.py`, che usa matplotlib e la libreria standard.

Input: `risultati/esperimento1.json`, una lista di dizionari. Campi usati:
- `strategia`: "casuale" o "curiosa"
- `densita_nome`: "normale" o "bassa"
- `curva`: lista di `{"passo": int, "totale": float}` (stessi passi per tutte le corse: 0, 10, 20, ..., 2000)

Output: `risultati/curve1.png`, una figura con 2 grafici affiancati, uno per densità ("normale" a sinistra,
"bassa" a destra). In ciascuno, per ogni strategia:
- una linea con la media di `totale` tra le corse, per ogni passo;
- una fascia trasparente (alpha 0.2) tra il minimo e il massimo tra le corse.
Asse x: "passi", limitato a 0–500. Asse y: "accuratezza", 0–1.05. Titolo: la densità. Legenda con le strategie.

Il file deve avere una funzione `main()` chiamata sotto `if __name__ == "__main__":` e girare con
`python3 -m esperimenti.grafico1` dalla cartella principale. Nient'altro.
