"""
Script 01 — Download barre M1 NQ da Databento
Scarica 1 anno di dati storici e li salva in CSV.
"""

import databento as db
import pandas as pd
from pathlib import Path

# === CONFIGURAZIONE ===

# La tua API key Databento (incollala tra le virgolette)
API_KEY = "db-9QUjtneXSH6bPCTGGdbPcxcccxpbU"

# Periodo da scaricare (formato AAAA-MM-GG)
DATA_INIZIO = "2024-06-01"
DATA_FINE   = "2025-06-01"

# Simbolo: NQ continuous front month (Databento gestisce il rollover)
SIMBOLO = "NQ.c.0"

# Cartella dove salvare il CSV
CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_OUTPUT = CARTELLA_DATI / f"NQ_M1_{DATA_INIZIO}_{DATA_FINE}.csv"


# === FUNZIONE PRINCIPALE ===

def scarica_dati():
    print("Connessione a Databento...")
    client = db.Historical(API_KEY)

    # Prima stimiamo il costo, cosi' non spendi a sorpresa
    print(f"\nStima costo download per NQ M1 dal {DATA_INIZIO} al {DATA_FINE}...")
    costo = client.metadata.get_cost(
        dataset="GLBX.MDP3",
        symbols=[SIMBOLO],
        schema="ohlcv-1m",
        stype_in="continuous",
        start=DATA_INIZIO,
        end=DATA_FINE,
    )
    print(f"Costo stimato: ${costo:.4f}")

    risposta = input("\nProcedere con il download? (s/n): ").strip().lower()
    if risposta != "s":
        print("Download annullato.")
        return

    print("\nDownload in corso (puo' richiedere 30-60 secondi)...")
    dati = client.timeseries.get_range(
        dataset="GLBX.MDP3",
        symbols=[SIMBOLO],
        schema="ohlcv-1m",
        stype_in="continuous",
        start=DATA_INIZIO,
        end=DATA_FINE,
    )

    # Converti in DataFrame pandas
    df = dati.to_df()
    print(f"\nScaricate {len(df):,} barre M1.")
    print(f"Periodo effettivo: dal {df.index.min()} al {df.index.max()}")

    # Salva in CSV
    CARTELLA_DATI.mkdir(exist_ok=True)
    df.to_csv(FILE_OUTPUT)
    print(f"\nDati salvati in: {FILE_OUTPUT}")
    print(f"Dimensione file: {FILE_OUTPUT.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    scarica_dati()