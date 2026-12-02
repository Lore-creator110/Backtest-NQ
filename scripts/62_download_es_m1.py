"""
Script 62 — Download barre M1 ES da Databento (stesso periodo delle M1 NQ)
Costo atteso: ~1-2 $. Chiede conferma prima di scaricare.
"""

import databento as db
from pathlib import Path

BASE = Path(__file__).parent.parent
API_KEY = (BASE / "databento_key.txt").read_text().strip()

DATA_INIZIO = "2024-06-01"
DATA_FINE   = "2025-06-01"
SIMBOLO = "ES.c.0"

FILE_OUTPUT = BASE / "data" / f"ES_M1_{DATA_INIZIO}_{DATA_FINE}.csv"


def main():
    client = db.Historical(API_KEY)
    costo = client.metadata.get_cost(dataset="GLBX.MDP3", symbols=[SIMBOLO], schema="ohlcv-1m",
                                     stype_in="continuous", start=DATA_INIZIO, end=DATA_FINE)
    print(f"Costo stimato barre M1 ES {DATA_INIZIO} -> {DATA_FINE}: ${costo:.4f}")
    if input("Procedere? (s/n): ").strip().lower() != "s":
        print("Annullato."); return
    df = client.timeseries.get_range(dataset="GLBX.MDP3", symbols=[SIMBOLO], schema="ohlcv-1m",
                                     stype_in="continuous", start=DATA_INIZIO, end=DATA_FINE).to_df()
    df.to_csv(FILE_OUTPUT)
    print(f"Scaricate {len(df):,} barre. Salvato in: {FILE_OUTPUT}")


if __name__ == "__main__":
    main()
