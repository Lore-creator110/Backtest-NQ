"""
Script 05 — Costruzione footprint M1 dai tick

Legge i trade tick (con prezzo, size, side aggressore), li aggrega per:
- barra M1 (timestamp arrotondato al minuto)
- livello di prezzo (tick-by-tick, 0.25 punti per NQ)

Per ogni cella (barra M1, livello prezzo) calcola:
- volume_buy   = somma size dei trade con side='B' (buyer aggressivo)
- volume_sell  = somma size dei trade con side='A' (seller aggressivo)
- delta        = volume_buy - volume_sell

Salva il footprint in formato parquet per uso successivo.
"""

import databento as db
import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_INPUT  = CARTELLA_DATI / "NQ_TRADES_2024-09-01_2024-10-01.dbn.zst"
FILE_OUTPUT = CARTELLA_DATI / "footprint_m1_2024-09.parquet"

# Tick size NQ = 0.25 punti
TICK_SIZE = 0.25


# === MAIN ===

def main():
    print(f"Apro file tick: {FILE_INPUT.name}")
    store = db.DBNStore.from_file(FILE_INPUT)

    print("Conversione in DataFrame (puo' richiedere 30-60 secondi)...")
    df = store.to_df()
    print(f"  {len(df):,} trade totali.")

    # Tieni solo colonne utili
    print("\nColonne disponibili nel DBN:")
    print(df.columns.tolist())

    # Le colonne di interesse: ts_event, price, size, side
    # side: 'A' = ask hit (aggressore SELL), 'B' = bid hit (aggressore BUY), 'N' = neutro
    df = df[["price", "size", "side"]].copy()

    # Converti timezone a Europe/Rome
    df.index = df.index.tz_convert("Europe/Rome")

    print(f"\nPeriodo: dal {df.index.min()} al {df.index.max()}")

    # Filtra solo trade con side definito (B o A)
    df = df[df["side"].isin(["B", "A"])].copy()
    print(f"Trade con side valido: {len(df):,}")

    # Crea colonna timestamp arrotondato al minuto (barra M1 di appartenenza)
    df["bar_m1"] = df.index.floor("1min")

    # Arrotonda il prezzo al tick size NQ (0.25)
    df["price_level"] = (df["price"] / TICK_SIZE).round() * TICK_SIZE

    # Separa volume buy vs sell
    df["volume_buy"]  = np.where(df["side"] == "B", df["size"], 0)
    df["volume_sell"] = np.where(df["side"] == "A", df["size"], 0)

    print("\nAggregazione footprint (barra M1 x livello prezzo)...")
    footprint = df.groupby(["bar_m1", "price_level"]).agg(
        volume_buy=("volume_buy", "sum"),
        volume_sell=("volume_sell", "sum"),
    ).reset_index()

    # Forza tipi signed per evitare overflow
    footprint["volume_buy"]  = footprint["volume_buy"].astype("int64")
    footprint["volume_sell"] = footprint["volume_sell"].astype("int64")
    footprint["delta"]  = footprint["volume_buy"] - footprint["volume_sell"]
    footprint["volume"] = footprint["volume_buy"] + footprint["volume_sell"]

    print(f"Celle footprint create: {len(footprint):,}")
    print(f"Barre M1 distinte:      {footprint['bar_m1'].nunique():,}")
    print(f"Media livelli/barra:    {len(footprint)/footprint['bar_m1'].nunique():.1f}")

    # Salva
    footprint.to_parquet(FILE_OUTPUT)
    print(f"\nSalvato in: {FILE_OUTPUT}")
    print(f"Dimensione: {FILE_OUTPUT.stat().st_size / 1024 / 1024:.2f} MB")

    # Anteprima
    print("\nAnteprima prime righe:")
    print(footprint.head(20).to_string())


if __name__ == "__main__":
    main()