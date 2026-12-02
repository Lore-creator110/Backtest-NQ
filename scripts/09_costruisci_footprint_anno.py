"""
Script 09 — Costruzione footprint M1 sui 10 mesi
Versione ottimizzata per dataset grande.
"""

import databento as db
import pandas as pd
import numpy as np
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_INPUT  = CARTELLA_DATI / "NQ_TRADES_2024-08-01_2025-06-01.dbn.zst"
FILE_OUTPUT = CARTELLA_DATI / "footprint_m1_2024-08_2025-06.parquet"

TICK_SIZE = 0.25


def main():
    print(f"Apro file tick: {FILE_INPUT.name}")
    print(f"Dimensione: {FILE_INPUT.stat().st_size / 1024 / 1024:.0f} MB")
    store = db.DBNStore.from_file(FILE_INPUT)

    print("\nConversione in DataFrame (puo' richiedere 2-5 minuti)...")
    df = store.to_df()
    print(f"  {len(df):,} trade totali.")

    df = df[["price", "size", "side"]].copy()
    df.index = df.index.tz_convert("Europe/Rome")
    print(f"  Periodo: {df.index.min()} -> {df.index.max()}")

    df = df[df["side"].isin(["B", "A"])].copy()
    print(f"  Trade con side valido: {len(df):,}")

    print("\nCalcolo bar_m1 e price_level...")
    df["bar_m1"] = df.index.floor("1min")
    df["price_level"] = (df["price"] / TICK_SIZE).round() * TICK_SIZE

    df["volume_buy"]  = np.where(df["side"] == "B", df["size"], 0).astype("int64")
    df["volume_sell"] = np.where(df["side"] == "A", df["size"], 0).astype("int64")

    print("\nAggregazione footprint (puo' richiedere 1-2 minuti)...")
    footprint = df.groupby(["bar_m1", "price_level"], sort=False).agg(
        volume_buy=("volume_buy", "sum"),
        volume_sell=("volume_sell", "sum"),
    ).reset_index()

    footprint["volume_buy"]  = footprint["volume_buy"].astype("int64")
    footprint["volume_sell"] = footprint["volume_sell"].astype("int64")
    footprint["delta"]  = footprint["volume_buy"] - footprint["volume_sell"]
    footprint["volume"] = footprint["volume_buy"] + footprint["volume_sell"]

    print(f"  Celle footprint: {len(footprint):,}")
    print(f"  Barre M1 distinte: {footprint['bar_m1'].nunique():,}")
    print(f"  Media livelli/barra: {len(footprint)/footprint['bar_m1'].nunique():.1f}")

    footprint.to_parquet(FILE_OUTPUT)
    print(f"\nSalvato in: {FILE_OUTPUT}")
    print(f"Dimensione: {FILE_OUTPUT.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()