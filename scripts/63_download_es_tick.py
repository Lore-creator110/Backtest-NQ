"""
Script 63 — Download tick ES (schema trades) SOLO per le sessioni NY (15:30-22:00 ora italiana)

Scarica una sessione alla volta, cosi' paghi solo le ore che servono e non l'overnight.
Prima stima il costo totale sommando le sessioni, poi chiede conferma.
I trade con size < SIZE_MINIMA vengono scartati subito: si salva solo il file dei big trades,
piu' un file leggero con il numero di trade e il volume per minuto (per il confronto NQ/ES).

Output:
  data/es_big_trades.parquet      (ts, price, size, side)   size >= SIZE_MINIMA
  data/es_minuti.parquet          (bar_m1, n_trade, volume, vol_buy, vol_sell)
"""

import databento as db
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date, timedelta

BASE = Path(__file__).parent.parent
API_KEY = (BASE / "databento_key.txt").read_text().strip()

DATA_INIZIO = date(2024, 8, 1)
DATA_FINE   = date(2025, 5, 30)
SIMBOLO = "ES.c.0"
SIZE_MINIMA = 50

FILE_BIG = BASE / "data" / "es_big_trades.parquet"
FILE_MIN = BASE / "data" / "es_minuti.parquet"
CACHE = BASE / "data" / "es_tick_cache"


def sessioni():
    d = DATA_INIZIO
    while d <= DATA_FINE:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def finestra_utc(d):
    start = pd.Timestamp.combine(d, pd.Timestamp("15:30").time()).tz_localize("Europe/Rome")
    end = pd.Timestamp.combine(d, pd.Timestamp("22:00").time()).tz_localize("Europe/Rome")
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def main():
    client = db.Historical(API_KEY)
    giorni = list(sessioni())
    CACHE.mkdir(parents=True, exist_ok=True)
    da_fare = [d for d in giorni if not (CACHE / f"{d}.parquet").exists()]
    print(f"Sessioni totali: {len(giorni)}, da scaricare: {len(da_fare)}")

    if da_fare:
        print("Stima del costo (una richiesta per sessione, puo' richiedere 1-2 minuti)...")
        costo = 0.0
        for d in da_fare:
            s, e = finestra_utc(d)
            try:
                costo += client.metadata.get_cost(dataset="GLBX.MDP3", symbols=[SIMBOLO], schema="trades",
                                                  stype_in="continuous", start=s, end=e)
            except Exception as ex:
                print(f"  {d}: stima fallita ({type(ex).__name__})")
        print(f"Costo stimato totale: ${costo:.2f}")
        if input("Procedere con il download? (s/n): ").strip().lower() != "s":
            print("Annullato."); return

        for i, d in enumerate(da_fare, 1):
            s, e = finestra_utc(d)
            try:
                df = client.timeseries.get_range(dataset="GLBX.MDP3", symbols=[SIMBOLO], schema="trades",
                                                 stype_in="continuous", start=s, end=e).to_df()
            except Exception as ex:
                print(f"  {d}: download fallito ({type(ex).__name__}: {str(ex)[:100]})"); continue
            if len(df) == 0:
                pd.DataFrame(columns=["price", "size", "side"]).to_parquet(CACHE / f"{d}.parquet"); continue
            df = df[["price", "size", "side"]]
            df = df[df["side"].isin(["A", "B"])].copy()
            df.index = df.index.tz_convert("Europe/Rome")
            df["bar_m1"] = df.index.floor("1min")
            # aggregato per minuto (leggero) + big trades
            minuti = df.groupby("bar_m1").agg(
                n_trade=("size", "size"), volume=("size", "sum"),
                vol_buy=("size", lambda x: int(x[df.loc[x.index, "side"] == "B"].sum())),
                vol_sell=("size", lambda x: int(x[df.loc[x.index, "side"] == "A"].sum())),
            ).reset_index()
            big = df[df["size"] >= SIZE_MINIMA].drop(columns="bar_m1")
            minuti.to_parquet(CACHE / f"{d}.parquet")
            big.to_parquet(CACHE / f"{d}_big.parquet")
            print(f"  [{i}/{len(da_fare)}] {d}: {len(df):,} trade, {len(big)} big")

    # Unisci
    mins = [pd.read_parquet(CACHE / f"{d}.parquet") for d in giorni if (CACHE / f"{d}.parquet").exists()]
    bigs = [pd.read_parquet(CACHE / f"{d}_big.parquet") for d in giorni if (CACHE / f"{d}_big.parquet").exists()]
    mins = [m for m in mins if len(m)]
    pd.concat(mins).to_parquet(FILE_MIN)
    pd.concat(bigs).rename_axis("ts").to_parquet(FILE_BIG)
    print(f"\nSalvati: {FILE_MIN.name} ({sum(len(m) for m in mins):,} minuti), "
          f"{FILE_BIG.name} ({sum(len(b) for b in bigs):,} big trades)")


if __name__ == "__main__":
    main()
