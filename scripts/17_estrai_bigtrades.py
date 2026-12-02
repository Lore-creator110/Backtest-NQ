"""
Script 17 - Estrazione BIG TRADES (singoli scambi >= 50) dal DBN annuale
========================================================================
Scorre il file DBN record-per-record (streaming, memoria bassa) e tiene solo i
trade con size >= SOGLIA e side definito (A/B). Salva un parquet compatto che
poi lo script 18 usa per lo studio "singolo-trade" su tutto l'anno.

Pensato per girare come job in background (la RAM disponibile e' poca, ma i big
trade sono pochi quindi la lista resta piccola).
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import databento as db

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_IN = CARTELLA_DATI / "NQ_TRADES_2024-08-01_2025-06-01.dbn.zst"
FILE_OUT = CARTELLA_DATI / "big_trades_anno.parquet"
SOGLIA = 50
PRICE_SCALE = 1e-9

def main():
    t0 = time.time()
    print(f"Apro {FILE_IN.name} (streaming)...", flush=True)
    store = db.DBNStore.from_file(FILE_IN)

    ts, px, sz, sd = [], [], [], []
    n = 0
    for r in store:
        n += 1
        s = r.size
        if s >= SOGLIA:
            side = r.side.value if hasattr(r.side, "value") else str(r.side)
            if side in ("A", "B"):
                ts.append(r.ts_event); px.append(r.price); sz.append(s); sd.append(side)
        if n % 5_000_000 == 0:
            print(f"  {n:,} record letti | big trade finora: {len(ts):,} | "
                  f"{time.time()-t0:.0f}s", flush=True)

    print(f"Totale record letti: {n:,} | big trade >= {SOGLIA}: {len(ts):,}", flush=True)

    df = pd.DataFrame({"ts_ns": ts, "price_raw": px, "size": sz, "side": sd})
    df["ts_event"] = pd.to_datetime(df["ts_ns"], utc=True).dt.tz_convert("Europe/Rome")
    df["price"] = df["price_raw"].astype("float64") * PRICE_SCALE
    df = df[["ts_event", "side", "price", "size"]].sort_values("ts_event").reset_index(drop=True)
    df.to_parquet(FILE_OUT)
    print(f"Salvato: {FILE_OUT}  ({len(df):,} righe, {time.time()-t0:.0f}s totali)", flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
