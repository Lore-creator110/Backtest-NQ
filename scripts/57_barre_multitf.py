"""
Script 57 — Barre multi-timeframe (M1, M2, M3, M5) con POC di candela e VWAP

Per ogni timeframe costruisce le barre OHLCV dalle M1 e aggiunge:
- poc: livello di prezzo con piu' volume dentro la candela (dal footprint)
- vwap: VWAP ancorato all'apertura della sessione NY PRECEDENTE (ieri 15:30),
        calcolato SOLO sulle barre delle due sessioni NY (ieri 15:30-22:00 + oggi
        15:30-22:00), overnight escluso
- wick_inf_ratio / wick_sup_ratio: ampiezza delle wick in frazione del range
- i campi di sessione (regime, VA di ieri, coincidenza) presi da sessioni.csv

Output: data/barre_M1.parquet, barre_M2.parquet, barre_M3.parquet, barre_M5.parquet
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI  = Path(__file__).parent.parent / "data"
FILE_M1        = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
FILE_FOOTPRINT = CARTELLA_DATI / "footprint_m1_2024-08_2025-06.parquet"
FILE_SESSIONI  = CARTELLA_DATI / "sessioni.csv"

TIMEFRAMES = [1, 2, 3, 5]
ORA_SESS_INIZIO = "15:30"
ORA_SESS_FINE   = "22:00"


# === FUNZIONI ===

def carica_m1():
    print(f"Carico M1: {FILE_M1.name}")
    df = pd.read_csv(FILE_M1, usecols=["ts_event", "open", "high", "low", "close", "volume"])
    df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("Europe/Rome")
    df = df.set_index("ts_event").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    print(f"  {len(df):,} barre M1")
    return df


def carica_footprint():
    print(f"Carico footprint: {FILE_FOOTPRINT.name}")
    fp = pd.read_parquet(FILE_FOOTPRINT, columns=["bar_m1", "price_level", "volume"])
    if fp["bar_m1"].dt.tz is None:
        fp["bar_m1"] = fp["bar_m1"].dt.tz_localize("Europe/Rome")
    else:
        fp["bar_m1"] = fp["bar_m1"].dt.tz_convert("Europe/Rome")
    print(f"  {len(fp):,} celle")
    return fp


def carica_sessioni():
    df = pd.read_csv(FILE_SESSIONI)
    df["data"] = pd.to_datetime(df["data"]).dt.date
    df["prev_data"] = pd.to_datetime(df["prev_data"]).dt.date
    return df


def poc_per_timeframe(fp, tf):
    """POC (livello con massimo volume) per ogni barra del timeframe tf."""
    bar_tf = fp["bar_m1"].dt.floor(f"{tf}min")
    prof = (fp.assign(bar_tf=bar_tf)
              .groupby(["bar_tf", "price_level"], sort=True)["volume"].sum()
              .reset_index())
    idx = prof.groupby("bar_tf")["volume"].idxmax()
    poc = prof.loc[idx].set_index("bar_tf")["price_level"]
    poc.name = "poc"
    return poc


def vwap_ancorato_ieri(df_m1, sessioni):
    """
    Per ogni giornata D con sessione precedente P: VWAP cumulato da P 15:30
    a D 22:00. Ritorna una Series M1 con il valore del VWAP solo per le barre di D.
    """
    t_ini = pd.Timestamp(ORA_SESS_INIZIO).time()
    t_fin = pd.Timestamp(ORA_SESS_FINE).time()
    # Solo barre dentro la sessione NY (15:30-22:00): l'overnight (Asia/Londra) e' escluso,
    # il VWAP va da sessione NY a sessione NY.
    ora = df_m1.index.time
    in_sess = (ora >= t_ini) & (ora < t_fin)
    m1s = df_m1[in_sess]
    tp = (m1s["high"] + m1s["low"] + m1s["close"]) / 3
    pv = tp * m1s["volume"]
    pezzi = []
    for _, r in sessioni.dropna(subset=["prev_data"]).iterrows():
        start = pd.Timestamp.combine(r["prev_data"], t_ini).tz_localize("Europe/Rome")
        end   = pd.Timestamp.combine(r["data"], t_fin).tz_localize("Europe/Rome")
        pv_w = pv.loc[start:end]
        if len(pv_w) == 0:
            continue
        vol_w = m1s["volume"].loc[start:end]
        vwap_w = pv_w.cumsum() / vol_w.cumsum().replace(0, np.nan)
        pezzi.append(vwap_w[vwap_w.index.date == r["data"]])
    vwap = pd.concat(pezzi)
    vwap = vwap[~vwap.index.duplicated(keep="first")]
    vwap.name = "vwap"
    return vwap


def main():
    df_m1 = carica_m1()
    fp = carica_footprint()
    sessioni = carica_sessioni()

    # Limita le M1 al periodo coperto dal footprint
    ini, fin = fp["bar_m1"].min(), fp["bar_m1"].max()
    df_m1 = df_m1[(df_m1.index >= ini) & (df_m1.index <= fin)]
    print(f"\nM1 nel periodo footprint: {len(df_m1):,}  ({ini.date()} -> {fin.date()})")

    print("Calcolo VWAP ancorato alla sessione precedente...")
    vwap_m1 = vwap_ancorato_ieri(df_m1, sessioni)

    campi_sess = sessioni[["data", "regime", "open_sess", "prev_poc", "prev_vah", "prev_val",
                           "coinc30", "coinc60", "coincide30", "coincide60"]]

    for tf in TIMEFRAMES:
        print(f"\n--- Timeframe M{tf} ---")
        regola = f"{tf}min"
        bars = df_m1.resample(regola, label="left", closed="left").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna(subset=["open"])

        poc = poc_per_timeframe(fp, tf)
        bars = bars.join(poc, how="left")

        vw = vwap_m1.resample(regola, label="left", closed="left").last()
        bars = bars.join(vw, how="left")

        rng = (bars["high"] - bars["low"]).replace(0, np.nan)
        corpo_min = bars[["open", "close"]].min(axis=1)
        corpo_max = bars[["open", "close"]].max(axis=1)
        bars["wick_inf_ratio"] = ((corpo_min - bars["low"]) / rng).fillna(0)
        bars["wick_sup_ratio"] = ((bars["high"] - corpo_max) / rng).fillna(0)
        bars["corpo_min"] = corpo_min
        bars["corpo_max"] = corpo_max

        bars["data"] = bars.index.date
        bars = bars.reset_index().merge(campi_sess, on="data", how="left").set_index("ts_event")
        bars.index.name = "ts"

        out = CARTELLA_DATI / f"barre_M{tf}.parquet"
        bars.to_parquet(out)
        print(f"  {len(bars):,} barre, POC presente su {bars['poc'].notna().mean():.1%}, "
              f"VWAP presente su {bars['vwap'].notna().mean():.1%}")
        print(f"  Salvato: {out.name}")

    print("\nFatto.")


if __name__ == "__main__":
    main()
