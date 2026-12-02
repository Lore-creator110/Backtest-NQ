"""
Script 11 — Simulazione trade sui trigger di 10 mesi
Identico al 07 nella logica, con stratificazioni piu' ricche.
"""

import pandas as pd
import numpy as np
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_M1_VWAP = CARTELLA_DATI / "m1_con_vwap.parquet"
FILE_TRIGGER = CARTELLA_DATI / "trigger_candidati_anno.parquet"
FILE_OUTPUT  = CARTELLA_DATI / "trade_simulati_anno.parquet"

SLIP_ENTRY_TICKS  = 1
SLIP_STOP_TICKS   = 2
SLIP_TARGET_TICKS = 1
COMM_USD_RT       = 5.00

TICK_SIZE     = 0.25
USD_PER_POINT = 20.0
TARGET_R      = 2.0
ORA_FINE_SESSIONE = "22:30"


def carica_dati():
    print("Carico trigger candidati...")
    trigger = pd.read_parquet(FILE_TRIGGER)
    print(f"  {len(trigger)} trigger.")
    print("Carico M1 con VWAP...")
    df_m1 = pd.read_parquet(FILE_M1_VWAP)
    print(f"  {len(df_m1):,} barre M1.\n")
    return trigger, df_m1


def simula_singolo_trade(trigger_row, df_m1):
    bias = trigger_row["bias"]
    trigger_time = trigger_row.name
    giorno = trigger_row["data"]

    close = trigger_row["close"]
    low   = trigger_row["low"]
    high  = trigger_row["high"]

    slip_entry = SLIP_ENTRY_TICKS * TICK_SIZE

    if bias == "long":
        entry  = close + slip_entry
        stop   = low - SLIP_STOP_TICKS * TICK_SIZE
        R = entry - low
        if R <= 0:
            return None
        target = entry + TARGET_R * R - SLIP_TARGET_TICKS * TICK_SIZE
    else:
        entry  = close - slip_entry
        stop   = high + SLIP_STOP_TICKS * TICK_SIZE
        R = high - entry
        if R <= 0:
            return None
        target = entry - TARGET_R * R + SLIP_TARGET_TICKS * TICK_SIZE

    inizio = trigger_time + pd.Timedelta(minutes=1)
    fine_sessione = pd.Timestamp.combine(
        giorno, pd.Timestamp(ORA_FINE_SESSIONE).time()
    ).tz_localize("Europe/Rome")

    barre_succ = df_m1[(df_m1.index >= inizio) & (df_m1.index <= fine_sessione)]
    barre_succ = barre_succ[barre_succ.index.date == giorno]

    if len(barre_succ) == 0:
        return None

    esito = "no_result"
    exit_price = None
    exit_time = None
    bars_in_trade = 0

    for ts, b in barre_succ.iterrows():
        bars_in_trade += 1
        if bias == "long":
            if b["low"] <= stop:
                esito = "stop"; exit_price = stop; exit_time = ts; break
            if b["high"] >= target:
                esito = "target"; exit_price = target; exit_time = ts; break
        else:
            if b["high"] >= stop:
                esito = "stop"; exit_price = stop; exit_time = ts; break
            if b["low"] <= target:
                esito = "target"; exit_price = target; exit_time = ts; break

    if esito == "no_result":
        ultima = barre_succ.iloc[-1]
        exit_price = ultima["close"]
        exit_time = barre_succ.index[-1]

    if bias == "long":
        pnl_punti = exit_price - entry
    else:
        pnl_punti = entry - exit_price

    pnl_R = pnl_punti / R
    pnl_usd_lordo = pnl_punti * USD_PER_POINT
    pnl_usd_netto = pnl_usd_lordo - COMM_USD_RT

    return {
        "trigger_time": trigger_time,
        "giorno": giorno,
        "bias": bias,
        "dev_std_tocco": trigger_row["dev_std_tocco"],
        "delta_pct": trigger_row["delta_pct"],
        "entry": entry,
        "stop": stop,
        "target": target,
        "R_punti": R,
        "exit_price": exit_price,
        "exit_time": exit_time,
        "esito": esito,
        "bars_in_trade": bars_in_trade,
        "pnl_punti": pnl_punti,
        "pnl_R": pnl_R,
        "pnl_usd_lordo": pnl_usd_lordo,
        "pnl_usd_netto": pnl_usd_netto,
        "ora_entry": trigger_time.hour + trigger_time.minute / 60,
        "giorno_settimana": trigger_time.day_name(),
        "ivb_range": trigger_row["ivb_high"] - trigger_row["ivb_low"],
        "mese": pd.Timestamp(giorno).strftime("%Y-%m"),
    }


def stampa_statistiche(df_trade, etichetta=""):
    if len(df_trade) == 0:
        print(f"  {etichetta}: 0 trade")
        return
    n = len(df_trade)
    wins = (df_trade["esito"] == "target").sum()
    losses = (df_trade["esito"] == "stop").sum()
    nores = (df_trade["esito"] == "no_result").sum()
    wr = wins / n * 100
    pnl_R_medio  = df_trade["pnl_R"].mean()
    pnl_R_tot    = df_trade["pnl_R"].sum()
    pnl_usd_tot  = df_trade["pnl_usd_netto"].sum()
    gains  = df_trade.loc[df_trade["pnl_R"] > 0, "pnl_R"].sum()
    losses_R = df_trade.loc[df_trade["pnl_R"] < 0, "pnl_R"].sum()
    pf = gains / abs(losses_R) if losses_R != 0 else float("inf")
    equity = df_trade["pnl_R"].cumsum()
    peak = equity.cummax()
    dd = (equity - peak).min()

    label = etichetta if etichetta else "GLOBALE"
    print(f"\n--- {label} ({n} trade) ---")
    print(f"  Target/Stop/NoRes: {wins}/{losses}/{nores}")
    print(f"  Win rate:        {wr:.1f}%")
    print(f"  Expectancy:      {pnl_R_medio:+.3f} R/trade")
    print(f"  PnL totale:      {pnl_R_tot:+.2f} R  ({pnl_usd_tot:+.0f} USD)")
    print(f"  Profit factor:   {pf:.2f}")
    print(f"  Max drawdown:    {dd:.2f} R")


def main():
    trigger, df_m1 = carica_dati()
    print(f"Simulo {len(trigger)} trade (puo' richiedere 2-5 minuti)...")
    risultati = []
    for ts, riga in trigger.iterrows():
        riga.name = ts
        res = simula_singolo_trade(riga, df_m1)
        if res is not None:
            risultati.append(res)

    df_trade = pd.DataFrame(risultati)
    print(f"Trade simulati: {len(df_trade)}")
    df_trade.to_parquet(FILE_OUTPUT)
    print(f"Salvato in: {FILE_OUTPUT}\n")

    stampa_statistiche(df_trade, "GLOBALE")

    print("\n" + "=" * 60)
    print("STRATIFICAZIONI")
    print("=" * 60)

    for bias in ["long", "short"]:
        stampa_statistiche(df_trade[df_trade["bias"] == bias], f"BIAS {bias.upper()}")

    for dev in ["dn1", "dn2", "up1", "up2"]:
        stampa_statistiche(df_trade[df_trade["dev_std_tocco"] == dev], f"DEV STD {dev}")

    # Combinazione dev std 1 vs 2 (aggregata)
    stampa_statistiche(df_trade[df_trade["dev_std_tocco"].isin(["dn1","up1"])], "DEV STD 1 (dn1+up1)")
    stampa_statistiche(df_trade[df_trade["dev_std_tocco"].isin(["dn2","up2"])], "DEV STD 2 (dn2+up2)")

    bucket_labels = ["13-15", "15-17", "17-19"]
    df_trade["delta_bucket"] = pd.cut(
        df_trade["delta_pct"], bins=[13, 15, 17, 19],
        labels=bucket_labels, include_lowest=True
    )
    for lab in bucket_labels:
        stampa_statistiche(df_trade[df_trade["delta_bucket"] == lab], f"DELTA% {lab}")

    print()
    for g in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
        stampa_statistiche(df_trade[df_trade["giorno_settimana"] == g], f"GIORNO {g}")

    # Stratificazione per mese (per vedere se ci sono outlier come settembre)
    print("\n--- ANDAMENTO MENSILE ---")
    for mese in sorted(df_trade["mese"].unique()):
        stampa_statistiche(df_trade[df_trade["mese"] == mese], f"MESE {mese}")


if __name__ == "__main__":
    main()