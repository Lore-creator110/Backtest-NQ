"""
Script 07 — Simulazione trade con slippage e commissioni

Per ogni trigger candidato:
1. Calcola entry, stop, target (2R)
2. Applica slippage all'entry
3. Cammina avanti sulle barre M1 successive (fino alle 22:30)
4. Determina esito: target colpito, stop colpito, o nessuno (time stop)
5. Calcola PnL netto in punti, R-multiple e USD

Output:
- Statistiche globali (expectancy, win rate, PF, max DD)
- Stratificazioni per bias, dev std, bucket delta%, giorno settimana, ora entry
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_M1_VWAP = CARTELLA_DATI / "m1_con_vwap.parquet"
FILE_TRIGGER = CARTELLA_DATI / "trigger_candidati.parquet"
FILE_OUTPUT  = CARTELLA_DATI / "trade_simulati.parquet"

# Frizioni
SLIP_ENTRY_TICKS  = 1     # 1 tick = 0.25 pt
SLIP_STOP_TICKS   = 2     # 2 tick = 0.50 pt
SLIP_TARGET_TICKS = 1
COMM_USD_RT       = 5.00  # commissioni round-trip per contratto NQ

# Costanti NQ
TICK_SIZE        = 0.25
USD_PER_POINT    = 20.0   # NQ full size: 1 punto = $20

# Target in R
TARGET_R = 2.0

# Fine sessione operativa
ORA_FINE_SESSIONE = "22:30"


# === FUNZIONI ===

def carica_dati():
    print("Carico trigger candidati...")
    trigger = pd.read_parquet(FILE_TRIGGER)
    print(f"  {len(trigger)} trigger.")

    print("Carico M1 con VWAP (per camminata in avanti)...")
    df_m1 = pd.read_parquet(FILE_M1_VWAP)
    print(f"  {len(df_m1):,} barre M1.\n")

    return trigger, df_m1


def simula_singolo_trade(trigger_row, df_m1):
    """
    Simula un singolo trade dato un trigger.
    Ritorna un dizionario con metadati ed esito.
    """
    bias = trigger_row["bias"]
    trigger_time = trigger_row.name  # l'indice e' il timestamp della candela trigger
    giorno = trigger_row["data"]

    # Entry, stop, target
    close = trigger_row["close"]
    low   = trigger_row["low"]
    high  = trigger_row["high"]

    slip_entry = SLIP_ENTRY_TICKS * TICK_SIZE

    if bias == "long":
        entry  = close + slip_entry            # entry sfavorevole
        stop   = low - SLIP_STOP_TICKS * TICK_SIZE   # stop si attiva sotto la wick, slippa giu'
        # R calcolato pre-slippage stop, su distanza entry->low della candela
        R = entry - low
        if R <= 0:
            return None  # candela degenere, scarto
        target = entry + TARGET_R * R - SLIP_TARGET_TICKS * TICK_SIZE
    else:  # short
        entry  = close - slip_entry
        stop   = high + SLIP_STOP_TICKS * TICK_SIZE
        R = high - entry
        if R <= 0:
            return None
        target = entry - TARGET_R * R + SLIP_TARGET_TICKS * TICK_SIZE

    # Camminata in avanti: prendi barre dopo trigger_time, stesso giorno, fino a 22:30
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
            # Stop colpito se low della barra <= stop
            colpisce_stop   = b["low"]  <= stop
            colpisce_target = b["high"] >= target
            # Se nella stessa barra succedono entrambi, assumiamo stop (caso peggiore)
            if colpisce_stop:
                esito = "stop"
                exit_price = stop
                exit_time = ts
                break
            if colpisce_target:
                esito = "target"
                exit_price = target
                exit_time = ts
                break
        else:  # short
            colpisce_stop   = b["high"] >= stop
            colpisce_target = b["low"]  <= target
            if colpisce_stop:
                esito = "stop"
                exit_price = stop
                exit_time = ts
                break
            if colpisce_target:
                esito = "target"
                exit_price = target
                exit_time = ts
                break

    # Se no_result: chiudo a close dell'ultima barra disponibile
    if esito == "no_result":
        ultima = barre_succ.iloc[-1]
        exit_price = ultima["close"]
        exit_time = barre_succ.index[-1]

    # PnL in punti (segno corretto in base alla direzione)
    if bias == "long":
        pnl_punti = exit_price - entry
    else:
        pnl_punti = entry - exit_price

    # PnL in R-multiple
    pnl_R = pnl_punti / R

    # PnL in USD lordi e netti (1 contratto NQ full size)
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
    }


def stampa_statistiche(df_trade, etichetta=""):
    """Stampa expectancy, win rate, profit factor su un set di trade."""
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

    # Max drawdown sull'equity in R
    equity = df_trade["pnl_R"].cumsum()
    peak = equity.cummax()
    dd = (equity - peak).min()

    label = etichetta if etichetta else "GLOBALE"
    print(f"\n--- {label} ({n} trade) ---")
    print(f"  Target: {wins}  |  Stop: {losses}  |  No-result: {nores}")
    print(f"  Win rate:        {wr:.1f}%")
    print(f"  Expectancy:      {pnl_R_medio:+.3f} R/trade")
    print(f"  PnL totale:      {pnl_R_tot:+.2f} R  ({pnl_usd_tot:+.2f} USD)")
    print(f"  Profit factor:   {pf:.2f}")
    print(f"  Max drawdown:    {dd:.2f} R")


def main():
    trigger, df_m1 = carica_dati()

    print(f"Simulo {len(trigger)} trade...")
    risultati = []
    for ts, riga in trigger.iterrows():
        riga.name = ts  # passo il timestamp come .name
        res = simula_singolo_trade(riga, df_m1)
        if res is not None:
            risultati.append(res)

    df_trade = pd.DataFrame(risultati)
    print(f"Trade simulati con successo: {len(df_trade)}\n")

    df_trade.to_parquet(FILE_OUTPUT)
    print(f"Salvato in: {FILE_OUTPUT}")

    # === Statistiche ===
    stampa_statistiche(df_trade, "GLOBALE")

    print("\n" + "=" * 50)
    print("STRATIFICAZIONI")
    print("=" * 50)

    # Per bias
    for bias in ["long", "short"]:
        stampa_statistiche(df_trade[df_trade["bias"] == bias], f"BIAS = {bias.upper()}")

    # Per dev std toccata
    for dev in ["dn1", "dn2", "up1", "up2"]:
        stampa_statistiche(df_trade[df_trade["dev_std_tocco"] == dev], f"DEV STD = {dev}")

    # Per bucket delta%
    bucket_labels = ["13-15", "15-17", "17-19"]
    df_trade["delta_bucket"] = pd.cut(
        df_trade["delta_pct"], bins=[13, 15, 17, 19],
        labels=bucket_labels, include_lowest=True
    )
    for lab in bucket_labels:
        stampa_statistiche(df_trade[df_trade["delta_bucket"] == lab], f"DELTA% {lab}")

    # Per giorno settimana
    print()
    for g in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
        stampa_statistiche(df_trade[df_trade["giorno_settimana"] == g], f"GIORNO = {g}")


if __name__ == "__main__":
    main()