"""
Script 03 — VWAP ancorato con bande di deviazione standard
"""

import pandas as pd
import numpy as np
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_M1   = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
FILE_BIAS = CARTELLA_DATI / "bias_giornaliera.csv"
FILE_OUTPUT = CARTELLA_DATI / "m1_con_vwap.parquet"

ORA_FINE_SESSIONE = "22:30"


def carica_m1(path):
    df = pd.read_csv(path)
    df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True)
    df = df.set_index("ts_event").sort_index()
    df.index = df.index.tz_convert("Europe/Rome")
    df = df[["open", "high", "low", "close", "volume"]]
    return df


def carica_bias(path):
    df = pd.read_csv(path)
    df["data"] = pd.to_datetime(df["data"]).dt.date
    # Parsing robusto: forza UTC e poi converti a Europe/Rome
    df["bias_time"] = pd.to_datetime(df["bias_time"], utc=True, errors="coerce")
    # Le righe non nulle vengono convertite, quelle nulle restano NaT
    mask = df["bias_time"].notna()
    if mask.any():
        df.loc[mask, "bias_time"] = df.loc[mask, "bias_time"].dt.tz_convert("Europe/Rome")
    return df


def calcola_vwap_ancorato(df_giorno_m1, ts_inizio):
    fine_mask = df_giorno_m1.index.time <= pd.Timestamp(ORA_FINE_SESSIONE).time()
    inizio_mask = df_giorno_m1.index >= ts_inizio
    df_finestra = df_giorno_m1[inizio_mask & fine_mask].copy()

    if len(df_finestra) == 0:
        return None

    prezzo_tipico = (df_finestra["high"] + df_finestra["low"] + df_finestra["close"]) / 3
    pv = prezzo_tipico * df_finestra["volume"]
    vwap = pv.cumsum() / df_finestra["volume"].cumsum()

    diff_quadrato = (prezzo_tipico - vwap) ** 2
    varianza = (diff_quadrato * df_finestra["volume"]).cumsum() / df_finestra["volume"].cumsum()
    dev_std = np.sqrt(varianza)

    df_finestra["vwap"]      = vwap
    df_finestra["vwap_up1"]  = vwap + dev_std
    df_finestra["vwap_dn1"]  = vwap - dev_std
    df_finestra["vwap_up2"]  = vwap + 2 * dev_std
    df_finestra["vwap_dn2"]  = vwap - 2 * dev_std

    return df_finestra


def main():
    print("Carico barre M1...")
    df_m1 = carica_m1(FILE_M1)
    print(f"  {len(df_m1):,} barre M1 caricate.\n")

    print("Carico bias giornaliera...")
    df_bias = carica_bias(FILE_BIAS)
    df_bias_validi = df_bias[df_bias["bias"].notna()].copy()
    print(f"  {len(df_bias_validi)} giornate con bias valida.\n")

    risultati = []
    for _, riga in df_bias_validi.iterrows():
        giorno = riga["data"]
        df_giorno = df_m1[df_m1.index.date == giorno]
        if len(df_giorno) == 0:
            continue

        ts_inizio = riga["bias_time"]

        df_vwap = calcola_vwap_ancorato(df_giorno, ts_inizio)
        if df_vwap is None:
            continue

        df_vwap["data"] = giorno
        df_vwap["bias"] = riga["bias"]
        df_vwap["ivb_high"] = riga["ivb_high"]
        df_vwap["ivb_low"]  = riga["ivb_low"]
        risultati.append(df_vwap)

    print(f"Elaborate {len(risultati)} giornate con VWAP.")

    df_finale = pd.concat(risultati)
    df_finale.to_parquet(FILE_OUTPUT)
    print(f"\nSalvato in: {FILE_OUTPUT}")
    print(f"Righe totali: {len(df_finale):,}")
    print(f"\nAnteprima ultime righe:")
    print(df_finale.tail(10)[["close", "vwap", "vwap_up1", "vwap_up2", "vwap_dn1", "vwap_dn2", "bias"]])


if __name__ == "__main__":
    main()