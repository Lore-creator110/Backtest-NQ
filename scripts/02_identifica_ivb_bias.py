"""
Script 02 — Identificazione IVB e Bias giornaliera

Per ogni giorno di trading:
1. Carica le barre M1
2. Converte il timestamp da UTC a ora italiana
3. Calcola l'IVB (high/low del range 15:30-16:00 IT)
4. Identifica la bias: prima chiusura M5 con corpo oltre IVB dopo le 16:00
5. Salva i risultati in CSV
"""

import pandas as pd
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_INPUT = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
FILE_OUTPUT = CARTELLA_DATI / "bias_giornaliera.csv"

# Orari (ora italiana) del setup
ORA_IVB_INIZIO = "15:30"
ORA_IVB_FINE   = "16:00"
ORA_FINE_SESSIONE = "22:30"


# === FUNZIONI ===

def carica_dati_m1(path):
    """Carica il CSV delle barre M1 e converte l'ora in Europe/Rome."""
    print(f"Carico {path.name}...")
    df = pd.read_csv(path)

    # La colonna timestamp di Databento si chiama 'ts_event'
    df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True)
    df = df.set_index("ts_event").sort_index()

    # Conversione a ora italiana (gestisce ora legale/solare automaticamente)
    df.index = df.index.tz_convert("Europe/Rome")

    # Teniamo solo le colonne utili
    df = df[["open", "high", "low", "close", "volume"]]

    print(f"Caricate {len(df):,} barre M1.")
    print(f"Periodo: dal {df.index.min()} al {df.index.max()}\n")
    return df


def aggrega_m5(df_m1):
    """Aggrega barre M1 in barre M5 (chiuse sul minuto 5)."""
    df_m5 = df_m1.resample("5min", label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()
    return df_m5


def analizza_giorno(df_m5_giorno):
    """
    Per un singolo giorno calcola IVB e bias.
    Ritorna un dizionario con i risultati, o None se la giornata non è valida.
    """
    # Estrai le barre M5 nel range 15:30-16:00 (6 barre M5)
    ivb_mask = (df_m5_giorno.index.time >= pd.Timestamp(ORA_IVB_INIZIO).time()) & \
               (df_m5_giorno.index.time <  pd.Timestamp(ORA_IVB_FINE).time())
    ivb_barre = df_m5_giorno[ivb_mask]

    if len(ivb_barre) == 0:
        return None  # Giornata senza dati nel range IVB (festivo, half-day, ecc.)

    ivb_high = ivb_barre["high"].max()
    ivb_low  = ivb_barre["low"].min()

    # Cerca la bias: prima candela M5 dopo le 16:00 con CORPO oltre IVB
    post_ivb_mask = (df_m5_giorno.index.time >= pd.Timestamp(ORA_IVB_FINE).time()) & \
                    (df_m5_giorno.index.time <= pd.Timestamp(ORA_FINE_SESSIONE).time())
    post_ivb = df_m5_giorno[post_ivb_mask]

    bias = None
    bias_time = None
    bias_close = None

    for ts, candela in post_ivb.iterrows():
        corpo_min = min(candela["open"], candela["close"])
        corpo_max = max(candela["open"], candela["close"])

        # Bias long: tutto il corpo sopra IVB high
        if corpo_min > ivb_high:
            bias = "long"
            bias_time = ts
            bias_close = candela["close"]
            break
        # Bias short: tutto il corpo sotto IVB low
        if corpo_max < ivb_low:
            bias = "short"
            bias_time = ts
            bias_close = candela["close"]
            break

    return {
        "data": df_m5_giorno.index[0].date(),
        "ivb_high": ivb_high,
        "ivb_low": ivb_low,
        "ivb_range": ivb_high - ivb_low,
        "bias": bias,
        "bias_time": bias_time,
        "bias_close": bias_close,
    }


def analizza_tutti_i_giorni(df_m5):
    """Itera su tutti i giorni e raccoglie i risultati."""
    risultati = []
    giorni = df_m5.index.normalize().unique()

    print(f"Analizzo {len(giorni)} giorni di trading...\n")
    for giorno in giorni:
        df_giorno = df_m5[df_m5.index.normalize() == giorno]
        ris = analizza_giorno(df_giorno)
        if ris is not None:
            risultati.append(ris)

    return pd.DataFrame(risultati)


# === MAIN ===

def main():
    df_m1 = carica_dati_m1(FILE_INPUT)
    df_m5 = aggrega_m5(df_m1)
    print(f"Aggregate {len(df_m5):,} barre M5.\n")

    df_bias = analizza_tutti_i_giorni(df_m5)

    # Statistiche di base
    totale = len(df_bias)
    con_bias = df_bias["bias"].notna().sum()
    long_count  = (df_bias["bias"] == "long").sum()
    short_count = (df_bias["bias"] == "short").sum()
    no_bias = totale - con_bias

    print("=" * 50)
    print("STATISTICHE BIAS")
    print("=" * 50)
    print(f"Giorni analizzati:     {totale}")
    print(f"Giorni con bias:       {con_bias} ({con_bias/totale*100:.1f}%)")
    print(f"  -> Long:             {long_count} ({long_count/totale*100:.1f}%)")
    print(f"  -> Short:            {short_count} ({short_count/totale*100:.1f}%)")
    print(f"Giorni senza bias:     {no_bias} ({no_bias/totale*100:.1f}%)")
    print()
    print(f"Ampiezza IVB media:    {df_bias['ivb_range'].mean():.2f} punti")
    print(f"Ampiezza IVB mediana:  {df_bias['ivb_range'].median():.2f} punti")

    # Salva
    df_bias.to_csv(FILE_OUTPUT, index=False)
    print(f"\nRisultati salvati in: {FILE_OUTPUT}")


if __name__ == "__main__":
    main()