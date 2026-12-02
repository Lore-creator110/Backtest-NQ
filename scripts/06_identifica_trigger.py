"""
Script 06 — Identificazione trigger candidati (Fase 2)

Per ogni barra M1 del periodo coperto dal footprint:
1. Carica M1+VWAP+bias e footprint M1
2. Per ogni candela calcola:
   - delta totale, delta%, volume
   - separazione livelli prezzo in wick_inf / corpo / wick_sup
   - delta per ciascuna regione
3. Applica filtri trigger:
   - sessione con bias
   - tocco 1a o 2a dev std (lato coerente con bias)
   - delta% in [13, 19]
   - filtro footprint wick assorbita > 30% del delta corpo opposto
4. Salva i trigger candidati con tutti i metadati per stratificazione
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_M1_VWAP   = CARTELLA_DATI / "m1_con_vwap.parquet"
FILE_FOOTPRINT = CARTELLA_DATI / "footprint_m1_2024-09.parquet"
FILE_OUTPUT    = CARTELLA_DATI / "trigger_candidati.parquet"

# Filtri strategia
DELTA_PCT_MIN = 13.0
DELTA_PCT_MAX = 19.0
SOGLIA_FOOTPRINT = 0.30   # 30%

TICK_SIZE = 0.25


# === FUNZIONI ===

def carica_dati():
    print("Carico M1 con VWAP...")
    df_m1 = pd.read_parquet(FILE_M1_VWAP)
    print(f"  {len(df_m1):,} barre M1 totali (tutte le giornate con bias)")

    print("Carico footprint...")
    fp = pd.read_parquet(FILE_FOOTPRINT)
    print(f"  {len(fp):,} celle footprint")

    # Allinea timezone: il footprint ha bar_m1 in Europe/Rome gia' settato
    # ma per sicurezza forziamo
    if fp["bar_m1"].dt.tz is None:
        fp["bar_m1"] = fp["bar_m1"].dt.tz_localize("Europe/Rome")

    # Filtra M1 al periodo coperto dal footprint
    inizio_fp = fp["bar_m1"].min()
    fine_fp   = fp["bar_m1"].max()
    print(f"\nPeriodo footprint: {inizio_fp} -> {fine_fp}")

    df_m1 = df_m1[(df_m1.index >= inizio_fp) & (df_m1.index <= fine_fp)].copy()
    print(f"Barre M1 nel periodo footprint: {len(df_m1):,}")

    return df_m1, fp


def calcola_metriche_footprint(df_m1, fp):
    """Per ogni barra M1 calcola delta totale, delta%, e separazione wick/corpo."""
    print("\nCalcolo metriche footprint per barra M1...")

    # 1) Aggregati totali per barra
    agg_totali = fp.groupby("bar_m1").agg(
        delta_tot=("delta", "sum"),
        volume_tot=("volume", "sum"),
        vol_buy_tot=("volume_buy", "sum"),
        vol_sell_tot=("volume_sell", "sum"),
    )

    # 2) Merge sulle barre M1 (l'indice di df_m1 e' ts_event = inizio barra)
    df = df_m1.join(agg_totali, how="left")

    # Riempi NaN per barre senza tick (improbabile ma sicurezza)
    for col in ["delta_tot", "volume_tot", "vol_buy_tot", "vol_sell_tot"]:
        df[col] = df[col].fillna(0)

    # delta% = |delta| / volume * 100
    df["delta_pct"] = np.where(
        df["volume_tot"] > 0,
        df["delta_tot"].abs() / df["volume_tot"] * 100,
        0
    )
    # segno del delta (per capire se candela "buy-dominated" o "sell-dominated")
    df["delta_segno"] = np.sign(df["delta_tot"])

    return df


def calcola_separazione_wick_corpo(df, fp):
    """
    Per ogni barra M1 calcola delta separato in:
    - wick_inf: livelli prezzo nel range [low, min(open,close))
    - corpo:    livelli prezzo nel range [min(open,close), max(open,close)]
    - wick_sup: livelli prezzo nel range (max(open,close), high]

    Il calcolo viene fatto solo sulle candele filtrate dai pre-trigger
    (per non sprecare tempo). Si usa un merge esplicito.
    """
    print("Calcolo separazione wick/corpo per ogni barra...")

    # Estrai per ogni barra i confini di wick e corpo
    df = df.copy()
    df["corpo_min"] = df[["open", "close"]].min(axis=1)
    df["corpo_max"] = df[["open", "close"]].max(axis=1)

    # Riportiamo l'indice come colonna per il merge
    df["bar_m1"] = df.index

    # Merge: footprint + confini barra. Big but necessario.
    merged = fp.merge(
        df[["bar_m1", "low", "high", "corpo_min", "corpo_max"]],
        on="bar_m1",
        how="inner"
    )

    # Tolleranza per uguaglianze di prezzo (mezzo tick)
    tol = TICK_SIZE / 2

    # Classifica ogni cella footprint in wick_inf / corpo / wick_sup
    cond_wick_inf = merged["price_level"] < merged["corpo_min"] - tol
    cond_wick_sup = merged["price_level"] > merged["corpo_max"] + tol
    cond_corpo    = ~cond_wick_inf & ~cond_wick_sup

    merged["regione"] = np.select(
        [cond_wick_inf, cond_corpo, cond_wick_sup],
        ["wick_inf", "corpo", "wick_sup"],
        default="corpo"
    )

    # Aggrega per (barra, regione)
    agg_regioni = merged.groupby(["bar_m1", "regione"]).agg(
        vol_buy=("volume_buy", "sum"),
        vol_sell=("volume_sell", "sum"),
        delta=("delta", "sum"),
    ).reset_index()

    # Pivot per avere colonne separate
    pivot_buy   = agg_regioni.pivot(index="bar_m1", columns="regione", values="vol_buy").fillna(0)
    pivot_sell  = agg_regioni.pivot(index="bar_m1", columns="regione", values="vol_sell").fillna(0)
    pivot_delta = agg_regioni.pivot(index="bar_m1", columns="regione", values="delta").fillna(0)

    # Rinomina
    pivot_buy.columns   = [f"buy_{c}"   for c in pivot_buy.columns]
    pivot_sell.columns  = [f"sell_{c}"  for c in pivot_sell.columns]
    pivot_delta.columns = [f"delta_{c}" for c in pivot_delta.columns]

    # Assicurati che esistano tutte le colonne attese
    for col in ["buy_wick_inf", "buy_corpo", "buy_wick_sup",
                "sell_wick_inf", "sell_corpo", "sell_wick_sup",
                "delta_wick_inf", "delta_corpo", "delta_wick_sup"]:
        for piv in [pivot_buy, pivot_sell, pivot_delta]:
            if col in piv.columns:
                continue

    # Merge sul df principale
    df = df.set_index("bar_m1")
    df = df.join(pivot_buy).join(pivot_sell).join(pivot_delta)

    # Riempi eventuali NaN con 0
    for prefix in ["buy_", "sell_", "delta_"]:
        for region in ["wick_inf", "corpo", "wick_sup"]:
            col = f"{prefix}{region}"
            if col not in df.columns:
                df[col] = 0
            df[col] = df[col].fillna(0)

    return df


def identifica_trigger(df):
    """Applica filtri trigger e ritorna il subset di candele candidate."""
    print("\nApplico filtri trigger...")

    # 1) Filtro bias presente (solo barre con bias non null)
    df = df[df["bias"].isin(["long", "short"])].copy()
    print(f"  Dopo filtro bias presente: {len(df):,} barre")

    # 2) Filtro delta% in [13, 19]
    df = df[(df["delta_pct"] >= DELTA_PCT_MIN) & (df["delta_pct"] <= DELTA_PCT_MAX)].copy()
    print(f"  Dopo filtro delta% in [{DELTA_PCT_MIN},{DELTA_PCT_MAX}]: {len(df):,} barre")

    # 3) Tocco dev std coerente con la bias
    # Long: cerco tocchi della 1a o 2a dev std INFERIORE (ritracciamento contro la bias long)
    # Short: cerco tocchi della 1a o 2a dev std SUPERIORE
    cond_long_dn1  = (df["bias"] == "long")  & (df["low"]  <= df["vwap_dn1"]) & (df["low"]  > df["vwap_dn2"])
    cond_long_dn2  = (df["bias"] == "long")  & (df["low"]  <= df["vwap_dn2"])
    cond_short_up1 = (df["bias"] == "short") & (df["high"] >= df["vwap_up1"]) & (df["high"] < df["vwap_up2"])
    cond_short_up2 = (df["bias"] == "short") & (df["high"] >= df["vwap_up2"])

    df["dev_std_tocco"] = np.select(
        [cond_long_dn2, cond_long_dn1, cond_short_up2, cond_short_up1],
        ["dn2", "dn1", "up2", "up1"],
        default=None
    )

    df = df[df["dev_std_tocco"].notna()].copy()
    print(f"  Dopo filtro tocco dev std: {len(df):,} barre")

    # 4) Filtro footprint wick assorbita vs corpo
    # Long: |delta_sell| sulla wick inferiore > 30% di delta_buy sul corpo
    # Short: delta_buy sulla wick superiore > 30% di |delta_sell| sul corpo

    # Long: sell_wick_inf e' il volume aggressivo SELL sulla wick inferiore (assorbiti)
    # Buy corpo = vol_buy del corpo
    # condizione: sell_wick_inf > 0.30 * buy_corpo  AND  buy_corpo > 0
    cond_fp_long = (
        (df["bias"] == "long") &
        (df["buy_corpo"] > 0) &
        (df["sell_wick_inf"] > SOGLIA_FOOTPRINT * df["buy_corpo"])
    )
    # Short: buy_wick_sup e' il volume aggressivo BUY sulla wick superiore (assorbiti)
    # Sell corpo = vol_sell del corpo
    cond_fp_short = (
        (df["bias"] == "short") &
        (df["sell_corpo"] > 0) &
        (df["buy_wick_sup"] > SOGLIA_FOOTPRINT * df["sell_corpo"])
    )

    df = df[cond_fp_long | cond_fp_short].copy()
    print(f"  Dopo filtro footprint (soglia {SOGLIA_FOOTPRINT*100:.0f}%): {len(df):,} TRIGGER VALIDI")

    return df


def main():
    df_m1, fp = carica_dati()
    df = calcola_metriche_footprint(df_m1, fp)
    df = calcola_separazione_wick_corpo(df, fp)
    trigger = identifica_trigger(df)

    # Colonne utili da salvare
    cols = [
        "data", "bias", "ivb_high", "ivb_low",
        "open", "high", "low", "close", "volume",
        "vwap", "vwap_up1", "vwap_up2", "vwap_dn1", "vwap_dn2",
        "delta_tot", "volume_tot", "delta_pct", "delta_segno",
        "buy_wick_inf", "buy_corpo", "buy_wick_sup",
        "sell_wick_inf", "sell_corpo", "sell_wick_sup",
        "delta_wick_inf", "delta_corpo", "delta_wick_sup",
        "dev_std_tocco",
    ]
    cols = [c for c in cols if c in trigger.columns]
    trigger_out = trigger[cols].copy()
    trigger_out.to_parquet(FILE_OUTPUT)

    print(f"\nSalvato in: {FILE_OUTPUT}")
    print(f"Trigger validi totali: {len(trigger_out)}")

    if len(trigger_out) > 0:
        print("\nDistribuzione trigger per bias:")
        print(trigger_out["bias"].value_counts())
        print("\nDistribuzione trigger per dev std toccata:")
        print(trigger_out["dev_std_tocco"].value_counts())
        print("\nDistribuzione delta% (bucket):")
        bucket = pd.cut(trigger_out["delta_pct"], bins=[13, 15, 17, 19])
        print(bucket.value_counts().sort_index())


if __name__ == "__main__":
    main()