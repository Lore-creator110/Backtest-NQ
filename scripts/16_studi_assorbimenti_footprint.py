"""
Script 16 - Studi ASSORBIMENTI su base FOOTPRINT (intero anno)
==============================================================

Come lo script 15, ma la definizione di "big trade >= 50" e' il VOLUME
AGGREGATO ESEGUITO su un livello di prezzo dentro la candela M1 (come le bolle
di DeepCharts), preso dal footprint annuale gia' costruito. Cosi' si copre tutto
l'anno in pochi secondi.

ASSORBIMENTO (bolla) = livello di prezzo su una wick con volume del lato
ASSORBITO >= soglia:
   bias LONG  -> volume_sell (side A) su un livello della WICK INFERIORE >= 50
   bias SHORT -> volume_buy  (side B) su un livello della WICK SUPERIORE >= 50

STUDIO 1: ri-assorbimento = il prezzo torna (stessa giornata) su un livello di
          assorbimento gia' visto e li' si forma una nuova bolla >= 50.
          Si misura il proseguimento (target 2R, come nel tuo script 07).
STUDIO 2: la candela M1 successiva all'assorbimento e' del colore OPPOSTO al
          lato assorbito (= a favore della bias)?

Dati usati:
   data/footprint_m1_2024-08_2025-06.parquet   (bolle)
   data/m1_con_vwap.parquet                     (OHLC per wick + walk-forward)
   data/bias_giornaliera.csv                    (bias + bias_time)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_FOOTPRINT = CARTELLA_DATI / "footprint_m1_2024-08_2025-06.parquet"
FILE_M1 = CARTELLA_DATI / "m1_con_vwap.parquet"
FILE_BIAS = CARTELLA_DATI / "bias_giornaliera.csv"

TICK_SIZE = 0.25
USD_PER_POINT = 20.0

BIG_SIZE = 50                 # soglia volume aggregato sul livello (lato assorbito)
ORA_FINE_SESSIONE = "22:00"
WICK_TOL = TICK_SIZE / 2      # tolleranza classificazione wick/corpo

# STUDIO 1
LEVEL_TOL_TICKS = 4
TARGET_R = 2.0
SLIP_ENTRY_TICKS = 1
SLIP_STOP_TICKS = 2
SLIP_TARGET_TICKS = 1


def carica():
    fp = pd.read_parquet(FILE_FOOTPRINT)
    m1 = pd.read_parquet(FILE_M1)
    m1 = m1.reset_index().rename(columns={"ts_event": "bar"})
    m1["body_min"] = m1[["open", "close"]].min(axis=1)
    m1["body_max"] = m1[["open", "close"]].max(axis=1)
    m1["bullish"] = m1["close"] > m1["open"]
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date

    b = pd.read_csv(FILE_BIAS)
    b["giorno"] = pd.to_datetime(b["data"]).dt.date
    b["bias_time"] = pd.to_datetime(b["bias_time"], utc=True, errors="coerce").dt.tz_convert("Europe/Rome")
    b = b[["giorno", "bias", "bias_time"]].dropna(subset=["bias"])
    return fp, m1, b


def trova_bolle(fp, m1_day, bias):
    """Ritorna DataFrame (bar, level, vol_assorbito) delle bolle di assorbimento
    per un giorno, unendo footprint e OHLC delle barre M1 del giorno."""
    barre = m1_day[["bar", "body_min", "body_max"]]
    sub = fp.merge(barre, left_on="bar_m1", right_on="bar", how="inner")
    if sub.empty:
        return pd.DataFrame()

    if bias == "long":
        # wick inferiore: livello sotto il corpo ; lato assorbito = SELL
        cond = sub["price_level"] < sub["body_min"] - WICK_TOL
        vol = sub["volume_sell"]
    else:
        cond = sub["price_level"] > sub["body_max"] + WICK_TOL
        vol = sub["volume_buy"]

    sub = sub[cond].copy()
    sub["vol_assorbito"] = vol[cond]
    sub = sub[sub["vol_assorbito"] >= BIG_SIZE]
    if sub.empty:
        return pd.DataFrame()
    return sub[["bar_m1", "price_level", "vol_assorbito"]].rename(
        columns={"bar_m1": "bar", "price_level": "level"})


def _misura_trade(candele, event_bar, bias):
    idx = candele.index
    if event_bar not in idx:
        return None
    pos = idx.get_loc(event_bar)
    c = candele.iloc[pos]
    slip_e = SLIP_ENTRY_TICKS * TICK_SIZE
    if bias == "long":
        entry = c["close"] + slip_e
        R = entry - c["low"]
        if R <= 0:
            return None
        stop = c["low"] - SLIP_STOP_TICKS * TICK_SIZE
        target = entry + TARGET_R * R - SLIP_TARGET_TICKS * TICK_SIZE
    else:
        entry = c["close"] - slip_e
        R = c["high"] - entry
        if R <= 0:
            return None
        stop = c["high"] + SLIP_STOP_TICKS * TICK_SIZE
        target = entry - TARGET_R * R + SLIP_TARGET_TICKS * TICK_SIZE

    fwd = candele.iloc[pos + 1:]
    esito, exit_price = "no_result", None
    for _, b in fwd.iterrows():
        if bias == "long":
            if b["low"] <= stop:
                esito, exit_price = "stop", stop; break
            if b["high"] >= target:
                esito, exit_price = "target", target; break
        else:
            if b["high"] >= stop:
                esito, exit_price = "stop", stop; break
            if b["low"] <= target:
                esito, exit_price = "target", target; break
    if esito == "no_result":
        if len(fwd) == 0:
            return None
        exit_price = fwd.iloc[-1]["close"]
    pnl = (exit_price - entry) if bias == "long" else (entry - exit_price)
    return {"esito": esito, "pnl_R": pnl / R, "pnl_punti": pnl}


def run(big_size):
    global BIG_SIZE
    BIG_SIZE = big_size
    fp, m1, bias_df = carica()
    print(f"Footprint: {len(fp):,} celle | M1: {len(m1):,} barre | soglia bolla >= {BIG_SIZE}")

    tutti_ass, s1_rows, s2_rows = [], [], []
    n_giorni = 0

    for _, brow in bias_df.iterrows():
        g, bias, bias_time = brow["giorno"], brow["bias"], brow["bias_time"]
        if bias not in ("long", "short"):
            continue
        m1_day = m1[m1["giorno"] == g]
        if m1_day.empty:
            continue
        fine = pd.Timestamp(f"{g} {ORA_FINE_SESSIONE}", tz="Europe/Rome")
        # barre operative: dopo bias_time, entro fine sessione
        m1_op = m1_day[(m1_day["bar"] >= bias_time) & (m1_day["bar"] <= fine)]
        if m1_op.empty:
            continue
        n_giorni += 1

        bolle = trova_bolle(fp, m1_op, bias)
        if bolle.empty:
            continue
        bolle["giorno"] = g
        bolle["bias"] = bias
        tutti_ass.append(bolle)

        # candele per walk-forward (tutto il giorno operativo), indicizzate per bar
        candele = m1_day.set_index("bar")[["open", "high", "low", "close", "bullish"]].sort_index()

        # --- una "bolla per bar" (dedup) per Studio 2 e per ordine temporale ---
        per_bar = (bolle.groupby("bar")
                   .agg(level=("level", "min" if bias == "long" else "max"),
                        vol=("vol_assorbito", "sum"))
                   .reset_index().sort_values("bar"))

        # STUDIO 2: colore candela successiva
        idx = candele.index
        for _, ev in per_bar.iterrows():
            if ev["bar"] not in idx:
                continue
            p = idx.get_loc(ev["bar"])
            if p + 1 >= len(idx):
                continue
            nxt = candele.iloc[p + 1]
            in_bias = bool(nxt["bullish"]) if bias == "long" else bool(not nxt["bullish"])
            s2_rows.append({"giorno": g, "bar": ev["bar"], "bias": bias,
                            "level": ev["level"], "vol": ev["vol"], "next_in_bias": in_bias})

        # STUDIO 1: ri-assorbimento su livello gia' visto (stessa giornata)
        tol = LEVEL_TOL_TICKS * TICK_SIZE
        prior_levels = []
        for _, ev in per_bar.iterrows():
            # cerca match tra i livelli delle bolle di questa barra e i livelli prior
            bar_levels = bolle[bolle["bar"] == ev["bar"]]["level"].tolist()
            match = None
            for lv in bar_levels:
                match = next((pl for pl in prior_levels if abs(lv - pl) <= tol), None)
                if match is not None:
                    break
            if match is not None:
                res = _misura_trade(candele, ev["bar"], bias)
                if res is not None:
                    s1_rows.append({"giorno": g, "bar": ev["bar"], "bias": bias,
                                    "level": ev["level"], "prior_level": match,
                                    "vol": ev["vol"], **res})
            prior_levels.extend(bar_levels)

    assorbimenti = pd.concat(tutti_ass, ignore_index=True) if tutti_ass else pd.DataFrame()
    s1 = pd.DataFrame(s1_rows)
    s2 = pd.DataFrame(s2_rows)
    report(n_giorni, assorbimenti, s1, s2)

    if not assorbimenti.empty:
        assorbimenti.to_csv(CARTELLA_DATI / "assorbimenti_anno.csv", index=False)
    if not s1.empty:
        s1.to_csv(CARTELLA_DATI / "studio1_anno.csv", index=False)
    if not s2.empty:
        s2.to_csv(CARTELLA_DATI / "studio2_anno.csv", index=False)
    return assorbimenti, s1, s2


def _pct(x, n):
    return f"{100.0*x/n:.1f}%" if n else "n/d"


def _wilson(k, n):
    """Intervallo di confidenza 95% (Wilson) per una proporzione."""
    if n == 0:
        return (0, 0)
    z = 1.96
    p = k / n
    d = 1 + z*z/n
    c = p + z*z/(2*n)
    m = z * ((p*(1-p)/n + z*z/(4*n*n)) ** 0.5)
    return ((c - m)/d, (c + m)/d)


def report(n_giorni, ass, s1, s2):
    print("\n" + "=" * 68)
    print("  STUDI ASSORBIMENTI - INTERO ANNO (footprint, sessione NY)")
    print("=" * 68)
    print(f"Giorni con bias operativi   : {n_giorni}")
    print(f"Soglia bolla (lato assorbito): >= {BIG_SIZE} contratti")
    print(f"Assorbimenti (bolle) totali : {0 if ass.empty else len(ass)}")
    if not ass.empty:
        nb = ass.drop_duplicates(['giorno', 'bar']).shape[0]
        print(f"   - barre con assorbimento : {nb}")
        print(f"   - bias long / short      : {(ass['bias']=='long').sum()} / {(ass['bias']=='short').sum()}")

    print("\n[STUDIO 2] Candela successiva a favore della bias (opposta al big trade)")
    if s2.empty:
        print("  Nessun evento.")
    else:
        n = len(s2); k = int(s2["next_in_bias"].sum())
        lo, hi = _wilson(k, n)
        print(f"  Eventi                    : {n}")
        print(f"  A favore bias             : {k}/{n} -> {_pct(k,n)}  (IC95%: {lo*100:.1f}-{hi*100:.1f}%)")
        for b in ("long", "short"):
            sub = s2[s2["bias"] == b]
            if len(sub):
                kk = int(sub["next_in_bias"].sum())
                print(f"     - {b:<5}                : {kk}/{len(sub)} -> {_pct(kk,len(sub))}")

    print("\n[STUDIO 1] Ri-assorbimento su livello precedente + proseguimento (target 2R)")
    if s1.empty:
        print("  Nessun evento.")
    else:
        n = len(s1)
        wins = int((s1["esito"] == "target").sum())
        loss = int((s1["esito"] == "stop").sum())
        nores = int((s1["esito"] == "no_result").sum())
        exp = s1["pnl_R"].mean()
        pfn = s1.loc[s1["pnl_R"] > 0, "pnl_R"].sum()
        pfd = abs(s1.loc[s1["pnl_R"] < 0, "pnl_R"].sum())
        pf = pfn/pfd if pfd else float("inf")
        lo, hi = _wilson(wins, wins+loss)
        print(f"  Eventi ri-assorbimento    : {n}")
        print(f"  Target / Stop / No-res    : {wins} / {loss} / {nores}")
        print(f"  Win rate (sui decisi)     : {_pct(wins, wins+loss)}  (IC95%: {lo*100:.1f}-{hi*100:.1f}%)")
        print(f"  Break-even a 2R            : 33.3%")
        print(f"  Expectancy                : {exp:+.3f} R/trade")
        print(f"  Profit factor             : {pf:.2f}")
        print(f"  PnL totale                : {s1['pnl_R'].sum():+.1f} R "
              f"({s1['pnl_punti'].sum()*USD_PER_POINT:+.0f} USD)")
    print("=" * 68)
    print("Salvati: assorbimenti_anno.csv, studio1_anno.csv, studio2_anno.csv\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-size", type=int, default=BIG_SIZE)
    args = ap.parse_args()
    run(args.min_size)
