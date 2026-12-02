"""
Script 18 - Studi ASSORBIMENTI, definizione SINGOLO-TRADE (intero anno)
=======================================================================
Come lo script 16, ma un "big trade >= 50" e' un SINGOLO scambio eseguito di
>= 50 contratti (dal file big_trades_anno.parquet prodotto dallo script 17),
non il volume aggregato sul livello.

ASSORBIMENTO = singolo big trade sulla wick coerente con la bias e col lato giusto:
   bias LONG  -> trade SELL (side A) sulla WICK INFERIORE
   bias SHORT -> trade BUY  (side B) sulla WICK SUPERIORE

Studi 1 e 2 identici allo script 16.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_BIG = CARTELLA_DATI / "big_trades_anno.parquet"
FILE_M1 = CARTELLA_DATI / "m1_con_vwap.parquet"
FILE_BIAS = CARTELLA_DATI / "bias_giornaliera.csv"

TICK_SIZE = 0.25
USD_PER_POINT = 20.0
BIG_SIZE = 50
ORA_FINE_SESSIONE = "22:00"
LEVEL_TOL_TICKS = 4
TARGET_R = 2.0
SLIP_ENTRY_TICKS = 1
SLIP_STOP_TICKS = 2
SLIP_TARGET_TICKS = 1


def carica():
    bt = pd.read_parquet(FILE_BIG)
    bt["ts_event"] = pd.to_datetime(bt["ts_event"], utc=True).dt.tz_convert("Europe/Rome")
    bt["bar"] = bt["ts_event"].dt.floor("1min")
    bt["giorno"] = bt["ts_event"].dt.date

    m1 = pd.read_parquet(FILE_M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["body_min"] = m1[["open", "close"]].min(axis=1)
    m1["body_max"] = m1[["open", "close"]].max(axis=1)
    m1["bullish"] = m1["close"] > m1["open"]
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date

    b = pd.read_csv(FILE_BIAS)
    b["giorno"] = pd.to_datetime(b["data"]).dt.date
    b["bias_time"] = pd.to_datetime(b["bias_time"], utc=True, errors="coerce").dt.tz_convert("Europe/Rome")
    b = b[["giorno", "bias", "bias_time"]].dropna(subset=["bias"])
    return bt, m1, b


def _misura_trade(candele, event_bar, bias):
    idx = candele.index
    if event_bar not in idx:
        return None
    pos = idx.get_loc(event_bar)
    c = candele.iloc[pos]
    slip_e = SLIP_ENTRY_TICKS * TICK_SIZE
    if bias == "long":
        entry = c["close"] + slip_e; R = entry - c["low"]
        if R <= 0: return None
        stop = c["low"] - SLIP_STOP_TICKS * TICK_SIZE
        target = entry + TARGET_R * R - SLIP_TARGET_TICKS * TICK_SIZE
    else:
        entry = c["close"] - slip_e; R = c["high"] - entry
        if R <= 0: return None
        stop = c["high"] + SLIP_STOP_TICKS * TICK_SIZE
        target = entry - TARGET_R * R + SLIP_TARGET_TICKS * TICK_SIZE
    fwd = candele.iloc[pos + 1:]
    esito, exit_price = "no_result", None
    for _, bb in fwd.iterrows():
        if bias == "long":
            if bb["low"] <= stop: esito, exit_price = "stop", stop; break
            if bb["high"] >= target: esito, exit_price = "target", target; break
        else:
            if bb["high"] >= stop: esito, exit_price = "stop", stop; break
            if bb["low"] <= target: esito, exit_price = "target", target; break
    if esito == "no_result":
        if len(fwd) == 0: return None
        exit_price = fwd.iloc[-1]["close"]
    pnl = (exit_price - entry) if bias == "long" else (entry - exit_price)
    return {"esito": esito, "pnl_R": pnl / R, "pnl_punti": pnl}


def run(big_size):
    global BIG_SIZE
    BIG_SIZE = big_size
    bt, m1, bias_df = carica()
    bt = bt[bt["size"] >= BIG_SIZE]
    print(f"Big trade singoli >= {BIG_SIZE}: {len(bt):,} | M1: {len(m1):,} barre")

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
        m1_op = m1_day[(m1_day["bar"] >= bias_time) & (m1_day["bar"] <= fine)]
        if m1_op.empty:
            continue
        n_giorni += 1

        day_bt = bt[(bt["giorno"] == g) & (bt["bar"] >= bias_time) & (bt["bar"] <= fine)]
        if day_bt.empty:
            continue
        side_ok = "A" if bias == "long" else "B"
        day_bt = day_bt[day_bt["side"] == side_ok]
        if day_bt.empty:
            continue

        bounds = m1_op[["bar", "body_min", "body_max"]]
        merged = day_bt.merge(bounds, on="bar", how="inner")
        if merged.empty:
            continue
        if bias == "long":
            merged = merged[merged["price"] < merged["body_min"]]
        else:
            merged = merged[merged["price"] > merged["body_max"]]
        if merged.empty:
            continue

        bolle = merged.rename(columns={"price": "level", "size": "vol_assorbito"})[
            ["bar", "level", "vol_assorbito"]].copy()
        bolle["giorno"] = g; bolle["bias"] = bias
        tutti_ass.append(bolle)

        candele = m1_day.set_index("bar")[["open", "high", "low", "close", "bullish"]].sort_index()
        per_bar = (bolle.groupby("bar")
                   .agg(level=("level", "min" if bias == "long" else "max"),
                        vol=("vol_assorbito", "sum"))
                   .reset_index().sort_values("bar"))
        idx = candele.index
        # Studio 2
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
        # Studio 1
        tol = LEVEL_TOL_TICKS * TICK_SIZE
        prior = []
        for _, ev in per_bar.iterrows():
            bar_levels = bolle[bolle["bar"] == ev["bar"]]["level"].tolist()
            match = None
            for lv in bar_levels:
                match = next((pl for pl in prior if abs(lv - pl) <= tol), None)
                if match is not None:
                    break
            if match is not None:
                res = _misura_trade(candele, ev["bar"], bias)
                if res is not None:
                    s1_rows.append({"giorno": g, "bar": ev["bar"], "bias": bias,
                                    "level": ev["level"], "prior_level": match,
                                    "vol": ev["vol"], **res})
            prior.extend(bar_levels)

    ass = pd.concat(tutti_ass, ignore_index=True) if tutti_ass else pd.DataFrame()
    s1 = pd.DataFrame(s1_rows); s2 = pd.DataFrame(s2_rows)
    report(n_giorni, ass, s1, s2)
    if not ass.empty: ass.to_csv(CARTELLA_DATI / "assorbimenti_single_anno.csv", index=False)
    if not s1.empty: s1.to_csv(CARTELLA_DATI / "studio1_single_anno.csv", index=False)
    if not s2.empty: s2.to_csv(CARTELLA_DATI / "studio2_single_anno.csv", index=False)


def _pct(x, n): return f"{100.0*x/n:.1f}%" if n else "n/d"


def _wilson(k, n):
    if n == 0: return (0, 0)
    z = 1.96; p = k/n; d = 1+z*z/n; c = p+z*z/(2*n)
    m = z*((p*(1-p)/n + z*z/(4*n*n))**0.5)
    return ((c-m)/d, (c+m)/d)


def report(n_giorni, ass, s1, s2):
    print("\n" + "=" * 68)
    print("  STUDI ASSORBIMENTI - SINGOLO-TRADE, INTERO ANNO")
    print("=" * 68)
    print(f"Giorni con bias operativi   : {n_giorni}")
    print(f"Soglia singolo trade         : >= {BIG_SIZE} contratti")
    print(f"Assorbimenti (bolle) totali : {0 if ass.empty else len(ass)}")
    if not ass.empty:
        nb = ass.drop_duplicates(['giorno', 'bar']).shape[0]
        print(f"   - barre con assorbimento : {nb}")
        print(f"   - long / short           : {(ass['bias']=='long').sum()} / {(ass['bias']=='short').sum()}")

    print("\n[STUDIO 2] Candela successiva a favore della bias")
    if s2.empty:
        print("  Nessun evento.")
    else:
        n = len(s2); k = int(s2["next_in_bias"].sum()); lo, hi = _wilson(k, n)
        print(f"  Eventi                    : {n}")
        print(f"  A favore bias             : {k}/{n} -> {_pct(k,n)}  (IC95%: {lo*100:.1f}-{hi*100:.1f}%)")
        for b in ("long", "short"):
            sub = s2[s2["bias"] == b]
            if len(sub):
                print(f"     - {b:<5}                : {_pct(int(sub['next_in_bias'].sum()), len(sub))}")

    print("\n[STUDIO 1] Ri-assorbimento + proseguimento (target 2R, break-even 33.3%)")
    if s1.empty:
        print("  Nessun evento.")
    else:
        n = len(s1); wins = int((s1['esito']=='target').sum()); loss = int((s1['esito']=='stop').sum())
        nores = int((s1['esito']=='no_result').sum()); exp = s1['pnl_R'].mean()
        pfn = s1.loc[s1['pnl_R']>0,'pnl_R'].sum(); pfd = abs(s1.loc[s1['pnl_R']<0,'pnl_R'].sum())
        pf = pfn/pfd if pfd else float('inf'); lo, hi = _wilson(wins, wins+loss)
        print(f"  Eventi ri-assorbimento    : {n}")
        print(f"  Target / Stop / No-res    : {wins} / {loss} / {nores}")
        print(f"  Win rate (sui decisi)     : {_pct(wins, wins+loss)}  (IC95%: {lo*100:.1f}-{hi*100:.1f}%)")
        print(f"  Expectancy                : {exp:+.3f} R/trade")
        print(f"  Profit factor             : {pf:.2f}")
        print(f"  PnL totale                : {s1['pnl_R'].sum():+.1f} R ({s1['pnl_punti'].sum()*USD_PER_POINT:+.0f} USD)")
    print("=" * 68)
    print("Salvati: assorbimenti_single_anno.csv, studio1_single_anno.csv, studio2_single_anno.csv\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-size", type=int, default=BIG_SIZE)
    args = ap.parse_args()
    run(args.min_size)
