# -*- coding: utf-8 -*-
"""
Script 29 - RETEST del bordo IVB dopo ACCETTAZIONE, con-trend
=============================================================
Accettazione = bias IVB (M5 che chiude il corpo oltre il box 09:30-10:00).
  bias long  = accettato sopra IVB high  -> bordo = IVB high
  bias short = accettato sotto IVB low   -> bordo = IVB low

Dopo l'accettazione si aspetta il RITORNO sul bordo rotto e si cerca un big
trade che confermi la CONTINUAZIONE (direzione = bias):
  INIZIATIVA   = big trade nel CORPO della candela (nel verso della bias)
  ASSORBIMENTO = big trade sulla WICK OPPOSTA all'entry
       long  -> big SELL su wick inferiore (venditori assorbiti sul ritracciamento)
       short -> big BUY  su wick superiore

Entry a chiusura candela del retest, stop oltre l'estremo, target 2R,
walk-forward a fine sessione.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
BIAS = D / "bias_giornaliera.csv"
TICK = 0.25; USD = 20.0; S = 50
SESS_END = "22:00"
TOL = 2.0          # tolleranza tocco del bordo IVB (punti)
TARGET_R = 2.0
SOLO_PRIMO_RETEST = False   # True = solo il primo retest della giornata


def carica():
    fp = pd.read_parquet(FP)
    fp["giorno"] = fp["bar_m1"].dt.date
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    m1["body_min"] = m1[["open", "close"]].min(axis=1)
    m1["body_max"] = m1[["open", "close"]].max(axis=1)
    b = pd.read_csv(BIAS)
    b["giorno"] = pd.to_datetime(b["data"]).dt.date
    b["bias_time"] = pd.to_datetime(b["bias_time"], utc=True, errors="coerce").dt.tz_convert("Europe/Rome")
    b = b.dropna(subset=["bias"])
    return fp, m1, b


def _sim(gd, pos, dirz):
    h, l, c = gd["high"], gd["low"], gd["close"]
    close = c[pos]
    if dirz == "long":
        entry = close + TICK; R = entry - l[pos]
        if R <= 0: return None
        stop = l[pos] - 2*TICK; target = entry + TARGET_R*R - TICK
    else:
        entry = close - TICK; R = h[pos] - entry
        if R <= 0: return None
        stop = h[pos] + 2*TICK; target = entry - TARGET_R*R + TICK
    fh, fl = h[pos+1:], l[pos+1:]
    if len(fh) == 0: return None
    if dirz == "long":
        s = np.where(fl <= stop)[0]; t = np.where(fh >= target)[0]
    else:
        s = np.where(fh >= stop)[0]; t = np.where(fl <= target)[0]
    si = s[0] if len(s) else 10**9; ti = t[0] if len(t) else 10**9
    esito = "no_result" if (si==10**9 and ti==10**9) else ("stop" if si<=ti else "target")
    ex = c[-1] if esito=="no_result" else (stop if esito=="stop" else target)
    pnl = (ex-entry) if dirz=="long" else (entry-ex)
    return {"esito": esito, "pnl": pnl}


def run():
    fp, m1, bias = carica()
    cells_by_bar = {bar: (d["price_level"].values, d["volume_buy"].values, d["volume_sell"].values)
                    for bar, d in fp.groupby("bar_m1")}
    m1_by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}

    eventi = []
    for _, br in bias.iterrows():
        g, b, bt = br["giorno"], br["bias"], br["bias_time"]
        if b not in ("long", "short") or pd.isna(bt):
            continue
        d = m1_by_day.get(g)
        if d is None:
            continue
        level = br["ivb_high"] if b == "long" else br["ivb_low"]
        fine = pd.Timestamp(f"{g} {SESS_END}", tz="Europe/Rome")
        op = d[(d["bar"] >= bt) & (d["bar"] <= fine)]
        primo = True
        for _, cand in op.iterrows():
            # retest del bordo?
            if b == "long":
                touch = abs(cand["low"] - level) <= TOL
            else:
                touch = abs(cand["high"] - level) <= TOL
            if not touch:
                continue
            cell = cells_by_bar.get(cand["bar"])
            if cell is None:
                continue
            pl, vb, vs = cell
            bmin, bmax = cand["body_min"], cand["body_max"]
            in_body = (pl >= bmin) & (pl <= bmax)
            got = False
            if b == "long":
                # iniziativa: big BUY nel corpo
                if (vb[in_body] >= S).any():
                    eventi.append((g, cand["bar"], "iniziativa", "long", int(vb[in_body].max(initial=0)))); got = True
                # assorbimento: big SELL su wick inferiore (opposta al long)
                m = (vs >= S) & (pl < bmin - TICK/2)
                if m.any():
                    eventi.append((g, cand["bar"], "assorbimento", "long", int(vs[m].max()))); got = True
            else:
                if (vs[in_body] >= S).any():
                    eventi.append((g, cand["bar"], "iniziativa", "short", int(vs[in_body].max(initial=0)))); got = True
                m = (vb >= S) & (pl > bmax + TICK/2)
                if m.any():
                    eventi.append((g, cand["bar"], "assorbimento", "short", int(vb[m].max()))); got = True
            if got and SOLO_PRIMO_RETEST and primo:
                break

    ev = pd.DataFrame(eventi, columns=["giorno", "bar", "famiglia", "direzione", "vol"])
    if ev.empty:
        print("Nessun evento."); return
    ev = ev.sort_values("vol", ascending=False).drop_duplicates(["bar", "famiglia", "direzione"])

    res = []
    for g, evg in ev.groupby("giorno"):
        d = m1_by_day[g]
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values,
              "pos": {b: i for i, b in enumerate(d["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] in gd["pos"]:
                r = _sim(gd, gd["pos"][e["bar"]], e["direzione"])
                if r: res.append({**e.to_dict(), **r})
    res = pd.DataFrame(res)
    report(res)
    if not res.empty:
        res.to_csv(D / "retest_ivb.csv", index=False)


def stat(s, lab):
    n = len(s)
    if n == 0:
        print(f"  {lab:26} n=0"); return
    win = 100*(s["esito"] == "target").mean()
    g = s.loc[s["pnl"] > 0, "pnl"].sum(); l = abs(s.loc[s["pnl"] < 0, "pnl"].sum())
    pf = g/l if l else float("inf")
    net = s["pnl"].mean()*USD - 5.0
    print(f"  {lab:26} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*68)
    print("  RETEST del bordo IVB dopo accettazione (con-trend, 2R, gross-5USD)")
    print("="*68)
    if res.empty:
        print("Nessun trade."); return
    for fam in ["iniziativa", "assorbimento"]:
        sub = res[res["famiglia"] == fam]
        print(f"\n### {fam.upper()}")
        stat(sub, "tutti")
        for dd in ["long", "short"]:
            stat(sub[sub["direzione"] == dd], f"  {dd}")
        for lab, lo, hi in [("50-99", 50, 100), ("100-199", 100, 200), ("200+", 200, 10**9)]:
            stat(sub[(sub["vol"] >= lo) & (sub["vol"] < hi)], f"  size {lab}")
    print("\n### COMBINATO (iniziativa + assorbimento)")
    stat(res, "tutti")


if __name__ == "__main__":
    run()
