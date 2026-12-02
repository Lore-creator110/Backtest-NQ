# -*- coding: utf-8 -*-
"""
Script 30 - MARKET STRUCTURE (M5) BOS + RETEST con big trade
============================================================
Struttura su M5 con swing HH/LL basati sulle WICK (high/low delle candele).
  - swing high (pivot) = high[i] > high dei k bar a sx e dx
  - swing low  (pivot) = low[i]  < low  dei k bar a sx e dx
BOS (break of structure):
  - LONG  : un massimo rompe l'ultimo swing high confermato -> zona = quel livello
  - SHORT : un minimo rompe l'ultimo swing low confermato   -> zona = quel livello
RETEST: dopo il BOS si aspetta il ritorno del prezzo sulla zona (livello rotto)
e si cerca il trigger sul footprint M1, con-trend:
  INIZIATIVA   = big trade nel CORPO
  ASSORBIMENTO = big trade sulla WICK OPPOSTA all'entry
     long -> big SELL su wick inferiore ; short -> big BUY su wick superiore
Entry a chiusura candela M1 del retest, stop oltre l'estremo, 2R, a fine sessione.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0; S = 50
SESS_START, SESS_END = "15:30", "22:00"
K_PIVOT = 2            # finestra pivot M5 (candele per lato)
TOL = 2.0              # tolleranza tocco della zona (punti)
RETEST_MIN = 90        # minuti massimi per il retest dopo il BOS
TARGET_R = 2.0


def carica():
    fp = pd.read_parquet(FP)
    fp["giorno"] = fp["bar_m1"].dt.date
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    m1["t"] = m1["bar"].dt.time
    m1 = m1[(m1["t"] >= pd.Timestamp(SESS_START).time()) & (m1["t"] <= pd.Timestamp(SESS_END).time())]
    m1["body_min"] = m1[["open", "close"]].min(axis=1)
    m1["body_max"] = m1[["open", "close"]].max(axis=1)
    return fp, m1


def swing_bos(m5):
    """Ritorna lista di eventi BOS: (bos_time, level, dir)."""
    h = m5["high"].values; l = m5["low"].values; ts = m5["bar"].values
    n = len(m5); k = K_PIVOT
    sh = np.zeros(n, bool); sl = np.zeros(n, bool)
    for i in range(k, n-k):
        if h[i] == h[i-k:i+k+1].max() and h[i] > h[i-k:i].max() and h[i] > h[i+1:i+k+1].max():
            sh[i] = True
        if l[i] == l[i-k:i+k+1].min() and l[i] < l[i-k:i].min() and l[i] < l[i+1:i+k+1].min():
            sl[i] = True
    events = []
    last_sh = None; last_sl = None
    broken_sh = broken_sl = None
    for t in range(n):
        p = t - k
        if p >= 0:
            if sh[p]: last_sh = (p, h[p])
            if sl[p]: last_sl = (p, l[p])
        if last_sh is not None and h[t] > last_sh[1] and broken_sh != last_sh[0] and t > last_sh[0]:
            events.append((ts[t], last_sh[1], "long")); broken_sh = last_sh[0]
        if last_sl is not None and l[t] < last_sl[1] and broken_sl != last_sl[0] and t > last_sl[0]:
            events.append((ts[t], last_sl[1], "short")); broken_sl = last_sl[0]
    return events


def _sim(gd, pos, dirz, target):
    """target = estremo dell'impulso (nuovo HH per long / LL per short)."""
    h, l, c = gd["high"], gd["low"], gd["close"]
    close = c[pos]
    if dirz == "long":
        entry = close + TICK; risk = entry - l[pos]
        if risk <= 0 or target <= entry: return None
        stop = l[pos] - 2*TICK
    else:
        entry = close - TICK; risk = h[pos] - entry
        if risk <= 0 or target >= entry: return None
        stop = h[pos] + 2*TICK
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
    rr = (target-entry)/risk if dirz=="long" else (entry-target)/risk
    return {"esito": esito, "pnl": pnl, "R": pnl/risk, "rr": rr}


def run():
    fp, m1 = carica()
    cells_by_bar = {bar: (d["price_level"].values, d["volume_buy"].values, d["volume_sell"].values)
                    for bar, d in fp.groupby("bar_m1")}
    m1_by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}

    eventi = []
    n_bos = 0
    for g, d in m1_by_day.items():
        m5 = (d.set_index("bar").resample("5min", label="left", closed="left")
              .agg(open=("open", "first"), high=("high", "max"),
                   low=("low", "min"), close=("close", "last")).dropna().reset_index())
        if len(m5) < 2*K_PIVOT + 2:
            continue
        bos = swing_bos(m5)
        n_bos += len(bos)
        bars = d["bar"].values
        for (bt, level, dirz) in bos:
            t0 = bt + np.timedelta64(5, "m")
            t1 = bt + np.timedelta64(RETEST_MIN, "m")
            win = d[(d["bar"].values >= t0) & (d["bar"].values <= t1)]
            for _, cand in win.iterrows():
                if dirz == "long":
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
                # target = estremo dell'impulso (nuovo HH/LL) tra la rottura e il retest
                bnp = d["bar"].values
                imp_mask = (bnp >= bt) & (bnp <= cand["bar"].to_datetime64())
                target = d["high"].values[imp_mask].max() if dirz == "long" else d["low"].values[imp_mask].min()
                fired = False
                if dirz == "long":
                    if (vb[in_body] >= S).any():
                        eventi.append((g, cand["bar"], "iniziativa", "long", int(vb[in_body].max(initial=0)), target)); fired = True
                    m = (vs >= S) & (pl < bmin - TICK/2)
                    if m.any():
                        eventi.append((g, cand["bar"], "assorbimento", "long", int(vs[m].max()), target)); fired = True
                else:
                    if (vs[in_body] >= S).any():
                        eventi.append((g, cand["bar"], "iniziativa", "short", int(vs[in_body].max(initial=0)), target)); fired = True
                    m = (vb >= S) & (pl > bmax + TICK/2)
                    if m.any():
                        eventi.append((g, cand["bar"], "assorbimento", "short", int(vb[m].max()), target)); fired = True
                if fired:
                    break   # primo retest valido per questo BOS

    ev = pd.DataFrame(eventi, columns=["giorno", "bar", "famiglia", "direzione", "vol", "target"])
    print(f"BOS totali: {n_bos} | trigger trovati: {len(ev)}")
    if ev.empty:
        return
    ev = ev.sort_values("vol", ascending=False).drop_duplicates(["bar", "famiglia", "direzione"])

    res = []
    for g, evg in ev.groupby("giorno"):
        d = m1_by_day[g]
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values,
              "pos": {b: i for i, b in enumerate(d["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] in gd["pos"]:
                r = _sim(gd, gd["pos"][e["bar"]], e["direzione"], e["target"])
                if r: res.append({**e.to_dict(), **r})
    res = pd.DataFrame(res)
    report(res)
    if not res.empty:
        res.to_csv(D / "bos_retest_targetHH.csv", index=False)


def stat(s, lab):
    n = len(s)
    if n == 0:
        print(f"  {lab:26} n=0"); return
    win = 100*(s["esito"] == "target").mean()
    g = s.loc[s["pnl"] > 0, "pnl"].sum(); l = abs(s.loc[s["pnl"] < 0, "pnl"].sum())
    pf = g/l if l else float("inf")
    net = s["pnl"].mean()*USD - 5.0
    expR = s["R"].mean(); rr = s["rr"].mean()
    print(f"  {lab:26} n={n:4d}  win={win:5.1f}%  R:R~{rr:4.1f}  expR={expR:+5.2f}  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*80)
    print("  BOS (M5) + RETEST  -  TARGET = nuovo HH/LL dell'impulso  (gross-5USD)")
    print("="*80)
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
    print("\n### COMBINATO")
    stat(res, "tutti")


if __name__ == "__main__":
    run()
