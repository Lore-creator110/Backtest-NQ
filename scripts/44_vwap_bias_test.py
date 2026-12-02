# -*- coding: utf-8 -*-
"""
Script 44 - VWAP di sessione (15:30) come arbitro di bias + entry sul test del VWAP
==================================================================================
VWAP ricalcolato da zero da M1 su tutta la giornata (m1_full_day.parquet, script 45).
Ancoraggio selezionabile da riga di comando:
  sessione  -> 15:30 IT (09:30 NY)
  giornata  -> 00:00 IT (giorno solare Roma = apertura Globex 18:00 NY)
  standard  -> 23:00 IT del giorno prima (17:00 NY: reset giornaliero OANDA/TradingView CFD)
  utc       -> 02:00 IT (00:00 UTC: reset giornaliero capital.com)
  ivb       -> momento del breakout IVB (bias_time), solo giorni con bias
Bias e trigger valutati SOLO nella finestra 15:30-22:00 IT.

A) BIAS VWAP (M5): long se il prezzo scambia sopra, short sotto. Flip SOLO quando
   una M5 chiude il corpo interamente dall'altra parte (accettazione).
   Misura: hit-rate direzionale a +30min e a fine sessione; flip/giorno.

B) ENTRY sul TEST del VWAP (M5, con-bias):
   bias short + la candela risale a toccare il VWAP e:
     - REJECTION : wick superiore >= 60% del range, chiude sotto il VWAP
     - ENGULFING : ribassista che ingloba il corpo della precedente, chiude sotto
   -> SHORT a chiusura, stop sopra il massimo, target 2R / 3R. Simmetrico long.

C) CONFLUENZA VP: filtro "POC in sviluppo si muove nel verso della bias"
   (POC ora vs POC 30 min fa). Confronto con/senza.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0
S_START, S_END = "15:30", "22:00"
TOL = 2.0            # tolleranza tocco VWAP (punti)
WICK_MIN = 0.60      # >=60% della candela "assorbita" (wick di rifiuto)
LOOK = 6             # M5 avanti per hit-rate (30 min) e per POC 30 min fa


def carica(anchor):
    m1 = pd.read_parquet(D / "m1_full_day.parquet").sort_values("bar")
    m1["tp"] = (m1["high"] + m1["low"] + m1["close"]) / 3
    m1["pvt"] = m1["tp"] * m1["volume"]
    if anchor == "ivb":
        # VWAP ancorato al momento del breakout IVB (bias_time); solo giorni con bias
        b = pd.read_csv(D / "bias_giornaliera.csv").dropna(subset=["bias"])
        bt = pd.to_datetime(b["bias_time"], utc=True).dt.tz_convert("Europe/Rome")
        start = dict(zip(pd.to_datetime(b["data"]).dt.date, bt))
        m1["gdate"] = m1["bar"].dt.date
        m1["st"] = m1["gdate"].map(start)
        m1 = m1[m1["st"].notna()]
        m1 = m1[m1["bar"] >= pd.to_datetime(m1["st"], utc=True).dt.tz_convert("Europe/Rome")].copy()
        m1["gv"] = m1["gdate"]
    else:
        off = {"sessione": "15:30", "giornata": "00:00", "standard": "23:00", "utc": "02:00"}[anchor]
        hh, mm = map(int, off.split(":"))
        shift = pd.Timedelta(hours=hh, minutes=mm)
        # "giorno vwap": ogni barra appartiene al periodo iniziato all'ultimo ancoraggio
        loc = m1["bar"].dt.tz_localize(None)
        m1["gv"] = (loc - shift).dt.date
    m1["cum_pv"] = m1.groupby("gv")["pvt"].cumsum()
    m1["cum_v"] = m1.groupby("gv")["volume"].cumsum()
    m1["svwap"] = m1["cum_pv"] / m1["cum_v"]
    m1["giorno"] = m1["bar"].dt.date; m1["t"] = m1["bar"].dt.time
    m1 = m1[(m1["t"] >= pd.Timestamp(S_START).time()) & (m1["t"] <= pd.Timestamp(S_END).time())]
    # M5
    rows = []
    for g, d in m1.groupby("giorno"):
        r = (d.set_index("bar").resample("5min", label="left", closed="left")
             .agg(open=("open","first"), high=("high","max"), low=("low","min"),
                  close=("close","last"), vwap=("svwap","last")).dropna().reset_index())
        r["giorno"] = g; rows.append(r)
    m5 = pd.concat(rows, ignore_index=True)
    m5["bmin"] = m5[["open","close"]].min(axis=1); m5["bmax"] = m5[["open","close"]].max(axis=1)
    # footprint aggregato per M5 (per il POC in sviluppo)
    fp = pd.read_parquet(FP)
    fp["t"] = fp["bar_m1"].dt.time
    fp = fp[(fp["t"] >= pd.Timestamp(S_START).time()) & (fp["t"] <= pd.Timestamp(S_END).time())]
    fp["m5"] = fp["bar_m1"].dt.floor("5min")
    agg = fp.groupby(["m5","price_level"])["volume"].sum().reset_index()
    cells = {b: (d["price_level"].values, d["volume"].values) for b, d in agg.groupby("m5")}
    return m5, cells


def sim(h, l, c, pos, dirz, R_mult):
    close = c[pos]
    if dirz == "long":
        entry = close + TICK; risk = entry - l[pos]
        if risk <= 0: return None
        stop = l[pos] - 2*TICK; target = entry + R_mult*risk - TICK
    else:
        entry = close - TICK; risk = h[pos] - entry
        if risk <= 0: return None
        stop = h[pos] + 2*TICK; target = entry - R_mult*risk + TICK
    fh, fl = h[pos+1:], l[pos+1:]
    if len(fh) == 0: return None
    if dirz == "long":
        s = np.where(fl <= stop)[0]; t = np.where(fh >= target)[0]
    else:
        s = np.where(fh >= stop)[0]; t = np.where(fl <= target)[0]
    si = s[0] if len(s) else 10**9; ti = t[0] if len(t) else 10**9
    esito = "no_result" if (si==10**9 and ti==10**9) else ("stop" if si<=ti else "target")
    ex = c[-1] if esito=="no_result" else (stop if esito=="stop" else target)
    return {"esito": esito, "pnl": (ex-entry) if dirz=="long" else (entry-ex)}


def run():
    import sys
    anchor = sys.argv[1] if len(sys.argv) > 1 else "sessione"
    print(f"### ANCORAGGIO VWAP: {anchor}")
    m5, cells = carica(anchor)
    hits30 = []; hitsend = []; flips = []
    ev = []
    for g, d in m5.groupby("giorno"):
        d = d.sort_values("bar").reset_index(drop=True)
        o = d["open"].values; h = d["high"].values; l = d["low"].values; c = d["close"].values
        vw = d["vwap"].values; bmin = d["bmin"].values; bmax = d["bmax"].values; bars = d["bar"].tolist()
        n = len(d)
        # bias dopo la chiusura di ogni M5 (accettazione col corpo)
        bias_after = [None]*n; b = None; nflip = 0
        for i in range(n):
            nb = b
            if bmin[i] > vw[i]: nb = "long"
            elif bmax[i] < vw[i]: nb = "short"
            if b is not None and nb != b: nflip += 1
            b = nb; bias_after[i] = b
        flips.append(nflip)
        # POC in sviluppo per M5
        running = {}; poc_hist = []
        for i in range(n):
            cell = cells.get(pd.Timestamp(bars[i]))
            if cell is not None:
                for p, v in zip(*cell): running[p] = running.get(p, 0) + v
            poc_hist.append(max(running, key=running.get) if running else np.nan)
        # A) hit-rate + B) trigger
        for i in range(1, n):
            bias = bias_after[i-1]
            if bias is None: continue
            sgn = 1 if bias == "long" else -1
            if i + LOOK < n: hits30.append(np.sign(c[i+LOOK] - c[i]) == sgn)
            hitsend.append(np.sign(c[-1] - c[i]) == sgn)
            rng = h[i] - l[i]
            if rng <= 0: continue
            # tocco del VWAP contro la bias
            if bias == "short" and h[i] >= vw[i] - TOL and c[i] < vw[i]:
                rej = (h[i] - bmax[i]) / rng >= WICK_MIN
                eng = (c[i-1] > o[i-1]) and (c[i] < o[i]) and (o[i] >= c[i-1]) and (c[i] <= o[i-1])
                trig = "rejection" if rej else ("engulfing" if eng else None)
            elif bias == "long" and l[i] <= vw[i] + TOL and c[i] > vw[i]:
                rej = (bmin[i] - l[i]) / rng >= WICK_MIN
                eng = (c[i-1] < o[i-1]) and (c[i] > o[i]) and (o[i] <= c[i-1]) and (c[i] >= o[i-1])
                trig = "rejection" if rej else ("engulfing" if eng else None)
            else:
                trig = None
            if trig is None: continue
            # filtro POC: valore che si muove nel verso della bias (POC ora vs 30 min fa)
            poc_ok = None
            if i-1 >= LOOK and not np.isnan(poc_hist[i-1]) and not np.isnan(poc_hist[i-1-LOOK]):
                dp = poc_hist[i-1] - poc_hist[i-1-LOOK]
                poc_ok = (dp >= 0) if bias == "long" else (dp <= 0)
            r2 = sim(h, l, c, i, bias, 2.0); r3 = sim(h, l, c, i, bias, 3.0)
            if r2 and r3:
                ev.append({"giorno": g, "bias": bias, "trigger": trig, "poc_ok": poc_ok,
                           "e2": r2["esito"], "p2": r2["pnl"], "e3": r3["esito"], "p3": r3["pnl"]})
    ev = pd.DataFrame(ev)
    print("="*70)
    print("  A) BIAS VWAP di sessione (flip su accettazione M5)")
    print("="*70)
    print(f"  flip medi/giorno         : {np.mean(flips):.2f}")
    print(f"  hit-rate direzione +30min: {np.mean(hits30)*100:.1f}%   (n={len(hits30)})")
    print(f"  hit-rate a fine sessione : {np.mean(hitsend)*100:.1f}%   (n={len(hitsend)})")
    print("\n" + "="*70)
    print("  B) ENTRY sul TEST del VWAP (con-bias, M5)  gross-5USD")
    print("="*70)
    def stat(s, lab, e, p, R):
        n = len(s)
        if n == 0: print(f"  {lab:34} n=0"); return
        w = (s[e]=="target").sum(); L = (s[e]=="stop").sum()
        g = s.loc[s[p]>0,p].sum(); l = abs(s.loc[s[p]<0,p].sum()); pf = g/l if l else 99
        print(f"  {lab:34} n={n:4d} win={100*w/n:5.1f}% PF={pf:5.2f} net={s[p].mean()*USD-5:+6.0f}USD")
    for R, e, p in [(2,"e2","p2"), (3,"e3","p3")]:
        print(f"\n  --- target {R}R ---")
        stat(ev, "tutti", e, p, R)
        for tr in ["rejection", "engulfing"]:
            stat(ev[ev["trigger"]==tr], f"  {tr}", e, p, R)
        for b in ["long", "short"]:
            stat(ev[ev["bias"]==b], f"  {b}", e, p, R)
        print("  -- C) confluenza VP: POC che si muove nel verso della bias --")
        stat(ev[ev["poc_ok"]==True], "  con filtro POC", e, p, R)
        stat(ev[ev["poc_ok"]==False], "  POC contrario (scartati)", e, p, R)
    ev.to_csv(D / f"vwap_test_entry_{anchor}.csv", index=False)


if __name__ == "__main__":
    run()
