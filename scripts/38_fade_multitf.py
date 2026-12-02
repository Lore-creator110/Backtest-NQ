# -*- coding: utf-8 -*-
"""
Script 38 - Fade VAH/VAL (assorbimento) con TRIGGER su M1 / M2 / M3
==================================================================
Stesso setup del fade dinamico (script 22): assorbimento su VAH/VAL, profilo
sviluppato, trade 09:30-14:00 NY, target 2R. Qui il TIMEFRAME della candela
trigger (e quindi wick/corpo e aggregazione del footprint) e' parametrico:
confronto M1, M2, M3.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0; S = 50
PSTART, WARM, TEND = "15:30", "16:00", "20:00"
VA = 0.70; TOL = 2.0; TARGET_R = 2.0


def va_from_arrays(prices, vols):
    if len(prices) == 0: return None
    poc_i = int(np.argmax(vols)); tot = vols.sum(); tgt = tot*VA
    lo = hi = poc_i; acc = vols[poc_i]; n = len(vols)
    while acc < tgt and (lo > 0 or hi < n-1):
        up = vols[hi+1] if hi+1 < n else -1; dn = vols[lo-1] if lo-1 >= 0 else -1
        if up >= dn: hi += 1; acc += vols[hi]
        else: lo -= 1; acc += vols[lo]
    return prices[poc_i], prices[hi], prices[lo]


def sim(gd, pos, dirz):
    h, l, c = gd["high"], gd["low"], gd["close"]; close = c[pos]
    if dirz == "long":
        entry = close + TICK; risk = entry - l[pos]
        if risk <= 0: return None
        stop = l[pos]-2*TICK; target = entry+TARGET_R*risk-TICK
    else:
        entry = close - TICK; risk = h[pos]-entry
        if risk <= 0: return None
        stop = h[pos]+2*TICK; target = entry-TARGET_R*risk+TICK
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


def run(tf):
    fp = pd.read_parquet(FP)
    fp["giorno"] = fp["bar_m1"].dt.date
    fp["tfbar"] = fp["bar_m1"].dt.floor(tf)
    fp["tt"] = fp["tfbar"].dt.time
    fp = fp[(fp["tt"] >= pd.Timestamp(PSTART).time()) & (fp["tt"] < pd.Timestamp(TEND).time())]
    agg = fp.groupby(["tfbar", "price_level"]).agg(
        volume=("volume","sum"), vb=("volume_buy","sum"), vs=("volume_sell","sum")).reset_index()
    cells = {}
    for tb, dd in agg.groupby("tfbar"):
        cells[tb] = (dd["price_level"].values, dd["volume"].values, dd["vb"].values, dd["vs"].values)

    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    tfc = []
    for g, d in m1.groupby("giorno"):
        r = (d.set_index("bar").resample(tf, label="left", closed="left")
             .agg(open=("open","first"), high=("high","max"), low=("low","min"),
                  close=("close","last")).dropna().reset_index())
        r["giorno"] = g; tfc.append(r)
    m1tf = pd.concat(tfc, ignore_index=True)
    m1tf["t"] = m1tf["bar"].dt.time
    m1tf["body_min"] = m1tf[["open","close"]].min(axis=1); m1tf["body_max"] = m1tf[["open","close"]].max(axis=1)
    m1tf = m1tf[(m1tf["t"] >= pd.Timestamp(PSTART).time()) & (m1tf["t"] <= pd.Timestamp("22:00").time())]
    by_day = {g: d.sort_values("bar") for g, d in m1tf.groupby("giorno")}

    t0, t1 = pd.Timestamp(PSTART).time(), pd.Timestamp(TEND).time(); tw = pd.Timestamp(WARM).time()
    eventi = []
    for g, d in by_day.items():
        wbars = d[(d["t"] >= t0) & (d["t"] < t1)]
        if wbars.empty: continue
        running = {}
        for row in wbars.itertuples(index=False):
            cell = cells.get(row.bar)
            if cell is not None and row.t >= tw and running:
                pl, vol, vb, vs = cell
                if (vb.max(initial=0) >= S) or (vs.max(initial=0) >= S):
                    pr = np.fromiter(running.keys(), float); vo = np.fromiter(running.values(), float)
                    o = np.argsort(pr); va = va_from_arrays(pr[o], vo[o])
                    if va is not None:
                        poc, vah, val = va
                        bmin, bmax = row.body_min, row.body_max
                        rng = row.high - row.low
                        twk = (1 - (bmax-bmin)/rng) if rng > 0 else 0
                        if abs(row.high - vah) <= TOL:
                            m = (vb >= S) & (pl > bmax + TICK/2)
                            if m.any(): eventi.append((g, row.bar, "short", int(vb[m].max()), twk))
                        if abs(row.low - val) <= TOL:
                            m = (vs >= S) & (pl < bmin - TICK/2)
                            if m.any(): eventi.append((g, row.bar, "long", int(vs[m].max()), twk))
            if cell is not None:
                pl, vol, vb, vs = cell
                for p, v in zip(pl, vol): running[p] = running.get(p, 0) + v

    ev = pd.DataFrame(eventi, columns=["giorno","bar","direzione","vol","tot_wick"])
    if ev.empty:
        return None
    ev = ev.sort_values("vol", ascending=False).drop_duplicates(["bar","direzione"])
    res = []
    for g, evg in ev.groupby("giorno"):
        d = by_day[g]
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values,
              "pos": {b: i for i, b in enumerate(d["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] in gd["pos"]:
                o = sim(gd, gd["pos"][e["bar"]], e["direzione"])
                if o: res.append({**e.to_dict(), **o})
    return pd.DataFrame(res)


def blocco(res, mask, lab):
    s = res[mask] if mask is not None else res
    n = len(s)
    if n == 0: print(f"    {lab:16} n=0"); return
    win = 100*(s["esito"] == "target").mean()
    g = s.loc[s["pnl"]>0,"pnl"].sum(); l = abs(s.loc[s["pnl"]<0,"pnl"].sum())
    pf = g/l if l else float("inf"); net = s["pnl"].mean()*USD - 5
    print(f"    {lab:16} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


if __name__ == "__main__":
    import sys
    tfs = [sys.argv[1]] if len(sys.argv) > 1 else ["1min", "2min", "3min"]
    for tf in tfs:
        print("\n" + "="*60)
        print(f"  TRIGGER TIMEFRAME = {tf}   (fade VAH/VAL assorbimento, 2R)")
        print("="*60)
        res = run(tf)
        if res is None or res.empty:
            print("  nessun evento"); continue
        blocco(res, None, "tutti")
        blocco(res, res["tot_wick"] >= 0.70, "wick>=70%")
        blocco(res, res["tot_wick"] >= 0.60, "wick>=60%")
        blocco(res, (res["vol"]>=50)&(res["vol"]<100), "size 50-99")
