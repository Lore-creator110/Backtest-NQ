# -*- coding: utf-8 -*-
"""
Script 32 - FADE VAH/VAL mean-reversion: target POC vs estremo opposto vs 2R
============================================================================
Assorbimento su VAH/VAL (profilo dinamico, trade 09:30-14:00 NY), come lo
script 22, ma confronto TRE uscite (stop sempre sull'estremo della candela):
   T_POC = fino al POC
   T_OPP = fino all'estremo opposto (VAH->VAL, VAL->VAH)
   T_2R  = 2R fisso (riferimento)
Riportato su tutti gli assorbimenti e sul sottoinsieme validato wick>=70%.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0; S = 50
PSTART, WARM, TEND = "15:30", "16:00", "20:00"
VA = 0.70; TOL = 2.0


def va_from_arrays(prices, vols):
    if len(prices) == 0: return None
    poc_i = int(np.argmax(vols)); tot = vols.sum(); tgt = tot*VA
    lo = hi = poc_i; acc = vols[poc_i]; n = len(vols)
    while acc < tgt and (lo > 0 or hi < n-1):
        up = vols[hi+1] if hi+1 < n else -1
        dn = vols[lo-1] if lo-1 >= 0 else -1
        if up >= dn: hi += 1; acc += vols[hi]
        else: lo -= 1; acc += vols[lo]
    return prices[poc_i], prices[hi], prices[lo]


def carica():
    fp = pd.read_parquet(FP); fp["t"] = fp["bar_m1"].dt.time; fp["giorno"] = fp["bar_m1"].dt.date
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date; m1["t"] = m1["bar"].dt.time
    m1["body_min"] = m1[["open", "close"]].min(axis=1); m1["body_max"] = m1[["open", "close"]].max(axis=1)
    return fp, m1


def sim(gd, pos, dirz, target, milestone=None):
    """target = estremo opposto. milestone: se raggiunta, sposta lo stop a BE.
    milestone=None -> niente BE."""
    h, l, c = gd["high"], gd["low"], gd["close"]; close = c[pos]
    if dirz == "long":
        entry = close + TICK; risk = entry - l[pos]
        if risk <= 0 or target <= entry: return None
        stop0 = l[pos] - 2*TICK
    else:
        entry = close - TICK; risk = h[pos] - entry
        if risk <= 0 or target >= entry: return None
        stop0 = h[pos] + 2*TICK
    stop = stop0; be = False
    esito, ex = "no_result", c[-1]
    for i in range(pos+1, len(h)):
        hi_, lo_ = h[i], l[i]
        if dirz == "long":
            if lo_ <= stop:                       # stop (o BE) colpito per primo (adverse)
                esito, ex = ("be" if be else "stop"), stop; break
            if milestone is not None and not be and hi_ >= milestone:
                be = True; stop = entry           # sposta a BE
            if hi_ >= target:
                esito, ex = "target", target; break
        else:
            if hi_ >= stop:
                esito, ex = ("be" if be else "stop"), stop; break
            if milestone is not None and not be and lo_ <= milestone:
                be = True; stop = entry
            if lo_ <= target:
                esito, ex = "target", target; break
    pnl = (ex-entry) if dirz=="long" else (entry-ex)
    return {"esito": esito, "pnl": pnl, "R": pnl/risk}


def run():
    fp, m1 = carica()
    t0, t1 = pd.Timestamp(PSTART).time(), pd.Timestamp(TEND).time()
    tw = pd.Timestamp(WARM).time()
    fpw = fp[(fp["t"] >= t0) & (fp["t"] < t1)]
    cells = {bar: (d["price_level"].values, d["volume"].values, d["volume_buy"].values, d["volume_sell"].values)
             for bar, d in fpw.groupby("bar_m1")}
    m1_by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}

    eventi = []
    for g, m1g in m1_by_day.items():
        wbars = m1g[(m1g["t"] >= t0) & (m1g["t"] < t1)]
        if wbars.empty: continue
        running = {}
        for _, cand in wbars.iterrows():
            cell = cells.get(cand["bar"])
            if cell is not None and cand["t"] >= tw and running:
                pl, vol, vb, vs = cell
                if (vb.max(initial=0) >= S) or (vs.max(initial=0) >= S):
                    pr = np.fromiter(running.keys(), float); vo = np.fromiter(running.values(), float)
                    o = np.argsort(pr); va = va_from_arrays(pr[o], vo[o])
                    if va is not None:
                        poc, vah, val = va
                        bmin, bmax = cand["body_min"], cand["body_max"]
                        rng = cand["high"] - cand["low"]
                        tw_frac = (1 - (bmax-bmin)/rng) if rng > 0 else 0
                        # SHORT alla VAH: big buy assorbito su wick alta
                        if abs(cand["high"] - vah) <= TOL:
                            m = (vb >= S) & (pl > bmax + TICK/2)
                            if m.any():
                                eventi.append((g, cand["bar"], "short", int(vb[m].max()), tw_frac, poc, val))
                        # LONG alla VAL
                        if abs(cand["low"] - val) <= TOL:
                            m = (vs >= S) & (pl < bmin - TICK/2)
                            if m.any():
                                eventi.append((g, cand["bar"], "long", int(vs[m].max()), tw_frac, poc, vah))
            if cell is not None:
                pl, vol, vb, vs = cell
                for p, v in zip(pl, vol): running[p] = running.get(p, 0) + v

    ev = pd.DataFrame(eventi, columns=["giorno", "bar", "direzione", "vol", "tot_wick", "poc", "opp"])
    if ev.empty:
        print("nessun evento"); return
    ev = ev.sort_values("vol", ascending=False).drop_duplicates(["bar", "direzione"])

    rows = []
    for g, evg in ev.groupby("giorno"):
        d = m1_by_day[g]
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values,
              "pos": {b: i for i, b in enumerate(d["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] not in gd["pos"]: continue
            pos = gd["pos"][e["bar"]]
            close = gd["close"][pos]
            risk = (close+TICK - gd["low"][pos]) if e["direzione"]=="long" else (gd["high"][pos] - (close-TICK))
            t2r_price = (close+TICK + 2*risk) if e["direzione"]=="long" else (close-TICK - 2*risk)
            r = {"giorno": g, "bar": e["bar"], "direzione": e["direzione"], "vol": e["vol"], "tot_wick": e["tot_wick"]}
            # target = estremo opposto; tre gestioni dello stop
            for nome, mile in [("NOBE", None), ("BE_POC", e["poc"]), ("BE_2R", t2r_price)]:
                out = sim(gd, pos, e["direzione"], e["opp"], milestone=mile)
                if out:
                    r[nome+"_esito"] = out["esito"]; r[nome+"_pnl"] = out["pnl"]; r[nome+"_R"] = out["R"]
            rows.append(r)
    res = pd.DataFrame(rows)
    report(res)
    res.to_csv(D / "fade_be.csv", index=False)


def blocco(res, nome):
    col = nome
    sub = res.dropna(subset=[col+"_esito"])
    n = len(sub)
    if n == 0:
        print(f"  {nome:7} n=0"); return
    e = sub[col+"_esito"]
    win = 100*(e == "target").mean(); bepct = 100*(e == "be").mean(); stoppct = 100*(e == "stop").mean()
    g = sub.loc[sub[col+"_pnl"] > 0, col+"_pnl"].sum(); l = abs(sub.loc[sub[col+"_pnl"] < 0, col+"_pnl"].sum())
    pf = g/l if l else float("inf")
    net = sub[col+"_pnl"].mean()*USD - 5.0
    print(f"  {nome:7} n={n:4d}  target={win:5.1f}%  BE={bepct:4.1f}%  stop={stoppct:4.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*84)
    print("  FADE VAH/VAL, target = ESTREMO OPPOSTO - gestione stop: niente / BE al POC / BE a 2R")
    print("  (gross - 5 USD commissioni)")
    print("="*84)
    print(f"\n### TUTTI gli assorbimenti (n={len(res)})")
    for t in ["NOBE", "BE_POC", "BE_2R"]:
        blocco(res, t)
    sub = res[res["tot_wick"] >= 0.70]
    print(f"\n### Solo wick >= 70% (n={len(sub)})")
    for t in ["NOBE", "BE_POC", "BE_2R"]:
        blocco(sub, t)

    print("\n" + "="*84)
    print("  WIN RATE (target raggiunto) per FASCIA di SIZE del big trade")
    print("="*84)
    buckets = [("50-74",50,75),("75-99",75,100),("100-149",100,150),("150-249",150,250),("250+",250,10**9)]
    for mgmt in ["BE_POC", "BE_2R"]:
        print(f"\n### gestione {mgmt}")
        print(f"  {'size':>8} | {'n':>4} | {'target%':>7} | {'BE%':>5} | {'stop%':>5} | {'PF':>5} | {'net':>6}")
        for lab, lo, hi in buckets:
            s = res[(res["vol"] >= lo) & (res["vol"] < hi)].dropna(subset=[mgmt+"_esito"])
            if len(s) == 0:
                print(f"  {lab:>8} | n=0"); continue
            e = s[mgmt+"_esito"]
            tp = 100*(e=="target").mean(); bp = 100*(e=="be").mean(); sp = 100*(e=="stop").mean()
            g = s.loc[s[mgmt+"_pnl"]>0, mgmt+"_pnl"].sum(); l = abs(s.loc[s[mgmt+"_pnl"]<0, mgmt+"_pnl"].sum())
            pf = g/l if l else 99
            net = s[mgmt+"_pnl"].mean()*USD - 5
            print(f"  {lab:>8} | {len(s):>4} | {tp:6.1f}% | {bp:4.1f}% | {sp:4.1f}% | {pf:5.2f} | {net:+6.0f}")


if __name__ == "__main__":
    run()
