# -*- coding: utf-8 -*-
"""
Script 35 - Volume profile ANCORATO al body-break del nuovo HH/LL + trigger fuori dalla VA
==========================================================================================
1) Struttura M5: nuovo HH (long) / LL (short). Quando una candela M5 CHIUDE il corpo
   oltre il nuovo HH/LL -> ANCORA. Solo congruente con la bias IVB del giorno.
2) Dall'ancora (inclusa) si sviluppa un volume profile (footprint M1).
3) Si cerca il trigger big trade quando il prezzo e' FUORI dalla value area, nel verso
   della rottura: long -> oltre la VAH ; short -> oltre la VAL.
   Se non c'e' trigger, si estende il profilo in avanti finche' non compare.
   Trigger: INIZIATIVA = big trade nel corpo ; ASSORBIMENTO = big trade wick opposta.
4) Entry a chiusura candela; stop oltre l'estremo; DUE target: 1:2 e 1:3.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
BIAS = D / "bias_giornaliera.csv"
TICK = 0.25; USD = 20.0; S = 50
SESS_START, SESS_END = "15:30", "22:00"
K_PIVOT = 2
VA_PCT = 0.70
SCAN_MIN = 120          # minuti max di scansione dopo l'ancora
MIN_PROFILE_BARS = 3    # warmup minimo del profilo ancorato


def carica():
    fp = pd.read_parquet(FP); fp["giorno"] = fp["bar_m1"].dt.date
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date; m1["t"] = m1["bar"].dt.time
    m1 = m1[(m1["t"] >= pd.Timestamp(SESS_START).time()) & (m1["t"] <= pd.Timestamp(SESS_END).time())]
    m1["body_min"] = m1[["open", "close"]].min(axis=1); m1["body_max"] = m1[["open", "close"]].max(axis=1)
    b = pd.read_csv(BIAS); b["giorno"] = pd.to_datetime(b["data"]).dt.date
    bias_day = dict(zip(b["giorno"], b["bias"]))
    return fp, m1, bias_day


def anchors(m5, bias):
    """Candele M5 che chiudono il CORPO oltre l'ultimo swing HH/LL, nel verso bias."""
    h = m5["high"].values; l = m5["low"].values; cl = m5["close"].values; ts = m5["bar"].values
    n = len(m5); k = K_PIVOT
    sh = np.zeros(n, bool); sl = np.zeros(n, bool)
    for i in range(k, n-k):
        if h[i] == h[i-k:i+k+1].max() and h[i] > h[i-k:i].max() and h[i] > h[i+1:i+k+1].max(): sh[i] = True
        if l[i] == l[i-k:i+k+1].min() and l[i] < l[i-k:i].min() and l[i] < l[i+1:i+k+1].min(): sl[i] = True
    out = []; last_sh = last_sl = None; brk_sh = brk_sl = None
    for t in range(n):
        p = t-k
        if p >= 0:
            if sh[p]: last_sh = (p, h[p])
            if sl[p]: last_sl = (p, l[p])
        if bias == "long" and last_sh is not None and cl[t] > last_sh[1] and brk_sh != last_sh[0] and t > last_sh[0]:
            out.append(ts[t]); brk_sh = last_sh[0]
        if bias == "short" and last_sl is not None and cl[t] < last_sl[1] and brk_sl != last_sl[0] and t > last_sl[0]:
            out.append(ts[t]); brk_sl = last_sl[0]
    return out


def va_from_arrays(prices, vols):
    if len(prices) == 0: return None
    poc_i = int(np.argmax(vols)); tot = vols.sum(); tgt = tot*VA_PCT
    lo = hi = poc_i; acc = vols[poc_i]; n = len(vols)
    while acc < tgt and (lo > 0 or hi < n-1):
        up = vols[hi+1] if hi+1 < n else -1; dn = vols[lo-1] if lo-1 >= 0 else -1
        if up >= dn: hi += 1; acc += vols[hi]
        else: lo -= 1; acc += vols[lo]
    return prices[poc_i], prices[hi], prices[lo]


def sim(gd, pos, dirz, R_mult):
    h, l, c = gd["high"], gd["low"], gd["close"]; close = c[pos]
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
    fp, m1, bias_day = carica()
    cells = {bar: (d["price_level"].values, d["volume"].values, d["volume_buy"].values, d["volume_sell"].values)
             for bar, d in fp.groupby("bar_m1")}
    m1_by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}

    eventi = []; n_anc = 0
    for g, d in m1_by_day.items():
        bias = bias_day.get(g)
        if bias not in ("long", "short"): continue
        m5 = (d.set_index("bar").resample("5min", label="left", closed="left")
              .agg(open=("open","first"), high=("high","max"), low=("low","min"), close=("close","last"))
              .dropna().reset_index())
        if len(m5) < 2*K_PIVOT+2: continue
        anc = anchors(m5, bias); n_anc += len(anc)
        dbars = d["bar"].values
        for a in anc:
            scan = d[(dbars >= a) & (dbars <= a + np.timedelta64(SCAN_MIN, "m"))]
            running = {}; nb = 0; fired = False
            for row in scan[["bar", "body_min", "body_max"]].itertuples(index=False):
                cell = cells.get(row.bar)
                if cell is not None and nb >= MIN_PROFILE_BARS and running:
                    pl, vol, vb, vs = cell
                    if (vb.max(initial=0) >= S) or (vs.max(initial=0) >= S):
                        pr = np.fromiter(running.keys(), float); vo = np.fromiter(running.values(), float)
                        o = np.argsort(pr); va = va_from_arrays(pr[o], vo[o])
                        if va is not None:
                            poc, vah, val = va
                            bmin, bmax = row.body_min, row.body_max
                            if bias == "long":
                                if ((vb >= S) & (pl >= bmin) & (pl <= bmax) & (pl > vah)).any():
                                    eventi.append((g, row.bar, "iniziativa", "long")); fired = True
                                elif ((vs >= S) & (pl < bmin - TICK/2) & (pl > vah)).any():
                                    eventi.append((g, row.bar, "assorbimento", "long")); fired = True
                            else:
                                if ((vs >= S) & (pl >= bmin) & (pl <= bmax) & (pl < val)).any():
                                    eventi.append((g, row.bar, "iniziativa", "short")); fired = True
                                elif ((vb >= S) & (pl > bmax + TICK/2) & (pl < val)).any():
                                    eventi.append((g, row.bar, "assorbimento", "short")); fired = True
                if cell is not None:
                    pl, vol, vb, vs = cell
                    for p, v in zip(pl, vol): running[p] = running.get(p, 0) + v
                    nb += 1
                if fired:
                    break

    ev = pd.DataFrame(eventi, columns=["giorno", "bar", "famiglia", "direzione"])
    print(f"Ancore (body-break congruenti bias): {n_anc} | trigger fuori VA: {len(ev)}")
    if ev.empty: return
    ev = ev.drop_duplicates(["giorno", "bar", "direzione"])

    res = []
    for g, evg in ev.groupby("giorno"):
        d = m1_by_day[g]
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values,
              "pos": {b: i for i, b in enumerate(d["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] not in gd["pos"]: continue
            pos = gd["pos"][e["bar"]]
            row = {"giorno": g, "famiglia": e["famiglia"], "direzione": e["direzione"]}
            for lab, Rm in [("2R", 2.0), ("3R", 3.0)]:
                o = sim(gd, pos, e["direzione"], Rm)
                if o: row[lab+"_esito"] = o["esito"]; row[lab+"_pnl"] = o["pnl"]
            res.append(row)
    res = pd.DataFrame(res)
    report(res)
    res.to_csv(D / "anchored_vp_breakout.csv", index=False)


def blocco(res, tgt, lab):
    s = res.dropna(subset=[tgt+"_esito"]); n = len(s)
    if n == 0: print(f"  {lab:22} n=0"); return
    win = 100*(s[tgt+"_esito"] == "target").mean()
    g = s.loc[s[tgt+"_pnl"] > 0, tgt+"_pnl"].sum(); l = abs(s.loc[s[tgt+"_pnl"] < 0, tgt+"_pnl"].sum())
    pf = g/l if l else float("inf"); net = s[tgt+"_pnl"].mean()*USD - 5.0
    print(f"  {lab:22} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*74)
    print("  VP ANCORATO al body-break HH/LL + trigger fuori VA (con-trend, gross-5USD)")
    print("="*74)
    for tgt in ["2R", "3R"]:
        print(f"\n### TARGET {tgt}")
        blocco(res, tgt, "tutti")
        for dd in ["long", "short"]:
            blocco(res[res["direzione"] == dd], tgt, f"  {dd}")
        for fam in ["iniziativa", "assorbimento"]:
            blocco(res[res["famiglia"] == fam], tgt, f"  {fam}")


if __name__ == "__main__":
    run()
