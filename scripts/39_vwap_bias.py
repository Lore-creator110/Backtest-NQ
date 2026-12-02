# -*- coding: utf-8 -*-
"""
Script 39 - VWAP come arbitro di bias + trigger big trade al ritorno sul VWAP
=============================================================================
Bias VWAP (M5): flippa quando una candela M5 chiude il CORPO interamente oltre
il VWAP (accettazione).  long = sopra il VWAP ; short = sotto.
Entry: quando il prezzo (M1) TORNA sul VWAP nel verso della bias e mostra il
trigger big trade:
   INIZIATIVA   = big trade nel corpo (verso bias)
   ASSORBIMENTO = big trade sulla wick opposta all'entry
Entry a chiusura M1, stop oltre l'estremo, target 2R, walk-forward a fine sessione.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0; S = 50
SESS_START, SESS_END = "15:30", "22:00"
TOL = 2.0; TARGET_R = 2.0


def carica():
    fp = pd.read_parquet(FP); fp["giorno"] = fp["bar_m1"].dt.date
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date; m1["t"] = m1["bar"].dt.time
    m1 = m1[(m1["t"] >= pd.Timestamp(SESS_START).time()) & (m1["t"] <= pd.Timestamp(SESS_END).time())]
    m1 = m1.sort_values("bar")
    m1["body_min"] = m1[["open","close"]].min(axis=1); m1["body_max"] = m1[["open","close"]].max(axis=1)
    m1["m5"] = m1["bar"].dt.floor("5min")
    return fp, m1


def sim(gd, pos, dirz):
    h, l, c = gd["high"], gd["low"], gd["close"]; close = c[pos]
    if dirz == "long":
        entry = close+TICK; risk = entry-l[pos]
        if risk <= 0: return None
        stop = l[pos]-2*TICK; target = entry+TARGET_R*risk-TICK
    else:
        entry = close-TICK; risk = h[pos]-entry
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


def run():
    fp, m1 = carica()
    cells = {bar: (d["price_level"].values, d["volume_buy"].values, d["volume_sell"].values)
             for bar, d in fp.groupby("bar_m1")}
    m1_by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}

    eventi = []
    for g, d in m1_by_day.items():
        # M5 con vwap (ultimo della finestra) e bias flip su accettazione del corpo
        m5 = (d.set_index("bar").resample("5min", label="left", closed="left")
              .agg(open=("open","first"), high=("high","max"), low=("low","min"),
                   close=("close","last"), vwap=("vwap","last")).dropna())
        m5["bmin"] = m5[["open","close"]].min(axis=1); m5["bmax"] = m5[["open","close"]].max(axis=1)
        bias_at = {}       # m5 start -> bias attivo dopo la chiusura di quella candela
        bias = None
        for ts, r in m5.iterrows():
            if r["bmin"] > r["vwap"]: bias = "long"
            elif r["bmax"] < r["vwap"]: bias = "short"
            bias_at[ts] = bias
        # walk M1
        gd_pos = {b: i for i, b in enumerate(d["bar"])}
        for row in d.itertuples(index=False):
            m5prev = row.m5 - pd.Timedelta(minutes=5)   # bias dalla M5 gia' chiusa
            b = bias_at.get(m5prev)
            if b is None:
                continue
            cell = cells.get(row.bar)
            if cell is None:
                continue
            pl, vb, vs = cell
            bmin, bmax = row.body_min, row.body_max
            vw = row.vwap
            in_body = (pl >= bmin) & (pl <= bmax)
            if b == "long" and abs(row.low - vw) <= TOL:      # pullback al VWAP dall'alto
                if (vb[in_body] >= S).any():
                    eventi.append((g, row.bar, "iniziativa", "long"))
                elif ((vs >= S) & (pl < bmin - TICK/2)).any():
                    eventi.append((g, row.bar, "assorbimento", "long"))
            elif b == "short" and abs(row.high - vw) <= TOL:  # pullback al VWAP dal basso
                if (vs[in_body] >= S).any():
                    eventi.append((g, row.bar, "iniziativa", "short"))
                elif ((vb >= S) & (pl > bmax + TICK/2)).any():
                    eventi.append((g, row.bar, "assorbimento", "short"))

    ev = pd.DataFrame(eventi, columns=["giorno","bar","famiglia","direzione"])
    print(f"trigger al VWAP: {len(ev)}")
    if ev.empty: return
    ev = ev.drop_duplicates(["giorno","bar"])
    res = []
    for g, evg in ev.groupby("giorno"):
        d = m1_by_day[g]
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values,
              "pos": {b: i for i, b in enumerate(d["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] in gd["pos"]:
                o = sim(gd, gd["pos"][e["bar"]], e["direzione"])
                if o: res.append({**e.to_dict(), **o})
    res = pd.DataFrame(res)
    report(res)
    res.to_csv(D / "vwap_bias.csv", index=False)


def stat(s, lab):
    n = len(s)
    if n == 0: print(f"  {lab:24} n=0"); return
    win = 100*(s["esito"] == "target").mean()
    g = s.loc[s["pnl"]>0,"pnl"].sum(); l = abs(s.loc[s["pnl"]<0,"pnl"].sum())
    pf = g/l if l else float("inf"); net = s["pnl"].mean()*USD - 5
    print(f"  {lab:24} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*66)
    print("  VWAP bias + trigger al ritorno sul VWAP (con-bias, 2R, gross-5USD)")
    print("="*66)
    if res.empty: print("nessun trade"); return
    stat(res, "TUTTI")
    for dd in ["long","short"]:
        stat(res[res["direzione"]==dd], f"  {dd}")
    for fam in ["iniziativa","assorbimento"]:
        stat(res[res["famiglia"]==fam], f"  {fam}")


if __name__ == "__main__":
    run()
