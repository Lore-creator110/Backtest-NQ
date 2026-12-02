# -*- coding: utf-8 -*-
"""
Script 40 - CVD / Delta: breakout confermato vs divergenza (mercato direzionale)
================================================================================
Delta di barra = somma(vol_buy - vol_sell) dal footprint.  CVD = delta cumulato
di sessione.
Setup su M1 (breakout dei massimi/minimi di N barre):
  CONFIRM  (continuazione): nuovo max + delta barra > 0  -> LONG ; nuovo min + delta<0 -> SHORT
  DIVERG   (reversal):      nuovo max + delta barra < 0  -> SHORT; nuovo min + delta>0 -> LONG
Filtro opzionale: CVD in trend (cumulato sopra/sotto il suo valore di K barre fa).
Entry a chiusura, stop estremo, target 2R, walk-forward a fine sessione.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0
SESS_START, SESS_END = "15:30", "22:00"
N_BREAK = 20; K_CVD = 15; TARGET_R = 2.0; D_STRONG = 100


def carica():
    fp = pd.read_parquet(FP)
    fp["delta"] = fp["volume_buy"] - fp["volume_sell"]
    dbar = fp.groupby("bar_m1")["delta"].sum().rename("delta")
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date; m1["t"] = m1["bar"].dt.time
    m1 = m1[(m1["t"] >= pd.Timestamp(SESS_START).time()) & (m1["t"] <= pd.Timestamp(SESS_END).time())]
    m1 = m1.merge(dbar, left_on="bar", right_index=True, how="left")
    m1["delta"] = m1["delta"].fillna(0)
    m1 = m1.sort_values("bar")
    m1["cvd"] = m1.groupby("giorno")["delta"].cumsum()
    m1["cvd_prev"] = m1.groupby("giorno")["cvd"].shift(K_CVD)
    m1["roll_hi"] = m1.groupby("giorno")["high"].transform(lambda s: s.rolling(N_BREAK).max().shift(1))
    m1["roll_lo"] = m1.groupby("giorno")["low"].transform(lambda s: s.rolling(N_BREAK).min().shift(1))
    return m1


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
    m1 = carica()
    by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}
    rows = []
    for g, d in by_day.items():
        arr = d[["high","low","close","delta","cvd","cvd_prev","roll_hi","roll_lo"]].values
        bars = list(d["bar"])
        for i in range(len(d)):
            hi, lo, cl, dl, cvd, cvdp, rhi, rlo = arr[i]
            if np.isnan(rhi) or np.isnan(cvdp):
                continue
            cvd_up = cvd > cvdp; cvd_dn = cvd < cvdp
            # breakout massimi
            if hi > rhi:
                if dl > 0:
                    rows.append((g, bars[i], "confirm", "long", i, cvd_up, abs(dl) >= D_STRONG))
                elif dl < 0:
                    rows.append((g, bars[i], "diverg", "short", i, cvd_dn, abs(dl) >= D_STRONG))
            # breakout minimi
            if lo < rlo:
                if dl < 0:
                    rows.append((g, bars[i], "confirm", "short", i, cvd_dn, abs(dl) >= D_STRONG))
                elif dl > 0:
                    rows.append((g, bars[i], "diverg", "long", i, cvd_up, abs(dl) >= D_STRONG))
    ev = pd.DataFrame(rows, columns=["giorno","bar","tipo","direzione","idx","cvd_align","strong"])
    ev = ev.drop_duplicates(["giorno","bar","tipo"])
    res = []
    for g, evg in ev.groupby("giorno"):
        d = by_day[g]
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values}
        for _, e in evg.iterrows():
            o = sim(gd, int(e["idx"]), e["direzione"])
            if o: res.append({**e.to_dict(), **o})
    res = pd.DataFrame(res)
    report(res)
    res.to_csv(D / "cvd.csv", index=False)


def stat(s, lab):
    n = len(s)
    if n == 0: print(f"  {lab:30} n=0"); return
    win = 100*(s["esito"] == "target").mean()
    g = s.loc[s["pnl"]>0,"pnl"].sum(); l = abs(s.loc[s["pnl"]<0,"pnl"].sum())
    pf = g/l if l else float("inf"); net = s["pnl"].mean()*USD - 5
    print(f"  {lab:30} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*70)
    print("  CVD/DELTA - breakout CONFERMATO vs DIVERGENZA (M1, 2R, gross-5USD)")
    print("="*70)
    for tp, titolo in [("confirm","BREAKOUT CONFERMATO DAL DELTA (continuazione)"),
                       ("diverg","DIVERGENZA DI DELTA (reversal)")]:
        s = res[res["tipo"]==tp]
        print(f"\n### {titolo}")
        stat(s, "tutti")
        for dd in ["long","short"]:
            stat(s[s["direzione"]==dd], f"  {dd}")
        stat(s[s["cvd_align"]], "  + CVD in trend")
        stat(s[s["strong"]], "  + delta forte (>=100)")
        stat(s[s["cvd_align"] & s["strong"]], "  + CVD trend & delta forte")


if __name__ == "__main__":
    run()
