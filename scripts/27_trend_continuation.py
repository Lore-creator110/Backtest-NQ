# -*- coding: utf-8 -*-
"""
Script 27 - EDGE sui GIORNI DIREZIONALI: big trade come CONTINUAZIONE
=====================================================================
Regime in tempo reale (leakage-free) dal VWAP:
   trend_up   = close > vwap  e  pendenza VWAP (ultimi K bar) > 0
   trend_down = close < vwap  e  pendenza VWAP < 0
   altrimenti range (ignorato qui: e' il dominio del fade)

Entry CON-TREND (solo quando il regime e' trend):
   BREAKOUT (iniziativa): big trade nel CORPO che rompe il max/min degli ultimi
        N bar, nella direzione del trend.
        trend_up  -> big BUY (vol_buy>=S) nel corpo + nuovo max -> LONG
        trend_down-> big SELL(vol_sell>=S) nel corpo + nuovo min -> SHORT
   PULLBACK (assorbimento con-trend): big trade assorbito CONTRO il pullback.
        trend_up  -> big SELL su wick bassa (venditori assorbiti sul ritracciamento) -> LONG
        trend_down-> big BUY su wick alta -> SHORT

Entry a chiusura candela, stop oltre l'estremo, target 2R, walk-forward a fine
sessione. Confronto anche col FADE (contro-trend) sugli stessi bar di trend.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0; S = 50
SESS_START, SESS_END = "15:30", "22:00"
K_SLOPE = 15       # bar per la pendenza VWAP
N_BREAK = 20       # lookback per breakout
TARGET_R = 2.0


def carica():
    fp = pd.read_parquet(FP)
    fp["giorno"] = fp["bar_m1"].dt.date
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    m1["t"] = m1["bar"].dt.time
    m1 = m1[(m1["t"] >= pd.Timestamp(SESS_START).time()) & (m1["t"] <= pd.Timestamp(SESS_END).time())]
    m1 = m1.sort_values("bar")
    m1["body_min"] = m1[["open", "close"]].min(axis=1)
    m1["body_max"] = m1[["open", "close"]].max(axis=1)
    # regime + breakout per giorno
    m1["vwap_slope"] = m1.groupby("giorno")["vwap"].diff(K_SLOPE)
    m1["roll_hi"] = m1.groupby("giorno")["high"].transform(lambda s: s.rolling(N_BREAK).max().shift(1))
    m1["roll_lo"] = m1.groupby("giorno")["low"].transform(lambda s: s.rolling(N_BREAK).min().shift(1))
    up = (m1["close"] > m1["vwap"]) & (m1["vwap_slope"] > 0)
    dn = (m1["close"] < m1["vwap"]) & (m1["vwap_slope"] < 0)
    m1["regime"] = np.select([up, dn], ["up", "down"], default="range")
    return fp, m1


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
    ex = c[-1] if (si == 10**9 and ti == 10**9) else (stop if si <= ti else target)
    pnl = (ex - entry) if dirz == "long" else (entry - ex)
    return {"esito": ("stop" if (si<=ti and si<10**9) else ("target" if ti<10**9 else "no_result")), "pnl": pnl}


def run():
    fp, m1 = carica()
    cells_by_bar = {bar: (d["price_level"].values, d["volume_buy"].values, d["volume_sell"].values)
                    for bar, d in fp.groupby("bar_m1")}
    m1_by_day = {g: d for g, d in m1.groupby("giorno")}

    eventi = []
    for g, d in m1_by_day.items():
        gd = {"high": d["high"].values, "low": d["low"].values, "close": d["close"].values,
              "pos": {b: i for i, b in enumerate(d["bar"])}}
        for _, cand in d.iterrows():
            reg = cand["regime"]
            if reg == "range":
                continue
            cell = cells_by_bar.get(cand["bar"])
            if cell is None:
                continue
            pl, vb, vs = cell
            bmin, bmax = cand["body_min"], cand["body_max"]
            in_body = (pl >= bmin) & (pl <= bmax)
            low_wick = pl < bmin - TICK/2
            up_wick = pl > bmax + TICK/2
            if reg == "up":
                # breakout long: big buy nel corpo + nuovo max
                if (vb[in_body] >= S).any() and cand["high"] > (cand["roll_hi"] if not np.isnan(cand["roll_hi"]) else -1):
                    eventi.append((g, cand["bar"], "breakout", "long", int(vb[in_body].max(initial=0))))
                # pullback long: big sell assorbito su wick bassa
                if (vs[low_wick] >= S).any():
                    eventi.append((g, cand["bar"], "pullback", "long", int(vs[low_wick].max(initial=0))))
                # fade (contro-trend) short: big buy assorbito su wick alta  -> per confronto
                if (vb[up_wick] >= S).any():
                    eventi.append((g, cand["bar"], "fade", "short", int(vb[up_wick].max(initial=0))))
            else:  # down
                if (vs[in_body] >= S).any() and cand["low"] < (cand["roll_lo"] if not np.isnan(cand["roll_lo"]) else 1e18):
                    eventi.append((g, cand["bar"], "breakout", "short", int(vs[in_body].max(initial=0))))
                if (vb[up_wick] >= S).any():
                    eventi.append((g, cand["bar"], "pullback", "short", int(vb[up_wick].max(initial=0))))
                if (vs[low_wick] >= S).any():
                    eventi.append((g, cand["bar"], "fade", "long", int(vs[low_wick].max(initial=0))))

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
        res.to_csv(D / "trend_continuation.csv", index=False)


def stat(s, lab):
    n = len(s)
    if n == 0:
        print(f"  {lab:28} n=0"); return
    win = 100*(s["esito"] == "target").mean()
    g = s.loc[s["pnl"] > 0, "pnl"].sum(); l = abs(s.loc[s["pnl"] < 0, "pnl"].sum())
    pf = g/l if l else float("inf")
    net = s["pnl"].mean()*USD - 5.0
    print(f"  {lab:28} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*70)
    print("  GIORNI DIREZIONALI (regime VWAP) - big trade come CONTINUAZIONE")
    print("  target 2R, gross(-5USD comm.), solo bar in regime di trend")
    print("="*70)
    for fam in ["breakout", "pullback", "fade"]:
        sub = res[res["famiglia"] == fam]
        titolo = {"breakout": "BREAKOUT iniziativa (con-trend)",
                  "pullback": "PULLBACK assorbimento (con-trend)",
                  "fade": "FADE assorbimento (CONTRO-trend, riferimento)"}[fam]
        print(f"\n### {titolo}")
        stat(sub, "tutti")
        for dd in ["long", "short"]:
            stat(sub[sub["direzione"] == dd], f"  {dd}")
        for lab, lo, hi in [("50-99", 50, 100), ("100-199", 100, 200), ("200+", 200, 10**9)]:
            stat(sub[(sub["vol"] >= lo) & (sub["vol"] < hi)], f"  size {lab}")


if __name__ == "__main__":
    run()
