"""
Script 22 - VAH/VAL DINAMICO + big trade, trading DENTRO 09:30-14:00 NY
=======================================================================
Profilo che si sviluppa minuto per minuto (leakage-free: la VAH/VAL usata per
decidere a t usa solo i dati fino a t-1). Si opera quando il prezzo tocca la
VAH/VAL correnti, dentro la finestra 09:30-14:00 NY (15:30-20:00 IT), con
warm-up di 30 min (trade dalle 10:00 NY / 16:00 IT).

   SHORT alla VAH, LONG alla VAL.
   INIZIATIVA  = big trade nel CORPO ; ASSORBIMENTO = big trade sulla WICK.
Entry a chiusura candela, 2R, walk-forward fino a 22:00 IT.
"""
from pathlib import Path
import numpy as np
import pandas as pd

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_FP = CARTELLA_DATI / "footprint_m1_2024-08_2025-06.parquet"
FILE_M1 = CARTELLA_DATI / "m1_con_vwap.parquet"
TICK = 0.25; USD = 20.0; SOGLIA = 50
PROFILO_START = "15:30"; WARMUP = "16:00"; FINE_TRADE = "20:00"; FINE_SESS = "22:00"
VALUE_AREA = 0.70; TOL_LIVELLO = 2.0; TARGET_R = 2.0
WICK_MIN_FRAC = 0.60   # l'assorbimento deve avere WICK >= 60% del range (corpo <= 40%)


def va_from_arrays(prices, vols):
    if len(prices) == 0:
        return None
    poc_i = int(np.argmax(vols)); tot = vols.sum(); target = tot * VALUE_AREA
    lo = hi = poc_i; acc = vols[poc_i]
    n = len(vols)
    while acc < target and (lo > 0 or hi < n - 1):
        up = vols[hi + 1] if hi + 1 < n else -1
        dn = vols[lo - 1] if lo - 1 >= 0 else -1
        if up >= dn:
            hi += 1; acc += vols[hi]
        else:
            lo -= 1; acc += vols[lo]
    return prices[poc_i], prices[hi], prices[lo]


def carica():
    fp = pd.read_parquet(FILE_FP)
    fp["t"] = fp["bar_m1"].dt.time
    fp["giorno"] = fp["bar_m1"].dt.date
    m1 = pd.read_parquet(FILE_M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    m1["t"] = m1["bar"].dt.time
    m1["body_min"] = m1[["open", "close"]].min(axis=1)
    m1["body_max"] = m1[["open", "close"]].max(axis=1)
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
    if si == 10**9 and ti == 10**9:
        esito, ex = "no_result", c[-1]
    elif si <= ti:
        esito, ex = "stop", stop
    else:
        esito, ex = "target", target
    pnl = (ex - entry) if dirz == "long" else (entry - ex)
    return {"esito": esito, "pnl": pnl}


def run():
    fp, m1 = carica()
    t_start = pd.Timestamp(PROFILO_START).time()
    t_warm = pd.Timestamp(WARMUP).time()
    t_end = pd.Timestamp(FINE_TRADE).time()

    fpw = fp[(fp["t"] >= t_start) & (fp["t"] < t_end)]
    # cells per (giorno,bar): array price/vol/buy/sell
    cells_by_bar = {}
    for bar, d in fpw.groupby("bar_m1"):
        cells_by_bar[bar] = (d["price_level"].values, d["volume"].values,
                             d["volume_buy"].values, d["volume_sell"].values)
    fpw_by_day = {g: d for g, d in fpw.groupby("giorno")}
    m1_by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}

    eventi = []
    for g, m1g in m1_by_day.items():
        if g not in fpw_by_day:
            continue
        wbars = m1g[(m1g["t"] >= t_start) & (m1g["t"] < t_end)]
        if wbars.empty:
            continue
        running = {}   # price -> volume cumulato
        for _, cand in wbars.iterrows():
            bar = cand["bar"]
            cell = cells_by_bar.get(bar)
            # valuta trade SOLO se c'e' un big trade nella candela e siamo dopo warmup
            if cell is not None and cand["t"] >= t_warm and running:
                pl, vol, vb, vs = cell
                has_big = (vb.max(initial=0) >= SOGLIA) or (vs.max(initial=0) >= SOGLIA)
                if has_big:
                    prices = np.fromiter(running.keys(), dtype=float)
                    vols = np.fromiter(running.values(), dtype=float)
                    order = np.argsort(prices)
                    va = va_from_arrays(prices[order], vols[order])
                    if va is not None:
                        poc, vah, val = va
                        bmin, bmax = cand["body_min"], cand["body_max"]
                        rng = cand["high"] - cand["low"]
                        body_frac = (bmax - bmin) / rng if rng > 0 else 1.0
                        wick_ok = (1 - body_frac) >= WICK_MIN_FRAC   # wick totale >= 60%
                        # wick di rifiuto dominante (versione direzionale)
                        low_wick = (bmin - cand["low"]) / rng if rng > 0 else 0
                        up_wick = (cand["high"] - bmax) / rng if rng > 0 else 0
                        # LONG alla VAL
                        if abs(cand["low"] - val) <= TOL_LIVELLO:
                            m = (vb >= SOGLIA) & (pl >= bmin) & (pl <= bmax)
                            if m.any(): eventi.append((g, bar, "iniziativa", "long", int(vb[m].max())))
                            m = (vs >= SOGLIA) & (pl < bmin - TICK/2)
                            if m.any() and wick_ok:
                                eventi.append((g, bar, "assorbimento", "long", int(vs[m].max())))
                            if m.any() and low_wick >= WICK_MIN_FRAC:
                                eventi.append((g, bar, "pin_direzionale", "long", int(vs[m].max())))
                        # SHORT alla VAH
                        if abs(cand["high"] - vah) <= TOL_LIVELLO:
                            m = (vs >= SOGLIA) & (pl >= bmin) & (pl <= bmax)
                            if m.any(): eventi.append((g, bar, "iniziativa", "short", int(vs[m].max())))
                            m = (vb >= SOGLIA) & (pl > bmax + TICK/2)
                            if m.any() and wick_ok:
                                eventi.append((g, bar, "assorbimento", "short", int(vb[m].max())))
                            if m.any() and up_wick >= WICK_MIN_FRAC:
                                eventi.append((g, bar, "pin_direzionale", "short", int(vb[m].max())))
            # aggiorna il profilo con la candela corrente (dopo la valutazione)
            if cell is not None:
                pl, vol, vb, vs = cell
                for p, v in zip(pl, vol):
                    running[p] = running.get(p, 0) + v

    ev = pd.DataFrame(eventi, columns=["giorno", "bar", "famiglia", "direzione", "vol"])
    if ev.empty:
        print("Nessun evento."); return
    ev = ev.sort_values("vol", ascending=False).drop_duplicates(["bar", "famiglia", "direzione"])

    res = []
    for g, evg in ev.groupby("giorno"):
        m1g = m1_by_day[g]
        gd = {"high": m1g["high"].values, "low": m1g["low"].values,
              "close": m1g["close"].values, "pos": {b: i for i, b in enumerate(m1g["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] in gd["pos"]:
                r = _sim(gd, gd["pos"][e["bar"]], e["direzione"])
                if r: res.append({**e.to_dict(), **r})
    res = pd.DataFrame(res)
    report(ev, res)
    if not res.empty:
        res.to_csv(CARTELLA_DATI / "vah_val_wickfilter.csv", index=False)


def stat(df, lab):
    n = len(df)
    if n == 0:
        print(f"  {lab:34} n=0"); return
    wr = 100*(df["esito"] == "target").mean(); exp = df["pnl"].mean()
    g = df.loc[df["pnl"] > 0, "pnl"].sum(); ll = abs(df.loc[df["pnl"] < 0, "pnl"].sum())
    pf = g/ll if ll else float("inf")
    print(f"  {lab:34} n={n:4d}  win={wr:5.1f}%  exp={exp:+6.2f}pt ({exp*USD:+6.0f}USD)  PF={pf:.2f}")


def report(ev, res):
    print("="*78)
    print(f"  VAH/VAL DINAMICO - ASSORBIMENTO con WICK >= {int(WICK_MIN_FRAC*100)}% del range")
    print("  (trade dentro 09:30-14:00 NY, 2R, gross)")
    print("="*78)
    print(f"Eventi totali: {len(ev)}\n")
    if res.empty:
        print("Nessun trade."); return
    for fam in ["assorbimento", "pin_direzionale", "iniziativa"]:
        sub = res[res["famiglia"] == fam]
        print(f"\n### {fam.upper()}")
        stat(sub, "tutti")
        for d in ["long", "short"]:
            stat(sub[sub["direzione"] == d], f"  {d} ({'VAL' if d=='long' else 'VAH'})")
        for lab, lo, hi in [("50-99", 50, 100), ("100-199", 100, 200), ("200+", 200, 10**9)]:
            stat(sub[(sub["vol"] >= lo) & (sub["vol"] < hi)], f"  size {lab}")
    print("\n### COMBINATO")
    stat(res, "tutti")
    stat(res[res["vol"] >= 200], "  solo size >= 200")
    print("\nSalvato: vah_val_dinamico.csv")


if __name__ == "__main__":
    run()
