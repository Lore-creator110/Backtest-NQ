"""
Script 21 - Trade su VAH/VAL con big trade (iniziativa vs assorbimento)
=======================================================================
Volume profile costruito sulla finestra 09:30-14:00 NY (15:30-20:00 IT).
Da esso: POC / VAH / VAL (value area 70%).
Trading DOPO le 14:00 NY (20:00-22:00 IT):
   - SHORT quando il prezzo tocca la VAH
   - LONG  quando il prezzo tocca la VAL

Segnale big trade (soglia volume/livello >= SOGLIA, dal footprint):
   INIZIATIVA  = big trade dentro il CORPO della candela
        long  (alla VAL): big BUY  (volume_buy)  nel corpo
        short (alla VAH): big SELL (volume_sell) nel corpo
   ASSORBIMENTO = big trade respinto sulla wick
        long  (alla VAL): big SELL (volume_sell) sulla WICK BASSA
        short (alla VAH): big BUY  (volume_buy)  sulla WICK ALTA

Entry alla chiusura candela, target 2R, walk-forward fino a 22:00 IT.
"""
from pathlib import Path
import numpy as np
import pandas as pd

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_FP = CARTELLA_DATI / "footprint_m1_2024-08_2025-06.parquet"
FILE_M1 = CARTELLA_DATI / "m1_con_vwap.parquet"
TICK = 0.25
USD = 20.0
SOGLIA = 50
PROFILO_START = "15:30"   # 09:30 NY
PROFILO_END = "20:00"     # 14:00 NY
TRADE_START = "20:00"
TRADE_END = "22:00"
VALUE_AREA = 0.70
TOL_LIVELLO = 2.0         # tolleranza tocco VAH/VAL in punti
TARGET_R = 2.0


def value_area(df_levels):
    """df_levels: colonne price_level, volume (per un giorno). Ritorna poc,vah,val."""
    d = df_levels.groupby("price_level")["volume"].sum().sort_index()
    if d.empty:
        return None
    prices = d.index.values
    vols = d.values
    poc_i = int(np.argmax(vols))
    tot = vols.sum()
    target = tot * VALUE_AREA
    lo = hi = poc_i
    acc = vols[poc_i]
    while acc < target and (lo > 0 or hi < len(vols) - 1):
        up = vols[hi + 1] if hi + 1 < len(vols) else -1
        dn = vols[lo - 1] if lo - 1 >= 0 else -1
        if up >= dn:
            hi += 1; acc += vols[hi]
        else:
            lo -= 1; acc += vols[lo]
    return prices[poc_i], prices[hi], prices[lo]   # poc, vah, val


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
    ts0, ts1 = pd.Timestamp(TRADE_START).time(), pd.Timestamp(TRADE_END).time()

    # --- pre-raggruppamenti (una volta sola) ---
    prof_mask = (fp["t"] >= pd.Timestamp(PROFILO_START).time()) & (fp["t"] < pd.Timestamp(PROFILO_END).time())
    prof_by_day = {g: d for g, d in fp[prof_mask].groupby("giorno")}
    trade_mask = (fp["t"] >= ts0) & (fp["t"] <= ts1)
    cells_by_bar = {bar: d for bar, d in fp[trade_mask].groupby("bar_m1")}
    m1_by_day = {g: d.sort_values("bar") for g, d in m1.groupby("giorno")}

    eventi = []
    for g, m1g in m1_by_day.items():
        prof = prof_by_day.get(g)
        if prof is None or prof.empty:
            continue
        va = value_area(prof)
        if va is None:
            continue
        poc, vah, val = va

        trade_bars = m1g[(m1g["t"] >= ts0) & (m1g["t"] <= ts1)]
        if trade_bars.empty:
            continue

        for _, cand in trade_bars.iterrows():
            bar = cand["bar"]
            cells = cells_by_bar.get(bar)
            if cells is None or cells.empty:
                continue
            bmin, bmax = cand["body_min"], cand["body_max"]

            # LONG alla VAL (tocco col minimo)
            if abs(cand["low"] - val) <= TOL_LIVELLO:
                # iniziativa: big BUY nel corpo
                c_in = cells[(cells["volume_buy"] >= SOGLIA) &
                             (cells["price_level"] >= bmin) & (cells["price_level"] <= bmax)]
                if not c_in.empty:
                    eventi.append((g, bar, "iniziativa", "long", int(c_in["volume_buy"].max())))
                # assorbimento: big SELL sulla wick bassa
                c_w = cells[(cells["volume_sell"] >= SOGLIA) & (cells["price_level"] < bmin - TICK/2)]
                if not c_w.empty:
                    eventi.append((g, bar, "assorbimento", "long", int(c_w["volume_sell"].max())))

            # SHORT alla VAH (tocco col massimo)
            if abs(cand["high"] - vah) <= TOL_LIVELLO:
                c_in = cells[(cells["volume_sell"] >= SOGLIA) &
                             (cells["price_level"] >= bmin) & (cells["price_level"] <= bmax)]
                if not c_in.empty:
                    eventi.append((g, bar, "iniziativa", "short", int(c_in["volume_sell"].max())))
                c_w = cells[(cells["volume_buy"] >= SOGLIA) & (cells["price_level"] > bmax + TICK/2)]
                if not c_w.empty:
                    eventi.append((g, bar, "assorbimento", "short", int(c_w["volume_buy"].max())))

    # simulazione (ricostruisco gd per giorno una volta)
    ev = pd.DataFrame(eventi, columns=["giorno", "bar", "famiglia", "direzione", "vol"])
    ev = ev.sort_values("vol", ascending=False).drop_duplicates(["bar", "famiglia", "direzione"])
    res = []
    for g, evg in ev.groupby("giorno"):
        m1g = m1[m1["giorno"] == g].sort_values("bar")
        gd = {"high": m1g["high"].values, "low": m1g["low"].values,
              "close": m1g["close"].values, "pos": {b: i for i, b in enumerate(m1g["bar"])}}
        for _, e in evg.iterrows():
            if e["bar"] not in gd["pos"]:
                continue
            r = _sim(gd, gd["pos"][e["bar"]], e["direzione"])
            if r:
                res.append({**e.to_dict(), **r})
    res = pd.DataFrame(res)
    report(ev, res)
    if not res.empty:
        res.to_csv(CARTELLA_DATI / "vah_val_bigtrades.csv", index=False)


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
    print("  VAH/VAL + BIG TRADE  (profilo 09:30-14:00 NY, trade 14:00-16:00 NY, 2R, gross)")
    print("="*78)
    print(f"Eventi totali: {len(ev)}\n")
    if res.empty:
        print("Nessun trade simulato."); return
    for fam in ["iniziativa", "assorbimento"]:
        sub = res[res["famiglia"] == fam]
        print(f"\n### {fam.upper()}")
        stat(sub, "tutti")
        for d in ["long", "short"]:
            stat(sub[sub["direzione"] == d], f"  {d} ({'VAL' if d=='long' else 'VAH'})")
        for lab, lo, hi in [("50-99", 50, 100), ("100-199", 100, 200), ("200+", 200, 10**9)]:
            stat(sub[(sub["vol"] >= lo) & (sub["vol"] < hi)], f"  size {lab}")
    print("\n### COMBINATO (iniziativa + assorbimento)")
    stat(res, "tutti")
    print("\nSalvato: vah_val_bigtrades.csv")


if __name__ == "__main__":
    run()
