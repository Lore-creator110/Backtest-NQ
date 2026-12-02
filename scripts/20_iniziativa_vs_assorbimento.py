"""
Script 20 - INIZIATIVA vs ASSORBIMENTO sui big trade (intero anno)
==================================================================
Due tipi di big trade (soglia sul volume aggregato per livello, dal footprint):

INIZIATIVA (rompe struttura nel verso dell'aggressore):
   BUY  (side B) con volume >= soglia su un livello  >  high candela PRECEDENTE  -> LONG
   SELL (side A) con volume >= soglia su un livello  <  low  candela PRECEDENTE  -> SHORT

ASSORBIMENTO (respinto sulla wick):
   SELL (side A) su livello < body_min (wick inferiore)  -> LONG
   BUY  (side B) su livello > body_max (wick superiore)  -> SHORT

Entry alla chiusura della candela; stop oltre l'estremo; target 2R; walk-forward
fino a fine sessione. Nessun filtro di bias. Confronto per famiglia, direzione e
dimensione del blocco.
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
SESS_START = "15:30"
SESS_END = "22:00"
TARGET_R = 2.0


def carica():
    fp = pd.read_parquet(FILE_FP)
    m1 = pd.read_parquet(FILE_M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    m1["t"] = m1["bar"].dt.time
    m1 = m1[(m1["t"] >= pd.Timestamp(SESS_START).time()) & (m1["t"] <= pd.Timestamp(SESS_END).time())]
    m1 = m1.sort_values("bar")
    m1["body_min"] = m1[["open", "close"]].min(axis=1)
    m1["body_max"] = m1[["open", "close"]].max(axis=1)
    m1["prev_high"] = m1.groupby("giorno")["high"].shift(1)
    m1["prev_low"] = m1.groupby("giorno")["low"].shift(1)
    return fp, m1


def costruisci_eventi(fp, m1):
    cols = ["bar", "giorno", "body_min", "body_max", "prev_high", "prev_low", "close", "high", "low"]
    sub = fp.merge(m1[cols], left_on="bar_m1", right_on="bar", how="inner")

    ev = []
    # INIZIATIVA BUY -> LONG
    m = (sub["volume_buy"] >= SOGLIA) & (sub["prev_high"].notna()) & (sub["price_level"] > sub["prev_high"])
    ev.append(_mk(sub[m], "iniziativa", "long", "volume_buy"))
    # INIZIATIVA SELL -> SHORT
    m = (sub["volume_sell"] >= SOGLIA) & (sub["prev_low"].notna()) & (sub["price_level"] < sub["prev_low"])
    ev.append(_mk(sub[m], "iniziativa", "short", "volume_sell"))
    # ASSORBIMENTO SELL su wick inf -> LONG
    m = (sub["volume_sell"] >= SOGLIA) & (sub["price_level"] < sub["body_min"] - TICK/2)
    ev.append(_mk(sub[m], "assorbimento", "long", "volume_sell"))
    # ASSORBIMENTO BUY su wick sup -> SHORT
    m = (sub["volume_buy"] >= SOGLIA) & (sub["price_level"] > sub["body_max"] + TICK/2)
    ev.append(_mk(sub[m], "assorbimento", "short", "volume_buy"))

    ev = pd.concat(ev, ignore_index=True)
    # un evento per (bar, famiglia, direzione): tieni il livello col volume maggiore
    ev = ev.sort_values("vol", ascending=False).drop_duplicates(["bar", "famiglia", "direzione"])
    return ev


def _mk(df, fam, dirz, volcol):
    if df.empty:
        return pd.DataFrame(columns=["bar", "giorno", "famiglia", "direzione", "level", "vol"])
    out = df[["bar", "giorno", "price_level"]].copy()
    out["famiglia"] = fam
    out["direzione"] = dirz
    out["level"] = df["price_level"].values
    out["vol"] = df[volcol].values
    return out[["bar", "giorno", "famiglia", "direzione", "level", "vol"]]


def simula_tutti(ev, m1):
    giorni = {}
    for g, d in m1.groupby("giorno"):
        d = d.sort_values("bar")
        giorni[g] = {
            "bars": list(d["bar"]),
            "pos": {b: i for i, b in enumerate(d["bar"])},
            "open": d["open"].values, "high": d["high"].values,
            "low": d["low"].values, "close": d["close"].values,
        }
    out = []
    for _, e in ev.iterrows():
        gd = giorni.get(e["giorno"])
        if gd is None or e["bar"] not in gd["pos"]:
            continue
        pos = gd["pos"][e["bar"]]
        r = _sim(gd, pos, e["direzione"])
        if r:
            out.append({**e.to_dict(), **r})
    return pd.DataFrame(out)


def _sim(gd, pos, dirz):
    o, h, l, c = gd["open"], gd["high"], gd["low"], gd["close"]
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
    if len(fh) == 0:
        return None
    if dirz == "long":
        s = np.where(fl <= stop)[0]; t = np.where(fh >= target)[0]
    else:
        s = np.where(fh >= stop)[0]; t = np.where(fl <= target)[0]
    si = s[0] if len(s) else 10**9
    ti = t[0] if len(t) else 10**9
    if si == 10**9 and ti == 10**9:
        esito = "no_result"; ex = c[-1]
    elif si <= ti:
        esito = "stop"; ex = stop
    else:
        esito = "target"; ex = target
    pnl = (ex - entry) if dirz == "long" else (entry - ex)
    return {"esito": esito, "pnl": pnl}


def stat(df, lab):
    n = len(df)
    if n == 0:
        print(f"  {lab:42} n=0"); return
    wr = 100*(df["esito"] == "target").mean()
    exp = df["pnl"].mean()
    g = df.loc[df["pnl"] > 0, "pnl"].sum(); ll = abs(df.loc[df["pnl"] < 0, "pnl"].sum())
    pf = g/ll if ll else float("inf")
    print(f"  {lab:42} n={n:5d}  win={wr:5.1f}%  exp={exp:+6.2f}pt ({exp*USD:+6.0f}USD)  PF={pf:.2f}")


if __name__ == "__main__":
    fp, m1 = carica()
    ev = costruisci_eventi(fp, m1)
    print(f"Eventi totali: {len(ev)}  (soglia volume/livello >= {SOGLIA})\n")
    res = simula_tutti(ev, m1)

    print("="*80)
    print("  INIZIATIVA vs ASSORBIMENTO  (target 2R, gross, senza filtro bias)")
    print("="*80)
    for fam in ["iniziativa", "assorbimento"]:
        sub = res[res["famiglia"] == fam]
        print(f"\n### {fam.upper()}")
        stat(sub, "tutti")
        for d in ["long", "short"]:
            stat(sub[sub["direzione"] == d], f"  direzione {d}")
        for lab, lo, hi in [("50-99", 50, 100), ("100-199", 100, 200), ("200-499", 200, 500), ("500+", 500, 10**9)]:
            stat(sub[(sub["vol"] >= lo) & (sub["vol"] < hi)], f"  size {lab}")
    res.to_csv(CARTELLA_DATI / "iniziativa_assorbimento.csv", index=False)
    print("\nSalvato: iniziativa_assorbimento.csv")
