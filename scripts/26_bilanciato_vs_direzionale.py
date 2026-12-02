# -*- coding: utf-8 -*-
"""
Script 26 - L'assorbimento a VAH/VAL su giornate BILANCIATE vs DIREZIONALI
==========================================================================
La strategia e' mean-reversion: fada la VAH/VAL. Qui testo dove funziona:
 (1) trade CON-TREND vs CONTRO-TREND rispetto alla bias IVB del giorno
 (2) giornate BILANCIATE vs DIREZIONALI (posizione della chiusura nel range)
Uso il punto operativo validato: wick totale >= 0.70.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
USD = 20.0; COMM = 5.0
WICK_TH = 0.70
SESS_START, SESS_END = "15:30", "22:00"

ev = pd.read_csv(D / "sweep_wick.csv")
ev["giorno"] = pd.to_datetime(ev["giorno"]).dt.date

bias = pd.read_csv(D / "bias_giornaliera.csv")
bias["giorno"] = pd.to_datetime(bias["data"]).dt.date
bias = bias[["giorno", "bias"]]

m1 = pd.read_parquet(D / "m1_con_vwap.parquet").reset_index().rename(columns={"ts_event": "bar"})
m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
m1["t"] = m1["bar"].dt.time
m1 = m1[(m1["t"] >= pd.Timestamp(SESS_START).time()) & (m1["t"] <= pd.Timestamp(SESS_END).time())]

# OHLC di sessione + tipo giornata (posizione chiusura nel range)
rows = []
for g, d in m1.sort_values("bar").groupby("giorno"):
    hi, lo = d["high"].max(), d["low"].min()
    cl = d["close"].iloc[-1]
    pos = (cl - lo) / (hi - lo) if hi > lo else 0.5
    if pos >= 0.80:
        tipo = "direzionale_su"
    elif pos <= 0.20:
        tipo = "direzionale_giu"
    else:
        tipo = "bilanciata"
    rows.append({"giorno": g, "close_pos": pos, "tipo_giornata": tipo})
giorni = pd.DataFrame(rows)

df = ev.merge(bias, on="giorno", how="left").merge(giorni, on="giorno", how="left")
df = df[df["tot_wick"] >= WICK_TH].copy()

# con-trend / contro-trend rispetto alla bias
def vs_bias(r):
    if r["bias"] not in ("long", "short"):
        return "no_bias"
    return "con_trend" if r["direzione"] == r["bias"] else "contro_trend"
df["vs_bias"] = df.apply(vs_bias, axis=1)

# la giornata e' direzionale a favore del trade?
def giorno_vs_trade(r):
    t = r["tipo_giornata"]
    if t == "bilanciata":
        return "bilanciata"
    dir_giorno = "long" if t == "direzionale_su" else "short"
    return "dir_a_favore" if dir_giorno == r["direzione"] else "dir_contro"
df["giornata"] = df.apply(giorno_vs_trade, axis=1)


def stat(s, lab):
    n = len(s)
    if n == 0:
        print(f"  {lab:26} n=0"); return
    win = 100*(s["esito"] == "target").mean()
    g = s.loc[s["pnl"] > 0, "pnl"].sum(); l = abs(s.loc[s["pnl"] < 0, "pnl"].sum())
    pf = g/l if l else float("inf")
    net = s["pnl"].mean()*USD - COMM
    print(f"  {lab:26} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


print("="*70)
print(f"  ASSORBIMENTO VAH/VAL (wick>=70%)  -  {len(df)} eventi")
print("="*70)

print("\n### (1) rispetto alla BIAS IVB del giorno")
stat(df, "TUTTI")
for k in ["con_trend", "contro_trend", "no_bias"]:
    stat(df[df["vs_bias"] == k], k)
print("\n  dettaglio direzione x bias:")
for d in ["long", "short"]:
    for k in ["con_trend", "contro_trend"]:
        stat(df[(df["direzione"] == d) & (df["vs_bias"] == k)], f"{d} {k}")

print("\n### (2) tipo di GIORNATA (chiusura nel range di sessione)")
for k in ["bilanciata", "direzionale_su", "direzionale_giu"]:
    stat(df[df["tipo_giornata"] == k], k)

print("\n### (3) la giornata direzionale e' PRO o CONTRO il trade?")
for k in ["bilanciata", "dir_a_favore", "dir_contro"]:
    stat(df[df["giornata"] == k], k)

df.to_csv(D / "bilanciato_vs_direzionale.csv", index=False)
print("\nSalvato: bilanciato_vs_direzionale.csv")
