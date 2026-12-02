# -*- coding: utf-8 -*-
"""
Script 43 - Classificatore giornata: DIREZIONALE vs ROTAZIONALE
===============================================================
Metriche per giorno (sessione NY 15:30-22:00 IT):
  - efficiency ratio  = |close-open| / somma|variazioni M5|   (alto = trend)
  - estensione        = day_range / ivb_range                 (quanto va oltre il box)
  - close_pos         = (close-low)/(high-low)                (near estremo = trend)
  - vwap_crossings    = n. attraversamenti del VWAP (M5)      (molti = rotazione)
Versione EARLY: le stesse calcolate solo fino alle 17:00 IT (11:00 NY, ~1h post-open).
Verifica routing: PF del fade (sweep_wick wick>=70) e della continuazione
(anchored_vp_breakout) nei giorni ROT vs TREND.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
M1 = D / "m1_con_vwap.parquet"
BIAS = D / "bias_giornaliera.csv"
OPEN_T, EARLY_T, END_T = "15:30", "17:00", "22:00"

m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event":"bar"})
m1["giorno"] = pd.to_datetime(m1["data"]).dt.date; m1["t"] = m1["bar"].dt.time
m1 = m1[(m1["t"]>=pd.Timestamp(OPEN_T).time()) & (m1["t"]<=pd.Timestamp(END_T).time())].sort_values("bar")
b = pd.read_csv(BIAS); b["giorno"]=pd.to_datetime(b["data"]).dt.date
ivb = {r["giorno"]:(r["ivb_high"],r["ivb_low"]) for _,r in b.iterrows()}

def metr(d):
    if len(d)<3: return None
    o=d["open"].iloc[0]; c=d["close"].iloc[-1]; hi=d["high"].max(); lo=d["low"].min()
    m5=d.set_index("bar").resample("5min").agg(close=("close","last"),vwap=("vwap","last")).dropna()
    path=m5["close"].diff().abs().sum()
    eff=abs(c-o)/path if path>0 else 0
    close_pos=(c-lo)/(hi-lo) if hi>lo else .5
    sign=np.sign(m5["close"]-m5["vwap"]); cross=int((sign.diff().abs()>0).sum())
    return dict(open=o,close=c,hi=hi,lo=lo,rng=hi-lo,eff=eff,close_pos=close_pos,cross=cross)

rows=[]
for g,d in m1.groupby("giorno"):
    if g not in ivb or pd.isna(ivb[g][0]): continue
    ivh,ivl=ivb[g]; ivr=ivh-ivl
    full=metr(d)
    early=metr(d[d["t"]<=pd.Timestamp(EARLY_T).time()])
    if full is None or early is None: continue
    rows.append(dict(giorno=g, ivb_range=ivr,
        ext=full["rng"]/ivr if ivr>0 else np.nan, eff=full["eff"], close_pos=full["close_pos"], cross=full["cross"],
        eff_early=early["eff"], ext_early=early["rng"]/ivr if ivr>0 else np.nan, cross_early=early["cross"]))
df=pd.DataFrame(rows)

# tipo giornata via TERZILI dell'efficiency ratio (relativo: intraday e' sempre basso)
q33,q67=df["eff"].quantile([.33,.67])
df["tipo"]=np.where(df["eff"]>=q67,"TREND",np.where(df["eff"]<=q33,"ROTAZ","MISTA"))
print(f"[soglie efficiency: ROTAZ<= {q33:.2f} < MISTA < {q67:.2f} <=TREND]")

print("="*68); print("  CLASSIFICATORE GIORNATA (n=%d giorni)"%len(df)); print("="*68)
print("\nDistribuzione tipi:", df["tipo"].value_counts().to_dict())
print("\n-- Metriche medie per tipo (fine giornata) --")
print(f"  {'tipo':7} {'eff':>6} {'ext(day/ivb)':>13} {'close_pos':>10} {'vwap_cross':>11}")
for t in ["TREND","MISTA","ROTAZ"]:
    s=df[df["tipo"]==t]
    print(f"  {t:7} {s['eff'].mean():6.2f} {s['ext'].mean():13.2f} {s['close_pos'].mean():10.2f} {s['cross'].mean():11.1f}")

print("\n-- Versione EARLY (fino alle 11:00 NY) media per tipo di fine giornata --")
print(f"  {'tipo':7} {'eff_early':>9} {'ext_early':>9} {'cross_early':>11}")
for t in ["TREND","MISTA","ROTAZ"]:
    s=df[df["tipo"]==t]
    print(f"  {t:7} {s['eff_early'].mean():9.2f} {s['ext_early'].mean():9.2f} {s['cross_early'].mean():11.1f}")

# quantili utili come soglie
print("\n-- Soglie pratiche (quantili su tutti i giorni) --")
for col,lab in [("ivb_range","IVB range (punti)"),("eff_early","efficiency early"),
                ("ext_early","estensione early"),("cross_early","vwap cross early")]:
    q=df[col].quantile([.33,.5,.67]).round(2).tolist()
    print(f"  {lab:22} 33%={q[0]}  mediana={q[1]}  67%={q[2]}")

# ---- routing: PF dei due setup per tipo giornata ----
def pf_by_type(csv, filt=None, lab="", ec="esito", pc="pnl"):
    p=D/csv
    if not p.exists(): print(f"  [{csv} assente]"); return
    r=pd.read_csv(p); r["giorno"]=pd.to_datetime(r["giorno"]).dt.date
    if filt is not None: r=r[filt(r)]
    r=r.merge(df[["giorno","tipo"]],on="giorno",how="left")
    print(f"\n  {lab}")
    for t in ["ROTAZ","MISTA","TREND"]:
        s=r[r["tipo"]==t]
        if len(s)==0: print(f"    {t:7} n=0"); continue
        g=s.loc[s[pc]>0,pc].sum(); l=abs(s.loc[s[pc]<0,pc].sum())
        pf=g/l if l else 99; win=100*(s[ec]=='target').mean()
        print(f"    {t:7} n={len(s):4d}  win={win:4.1f}%  PF={pf:.2f}")

print("\n" + "="*68); print("  ROUTING - il setto giusto nel giorno giusto?"); print("="*68)
pf_by_type("sweep_wick.csv", lambda r:r["tot_wick"]>=0.70, "FADE (assorbimento VAH/VAL, wick>=70) per tipo:")
pf_by_type("anchored_vp_breakout.csv", lambda r:r["famiglia"]=="iniziativa",
           "CONTINUAZIONE (VP ancorato, iniziativa) per tipo:", ec="2R_esito", pc="2R_pnl")
