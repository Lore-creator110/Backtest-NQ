# -*- coding: utf-8 -*-
"""
Script 41 - Punti decisionali IVB (max/min box 09:30-10:00) x CVD/delta
=======================================================================
Al PRIMO tocco del IVB high / IVB low dopo le 10:00 NY, si classifica la barra M1
con delta (effort) e chiusura (result):
  al IVB high:
     CONTINUAZIONE : close > IVB_high & delta>0            -> LONG
     ASSORBIMENTO  : close <= IVB_high & delta >= +D_STRONG -> SHORT (buy assorbito)
     ESAURIMENTO   : close <= IVB_high & delta <  +D_STRONG -> SHORT (no demand)
  al IVB low: simmetrico.
Si registra l'allineamento del CVD di sessione. Entry a chiusura, stop estremo, 2R.
"""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent.parent / "data"
FP = D / "footprint_m1_2024-08_2025-06.parquet"
M1 = D / "m1_con_vwap.parquet"
BIAS = D / "bias_giornaliera.csv"
TICK = 0.25; USD = 20.0
DOPO = "16:00"   # dopo la fine del box (10:00 NY)
FINE = "22:00"
TOL = 2.0; D_STRONG = 300; TARGET_R = 2.0; TF = "5min"


def carica():
    fp = pd.read_parquet(FP); fp["delta"] = fp["volume_buy"]-fp["volume_sell"]
    dbar = fp.groupby("bar_m1")["delta"].sum().rename("delta")
    m1 = pd.read_parquet(M1).reset_index().rename(columns={"ts_event":"bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    m1 = m1.merge(dbar, left_on="bar", right_index=True, how="left"); m1["delta"] = m1["delta"].fillna(0)
    m1 = m1.sort_values("bar")
    # aggrega a M5 per giorno
    rows = []
    for g, d in m1.groupby("giorno"):
        r = (d.set_index("bar").resample(TF, label="left", closed="left")
             .agg(open=("open","first"), high=("high","max"), low=("low","min"),
                  close=("close","last"), delta=("delta","sum")).dropna(subset=["open"]).reset_index())
        r["giorno"] = g; rows.append(r)
    m5 = pd.concat(rows, ignore_index=True)
    m5["t"] = m5["bar"].dt.time
    m5["cvd"] = m5.groupby("giorno")["delta"].cumsum()
    b = pd.read_csv(BIAS); b["giorno"] = pd.to_datetime(b["data"]).dt.date
    ivb = {r["giorno"]:(r["ivb_high"], r["ivb_low"]) for _,r in b.iterrows()}
    return m5, ivb


def sim(gd, pos, dirz):
    h,l,c = gd["high"],gd["low"],gd["close"]; close=c[pos]
    if dirz=="long":
        entry=close+TICK; risk=entry-l[pos]
        if risk<=0: return None
        stop=l[pos]-2*TICK; target=entry+TARGET_R*risk-TICK
    else:
        entry=close-TICK; risk=h[pos]-entry
        if risk<=0: return None
        stop=h[pos]+2*TICK; target=entry-TARGET_R*risk+TICK
    fh,fl=h[pos+1:],l[pos+1:]
    if len(fh)==0: return None
    if dirz=="long":
        s=np.where(fl<=stop)[0]; t=np.where(fh>=target)[0]
    else:
        s=np.where(fh>=stop)[0]; t=np.where(fl<=target)[0]
    si=s[0] if len(s) else 10**9; ti=t[0] if len(t) else 10**9
    esito="no_result" if (si==10**9 and ti==10**9) else ("stop" if si<=ti else "target")
    ex=c[-1] if esito=="no_result" else (stop if esito=="stop" else target)
    return {"esito":esito,"pnl":(ex-entry) if dirz=="long" else (entry-ex)}


def run():
    m1, ivb = carica()
    by_day = {g:d.sort_values("bar") for g,d in m1.groupby("giorno")}
    ev=[]
    for g,d in by_day.items():
        if g not in ivb: continue
        ivh, ivl = ivb[g]
        if pd.isna(ivh): continue
        w = d[(d["t"]>=pd.Timestamp(DOPO).time()) & (d["t"]<=pd.Timestamp(FINE).time())].reset_index(drop=True)
        hi=w["high"].values; lo=w["low"].values; cl=w["close"].values; dl=w["delta"].values; cvd=w["cvd"].values
        done_h=done_l=False
        for i in range(len(w)):
            if not done_h and hi[i] >= ivh - TOL:
                done_h=True
                if cl[i] > ivh:   tipo,dirz = "continuazione","long"
                elif dl[i] >= D_STRONG: tipo,dirz = "assorbimento","short"
                else: tipo,dirz = "esaurimento","short"
                ev.append((g, i, "IVBhigh", tipo, dirz, dl[i], cvd[i]))
            if not done_l and lo[i] <= ivl + TOL:
                done_l=True
                if cl[i] < ivl:   tipo,dirz = "continuazione","short"
                elif dl[i] <= -D_STRONG: tipo,dirz = "assorbimento","long"
                else: tipo,dirz = "esaurimento","long"
                ev.append((g, i, "IVBlow", tipo, dirz, dl[i], cvd[i]))
            if done_h and done_l: break
    evdf=pd.DataFrame(ev, columns=["giorno","idx","livello","tipo","direzione","delta","cvd"])
    res=[]
    for g,grp in evdf.groupby("giorno"):
        d=by_day[g]
        w=d[(d["t"]>=pd.Timestamp(DOPO).time()) & (d["t"]<=pd.Timestamp(FINE).time())].reset_index(drop=True)
        gd={"high":w["high"].values,"low":w["low"].values,"close":w["close"].values}
        for _,e in grp.iterrows():
            o=sim(gd,int(e["idx"]),e["direzione"])
            if o:
                aligned = (e["cvd"]>0 and e["direzione"]=="long") or (e["cvd"]<0 and e["direzione"]=="short")
                res.append({**e.to_dict(),**o,"cvd_align":aligned})
    res=pd.DataFrame(res)
    report(res)
    res.to_csv(D/"ivb_cvd_m5.csv", index=False)


def stat(s,lab):
    n=len(s)
    if n==0: print(f"  {lab:26} n=0"); return
    win=100*(s["esito"]=="target").mean()
    g=s.loc[s["pnl"]>0,"pnl"].sum(); l=abs(s.loc[s["pnl"]<0,"pnl"].sum())
    pf=g/l if l else float("inf"); net=s["pnl"].mean()*USD-5
    print(f"  {lab:26} n={n:4d}  win={win:5.1f}%  PF={pf:5.2f}  net={net:+6.0f}USD")


def report(res):
    print("="*68)
    print("  PUNTI DECISIONALI IVB x CVD/DELTA  (primo tocco, M5, 2R, gross-5USD)")
    print("="*68)
    if res.empty: print("nessun evento"); return
    for tp in ["continuazione","assorbimento","esaurimento"]:
        s=res[res["tipo"]==tp]
        print(f"\n### {tp.upper()}")
        stat(s,"tutti")
        for dd in ["long","short"]:
            stat(s[s["direzione"]==dd], f"  {dd}")
        stat(s[s["cvd_align"]], "  + CVD allineato")
    print("\n### tutti gli eventi")
    stat(res,"tutti")


if __name__ == "__main__":
    run()
