"""
Script 47 - Classificazione finale degli shape + esempi reali + statistiche (usa output script 46)
"""
import json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
prof = json.load(open(D/"shape_profiles_raw.json")); df = pd.read_csv(D/"shape_profili.csv")
m1 = pd.read_parquet(D/"m1_full_day.parquet"); tt = m1["bar"].dt.time
ses = m1[(tt >= pd.Timestamp("15:30").time()) & (tt < pd.Timestamp("22:00").time())].copy()
ses["giorno"] = ses["bar"].dt.date.astype(str)
def smooth(v,k=7): return np.convolve(v,np.ones(k)/k,mode="same")
def peaks(v, thr=0.5, sep=0.2, valley=0.5):
    s=smooth(v); n=len(s); mx=s.max()
    cand=[i for i in range(1,n-1) if s[i]>=s[i-1] and s[i]>=s[i+1] and s[i]>=thr*mx]
    out=[]
    for i in cand:
        if out and (i-out[-1])<max(3,sep*n):
            if s[i]>s[out[-1]]: out[-1]=i
        else: out.append(i)
    good=[out[0]] if out else []; vr=1.0
    for j in range(1,len(out)):
        a,b=good[-1],out[j]; vmin=s[a:b+1].min(); ratio=vmin/min(s[a],s[b])
        if ratio<=valley: good.append(b); vr=min(vr,ratio)
        elif s[b]>s[a]: good[-1]=b
    return good, vr
med_rng = df.rng.median()
rows=[]
for _,r in df.iterrows():
    px,v = prof[r.giorno]; v=np.array(v); n=len(v); thr=0.25*v.max()
    pk,vr = peaks(v)
    lo=0
    for x in v:
        if x<thr: lo+=1
        else: break
    hi=0
    for x in v[::-1]:
        if x<thr: hi+=1
        else: break
    d = ses[ses.giorno==r.giorno]
    th = d.loc[d.high.idxmax(),"bar"]; tl = d.loc[d.low.idxmin(),"bar"]
    mins = lambda t: (t.hour-15)*60 + t.minute - 30
    rows.append(dict(npk=len(pk), valley=vr, lo_tail=lo/n, hi_tail=hi/n, t_high=mins(th), t_low=mins(tl),
                     open_pos=(r.open-r.low)/r.rng))
X = pd.concat([df, pd.DataFrame(rows)], axis=1)
def cls(r):
    if r.npk>=2: return "B"
    if r.flat<=2.6 and r.va_frac>=0.55 and r.rng>=1.1*med_rng: return "I"
    if r.pocpos>=0.6 and r.lo_tail>=0.2: return "P"
    if r.pocpos<=0.4 and r.hi_tail>=0.2: return "b"
    return "D"
X["shape"]=X.apply(cls,axis=1)
nbars = ses.groupby("giorno").size()
X["nbars"] = X.giorno.map(nbars)
full = X[X.nbars >= 380]
X.to_csv(D/"shape_profili_classificati.csv", index=False)
print(X["shape"].value_counts())
stats={}
for sh,s in X.groupby("shape"):
    stats[sh]=dict(n=int(len(s)), pct=round(100*len(s)/len(X),1), pocpos=round(s.pocpos.mean(),2),
        va_frac=round(s.va_frac.mean(),2), rng=int(s.rng.mean()), rng_med_all=int(med_rng),
        open_pos=round(s.open_pos.mean(),2), close_pos=round(s.close_pos.mean(),2),
        t_high=int(s.t_high.median()), t_low=int(s.t_low.median()),
        up_day=int(round(100*(s.dir_day=="up").mean())),
        close_sopra_poc=int(round(100*(s.close_vs_poc=="sopra").mean())),
        next_open={k:int(round(100*v)) for k,v in s.next_open_vs_va.value_counts(normalize=True).items()},
        next_break_high=int(round(100*s.next_break_high.mean())), next_break_low=int(round(100*s.next_break_low.mean())),
        next_poc_su=int(round(100*(s.next_poc_dir=="su").mean())), next_rng_ratio=round(s.next_rng_ratio.median(),2),
        next_close_sopra_poc=int(round(100*(s.next_close_vs_today_poc=="sopra").mean())))
    print(sh, stats[sh])
sel = {
 "D": full[full["shape"]=="D"].assign(k=lambda s:(s.pocpos-0.5).abs()*2+(s.va_frac-0.45).abs()+s.lo_tail+s.hi_tail+(s.npk-1)).sort_values("k").head(2),
 "P": full[full["shape"]=="P"].assign(k=lambda s:s.lo_tail+s.pocpos-s.hi_tail).sort_values("k",ascending=False).head(2),
 "b": full[full["shape"]=="b"].assign(k=lambda s:s.hi_tail-s.pocpos-s.lo_tail).sort_values("k",ascending=False).head(2),
 "B": full[full["shape"]=="B"].sort_values("valley").head(2),
 "I": full[full["shape"]=="I"].assign(k=lambda s:s.flat-s.rng/med_rng).sort_values("k").head(2),
}
m5 = ses.set_index("bar").resample("5min").agg(close=("close","last"),high=("high","max"),low=("low","min")).dropna().reset_index()
m5["giorno"]=m5["bar"].dt.date.astype(str)
days = list(X.giorno)
ex={}
for sh,s in sel.items():
    ex[sh]=[]
    for _,r in s.iterrows():
        px,v=prof[r.giorno]; p=m5[m5.giorno==r.giorno]
        i=days.index(r.giorno); nd = days[i+1] if i+1<len(days) else None
        e=dict(giorno=r.giorno, open=r.open, high=r.high, low=r.low, close=r.close, poc=r.poc, vah=r.vah, val=r.val,
               bins=[[a,int(b)] for a,b in zip(px,v)],
               path=[[b.strftime("%H:%M"), round(c,2), round(h,2), round(l,2)] for b,c,h,l in zip(p.bar,p.close,p.high,p.low)])
        if nd:
            pn=m5[m5.giorno==nd]; rn=X[X.giorno==nd].iloc[0]
            e["next"]=dict(giorno=nd, open=rn.open, high=rn.high, low=rn.low, close=rn.close, poc=rn.poc, vah=rn.vah, val=rn.val,
                           path=[[b.strftime("%H:%M"), round(c,2), round(h,2), round(l,2)] for b,c,h,l in zip(pn.bar,pn.close,pn.high,pn.low)],
                           bins=[[a,int(b)] for a,b in zip(*prof[nd])])
        ex[sh].append(e); print(sh, r.giorno, "->", nd)
json.dump(dict(stats=stats, esempi=ex), open(D/"shape_esempi.json","w"), default=float)
