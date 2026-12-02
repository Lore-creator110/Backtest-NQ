"""
Script 45 - M1 OHLCV su tutta la giornata (00:00-23:59 IT) dal DBN annuale
Serve per i VWAP ancorati a 00:00 e per il VWAP "standard" (reset 23:00 IT = 17:00 NY).
"""
import time
from pathlib import Path
import numpy as np, pandas as pd, databento as db
D = Path(__file__).parent.parent / "data"
FILE_IN = D / "NQ_TRADES_2024-08-01_2025-06-01.dbn.zst"
OUT = D / "m1_full_day.parquet"
def main():
    t0=time.time(); store=db.DBNStore.from_file(FILE_IN)
    keys=[]; o=[]; h=[]; l=[]; c=[]; v=[]; pv=[]
    cur=None; n=0
    for r in store:
        n+=1
        k=r.ts_event//60_000_000_000
        p=r.price; s=r.size
        if k!=cur:
            if cur is not None:
                keys.append(cur); o.append(bo); h.append(bh); l.append(bl); c.append(bc); v.append(bv); pv.append(bpv)
            cur=k; bo=p; bh=p; bl=p; bc=p; bv=s; bpv=p*s
        else:
            if p>bh: bh=p
            if p<bl: bl=p
            bc=p; bv+=s; bpv+=p*s
        if n%10_000_000==0: print(f"  {n:,} {time.time()-t0:.0f}s", flush=True)
    keys.append(cur); o.append(bo); h.append(bh); l.append(bl); c.append(bc); v.append(bv); pv.append(bpv)
    df=pd.DataFrame({"k":keys,"open":o,"high":h,"low":l,"close":c,"volume":v,"pv":pv})
    df["bar"]=pd.to_datetime(df["k"]*60,unit="s",utc=True).dt.tz_convert("Europe/Rome")
    for col in ["open","high","low","close"]: df[col]=df[col].astype("float64")*1e-9
    df["pv"]=df["pv"].astype("float64")*1e-9
    df=df[["bar","open","high","low","close","volume","pv"]]
    df.to_parquet(OUT); print(f"salvato {len(df):,} barre M1 in {time.time()-t0:.0f}s")
if __name__=="__main__": main()
