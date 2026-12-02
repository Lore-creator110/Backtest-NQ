"""
Script 46 - Classificazione degli SHAPE del volume profile di sessione (15:30-22:00 IT)
Produce data/shape_profili.csv (una riga per giorno) e data/shape_esempi.json (profili reali
di esempio + percorso M5 + statistiche per shape) per la pagina esplicativa.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).parent.parent / "data"
BIN = 5.0
S0, S1 = "15:30", "22:00"

fp = pd.read_parquet(D / "footprint_m1_2024-08_2025-06.parquet", columns=["bar_m1","price_level","volume"])
t = fp["bar_m1"].dt.time
fp = fp[(t >= pd.Timestamp(S0).time()) & (t < pd.Timestamp(S1).time())].copy()
fp["giorno"] = fp["bar_m1"].dt.date
fp["bin"] = (fp["price_level"] // BIN) * BIN
prof = fp.groupby(["giorno","bin"])["volume"].sum().reset_index()

m1 = pd.read_parquet(D / "m1_full_day.parquet")
tt = m1["bar"].dt.time
ses = m1[(tt >= pd.Timestamp(S0).time()) & (tt < pd.Timestamp(S1).time())].copy()
ses["giorno"] = ses["bar"].dt.date
ohlc = ses.groupby("giorno").agg(open=("open","first"), high=("high","max"), low=("low","min"), close=("close","last"))

def smooth(v, k=5):
    ker = np.ones(k)/k
    return np.convolve(v, ker, mode="same")

def va_70(px, vol):
    tot = vol.sum(); i = int(np.argmax(vol)); lo = hi = i; acc = vol[i]
    while acc < 0.7*tot:
        up = vol[hi+1] if hi+1 < len(vol) else -1
        dn = vol[lo-1] if lo-1 >= 0 else -1
        if up >= dn: hi += 1; acc += up
        else: lo -= 1; acc += dn
    return px[lo], px[hi], px[i]

def peaks(v):
    s = smooth(v); n = len(s); mx = s.max()
    cand = [i for i in range(1,n-1) if s[i] >= s[i-1] and s[i] >= s[i+1] and s[i] >= 0.45*mx]
    # unisci picchi vicini (< 12% del range)
    out = []
    for i in cand:
        if out and (i - out[-1]) < max(3, 0.12*n):
            if s[i] > s[out[-1]]: out[-1] = i
        else: out.append(i)
    # richiedi valle tra picchi
    good = [out[0]] if out else []
    for j in range(1, len(out)):
        a, b = good[-1], out[j]
        valley = s[a:b+1].min()
        if valley <= 0.6*min(s[a], s[b]): good.append(b)
        elif s[b] > s[a]: good[-1] = b
    return good, s

rows = []; profiles = {}
for g, d in prof.groupby("giorno"):
    if g not in ohlc.index: continue
    d = d.sort_values("bin"); px = d["bin"].values; vol = d["volume"].values.astype(float)
    # riempi bin vuoti
    full = np.arange(px.min(), px.max()+BIN, BIN); v = np.zeros(len(full))
    v[((px-px.min())/BIN).astype(int)] = vol
    if len(full) < 8: continue
    val, vah, poc = va_70(full, v)
    o = ohlc.loc[g]; rng = o.high - o.low
    pocpos = (poc - o.low)/rng if rng else 0.5
    pk, s = peaks(v)
    flat = v.max()/v.mean()
    va_frac = (vah - val + BIN)/rng if rng else 1
    rows.append(dict(giorno=g, open=o.open, high=o.high, low=o.low, close=o.close, rng=rng,
                     poc=poc, vah=vah, val=val, pocpos=pocpos, npeaks=len(pk), flat=flat, va_frac=va_frac,
                     peak_pos=json.dumps([round((full[i]-o.low)/rng,2) for i in pk])))
    profiles[str(g)] = (full.tolist(), v.tolist())

json.dump(profiles, open(D/"shape_profiles_raw.json","w"))
df = pd.DataFrame(rows).sort_values("giorno").reset_index(drop=True)
flat_lo = df["flat"].quantile(0.25)
def classify(r):
    if r.npeaks >= 2:
        return "B"
    if r.flat <= flat_lo and r.va_frac >= df["va_frac"].quantile(0.6):
        return "I"
    if r.pocpos >= 0.62: return "P"
    if r.pocpos <= 0.38: return "b"
    return "D"
df["shape"] = df.apply(classify, axis=1)
# posizione della chiusura e statistiche giorno dopo
df["close_pos"] = (df.close - df.low)/df.rng
df["close_vs_poc"] = np.where(df.close > df.poc, "sopra", "sotto")
df["dir_day"] = np.where(df.close > df.open, "up", "down")
nxt = df.shift(-1)
df["next_open_vs_va"] = np.where(nxt.open > df.vah, "sopra VA", np.where(nxt.open < df.val, "sotto VA", "dentro VA"))
df["next_break_high"] = nxt.high > df.high
df["next_break_low"] = nxt.low < df.low
df["next_poc_dir"] = np.where(nxt.poc > df.poc, "su", np.where(nxt.poc < df.poc, "giu", "uguale"))
df["next_rng_ratio"] = nxt.rng/df.rng
df["next_close_vs_today_poc"] = np.where(nxt.close > df.poc, "sopra", "sotto")
df.iloc[:-1].to_csv(D / "shape_profili.csv", index=False)

print(df.shape[0], "giorni"); print(df["shape"].value_counts())
stats = {}
for sh, s in df.iloc[:-1].groupby("shape"):
    stats[sh] = dict(n=int(len(s)), pct=round(100*len(s)/len(df),1),
        pocpos=round(s.pocpos.mean(),2), va_frac=round(s.va_frac.mean(),2), rng=round(s.rng.mean(),0),
        close_sopra_poc=round(100*(s.close_vs_poc=="sopra").mean(),0),
        close_pos=round(s.close_pos.mean(),2),
        up_day=round(100*(s.dir_day=="up").mean(),0),
        next_open=s.next_open_vs_va.value_counts(normalize=True).round(2).to_dict(),
        next_break_high=round(100*s.next_break_high.mean(),0), next_break_low=round(100*s.next_break_low.mean(),0),
        next_poc_su=round(100*(s.next_poc_dir=="su").mean(),0),
        next_rng_ratio=round(s.next_rng_ratio.median(),2),
        next_close_sopra_poc=round(100*(s.next_close_vs_today_poc=="sopra").mean(),0))
    print(sh, stats[sh])
# per P e b: la coda (tail) e dove chiude
# esempi: scegli i giorni piu' "puri" per shape
ex = {}
def pick(sh, key, n=2):
    s = df[df["shape"]==sh].copy(); s = s.sort_values(key(s)).head(n) if callable(key) else s
    return s
sel = {
 "D": df[(df["shape"]=="D")].assign(k=lambda s: (s.pocpos-0.5).abs() + (s.va_frac-0.5).abs()).sort_values("k").head(2),
 "P": df[(df["shape"]=="P")].sort_values("pocpos", ascending=False).head(2),
 "b": df[(df["shape"]=="b")].sort_values("pocpos").head(2),
 "B": df[(df["shape"]=="B")].sort_values("flat", ascending=False).head(2),
 "I": df[(df["shape"]=="I")].sort_values("flat").head(2),
}
m5 = ses.set_index("bar").groupby("giorno").resample("5min").agg(close=("close","last")).dropna().reset_index()
for sh, s in sel.items():
    ex[sh] = []
    for _, r in s.iterrows():
        g = str(r.giorno); px, v = profiles[g]
        path = m5[m5.giorno==r.giorno]
        ex[sh].append(dict(giorno=g, open=r.open, high=r.high, low=r.low, close=r.close, poc=r.poc, vah=r.vah, val=r.val,
                           bins=[[p, round(x)] for p,x in zip(px, v)],
                           path=[[b.strftime("%H:%M"), round(c,2)] for b,c in zip(path.bar, path.close)],
                           next_open=float(nxt.loc[r.name,"open"]) if not np.isnan(nxt.loc[r.name,"open"]) else None,
                           next_high=float(nxt.loc[r.name,"high"]) if not np.isnan(nxt.loc[r.name,"high"]) else None,
                           next_low=float(nxt.loc[r.name,"low"]) if not np.isnan(nxt.loc[r.name,"low"]) else None,
                           next_close=float(nxt.loc[r.name,"close"]) if not np.isnan(nxt.loc[r.name,"close"]) else None))
json.dump(dict(stats=stats, esempi=ex, soglie=dict(bin=BIN, flat_lo=round(flat_lo,2), va_frac_hi=round(df["va_frac"].quantile(0.6),2))),
          open(D / "shape_esempi.json","w"), default=float)
print("ok")
