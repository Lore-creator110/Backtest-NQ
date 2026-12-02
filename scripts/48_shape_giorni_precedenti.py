"""
Script 48 - Cosa fa il mercato rispetto al profilo dei GIORNI PRECEDENTI
Usa data/shape_profili_classificati.csv (script 47), shape_profiles_raw.json e m1_full_day.parquet.
Output: data/shape_prev_day.json (statistiche) per l'Atlante.
"""
import json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
X = pd.read_csv(D/"shape_profili_classificati.csv").sort_values("giorno").reset_index(drop=True)
X = X[X.nbars >= 380].reset_index(drop=True)           # solo sessioni complete
prof = json.load(open(D/"shape_profiles_raw.json"))
m1 = pd.read_parquet(D/"m1_full_day.parquet"); tt = m1["bar"].dt.time
ses = m1[(tt >= pd.Timestamp("15:30").time()) & (tt < pd.Timestamp("22:00").time())].copy()
ses["g"] = ses["bar"].dt.date.astype(str)
S = {g: d for g, d in ses.groupby("g")}
ORDER = ["D","P","b","B","I"]
out = {}

# ---------- A) matrice di transizione ----------
tr = pd.crosstab(X["shape"].shift(1), X["shape"]).reindex(index=ORDER, columns=ORDER).fillna(0).astype(int)
out["transizione"] = {"ordine": ORDER, "conteggi": tr.values.tolist(),
                      "righe_pct": (tr.div(tr.sum(axis=1), axis=0)*100).round(0).fillna(0).values.tolist()}

# ---------- helper per giorno t rispetto a t-1 ----------
rows = []
for i in range(1, len(X)):
    y = X.iloc[i-1]; t = X.iloc[i]
    d = S.get(t.giorno)
    if d is None: continue
    o = t.open; rng_y = y.high - y.low
    loc = "sopra VA" if o > y.vah else ("sotto VA" if o < y.val else "dentro VA")
    gap_pts = o - y.close
    hi, lo, cl = d.high.values, d.low.values, d.close.values
    touched = lambda lvl: bool((lo <= lvl).any() and (hi >= lvl).any())
    # tocco POC / VAH / VAL / high / low di ieri
    t_poc = touched(y.poc); t_vah = touched(y.vah); t_val = touched(y.val); t_h = touched(y.high); t_l = touched(y.low)
    # regola 80%: apre fuori VA, rientra e accetta (2 chiusure M15 consecutive dentro) -> attraversa tutta la VA?
    r80 = None; r80_m5 = None
    if loc != "dentro VA":
        m15 = d.set_index("bar").resample("15min").agg(close=("close","last"),high=("high","max"),low=("low","min")).dropna()
        inside = ((m15.close <= y.vah) & (m15.close >= y.val)).values
        acc = None
        for k in range(1, len(inside)):
            if inside[k] and inside[k-1]: acc = k; break
        if acc is not None:
            after = m15.iloc[acc+1:]
            target = y.val if loc == "sopra VA" else y.vah
            r80 = bool((after.low <= target).any()) if loc == "sopra VA" else bool((after.high >= target).any())
        m5 = d.set_index("bar").resample("5min").agg(close=("close","last"),high=("high","max"),low=("low","min")).dropna()
        ins5 = ((m5.close <= y.vah) & (m5.close >= y.val)).values
        acc5 = next((k for k in range(len(ins5)) if ins5[k]), None)
        if acc5 is not None:
            after = m5.iloc[acc5+1:]
            r80_m5 = bool((after.low <= y.val).any()) if loc == "sopra VA" else bool((after.high >= y.vah).any())
    # riempimento coda (P: coda sotto VAL; b: coda sopra VAH)
    tail_fill = None; tail_full = None
    if y["shape"] == "P" and (y.val - y.low) > 0:
        depth = max(0.0, y.val - d.low.min()); tail_fill = min(1.0, depth/(y.val - y.low)); tail_full = bool(d.low.min() <= y.low)
    if y["shape"] == "b" and (y.high - y.vah) > 0:
        depth = max(0.0, d.high.max() - y.vah); tail_fill = min(1.0, depth/(y.high - y.vah)); tail_full = bool(d.high.max() >= y.high)
    # relazione di valore oggi vs ieri (Dalton)
    if t.val > y.vah: rel = "valore più alto (fuori)"
    elif t.vah < y.val: rel = "valore più basso (fuori)"
    elif t.val >= y.val and t.vah <= y.vah: rel = "dentro (più stretto)"
    elif t.val <= y.val and t.vah >= y.vah: rel = "esterno (più largo)"
    elif t.poc > y.poc: rel = "sovrapposto, più alto"
    else: rel = "sovrapposto, più basso"
    # dove chiude oggi rispetto alla VA di ieri
    cl_loc = "sopra VA" if t.close > y.vah else ("sotto VA" if t.close < y.val else "dentro VA")
    # gap: se apre fuori VA, torna al close di ieri?
    gap_fill = bool((lo <= y.close).any() and (hi >= y.close).any()) if abs(gap_pts) > 0 else None
    rows.append(dict(giorno=t.giorno, y_shape=y["shape"], t_shape=t["shape"], open_loc=loc, gap=gap_pts, gap_abs=abs(gap_pts)/rng_y,
                     t_poc=t_poc, t_vah=t_vah, t_val=t_val, t_h=t_h, t_l=t_l, r80=r80, r80_m5=r80_m5,
                     tail_fill=tail_fill, tail_full=tail_full, rel=rel, cl_loc=cl_loc, gap_fill=gap_fill,
                     up=(t.close > t.open), rng_ratio=t.rng/y.rng, close_vs_ypoc=("sopra" if t.close > y.poc else "sotto"),
                     y_close_pos=y.close_pos))
R = pd.DataFrame(rows)
R.to_csv(D/"shape_prev_day_rows.csv", index=False)

def pc(s): return int(round(100*s.mean())) if len(s) else None
# ---------- B) apertura vs VA di ieri × shape di ieri ----------
B = {}
for sh in ORDER:
    s = R[R.y_shape == sh]; B[sh] = {}
    for loc in ["sopra VA","dentro VA","sotto VA"]:
        q = s[s.open_loc == loc]
        B[sh][loc] = dict(n=int(len(q)), tocca_poc=pc(q.t_poc), chiude_sopra_poc=pc(q.close_vs_ypoc=="sopra"),
                          chiude=q.cl_loc.value_counts(normalize=True).mul(100).round(0).astype(int).to_dict() if len(q) else {})
out["apertura"] = B
# globale
G = {}
for loc in ["sopra VA","dentro VA","sotto VA"]:
    q = R[R.open_loc == loc]
    G[loc] = dict(n=int(len(q)), pct=int(round(100*len(q)/len(R))), tocca_poc=pc(q.t_poc), tocca_vah=pc(q.t_vah), tocca_val=pc(q.t_val),
                  chiude=q.cl_loc.value_counts(normalize=True).mul(100).round(0).astype(int).to_dict(),
                  gap_fill=pc(q.gap_fill.dropna()) if loc != "dentro VA" else None)
out["apertura_globale"] = G
# ---------- C) regola 80% ----------
q = R[R.r80.notna()]; q5 = R[R.r80_m5.notna()]
fuori = R[R.open_loc != "dentro VA"]
out["regola80"] = dict(aperture_fuori=int(len(fuori)), rientra_accetta_m15=int(len(q)), pct_rientra=int(round(100*len(q)/len(fuori))),
                       attraversa=pc(q.r80), n5=int(len(q5)), attraversa_m5=pc(q5.r80_m5),
                       per_lato={loc: dict(n=int((q.open_loc==loc).sum()), attraversa=pc(q[q.open_loc==loc].r80)) for loc in ["sopra VA","sotto VA"]},
                       per_shape={sh: dict(n=int((q.y_shape==sh).sum()), attraversa=pc(q[q.y_shape==sh].r80)) for sh in ORDER})
# ---------- D) livelli di ieri: tocco ----------
L = {}
for sh in ORDER + ["tutti"]:
    s = R if sh == "tutti" else R[R.y_shape == sh]
    L[sh] = dict(n=int(len(s)), poc=pc(s.t_poc), vah=pc(s.t_vah), val=pc(s.t_val), high=pc(s.t_h), low=pc(s.t_l))
out["livelli"] = L
# ---------- E) coda ----------
E = {}
for sh in ["P","b"]:
    s = R[(R.y_shape == sh) & R.tail_fill.notna()]
    E[sh] = dict(n=int(len(s)), entra=pc(s.tail_fill > 0.05), meta=pc(s.tail_fill >= 0.5), tutta=pc(s.tail_full), fill_medio=int(round(100*s.tail_fill.mean())))
out["coda"] = E
# ---------- F) naked POC ----------
days = list(X.giorno); pocs = list(X.poc)
rev = []
for i in range(len(days)-1):
    p = pocs[i]; k = None
    for j in range(i+1, min(i+21, len(days))):
        d = S.get(days[j])
        if d is None: continue
        if d.low.min() <= p <= d.high.max(): k = j - i; break
    rev.append(k)
rev = pd.Series(rev)
out["naked_poc"] = dict(n=int(len(rev)), entro={str(k): int(round(100*(rev.dropna() <= k).mean() * (len(rev.dropna())/len(rev)))) for k in [1,2,3,5,10,20]},
                        mai_entro20=int(round(100*rev.isna().mean())), mediana_giorni=float(rev.dropna().median()))
# ---------- G) relazione di valore ----------
V = R.rel.value_counts()
out["valore"] = {k: dict(n=int(v), pct=int(round(100*v/len(R))), up=pc(R[R.rel==k].up), rng_ratio=round(float(R[R.rel==k].rng_ratio.median()),2),
                         next_up=pc(R[R.rel==k].index.to_series().add(1).map(lambda j: R.up.iloc[j] if j < len(R) else np.nan).dropna()))
                 for k, v in V.items()}
# ---------- H) shape di ieri -> direzione oggi ----------
out["direzione"] = {sh: dict(n=int((R.y_shape==sh).sum()), up=pc(R[R.y_shape==sh].up), rng_ratio=round(float(R[R.y_shape==sh].rng_ratio.median()),2),
                             close_sopra_ypoc=pc(R[R.y_shape==sh].close_vs_ypoc=="sopra")) for sh in ORDER}
# ---------- I) chiusura di ieri nel range × oggi ----------
R["ycp"] = pd.cut(R.y_close_pos, [0,0.25,0.75,1.0001], labels=["chiude nel quarto basso","chiude al centro","chiude nel quarto alto"])
out["chiusura"] = {str(k): dict(n=int(len(s)), up=pc(s.up), rompe_high=None, apre=s.open_loc.value_counts(normalize=True).mul(100).round(0).astype(int).to_dict()) for k, s in R.groupby("ycp", observed=True)}
json.dump(out, open(D/"shape_prev_day.json","w"), default=float, indent=1)
print(json.dumps(out, default=float, indent=1)[:6000])
