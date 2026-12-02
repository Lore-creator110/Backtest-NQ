"""
Script 49 - Sequenze di DUE giorni (giorno 1, giorno 2) -> cosa fa il giorno 3
Codifica: posizione del POC nel range (basso <=0.38, alto >=0.62, centro) e migrazione del POC.
Output: data/shape_seq2.json
"""
import json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
X = pd.read_csv(D/"shape_profili_classificati.csv").sort_values("giorno").reset_index(drop=True)
X = X[X.nbars >= 380].reset_index(drop=True)
def pos(p): return "basso" if p <= 0.38 else ("alto" if p >= 0.62 else "centro")
X["pos"] = X.pocpos.apply(pos)
POS = ["basso","centro","alto"]
def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (int(round(100*(c-h))), int(round(100*(c+h))))
rows = []
for i in range(2, len(X)):
    a, b, c = X.iloc[i-2], X.iloc[i-1], X.iloc[i]
    rows.append(dict(g1=a.giorno, g2=b.giorno, g3=c.giorno, p1=a.pos, p2=b.pos, s1=a["shape"], s2=b["shape"], s3=c["shape"],
                     mig12=("su" if b.poc > a.poc else "giu"), mig23=("su" if c.poc > b.poc else "giu"),
                     up3=bool(c.close > c.open), up2=bool(b.close > b.open),
                     open3=("sopra" if c.open > b.vah else ("sotto" if c.open < b.val else "dentro")),
                     brk_h2=bool(c.high > b.high), brk_l2=bool(c.low < b.low),
                     close3_vs_poc2=bool(c.close > b.poc), close3_vs_poc1=bool(c.close > a.poc),
                     tocca_poc1=bool(c.low <= a.poc <= c.high), tocca_poc2=bool(c.low <= b.poc <= c.high),
                     rng3_2=c.rng/b.rng, pos3=c.pos,
                     val_rel=("sopra" if b.val > a.vah else ("sotto" if b.vah < a.val else "sovrapposto"))))
R = pd.DataFrame(rows); R.to_csv(D/"shape_seq2_rows.csv", index=False)
def summ(s):
    n = len(s)
    if n == 0: return dict(n=0)
    k = int(s.up3.sum())
    return dict(n=n, up3=int(round(100*s.up3.mean())), up3_ci=wilson(k, n),
                close3_sopra_poc2=int(round(100*s.close3_vs_poc2.mean())), close3_sopra_poc1=int(round(100*s.close3_vs_poc1.mean())),
                brk_h2=int(round(100*s.brk_h2.mean())), brk_l2=int(round(100*s.brk_l2.mean())),
                open3=s.open3.value_counts(normalize=True).mul(100).round(0).astype(int).to_dict(),
                tocca_poc1=int(round(100*s.tocca_poc1.mean())), tocca_poc2=int(round(100*s.tocca_poc2.mean())),
                rng3_2=round(float(s.rng3_2.median()), 2), mig23_su=int(round(100*(s.mig23=="su").mean())),
                pos3=s.pos3.value_counts(normalize=True).mul(100).round(0).astype(int).to_dict(),
                shape3=s.s3.value_counts(normalize=True).mul(100).round(0).astype(int).to_dict())
out = dict(n=len(R), base=summ(R), pos_order=POS)
out["griglia"] = {p1: {p2: summ(R[(R.p1==p1)&(R.p2==p2)]) for p2 in POS} for p1 in POS}
# solo giorno 2 (per confronto: quanto aggiunge il giorno 1)
out["solo_g2"] = {p2: summ(R[R.p2==p2]) for p2 in POS}
out["solo_g1"] = {p1: summ(R[R.p1==p1]) for p1 in POS}
# migrazione del POC + posizione del giorno 2
out["mig"] = {m: {p2: summ(R[(R.mig12==m)&(R.p2==p2)]) for p2 in POS} for m in ["su","giu"]}
out["mig_solo"] = {m: summ(R[R.mig12==m]) for m in ["su","giu"]}
# relazione di valore g2 vs g1 + posizione POC g2
out["valrel"] = {v: {p2: summ(R[(R.val_rel==v)&(R.p2==p2)]) for p2 in POS} for v in ["sopra","sovrapposto","sotto"]}
out["valrel_solo"] = {v: summ(R[R.val_rel==v]) for v in ["sopra","sovrapposto","sotto"]}
# direzione g2 x posizione POC g2 (POC alto in giornata rialzista vs ribassista)
out["dir2_pos2"] = {("rialzo" if u else "ribasso"): {p2: summ(R[(R.up2==u)&(R.p2==p2)]) for p2 in POS} for u in [True, False]}
# sequenze di shape raggruppate: D / dir (P,b) / vol (B,I)
grp = {"D":"D","P":"dir","b":"dir","B":"vol","I":"vol"}
R["gs1"] = R.s1.map(grp); R["gs2"] = R.s2.map(grp)
out["shape_seq"] = {f"{a}->{b}": summ(R[(R.gs1==a)&(R.gs2==b)]) for a in ["D","dir","vol"] for b in ["D","dir","vol"]}
# il caso chiesto: basso -> alto, dettaglio per giorno
c = R[(R.p1=="basso")&(R.p2=="alto")]
out["caso_basso_alto"] = c[["g1","g2","g3","s1","s2","s3","up3","open3","brk_h2","brk_l2","close3_vs_poc2"]].to_dict(orient="records")
json.dump(out, open(D/"shape_seq2.json","w"), default=float, indent=1)
print("n triple:", len(R)); print("base", out["base"])
for p1 in POS:
    for p2 in POS:
        s = out["griglia"][p1][p2]; print(f"{p1:6}->{p2:6} n={s['n']:3d} up3={s.get('up3')} ci={s.get('up3_ci')} brkH={s.get('brk_h2')} brkL={s.get('brk_l2')} close>poc2={s.get('close3_sopra_poc2')} open3={s.get('open3')} rng={s.get('rng3_2')}")
print("solo g2", {k: (v['n'], v['up3'], v['brk_h2'], v['brk_l2']) for k, v in out["solo_g2"].items()})
print("mig", {m: {p: (v['n'], v['up3'], v['brk_h2'], v['brk_l2']) for p, v in d.items()} for m, d in out["mig"].items()})
print("valrel", {m: {p: (v['n'], v['up3'], v['brk_h2'], v['brk_l2']) for p, v in d.items()} for m, d in out["valrel"].items()})
print("dir2", {m: {p: (v['n'], v['up3'], v['brk_h2'], v['brk_l2']) for p, v in d.items()} for m, d in out["dir2_pos2"].items()})
print("shape_seq", {k: (v['n'], v.get('up3'), v.get('brk_h2'), v.get('brk_l2'), v.get('rng3_2')) for k, v in out["shape_seq"].items()})
