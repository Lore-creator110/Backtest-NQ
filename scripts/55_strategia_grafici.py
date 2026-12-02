"""Script 55 - Dati per schemi/grafici della strategia 53 -> data/strat53_grafici.json"""
import json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
out = {}
for TF in ["m1", "m5"]:
    E = pd.read_csv(D/f"strat53_eventi_{TF}.csv"); E["g"] = pd.to_datetime(E.g)
    P = pd.read_csv(D/f"strat53_poc_{TF}.csv")
    P["rev_full"] = np.where(P.bias == "long", P.close_sess < P.ivb_l, P.close_sess > P.ivb_h).astype(int)
    P["rev_box"] = np.where(P.bias == "long", P.close_sess < P.ivb_h, P.close_sess > P.ivb_l).astype(int)
    def st(s):
        if len(s) == 0: return dict(n=0)
        return dict(n=int(len(s)), box=int(round(100*s.rev_box.mean())), full=int(round(100*s.rev_full.mean())), f60=int(round(100*(s.f60.dropna() > 0).mean())))
    q = P[P.d30.notna()]; first = P[P.poc_vs_box < 0].groupby("g").head(1)
    poc = {"base": st(P), "POC −20 pt vs bias in 30 min": st(q[q.d30 <= -20]), "POC −10 pt in 30 min": st(q[q.d30 <= -10]), "POC fermo (±5)": st(q[q.d30.abs() <= 5]), "POC +10 pt a favore in 30 min": st(q[q.d30 >= 10]),
           "POC dentro la box IVB": st(P[P.poc_vs_box < 0]), "POC oltre la box": st(P[P.poc_vs_box >= 0]), "POC dentro box + prezzo dentro box": st(P[(P.poc_vs_box < 0) & (P.prezzo_vs_box < 0)]),
           "POC dentro box + prezzo fuori": st(P[(P.poc_vs_box < 0) & (P.prezzo_vs_box >= 0)]), "POC fuori + prezzo rientrato in box": st(P[(P.poc_vs_box >= 0) & (P.prezzo_vs_box < 0)]),
           "primo ingresso del POC nella box (1/giorno)": st(first), "giorni": int(P.g.nunique()), "giorni_poc_in_box": int(first.g.nunique())}
    # 15 min
    q15 = P[P.d15.notna()]; poc["POC −10 pt in 15 min"] = st(q15[q15.d15 <= -10]); poc["POC +10 pt in 15 min"] = st(q15[q15.d15 >= 10])
    # per ora dalla rottura: POC nella box
    poc["poc_in_box_per_ora"] = {f"{a}-{b}": st(P[(P.poc_vs_box < 0) & (P.min_da_rottura >= a) & (P.min_da_rottura < b)]) for a, b in [(0, 60), (60, 120), (120, 240), (240, 400)]}
    # equity del fade contro bias wick>=70 a VAH/VAL e con bias
    def eq(s): s = s.sort_values(["g", "bar"]); return [[str(d.date()), round(float(r), 2)] for d, r in zip(s.g, s.R.cumsum())]
    F = E[(E.tipo == "assorbito") & (E.wick >= 0.7) & E.zona.isin(["VAH", "VAL"])]
    eqs = {"contro_bias": eq(F[F.con_bias == 0]), "con_bias": eq(F[F.con_bias == 1]), "tutti": eq(F)}
    # peggiore: recupero entro 3 min fuori VA con bias
    W = E[(E.tipo == "recuperato") & (E.minuti <= 3) & E.zona.isin(["sopra_VAH", "sotto_VAL"]) & (E.con_bias == 1)]
    eqs["recupero_fuoriVA_conbias"] = eq(W)
    # PF mensile del fade contro bias
    F2 = F[F.con_bias == 0].copy(); F2["m"] = F2.g.dt.to_period("M").astype(str)
    mens = {}
    for m, s in F2.groupby("m"):
        g_ = s.loc[s.pnl > 0, "pnl"].sum(); l_ = abs(s.loc[s.pnl < 0, "pnl"].sum()); mens[m] = dict(n=int(len(s)), pf=round(g_/l_, 2) if l_ else None, R=round(float(s.R.sum()), 1))
    out[TF] = {"poc": poc, "equity": eqs, "mensile_fade_contro": mens, "n_eventi": int(len(E)), "giorni": int(E.g.nunique())}
json.dump(out, open(D/"strat53_grafici.json", "w"), default=float)
print("ok", {k: (v["n_eventi"], v["giorni"], len(v["equity"]["contro_bias"]), len(v["equity"]["con_bias"])) for k, v in out.items()})
