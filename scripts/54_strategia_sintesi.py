import sys, json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
USD = 20.0; COMM = 5.0
def st(s):
    n = len(s)
    if n == 0: return dict(n=0)
    g = s.loc[s.pnl > 0, "pnl"].sum(); l = abs(s.loc[s.pnl < 0, "pnl"].sum())
    return dict(n=int(n), win=int(round(100*(s.esito == "target").mean())), pf=round(g/l, 2) if l else None, expR=round(float(s.R.mean()), 2), net=int(round(s.pnl.mean()*USD - COMM)))
out = {}
for TF in ["m1", "m5"]:
    E = pd.read_csv(D/f"strat53_eventi_{TF}.csv"); E["g"] = pd.to_datetime(E.g)
    E["IS"] = E.g < "2024-12-11"
    o = {"giorni": int(E.g.nunique()), "n": int(len(E))}
    ZO = ["sotto_VAL", "VAL", "dentro_VA", "VAH", "sopra_VAH"]
    for tipo in ["assorbito", "iniziativa", "recuperato"]:
        T = E[E.tipo == tipo]; o[tipo] = {}
        for cb, lab in [(1, "con_bias"), (0, "contro_bias")]:
            S = T[T.con_bias == cb]; o[tipo][lab] = {"tutti": st(S), "zone": {z: st(S[S.zona == z]) for z in ZO}}
            if tipo == "assorbito":
                o[tipo][lab]["wick70_VAHVAL"] = st(S[(S.wick >= 0.7) & S.zona.isin(["VAH", "VAL"])])
                o[tipo][lab]["VAHVAL"] = st(S[S.zona.isin(["VAH", "VAL"])])
            if tipo == "recuperato":
                o[tipo][lab]["entro3min"] = st(S[S.minuti <= 3]); o[tipo][lab]["4-10min"] = st(S[S.minuti > 3])
                o[tipo][lab]["entro3_VAHVAL"] = st(S[(S.minuti <= 3) & S.zona.isin(["VAH", "VAL"])])
                o[tipo][lab]["entro3_fuoriVA"] = st(S[(S.minuti <= 3) & S.zona.isin(["sopra_VAH", "sotto_VAL"])])
        # IS/OOS per i candidati
        o[tipo]["ISOOS"] = {}
        for cb, lab in [(1, "con_bias"), (0, "contro_bias")]:
            S = T[T.con_bias == cb]
            for z in ["VAH", "VAL", "dentro_VA", "sopra_VAH", "sotto_VAL"]:
                o[tipo]["ISOOS"][f"{lab}_{z}"] = {"IS": st(S[(S.zona == z) & S.IS]), "OOS": st(S[(S.zona == z) & ~S.IS])}
    # il fade classico (assorbito a VAL in bias long = con_bias; a VAH in bias short) vs contro
    out[TF] = o
    # ---- POC monitor ----
    Pc = pd.read_csv(D/f"strat53_poc_{TF}.csv")
    def dirstat(s):
        n = len(s)
        if n == 0: return dict(n=0)
        return dict(n=int(n), f30_bias=int(round(100*(s.f30.dropna() > 0).mean())), f60_bias=int(round(100*(s.f60.dropna() > 0).mean())), close_bias=int(round(100*(s.fclose > 0).mean())), f60_med=round(float(s.f60.dropna().median()), 1), close_med=round(float(s.fclose.median()), 1))
    pm = {"base": dirstat(Pc)}
    for col, lab in [("d15", "15min"), ("d30", "30min")]:
        q = Pc[Pc[col].notna()]
        pm[lab] = {"POC contro bias >=20pt": dirstat(q[q[col] <= -20]), "POC contro bias 5-20pt": dirstat(q[(q[col] < -5) & (q[col] > -20)]), "POC fermo (+-5)": dirstat(q[q[col].abs() <= 5]), "POC a favore 5-20pt": dirstat(q[(q[col] > 5) & (q[col] < 20)]), "POC a favore >=20pt": dirstat(q[q[col] >= 20])}
    pm["due_shift_contro_consecutivi"] = dirstat(Pc[Pc.n_shift_contro >= 2]); pm["nessuno_shift_contro"] = dirstat(Pc[Pc.n_shift_contro == 0])
    q = Pc[Pc.d30.notna()]
    pm["POC contro + prezzo sotto POC (vs bias)"] = dirstat(q[(q.d30 <= -5) & (q.prezzo_vs_poc < 0)]); pm["POC contro + prezzo sopra POC"] = dirstat(q[(q.d30 <= -5) & (q.prezzo_vs_poc >= 0)])
    pm["POC a favore + prezzo sopra POC"] = dirstat(q[(q.d30 >= 5) & (q.prezzo_vs_poc >= 0)])
    # per orario dalla rottura
    pm["per_ora_dalla_rottura"] = {f"{a}-{b} min": dirstat(q[(q.min_da_rottura >= a) & (q.min_da_rottura < b) & (q.d30 <= -5)]) for a, b in [(0, 60), (60, 120), (120, 240), (240, 400)]}
    out[TF]["poc"] = pm
json.dump(out, open(D/"strat53_sintesi.json", "w"), default=float, indent=1)
def pr(d, ind=0):
    for k, v in d.items():
        if isinstance(v, dict) and ("n" in v): print(" "*ind + f"{k}: " + " ".join(f"{a}={b}" for a, b in v.items()))
        elif isinstance(v, dict): print(" "*ind + k); pr(v, ind+2)
        else: print(" "*ind + f"{k}: {v}")
pr(out)
