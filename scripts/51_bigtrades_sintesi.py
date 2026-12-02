"""Script 51 - Sintesi del ciclo di vita dei big trades -> data/bigtrades_ciclo.json"""
import json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
E = pd.read_csv(D/"bigtrades_eventi_2024-08-01.csv")
E_all = E.copy()
E = E[E.bar < "20:30"]   # finestra forward di almeno 90 minuti
R = E[E.cat != "controllo"].copy(); K = E[E.cat == "controllo"].copy()
def pc(s): s = s.dropna(); return int(round(100*s.mean())) if len(s) else None
def pp(x): x = x.dropna(); return int(round(100*(x > 0).mean())) if len(x) else None
def med(s): s = s.dropna(); return round(float(s.median()), 1) if len(s) else None
def blk(s):
    return dict(n=int(len(s)), f5_pos=pp(s.f5), f15_pos=pp(s.f15), f30_pos=pp(s.f30), f60_pos=pp(s.f60),
                f15_med=med(s.f15), f30_med=med(s.f30), mfe30=med(s.mfe30), mae30=med(s.mae30),
                rev=pc(s.t_rev.notna()), t_rev=med(s.t_rev), acc=pc(s.t_acc.notna()), t_acc=med(s.t_acc),
                hold=pc(s.hold), reload=pc(s.reload), acc_race=pc(s.acc_race), acc_mfe15=med(s.acc_mfe15), acc_mfe30=med(s.acc_mfe30), acc_ret=pc(s.acc_ret), t_ret=med(s.t_ret), flip_hold=pc(s.flip_hold), flip_f15_pos=pp(s.flip_f15), flip_f15_med=med(s.flip_f15))
out = {"n": int(len(R)), "n_ctrl": int(len(K))}
out["cat"] = {k: blk(s) for k, s in R.groupby("cat")}
out["cat"]["controllo"] = blk(K)
out["side"] = {f"{k[0]}|{k[1]}": blk(s) for k, s in R.groupby(["cat", "side"])}
# posizione nel range di sessione (assorbiti): all'estremo vs in mezzo
R["estremo"] = np.where(((R.side == "sell") & (R.pos_rng <= 0.15)) | ((R.side == "buy") & (R.pos_rng >= 0.85)), "estremo", np.where((R.pos_rng > 0.35) & (R.pos_rng < 0.65), "centro", "intermedio"))
out["assorbito_pos"] = {k: blk(s) for k, s in R[R.cat == "assorbito"].groupby("estremo")}
out["iniziativa_pos"] = {k: blk(s) for k, s in R[R.cat == "iniziativa"].groupby("estremo")}
# stacking
R["stk"] = pd.cut(R["stack"], [-1, 0, 1, 2, 99], labels=["0", "1", "2", "3+"])
out["assorbito_stack"] = {str(k): blk(s) for k, s in R[R.cat == "assorbito"].groupby("stk", observed=True)}
out["iniziativa_stack"] = {str(k): blk(s) for k, s in R[R.cat == "iniziativa"].groupby("stk", observed=True)}
# size
R["sz"] = pd.cut(R.vol, [49, 74, 99, 199, 9999], labels=["50-74", "75-99", "100-199", "200+"])
out["assorbito_size"] = {str(k): blk(s) for k, s in R[R.cat == "assorbito"].groupby("sz", observed=True)}
out["iniziativa_size"] = {str(k): blk(s) for k, s in R[R.cat == "iniziativa"].groupby("sz", observed=True)}
# wick fraction (assorbiti)
R["wf"] = pd.cut(R.wick_frac, [-0.01, 0.5, 0.7, 0.85, 1.01], labels=["<50%", "50-70%", "70-85%", ">85%"])
out["assorbito_wick"] = {str(k): blk(s) for k, s in R[R.cat == "assorbito"].groupby("wf", observed=True)}
# contesto VWAP: iniziativa con trend (prezzo gia' dal lato dell'aggressore rispetto al VWAP) vs contro
R["ctx"] = np.where(R.rel_vwap > 0, "con_trend", "contro_trend")
out["iniziativa_ctx"] = {k: blk(s) for k, s in R[R.cat == "iniziativa"].groupby("ctx")}
out["assorbito_ctx"] = {k: blk(s) for k, s in R[R.cat == "assorbito"].groupby("ctx")}
# reload: iniziativa con trend dopo pullback (>= 10 pt di ritorno dall'estremo recente) vs senza pullback
ini = R[R.cat == "iniziativa"]
out["reload"] = {"con_trend_pullback": blk(ini[(ini.ctx == "con_trend") & (ini.pull >= 10)]), "con_trend_no_pullback": blk(ini[(ini.ctx == "con_trend") & (ini.pull < 3)]),
                 "contro_trend_pullback": blk(ini[(ini.ctx == "contro_trend") & (ini.pull >= 10)])}
# iniziativa dall'estremo: al minimo/massimo di sessione vs no
out["ini_estremo_pos"] = {k: blk(s) for k, s in R[R.cat == "iniziativa_estremo"].groupby("estremo")}
# ora
RA = E_all[E_all.cat != "controllo"].copy(); RA["hr"] = RA.bar.str[:2]
out["ora"] = {k: {"n": int(len(s)), "assorbito": blk(s[s.cat == "assorbito"]), "iniziativa": blk(s[s.cat == "iniziativa"])} for k, s in RA.groupby("hr")}
out["n_all"] = int(len(RA))
# accettazione dopo assorbimento: confronto con controllo, per tempo di accettazione
A = R[R.cat == "assorbito"]
out["acc_confronto"] = {"assorbito": blk(A[A.t_acc.notna()]), "assorbito_corpo": blk(R[(R.cat == "assorbito_corpo") & R.t_acc.notna()]), "controllo": blk(K[K.t_acc.notna()])}
A2 = A[A.t_acc.notna()].copy(); A2["tb"] = pd.cut(A2.t_acc, [0, 5, 15, 30, 60, 999], labels=["1-5", "6-15", "16-30", "31-60", "60+"])
out["acc_tempo"] = {str(k): blk(s) for k, s in A2.groupby("tb", observed=True)}
# accettazione dopo assorbimento con stacking (piu' passivi intrappolati)
out["acc_stack"] = {str(k): blk(s) for k, s in A2.groupby(pd.cut(A2["stack"], [-1, 0, 1, 99], labels=["0", "1", "2+"]), observed=True)}
# tenuta al ritorno per size/stack
out["hold_size"] = {str(k): pc(s.hold) for k, s in A.groupby("sz", observed=True)}
A3 = A[A.t_acc.notna() & A.t_ret.notna()]
out["flip_reload"] = {"con_reload": blk(A3[A3.reload_flip == 1]), "senza_reload": blk(A3[A3.reload_flip == 0])}
A4 = A[A.t_acc.notna()]
out["acc_ritorno"] = {"torna_al_livello": blk(A4[A4.acc_ret == 1]), "non_torna": blk(A4[A4.acc_ret == 0])}
# esito a 30 min per tenuta al primo ritorno (assorbiti): regge vs non regge
out["hold_esito"] = {"regge": blk(A[A.hold == 1]), "non_regge": blk(A[A.hold == 0])}
json.dump(out, open(D/"bigtrades_ciclo.json", "w"), default=float, indent=1)
print("flip_reload", {k: (v["n"], v["flip_f15_pos"], v["flip_f15_med"], v["flip_hold"]) for k, v in out["flip_reload"].items()})
print("acc_ritorno", {k: (v["n"], v["acc_mfe30"], v["f30_pos"], v["f60_pos"]) for k, v in out["acc_ritorno"].items()})
print("hold_esito", {k: (v["n"], v["f30_pos"], v["f30_med"], v["f60_pos"]) for k, v in out["hold_esito"].items()})
for k in ["assorbito", "assorbito_corpo", "iniziativa", "iniziativa_estremo", "controllo"]: print(k, out["cat"][k])
print("acc_confronto", out["acc_confronto"]); print("acc_tempo", {k: (v["n"], v["acc_race"], v["acc_mfe30"], v["acc_ret"]) for k, v in out["acc_tempo"].items()})
print("reload", {k: (v["n"], v["f30_pos"], v["f30_med"], v["mfe30"], v["mae30"]) for k, v in out["reload"].items()})
print("ini_ctx", {k: (v["n"], v["f30_pos"], v["f30_med"]) for k, v in out["iniziativa_ctx"].items()})
print("ass_pos", {k: (v["n"], v["hold"], v["acc"], v["f30_pos"]) for k, v in out["assorbito_pos"].items()})
print("ass_stack", {k: (v["n"], v["hold"], v["acc"], v["f30_pos"]) for k, v in out["assorbito_stack"].items()})
print("ass_size", {k: (v["n"], v["hold"], v["acc"], v["f30_pos"]) for k, v in out["assorbito_size"].items()})
print("ass_wick", {k: (v["n"], v["hold"], v["acc"], v["f30_pos"], v["f30_med"]) for k, v in out["assorbito_wick"].items()})
print("ini_size", {k: (v["n"], v["f30_pos"], v["f30_med"]) for k, v in out["iniziativa_size"].items()})
print("ini_stack", {k: (v["n"], v["f30_pos"], v["f30_med"]) for k, v in out["iniziativa_stack"].items()})
print("ini_estremo", {k: (v["n"], v["f30_pos"], v["f30_med"]) for k, v in out["ini_estremo_pos"].items()})
print("flip", {k: (v["n"], v["acc_ret"], v["t_ret"], v["flip_hold"], v["flip_f15_pos"], v["flip_f15_med"]) for k, v in out["acc_confronto"].items()})
print("acc_stack", {k: (v["n"], v["acc_race"], v["acc_mfe30"]) for k, v in out["acc_stack"].items()})
