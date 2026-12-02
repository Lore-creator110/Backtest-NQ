"""
Script 52 - Cosa distingue, IN ANTICIPO, un livello assorbito che regge da uno che intrappola la parte passiva.
Per ogni big trade assorbito (prima delle 20:30) calcola le informazioni disponibili al momento del PRIMO RITORNO
sul livello e al momento dell'ACCETTAZIONE, e misura quanto separano gli esiti.
Output: data/passivo_predittori.json
"""
import json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
E = pd.read_csv(D/"bigtrades_eventi_2024-08-01.csv")
A = E[(E["cat"] == "assorbito") & (E.bar < "20:30")].copy()
fp = pd.read_parquet(D/"footprint_m1_2024-08_2025-06.parquet")
m1 = pd.read_parquet(D/"m1_full_day.parquet"); tt = m1.bar.dt.time
m1 = m1[(tt >= pd.Timestamp("15:30").time()) & (tt < pd.Timestamp("22:00").time())].copy(); m1["g"] = m1.bar.dt.date.astype(str)
fp["g"] = fp.bar_m1.dt.date.astype(str)
rows = []
for g, d in m1.groupby("g"):
    a = A[A.g == g]
    if a.empty: continue
    d = d.sort_values("bar").reset_index(drop=True); n = len(d)
    o, h, l, c, v = d.open.values, d.high.values, d.low.values, d.close.values, d.volume.values
    f = fp[fp.g == g]; bidx = {b: i for i, b in enumerate(d.bar)}
    # big trades per barra: liste (price, buy, sell)
    fb = {}
    for r in f[(f.volume_buy >= 50) | (f.volume_sell >= 50)].itertuples():
        i = bidx.get(r.bar_m1)
        if i is not None: fb.setdefault(i, []).append((float(r.price_level), int(r.volume_buy), int(r.volume_sell)))
    # delta per barra
    dl = f.groupby("bar_m1").agg(vb=("volume_buy", "sum"), vs=("volume_sell", "sum"))
    delta = np.zeros(n)
    for b, r in dl.iterrows():
        i = bidx.get(b)
        if i is not None: delta[i] = r.vb - r.vs
    for r in a.itertuples():
        i = int(r.i); p = r.p; sgn = -1 if r.side == "sell" else 1     # direzione dell'aggressore
        if np.isnan(r.t_rev): continue
        rv = i + int(r.t_rev)
        # prima del ritorno: quanto il prezzo si e' allontanato a favore del passivo (escursione contro l'aggressore)
        seg_h, seg_l = h[i+1:rv+1], l[i+1:rv+1]
        exc_pass = ((seg_h.max() - p) if sgn < 0 else (p - seg_l.min())) if len(seg_h) else 0.0
        # al ritorno: big trade stesso lato (reload aggressore) o lato opposto (difesa passiva) entro +-1pt, barre rv..rv+2
        rel_agg = 0; rel_pas = 0; vol_agg = 0; vol_pas = 0
        for j in range(rv, min(n, rv+3)):
            for (pp, vb, vs) in fb.get(j, []):
                if abs(pp - p) <= 1.0:
                    ag = vs if sgn < 0 else vb; pa = vb if sgn < 0 else vs
                    if ag >= 50: rel_agg = 1; vol_agg = max(vol_agg, ag)
                    if pa >= 50: rel_pas = 1; vol_pas = max(vol_pas, pa)
        # candela del ritorno: chiude dalla parte del passivo?
        ret_close_pass = int((c[rv] - p) * sgn < 0)
        ret_wick_pass = 0
        rng = h[rv] - l[rv]
        if rng > 0:
            bmin, bmax = min(o[rv], c[rv]), max(o[rv], c[rv])
            ret_wick_pass = ((bmin - l[rv]) / rng) if sgn < 0 else ((h[rv] - bmax) / rng)   # wick di rifiuto dal lato dell'aggressore
        # delta cumulato tra evento e ritorno, nel verso dell'aggressore
        dsum = delta[i+1:rv+1].sum() * sgn if rv > i else 0.0
        # delta della candela originale (aggressore)
        d0 = delta[i] * sgn
        # accettazione: caratteristiche della candela di accettazione (se c'e')
        acc_body = np.nan; acc_delta = np.nan; acc_bigagg = np.nan; acc_vol = np.nan
        if not np.isnan(r.t_acc):
            ac = i + int(r.t_acc); acc_body = abs(c[ac] - o[ac]); acc_delta = delta[ac] * sgn; acc_vol = v[ac]
            acc_bigagg = int(any(((vs if sgn < 0 else vb) >= 50) for (pp, vb, vs) in fb.get(ac, [])))
        rows.append(dict(g=g, i=i, side=r.side, vol=r.vol, wick_frac=r.wick_frac, stack=r.stack, rel_vwap=r.rel_vwap, pos_rng=r.pos_rng, hour=int(r.bar[:2]),
                         t_rev=r.t_rev, exc_pass=exc_pass, rel_agg=rel_agg, rel_pas=rel_pas, vol_agg=vol_agg, vol_pas=vol_pas, ret_close_pass=ret_close_pass, ret_wick_pass=ret_wick_pass,
                         dsum=dsum, d0=d0, hold=r.hold, t_acc=r.t_acc, acc_ret=r.acc_ret, acc_mfe30=r.acc_mfe30, acc_body=acc_body, acc_delta=acc_delta, acc_bigagg=acc_bigagg, acc_vol=acc_vol, f30=r.f30))
X = pd.DataFrame(rows); X.to_csv(D/"passivo_predittori_rows.csv", index=False)
def pc(s): s = s.dropna(); return int(round(100*s.mean())) if len(s) else None
out = {"n": int(len(X)), "hold_base": pc(X.hold)}
H = X[X.hold.notna()]
def by(col, bins, labels, target="hold", df=None):
    df = H if df is None else df
    cat = pd.cut(df[col], bins, labels=labels) if bins else df[col]
    return {str(k): dict(n=int(len(s)), pct=pc(s[target])) for k, s in df.groupby(cat, observed=True)}
out["ritorno"] = {
 "reload_aggressore_al_ritorno": by("rel_agg", None, None),
 "difesa_passiva_al_ritorno": by("rel_pas", None, None),
 "combinazione": {f"agg{a}_pas{b}": dict(n=int(len(s)), pct=pc(s.hold)) for (a, b), s in H.groupby(["rel_agg", "rel_pas"])},
 "candela_ritorno_chiude_lato_passivo": by("ret_close_pass", None, None),
 "wick_rifiuto_al_ritorno": by("ret_wick_pass", [-0.01, 0.2, 0.5, 0.7, 1.01], ["<20%", "20-50%", "50-70%", ">70%"]),
 "tempo_al_ritorno": by("t_rev", [0, 1, 3, 10, 30, 999], ["1 min", "2-3", "4-10", "11-30", ">30"]),
 "escursione_prima_del_ritorno": by("exc_pass", [-0.01, 2, 5, 10, 20, 9999], ["<2 pt", "2-5", "5-10", "10-20", ">20"]),
 "delta_cumulato_evento_ritorno": by("dsum", [-1e9, -500, -100, 0, 100, 500, 1e9], ["<-500", "-500..-100", "-100..0", "0..100", "100..500", ">500"]),
 "delta_candela_originale": by("d0", [-1e9, -200, 0, 200, 1e9], ["<-200 (passivo domina)", "-200..0", "0..200", ">200 (aggressore domina)"]),
 "stacking": by("stack", [-1, 0, 1, 99], ["0", "1", "2+"]),
 "size": by("vol", [49, 74, 99, 199, 9999], ["50-74", "75-99", "100-199", "200+"]),
 "wick_candela_originale": by("wick_frac", [-0.01, 0.5, 0.7, 0.85, 1.01], ["<50%", "50-70%", "70-85%", ">85%"]),
 "contesto_vwap": {"prezzo dal lato dell'aggressore (contro il passivo)": dict(n=int((H.rel_vwap > 0).sum()), pct=pc(H[H.rel_vwap > 0].hold)), "prezzo dal lato del passivo": dict(n=int((H.rel_vwap <= 0).sum()), pct=pc(H[H.rel_vwap <= 0].hold))},
 "posizione_range": by("pos_rng", [-0.01, 0.15, 0.35, 0.65, 0.85, 1.01], ["estremo basso", "basso", "centro", "alto", "estremo alto"]),
 "ora": by("hour", None, None),
}
# combinazioni "migliori" e "peggiori"
best = H[(H.rel_pas == 1) & (H.rel_agg == 0) & (H.ret_close_pass == 1)]; worst = H[(H.rel_agg == 1) & (H.rel_pas == 0) & (H.ret_close_pass == 0)]
out["ritorno"]["profilo_migliore"] = dict(desc="difesa passiva al ritorno, nessun reload aggressore, candela del ritorno chiude dal lato del passivo", n=int(len(best)), hold=pc(best.hold), f30_pass=pc(best.f30 < 0))
out["ritorno"]["profilo_peggiore"] = dict(desc="reload aggressore al ritorno, nessuna difesa, candela del ritorno chiude dal lato dell'aggressore", n=int(len(worst)), hold=pc(worst.hold), f30_pass=pc(worst.f30 < 0))
# semplice score additivo (regressione logistica a mano via numpy)
feats = ["rel_agg", "rel_pas", "ret_close_pass", "ret_wick_pass", "dsum", "d0", "exc_pass", "t_rev", "stack", "rel_vwap", "pos_rng"]
Z = H[feats].copy(); Z["dsum"] = np.clip(Z.dsum, -1000, 1000)/1000; Z["d0"] = np.clip(Z.d0, -500, 500)/500; Z["exc_pass"] = np.clip(Z.exc_pass, 0, 30)/30; Z["t_rev"] = np.log1p(Z.t_rev)/4; Z["stack"] = np.clip(Z["stack"], 0, 3)/3; Z["rel_vwap"] = np.clip(Z.rel_vwap, -50, 50)/50
Zm = np.c_[np.ones(len(Z)), Z.values.astype(float)]; y = H.hold.values.astype(float)
w = np.zeros(Zm.shape[1])
for it in range(3000):
    pr = 1/(1+np.exp(-Zm @ w)); grad = Zm.T @ (pr - y)/len(y) + 0.001*w; w -= 0.5*grad
pr = 1/(1+np.exp(-Zm @ w)); dec = pd.qcut(pr, 5, labels=["q1 (meno probabile che regga)", "q2", "q3", "q4", "q5 (piu' probabile)"], duplicates="drop")
out["modello"] = {"coefficienti": dict(zip(["intercetta"] + feats, [round(float(x), 2) for x in w])), "quintili": {str(k): dict(n=int(len(s)), hold=pc(s)) for k, s in pd.Series(y).groupby(dec, observed=True)}}
# ---- accettazione: torna (passivo esce) vs non torna (intrappolato) ----
Q = X[X.acc_ret.notna()].copy(); Q["trap"] = (Q.acc_ret == 0).astype(int)
out["accettazione"] = {"n": int(len(Q)), "trap_base": pc(Q.trap),
 "tempo_accettazione": by("t_acc", [0, 5, 15, 30, 60, 999], ["1-5", "6-15", "16-30", "31-60", ">60"], "trap", Q),
 "corpo_candela_accettazione": by("acc_body", [-0.01, 3, 6, 10, 20, 9999], ["<3 pt", "3-6", "6-10", "10-20", ">20"], "trap", Q),
 "delta_candela_accettazione": by("acc_delta", [-1e9, -200, 0, 200, 500, 1e9], ["<-200 (contro)", "-200..0", "0..200", "200..500", ">500 (aggressore)"], "trap", Q),
 "big_trade_aggressore_nella_candela_di_accettazione": by("acc_bigagg", None, None, "trap", Q),
 "volume_candela_accettazione": by("acc_vol", [0, 1500, 3000, 6000, 1e9], ["<1500", "1500-3000", "3000-6000", ">6000"], "trap", Q),
 "contesto_vwap": {"prezzo dal lato dell'aggressore": dict(n=int((Q.rel_vwap > 0).sum()), pct=pc(Q[Q.rel_vwap > 0].trap)), "prezzo dal lato del passivo": dict(n=int((Q.rel_vwap <= 0).sum()), pct=pc(Q[Q.rel_vwap <= 0].trap))},
 "posizione_range": by("pos_rng", [-0.01, 0.15, 0.35, 0.65, 0.85, 1.01], ["estremo basso", "basso", "centro", "alto", "estremo alto"], "trap", Q),
 "reload_aggressore_al_primo_ritorno": by("rel_agg", None, None, "trap", Q),
}
bestQ = Q[(Q.t_acc <= 5) & (Q.acc_body >= 6) & (Q.acc_delta > 0)]; worstQ = Q[(Q.t_acc > 15) & (Q.acc_body < 3)]
out["accettazione"]["profilo_intrappola"] = dict(desc="accettazione entro 5 min, corpo >= 6 pt, delta a favore dell'aggressore", n=int(len(bestQ)), trap=pc(bestQ.trap), f30_agg=pc(bestQ.f30 > 0), mfe30=round(float(bestQ.acc_mfe30.median()), 1))
out["accettazione"]["profilo_esce"] = dict(desc="accettazione dopo 15+ min con corpo < 3 pt", n=int(len(worstQ)), trap=pc(worstQ.trap), f30_agg=pc(worstQ.f30 > 0), mfe30=round(float(worstQ.acc_mfe30.median()), 1))
json.dump(out, open(D/"passivo_predittori.json", "w"), default=float, indent=1)
print(json.dumps(out, default=float, indent=1)[:9000])
