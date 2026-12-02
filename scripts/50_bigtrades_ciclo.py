"""
Script 50 - Ciclo di vita dei BIG TRADES (>=50 aggregati per livello, M1)
Per ogni big trade: posizione nella candela, esito nella candela, contesto (VWAP, range di sessione,
stacking), e cosa succede dopo: ritorno al livello, accettazione oltre il livello, escursione
a favore/contro dell'aggressore, "gara" dopo l'accettazione. Uso: python 50_... 2024-08-01 2024-10-01
Output: data/bigtrades_eventi_<start>.csv (una riga per big trade)
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
start, end = sys.argv[1], sys.argv[2]
SOGLIA = 50; ACC = 1.0   # accettazione: corpo M1 interamente oltre il livello e chiusura oltre di >= 1 punto
fp = pd.read_parquet(D/"footprint_m1_2024-08_2025-06.parquet")
fp = fp[(fp.bar_m1 >= pd.Timestamp(start, tz="Europe/Rome")) & (fp.bar_m1 < pd.Timestamp(end, tz="Europe/Rome"))]
t = fp.bar_m1.dt.time; fp = fp[(t >= pd.Timestamp("15:30").time()) & (t < pd.Timestamp("22:00").time())]
m1 = pd.read_parquet(D/"m1_full_day.parquet")
m1 = m1[(m1.bar >= pd.Timestamp(start, tz="Europe/Rome")) & (m1.bar < pd.Timestamp(end, tz="Europe/Rome"))]
tt = m1.bar.dt.time; m1 = m1[(tt >= pd.Timestamp("15:30").time()) & (tt < pd.Timestamp("22:00").time())].copy()
m1["g"] = m1.bar.dt.date
big = fp[(fp.volume_buy >= SOGLIA) | (fp.volume_sell >= SOGLIA)].copy(); big["g"] = big.bar_m1.dt.date
rows = []
for g, d in m1.groupby("g"):
    d = d.sort_values("bar").reset_index(drop=True); n = len(d)
    o, h, l, c, v = d.open.values, d.high.values, d.low.values, d.close.values, d.volume.values
    tp = (h + l + c) / 3; vwap = np.cumsum(tp * v) / np.cumsum(v)
    hi_so = np.maximum.accumulate(h); lo_so = np.minimum.accumulate(l)
    bidx = {b: i for i, b in enumerate(d.bar)}
    bd = big[big.g == g]
    if bd.empty: continue
    # stacking: big trades per (side, livello arrotondato al punto) con indice barra
    hist = {}  # (side, round(p)) -> list of bar idx
    evs = []
    for r in bd.itertuples():
        i = bidx.get(r.bar_m1);
        if i is None: continue
        for side, vol in (("sell", r.volume_sell), ("buy", r.volume_buy)):
            if vol >= SOGLIA: evs.append((i, float(r.price_level), side, int(vol)))
    evs.sort()
    bigbars = {}
    for (ii, pp, ss, vv) in evs: bigbars.setdefault(ii, []).append((pp, ss))
    ctrl = []
    for i in range(n):
        rng = h[i] - l[i]
        if rng <= 0: continue
        bmin, bmax = min(o[i], c[i]), max(o[i], c[i])
        if (bmin - l[i]) / rng >= 0.5 and not any(ss == "sell" and pp < bmin for (pp, ss) in bigbars.get(i, [])): ctrl.append((i, float(l[i]), "sell", 0))
        if (h[i] - bmax) / rng >= 0.5 and not any(ss == "buy" and pp > bmax for (pp, ss) in bigbars.get(i, [])): ctrl.append((i, float(h[i]), "buy", 0))
    for (i, p, side, vol) in evs + ctrl:
        bmin, bmax = min(o[i], c[i]), max(o[i], c[i]); rng = h[i] - l[i]
        pos = "wick_basso" if p < bmin - 0.125 else ("wick_alto" if p > bmax + 0.125 else "corpo")
        sgn = -1 if side == "sell" else 1               # direzione voluta dall'aggressore
        won = (c[i] - p) * sgn > 0                        # a chiusura il prezzo e' dalla parte dell'aggressore
        if vol == 0: cat = "controllo"
        elif side == "sell": cat = "assorbito" if pos == "wick_basso" else ("iniziativa_estremo" if pos == "wick_alto" else ("iniziativa" if won else "assorbito_corpo"))
        elif side == "buy": cat = "assorbito" if pos == "wick_alto" else ("iniziativa_estremo" if pos == "wick_basso" else ("iniziativa" if won else "assorbito_corpo"))
        key = (side, round(p)); prev = [j for j in hist.get(key, []) if i - 10 <= j < i]; stack = len(prev)
        if vol > 0: hist.setdefault(key, []).append(i)
        rel_vwap = (c[i] - vwap[i]) * sgn               # >0: il prezzo e' gia' dalla parte dell'aggressore rispetto al VWAP
        pos_rng = (p - lo_so[i]) / (hi_so[i] - lo_so[i]) if hi_so[i] > lo_so[i] else 0.5
        # pullback: negli ultimi 30 minuti il prezzo si e' allontanato dall'estremo a favore dell'aggressore?
        w0 = max(0, i - 30); ext = c[w0:i+1].max() if sgn > 0 else c[w0:i+1].min()
        pull = (ext - c[i]) * sgn                        # quanto il prezzo e' "tornato indietro" rispetto all'estremo recente (>0 = pullback)
        # forward
        def fwd(k): return ((c[min(n-1, i+k)] - c[i]) * sgn) if i + k < n else np.nan
        f5, f15, f30, f60 = fwd(5), fwd(15), fwd(30), fwd(60)
        fh, fl = h[i+1:i+31], l[i+1:i+31]
        mfe = ((fh.max() - c[i]) if sgn > 0 else (c[i] - fl.min())) if len(fh) else np.nan
        mae = ((c[i] - fl.min()) if sgn > 0 else (fh.max() - c[i])) if len(fh) else np.nan
        # ritorno al livello e accettazione oltre (nella direzione dell'aggressore)
        rev = None; acc = None
        for j in range(i+1, n):
            if rev is None and l[j] <= p <= h[j]: rev = j
            if (c[j] - p) * sgn >= ACC and (o[j] - p) * sgn > 0: acc = j; break
        # dopo l'accettazione: escursione ed eventuale ritorno al livello ("uscita per la parte passiva")
        acc_mfe15 = acc_mfe30 = acc_ret = acc_race = np.nan; flip_hold = flip_f15 = np.nan; t_ret = np.nan; reload_flip = np.nan
        if acc is not None and acc + 1 < n:
            ah, al = h[acc+1:acc+31], l[acc+1:acc+31]
            acc_mfe15 = ((h[acc+1:acc+16].max() - c[acc]) if sgn > 0 else (c[acc] - l[acc+1:acc+16].min())) if acc + 1 < n else np.nan
            acc_mfe30 = ((ah.max() - c[acc]) if sgn > 0 else (c[acc] - al.min()))
            acc_ret = int(bool(((al <= p) & (ah >= p)).any()))        # il prezzo torna al livello entro 30 min dopo l'accettazione
            # gara: +10 pt a favore prima di -5 pt contro (dalla chiusura di accettazione)
            up = np.where(((ah - c[acc]) * sgn if sgn > 0 else (c[acc] - al) ) >= 10)[0]; dn = np.where(((c[acc] - al) if sgn > 0 else (ah - c[acc])) >= 5)[0]
            ui = up[0] if len(up) else 10**9; di = dn[0] if len(dn) else 10**9
            acc_race = np.nan if (ui == 10**9 and di == 10**9) else int(ui < di)
            # ritorno al livello dopo l'accettazione (retest) e cambio di polarita': il livello regge dall'altra parte?
            rr = None
            for j in range(acc+1, min(n, acc+31)):
                if l[j] <= p <= h[j]: rr = j; break
            if rr is not None:
                t_ret = rr - acc
                flip_hold = int(all((c[j] - p) * sgn > -ACC for j in range(rr, min(n, rr+11))))   # nessuna chiusura >=1pt dalla parte passiva
                flip_f15 = ((c[min(n-1, rr+15)] - c[rr]) * sgn) if rr + 15 < n else np.nan
                reload_flip = int(any(abs(pp - p) <= 1.0 and rr <= jj <= rr+3 for (jj, pp, ss, vv) in evs if ss == side and jj > acc))
        # tenuta al primo ritorno (per gli assorbiti): il livello regge se nei 10 min dopo il ritorno non c'e' accettazione
        hold = np.nan
        if rev is not None and (acc is None or acc > rev):
            hold = int(all(((c[j] - p) * sgn < ACC) or ((o[j] - p) * sgn <= 0) for j in range(rev, min(n, rev+11))))
        elif rev is not None: hold = 0
        # reload al ritorno: nuovo big trade stesso lato entro +-1 pt nei 3 min dopo il ritorno
        reload_ = np.nan
        if rev is not None:
            reload_ = int(any(abs(pp - p) <= 1.0 and rev <= jj <= rev+3 for (jj, pp, ss, vv) in evs if ss == side and jj > i))
        rows.append(dict(g=str(g), bar=d.bar[i].strftime("%H:%M"), i=i, p=p, side=side, vol=vol, pos=pos, won=int(won), cat=cat,
                         wick_frac=(1 - (bmax - bmin) / rng) if rng > 0 else np.nan, stack=stack, rel_vwap=rel_vwap, pos_rng=pos_rng, pull=pull,
                         f5=f5, f15=f15, f30=f30, f60=f60, mfe30=mfe, mae30=mae,
                         t_rev=(rev - i) if rev is not None else np.nan, t_acc=(acc - i) if acc is not None else np.nan,
                         acc_mfe15=acc_mfe15, acc_mfe30=acc_mfe30, acc_ret=acc_ret, acc_race=acc_race, t_ret=t_ret, flip_hold=flip_hold, flip_f15=flip_f15, reload_flip=reload_flip, hold=hold, reload=reload_))
out = pd.DataFrame(rows); out.to_csv(D/f"bigtrades_eventi_{start}.csv", index=False)
print(start, end, len(out), "eventi"); print(out.cat.value_counts())
