"""
Script 53 - Strategia completa: bias IVB -> profilo ancorato alla rottura -> big trades in tre modi
  + monitor dello spostamento del POC (15 e 30 min) dalla rottura IVB.
Uso: python 53_... m1|m5 [start] [end]
  m1 / m5 = time frame della candela di accettazione della bias (corpo interamente fuori dalla box 15:30-16:00)
Output: data/strat53_eventi_<tf>.csv, data/strat53_poc_<tf>.csv
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent.parent / "data"
TF = sys.argv[1] if len(sys.argv) > 1 else "m1"
start = sys.argv[2] if len(sys.argv) > 2 else "2024-08-01"; end = sys.argv[3] if len(sys.argv) > 3 else "2025-06-01"
SOGLIA = 50; TOL = 2.0; TICK = 0.25; FINE_TRADE = "20:00"; RECUP_MAX = 10
fp = pd.read_parquet(D/"footprint_m1_2024-08_2025-06.parquet")
fp = fp[(fp.bar_m1 >= pd.Timestamp(start, tz="Europe/Rome")) & (fp.bar_m1 < pd.Timestamp(end, tz="Europe/Rome"))]
t = fp.bar_m1.dt.time; fp = fp[(t >= pd.Timestamp("15:30").time()) & (t < pd.Timestamp("22:00").time())]
m1 = pd.read_parquet(D/"m1_full_day.parquet")
m1 = m1[(m1.bar >= pd.Timestamp(start, tz="Europe/Rome")) & (m1.bar < pd.Timestamp(end, tz="Europe/Rome"))]
tt = m1.bar.dt.time; m1 = m1[(tt >= pd.Timestamp("15:30").time()) & (tt < pd.Timestamp("22:00").time())].copy(); m1["g"] = m1.bar.dt.date
fp["g"] = fp.bar_m1.dt.date
cells_by_bar = {b: (d.price_level.values, d.volume.values, d.volume_buy.values, d.volume_sell.values) for b, d in fp.groupby("bar_m1")}

def va_from(running):
    if not running: return None
    pr = np.fromiter(running.keys(), dtype=float); vo = np.fromiter(running.values(), dtype=float); o = np.argsort(pr); pr, vo = pr[o], vo[o]
    pi = int(np.argmax(vo)); tot = vo.sum(); lo = hi = pi; acc = vo[pi]; n = len(vo)
    while acc < 0.7*tot and (lo > 0 or hi < n-1):
        up = vo[hi+1] if hi+1 < n else -1; dn = vo[lo-1] if lo-1 >= 0 else -1
        if up >= dn: hi += 1; acc += vo[hi]
        else: lo -= 1; acc += vo[lo]
    return pr[pi], pr[hi], pr[lo]

def zona(p, vah, val):
    if p > vah + TOL: return "sopra_VAH"
    if abs(p - vah) <= TOL: return "VAH"
    if p < val - TOL: return "sotto_VAL"
    if abs(p - val) <= TOL: return "VAL"
    return "dentro_VA"

def sim(h, l, c, pos, dirz):
    close = c[pos]
    if dirz == "long": entry = close + TICK; risk = entry - (l[pos] - 2*TICK); stop = l[pos] - 2*TICK; target = entry + 2*risk - TICK
    else: entry = close - TICK; risk = (h[pos] + 2*TICK) - entry; stop = h[pos] + 2*TICK; target = entry - 2*risk + TICK
    if risk <= 0.5: return None
    fh, fl = h[pos+1:], l[pos+1:]
    if len(fh) == 0: return None
    if dirz == "long": s = np.where(fl <= stop)[0]; tg = np.where(fh >= target)[0]
    else: s = np.where(fh >= stop)[0]; tg = np.where(fl <= target)[0]
    si = s[0] if len(s) else 10**9; ti = tg[0] if len(tg) else 10**9
    esito = "no_result" if (si == 10**9 and ti == 10**9) else ("stop" if si <= ti else "target")
    ex = c[-1] if esito == "no_result" else (stop if esito == "stop" else target)
    pnl = (ex - entry) if dirz == "long" else (entry - ex)
    return dict(esito=esito, pnl=pnl, R=pnl/risk, risk=risk)

eventi = []; pocrows = []
for g, d in m1.groupby("g"):
    d = d.sort_values("bar").reset_index(drop=True); n = len(d)
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values; bars = list(d.bar); tm = [b.strftime("%H:%M") for b in bars]
    # ---- IVB box 15:30-15:59 ----
    box = [i for i in range(n) if tm[i] < "16:00"]
    if len(box) < 20: continue
    ivb_h, ivb_l = h[box].max(), l[box].min()
    # ---- bias: prima candela (M1 o M5) con corpo interamente fuori dalla box ----
    bias = None; bt = None
    if TF == "m1":
        for i in range(len(box), n):
            if tm[i] >= FINE_TRADE: break
            bmin, bmax = min(o[i], c[i]), max(o[i], c[i])
            if bmin > ivb_h: bias, bt = "long", i; break
            if bmax < ivb_l: bias, bt = "short", i; break
    else:
        i = len(box)
        while i + 4 < n:
            if tm[i] >= FINE_TRADE: break
            o5, c5 = o[i], c[i+4]; bmin, bmax = min(o5, c5), max(o5, c5)
            if bmin > ivb_h: bias, bt = "long", i+4; break
            if bmax < ivb_l: bias, bt = "short", i+4; break
            i += 5
    if bias is None: continue
    sgn_b = 1 if bias == "long" else -1
    # ---- profilo ancorato alla rottura (dalla candela di accettazione inclusa) ----
    running = {}; va = None
    assorbiti = []   # (bar idx, livello, side, vol, zona) in attesa di recupero
    poc_hist = []    # (idx, poc)
    for i in range(bt, n):
        cell = cells_by_bar.get(bars[i])
        trade_ok = tm[i] < FINE_TRADE
        # --- recupero: candela i accetta col corpo un livello assorbito nei RECUP_MAX minuti precedenti ---
        if cell is not None and trade_ok and va is not None:
            for a in list(assorbiti):
                ai, ap, aside, avol, az, awick = a
                if i - ai > RECUP_MAX: assorbiti.remove(a); continue
                sg = -1 if aside == "sell" else 1
                if (c[i] - ap) * sg >= 1.0 and (o[i] - ap) * sg > 0:   # corpo oltre il livello nella direzione dell'aggressore
                    dirz = "short" if aside == "sell" else "long"
                    r = sim(h, l, c, i, dirz)
                    if r: eventi.append(dict(g=str(g), bar=tm[i], tipo="recuperato", zona=az, dirz=dirz, con_bias=int((dirz == bias)), vol=avol, wick=awick, minuti=i-ai, **r))
                    assorbiti.remove(a)
        if cell is not None and trade_ok and va is not None and i > bt:
            pl, vol, vb, vs = cell
            if vb.max(initial=0) >= SOGLIA or vs.max(initial=0) >= SOGLIA:
                poc, vah, val = va
                bmin, bmax = min(o[i], c[i]), max(o[i], c[i]); rng = h[i] - l[i]
                if rng > 0:
                    wick_tot = 1 - (bmax - bmin)/rng
                    # --- assorbimento sul wick (sell su wick basso -> long; buy su wick alto -> short) ---
                    m = (vs >= SOGLIA) & (pl < bmin - TICK/2)
                    if m.any():
                        p = float(pl[m][np.argmax(vs[m])]); z = zona(l[i], vah, val)
                        r = sim(h, l, c, i, "long")
                        if r: eventi.append(dict(g=str(g), bar=tm[i], tipo="assorbito", zona=z, dirz="long", con_bias=int(bias == "long"), vol=int(vs[m].max()), wick=wick_tot, minuti=0, **r))
                        assorbiti.append((i, p, "sell", int(vs[m].max()), z, wick_tot))
                    m = (vb >= SOGLIA) & (pl > bmax + TICK/2)
                    if m.any():
                        p = float(pl[m][np.argmax(vb[m])]); z = zona(h[i], vah, val)
                        r = sim(h, l, c, i, "short")
                        if r: eventi.append(dict(g=str(g), bar=tm[i], tipo="assorbito", zona=z, dirz="short", con_bias=int(bias == "short"), vol=int(vb[m].max()), wick=wick_tot, minuti=0, **r))
                        assorbiti.append((i, p, "buy", int(vb[m].max()), z, wick_tot))
                    # --- iniziativa nel corpo, nella direzione della candela ---
                    inb = (pl >= bmin - TICK/2) & (pl <= bmax + TICK/2)
                    if c[i] > o[i] and (inb & (vb >= SOGLIA)).any():
                        z = zona(c[i], vah, val); r = sim(h, l, c, i, "long")
                        if r: eventi.append(dict(g=str(g), bar=tm[i], tipo="iniziativa", zona=z, dirz="long", con_bias=int(bias == "long"), vol=int(vb[inb].max()), wick=wick_tot, minuti=0, **r))
                    if c[i] < o[i] and (inb & (vs >= SOGLIA)).any():
                        z = zona(c[i], vah, val); r = sim(h, l, c, i, "short")
                        if r: eventi.append(dict(g=str(g), bar=tm[i], tipo="iniziativa", zona=z, dirz="short", con_bias=int(bias == "short"), vol=int(vs[inb].max()), wick=wick_tot, minuti=0, **r))
        # --- aggiorna profilo ---
        if cell is not None:
            pl, vol, vb, vs = cell
            for p, v in zip(pl, vol): running[p] = running.get(p, 0.0) + float(v)
            if (vb.max(initial=0) >= SOGLIA) or (vs.max(initial=0) >= SOGLIA) or ((i - bt) % 5 == 0): va = va_from(running)
        # --- monitor POC ogni 15 min dalla rottura ---
        if (i - bt) % 15 == 0 and (i - bt) > 0:
            vv = va_from(running)
            if vv: poc_hist.append((i, vv[0], vv[1], vv[2]))
    # ---- righe del monitor: per ogni checkpoint, spostamento del POC vs 15 e 30 min prima, esiti successivi ----
    for k, (i, poc, vah, val) in enumerate(poc_hist):
        d15 = (poc - poc_hist[k-1][1]) * sgn_b if k >= 1 else np.nan
        d30 = (poc - poc_hist[k-2][1]) * sgn_b if k >= 2 else np.nan
        def fwd(m): return ((c[min(n-1, i+m)] - c[i]) * sgn_b) if i + m < n else np.nan
        pocrows.append(dict(g=str(g), bar=tm[i], min_da_rottura=i-bt, bias=bias, poc=poc, d15=d15, d30=d30, ivb_h=ivb_h, ivb_l=ivb_l, close_i=c[i], close_sess=c[-1], poc_vs_box=((poc - ivb_h) if bias=='long' else (ivb_l - poc)), prezzo_vs_box=((c[i]-ivb_h) if bias=='long' else (ivb_l-c[i])),
                            prezzo_vs_poc=(c[i]-poc)*sgn_b, f30=fwd(30), f60=fwd(60), fclose=(c[-1]-c[i])*sgn_b,
                            n_shift_contro=sum(1 for j in range(max(1,k-1), k+1) if (poc_hist[j][1]-poc_hist[j-1][1])*sgn_b < 0)))
E = pd.DataFrame(eventi); Pc = pd.DataFrame(pocrows)
E.to_csv(D/f"strat53_eventi_{TF}.csv", index=False); Pc.to_csv(D/f"strat53_poc_{TF}.csv", index=False)
print(TF, "eventi", len(E), "giorni con bias", E.g.nunique() if len(E) else 0, "righe POC", len(Pc))
print(E.groupby(["tipo","con_bias"]).size())
