"""
Script 67 — Accettazione oltre il massimo/minimo di un range, con filtro volume

Barre M5 del NQ, sessione NY 15:30-22:00 (un anno: giugno 2024 - maggio 2025).

RANGE (a ogni candela t, guardando le L candele precedenti, L = 24 = 2 ore):
- range_hi = max high, range_lo = min low delle L candele precedenti (t esclusa)
- ampiezza = range_hi - range_lo in [AMP_MIN, AMP_MAX]  (base 100-150, varianti 60-100 e 150-250)
- massimo e minimo "vecchi" di almeno 3 candele (non fatti nelle ultime 3)
- almeno 12 candele (1 ora) nella finestra

ENTRY: la candela t chiude con il CORPO interamente oltre il range
  long:  min(open, close) > range_hi     short: max(open, close) < range_lo
  entry = close + 1 tick di slippage; stop = estremo opposto della candela +/- 2 tick
  target: RR 1 / 1.5 / 2 / 3 e "range" (= ampiezza del range sopra l'entry); uscita 22:00
  una entry per direzione ogni 6 candele (30 min) per non contare la stessa rottura piu' volte

VOLUME: vol_rel = volume della candela / media delle 20 candele precedenti.
  Bucket: <1x, 1-1.5x, 1.5-2x, >2x. Volume reale CME.

Output: data/accettazione_trade.parquet, data/output_accettazione.txt
"""

import numpy as np
import pandas as pd
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_M1 = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
OUT_TRADE = CARTELLA_DATI / "accettazione_trade.parquet"
OUT_TXT = CARTELLA_DATI / "output_accettazione.txt"

T_INI, T_FIN = "15:30", "22:00"
TF = 5
L = 24            # candele di lookback (2 ore)
MIN_BARRE = 12    # almeno 1 ora di range
ETA_MIN = 3       # estremi vecchi di almeno 3 candele
VOL_LOOK = 20
COOLDOWN = 6
AMPIEZZE = {"60-100": (60, 100), "100-150": (100, 150), "150-250": (150, 250)}
RR = [1.0, 1.5, 2.0, 3.0]
TICK = 0.25
SLIP_E, SLIP_S, SLIP_T = 1, 2, 1
COMM, USD_PT = 5.0, 20.0


def carica():
    df = pd.read_csv(FILE_M1, usecols=["ts_event", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("Europe/Rome")
    df = df.set_index("ts").sort_index().drop(columns="ts_event")
    df = df[~df.index.duplicated(keep="last")]
    return df


def barre_sessione(m1):
    b = m1.resample(f"{TF}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    t0, t1 = pd.Timestamp(T_INI).time(), pd.Timestamp(T_FIN).time()
    return b[(b.index.time >= t0) & (b.index.time < t1)]


def segnali(giorno):
    """Segnali di accettazione per una giornata (DataFrame M5 della sessione)."""
    out = []
    h, l, o, c, v = (giorno["high"].to_numpy(), giorno["low"].to_numpy(), giorno["open"].to_numpy(),
                     giorno["close"].to_numpy(), giorno["volume"].to_numpy())
    idx = giorno.index
    ultimo = {"long": -99, "short": -99}
    for t in range(MIN_BARRE, len(giorno)):
        i0 = max(0, t - L)
        i1 = t - ETA_MIN                      # gli estremi del range escludono le ultime ETA_MIN candele
        hw, lw = h[i0:i1], l[i0:i1]
        if len(hw) < MIN_BARRE:
            continue
        range_hi, range_lo = hw.max(), lw.min()
        amp = range_hi - range_lo
        i_hi, i_lo = i0 + int(np.argmax(hw)), i0 + int(np.argmin(lw))
        cmin, cmax = min(o[t], c[t]), max(o[t], c[t])
        pmin, pmax = min(o[t - 1], c[t - 1]), max(o[t - 1], c[t - 1])
        # prima candela con il corpo interamente oltre (la precedente non lo era ancora)
        if cmin > range_hi and not (pmin > range_hi):
            d = "long"
        elif cmax < range_lo and not (pmax < range_lo):
            d = "short"
        else:
            continue
        if t - ultimo[d] < COOLDOWN:
            continue
        ultimo[d] = t
        vmean = v[max(0, t - VOL_LOOK):t].mean()
        out.append(dict(ts=idx[t], direzione=d, range_hi=range_hi, range_lo=range_lo, ampiezza=amp,
                        open=o[t], high=h[t], low=l[t], close=c[t], volume=v[t],
                        vol_rel=v[t] / vmean if vmean > 0 else np.nan,
                        corpo=abs(c[t] - o[t]), range_candela=h[t] - l[t],
                        n_barre_range=t - i0, eta_estremo=min(t - i_hi, t - i_lo)))
    return out


def simula(s, m1, target_pt):
    d = s["direzione"]; sgn = 1 if d == "long" else -1
    entry = s["close"] + sgn * SLIP_E * TICK
    stop = (s["low"] - SLIP_S * TICK) if d == "long" else (s["high"] + SLIP_S * TICK)
    R = sgn * (entry - stop)
    if R <= 0:
        return None
    target = entry + sgn * target_pt
    fine = pd.Timestamp.combine(s["ts"].date(), pd.Timestamp(T_FIN).time()).tz_localize("Europe/Rome")
    bars = m1.loc[s["ts"] + pd.Timedelta(minutes=TF):fine]
    if bars.empty:
        return None
    hi, lo, cl = bars.high.to_numpy(), bars.low.to_numpy(), bars.close.to_numpy()
    it = np.flatnonzero(hi >= target) if d == "long" else np.flatnonzero(lo <= target)
    is_ = np.flatnonzero(lo <= stop) if d == "long" else np.flatnonzero(hi >= stop)
    it = it[0] if len(it) else None; is_ = is_[0] if len(is_) else None
    if is_ is not None and (it is None or is_ <= it):
        esito, xp = "stop", stop - sgn * SLIP_S * TICK
    elif it is not None:
        esito, xp = "target", target - sgn * SLIP_T * TICK
    else:
        esito, xp = "no_result", cl[-1]
    pnl = sgn * (xp - entry)
    return dict(entry=entry, stop=stop, R_punti=R, esito=esito, pnl_R=pnl / R, pnl_usd=pnl * USD_PT - COMM)


def stat(df):
    if len(df) == 0:
        return None
    w = (df.esito == "target").mean() * 100
    g = df.loc[df.pnl_R > 0, "pnl_R"].sum(); l = df.loc[df.pnl_R < 0, "pnl_R"].sum()
    eq = df.sort_values("ts").pnl_R.cumsum()
    return dict(n=len(df), win=round(w, 1), exp=round(df.pnl_R.mean(), 3), pnl=round(df.pnl_R.sum(), 1),
                pf=round(g / abs(l), 2) if l else np.inf, dd=round((eq - eq.cummax()).min(), 1))


def tab(df, chiavi, titolo, out):
    rows = []
    for k, g in df.groupby(chiavi, dropna=False, observed=True):
        s = stat(g)
        if s:
            rows.append(dict(zip(chiavi, k if isinstance(k, tuple) else (k,)), **s))
    out.append(f"\n=== {titolo} ===")
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        out.append(pd.DataFrame(rows).to_string(index=False))


def main():
    m1 = carica()
    m5 = barre_sessione(m1)
    seg = []
    for g, d in m5.groupby(m5.index.date):
        seg += segnali(d)
    S = pd.DataFrame(seg)
    S["amp_bucket"] = pd.cut(S.ampiezza, [0, 60, 100, 150, 250, 10000],
                             labels=["<60", "60-100", "100-150", "150-250", ">250"])
    S["vol_bucket"] = pd.cut(S.vol_rel, [0, 1, 1.5, 2, 100], labels=["<1x", "1-1.5x", "1.5-2x", ">2x"])
    S["ora"] = S.ts.dt.hour
    S["mese"] = S.ts.dt.strftime("%Y-%m")

    rows = []
    for _, s in S.iterrows():
        R0 = (s.close + SLIP_E * TICK - (s.low - SLIP_S * TICK)) if s.direzione == "long" \
             else ((s.high + SLIP_S * TICK) - (s.close - SLIP_E * TICK))
        for nome, tp in [(f"RR{r}", r * R0) for r in RR] + [("range", s.ampiezza)]:
            r = simula(s, m1, tp)
            if r:
                rows.append(dict(s.to_dict(), target=nome, **r))
    T = pd.DataFrame(rows)
    T.to_parquet(OUT_TRADE)

    out = [f"Segnali di accettazione (tutte le ampiezze): {len(S)}  in {S.ts.dt.date.nunique()} giornate",
           "\nSegnali per ampiezza del range:", S.amp_bucket.value_counts().sort_index().to_string(),
           "\nSegnali per volume relativo:", S.vol_bucket.value_counts().sort_index().to_string()]
    base = T[T.amp_bucket == "100-150"]
    tab(base, ["target"], "RANGE 100-150: tutti i segnali, per target", out)
    tab(base, ["target", "vol_bucket"], "RANGE 100-150: per target e volume relativo (il trigger)", out)
    tab(base[base.target == "RR2.0"], ["vol_bucket", "direzione"], "RANGE 100-150, RR 2: volume x direzione", out)
    tab(T[T.target == "RR2.0"], ["amp_bucket", "vol_bucket"], "RR 2: ampiezza del range x volume", out)
    tab(T[T.target == "RR2.0"], ["amp_bucket"], "RR 2: per ampiezza del range (senza filtro volume)", out)
    alto = base[base.vol_rel >= 1.5]
    tab(alto, ["target"], "RANGE 100-150, volume >= 1.5x: per target", out)
    tab(alto[alto.target == "RR2.0"], ["ora"], "RANGE 100-150, volume >= 1.5x, RR 2: per ora", out)
    tab(alto[alto.target == "RR2.0"], ["mese"], "RANGE 100-150, volume >= 1.5x, RR 2: per mese", out)
    tab(base[base.target == "RR2.0"], ["ora"], "RANGE 100-150, RR 2, senza filtro volume: per ora", out)
    base2 = base[base.target == "RR2.0"].copy()
    base2["corpo_pct"] = pd.cut(base2.corpo / base2.range_candela, [0, 0.5, 0.7, 0.85, 1.0],
                                labels=["<50%", "50-70%", "70-85%", ">85%"])
    tab(base2, ["corpo_pct", "vol_bucket"], "RANGE 100-150, RR 2: corpo/range della candela x volume", out)
    base2["R_bucket"] = pd.cut(base2.R_punti, [0, 20, 35, 50, 1000], labels=["<20 pt", "20-35", "35-50", ">50"])
    tab(base2, ["R_bucket"], "RANGE 100-150, RR 2: per ampiezza dello stop", out)
    txt = "\n".join(out)
    OUT_TXT.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
