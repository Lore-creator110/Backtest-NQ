"""
Script 64 — NQ vs ES: chi rompe prima l'IVB, e c'e' edge quando l'ES anticipa?

Per ogni giornata e per ciascun indice:
- IVB = high/low del range 15:30-16:00 (ora italiana)
- rottura = prima candela (M1 e, separatamente, M5) dopo le 16:00 che CHIUDE con il corpo
  interamente oltre l'IVB (stessa regola dello script 02); direzione long/short
Poi:
- classificazione delle giornate: chi rompe prima, ritardo in minuti, direzioni concordi o no
- quando l'ES rompe per primo: quanto spesso e dopo quanto il NQ segue nella stessa direzione
- simulazione sul NQ di tre entry:
    A) al momento in cui il NQ rompe (regola classica), stratificata per "chi ha rotto prima"
    B) al momento in cui l'ES rompe, se il NQ non ha ancora rotto (entry anticipata)
    C) al momento in cui l'ES rompe, ma solo se il NQ e' gia' oltre la meta' del suo IVB nella
       stessa direzione (anticipata con conferma)
  stop = lato opposto dell'IVB NQ (variante: meta' IVB); target 1.5R / 2R / 3R; uscita 22:00.
  Frizioni: 1 tick entry, 2 tick stop, 1 tick target, 5 $ round trip.

Output: data/nq_es_ivb_giorni.csv, data/nq_es_ivb_trade.parquet, report a video.
"""

import numpy as np
import pandas as pd
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_NQ = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
FILE_ES = CARTELLA_DATI / "ES_M1_2024-06-01_2025-06-01.csv"
OUT_GIORNI = CARTELLA_DATI / "nq_es_ivb_giorni.csv"
OUT_TRADE = CARTELLA_DATI / "nq_es_ivb_trade.parquet"

T_IVB_INI, T_IVB_FIN, T_FINE = "15:30", "16:00", "22:00"
RR = [1.5, 2.0, 3.0]
TICK_NQ = 0.25
SLIP_E, SLIP_S, SLIP_T = 1, 2, 1
COMM = 5.0
USD_PT = 20.0


def carica(path):
    df = pd.read_csv(path, usecols=["ts_event", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("Europe/Rome")
    df = df.set_index("ts").sort_index().drop(columns="ts_event")
    df = df[~df.index.duplicated(keep="last")]
    return df


def m5(df):
    return df.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"])


def rottura(bars, hi, lo):
    """Prima barra dopo le 16:00 con corpo interamente oltre l'IVB. Ritorna (ts_chiusura, dir) o (None, None)."""
    t0, t1 = pd.Timestamp(T_IVB_FIN).time(), pd.Timestamp(T_FINE).time()
    b = bars[(bars.index.time >= t0) & (bars.index.time < t1)]
    cmin, cmax = b[["open", "close"]].min(axis=1), b[["open", "close"]].max(axis=1)
    up = b.index[cmin > hi]
    dn = b.index[cmax < lo]
    cands = []
    if len(up): cands.append((up[0], "long"))
    if len(dn): cands.append((dn[0], "short"))
    if not cands:
        return None, None
    return min(cands)


def giornata(nq, es, giorno):
    t0, t1 = pd.Timestamp(T_IVB_INI).time(), pd.Timestamp(T_IVB_FIN).time()
    out = {"data": giorno}
    for nome, df in [("nq", nq), ("es", es)]:
        d = df[df.index.date == giorno]
        ivb = d[(d.index.time >= t0) & (d.index.time < t1)]
        if len(ivb) < 20:
            return None
        hi, lo = ivb["high"].max(), ivb["low"].min()
        out[f"{nome}_ivb_hi"], out[f"{nome}_ivb_lo"] = hi, lo
        for tf, bars in [("m1", d), ("m5", m5(d))]:
            ts, direz = rottura(bars, hi, lo)
            # orario di chiusura della barra = inizio + durata
            out[f"{nome}_{tf}_ts"] = ts + pd.Timedelta(minutes=1 if tf == "m1" else 5) if ts is not None else pd.NaT
            out[f"{nome}_{tf}_dir"] = direz
    return out


def classifica(g, tf):
    a, b = g[f"nq_{tf}_ts"], g[f"es_{tf}_ts"]
    if pd.isna(a) and pd.isna(b):
        return "nessuno", np.nan
    if pd.isna(a):
        return "solo_es", np.nan
    if pd.isna(b):
        return "solo_nq", np.nan
    diff = (a - b).total_seconds() / 60  # >0: ES prima
    if diff > 0:
        return "es_prima", diff
    if diff < 0:
        return "nq_prima", diff
    return "insieme", 0.0


def simula_nq(nq_g, t_entry, direz, hi, lo, stop_mode, rr):
    """Entry al close della barra M1 che chiude a t_entry (t_entry = fine barra)."""
    bar = nq_g[nq_g.index == t_entry - pd.Timedelta(minutes=1)]
    if bar.empty:
        return None
    entry = bar["close"].iloc[0] + (SLIP_E * TICK_NQ if direz == "long" else -SLIP_E * TICK_NQ)
    mid = (hi + lo) / 2
    if direz == "long":
        stop = (lo if stop_mode == "opposto" else mid) - SLIP_S * TICK_NQ
        R = entry - stop
        target = entry + rr * R
    else:
        stop = (hi if stop_mode == "opposto" else mid) + SLIP_S * TICK_NQ
        R = stop - entry
        target = entry - rr * R
    if R <= 0:
        return None
    fine = pd.Timestamp.combine(t_entry.date(), pd.Timestamp(T_FINE).time()).tz_localize("Europe/Rome")
    bars = nq_g.loc[t_entry:fine]
    if bars.empty:
        return None
    h, l, c = bars["high"].to_numpy(), bars["low"].to_numpy(), bars["close"].to_numpy()
    if direz == "long":
        it, is_ = np.flatnonzero(h >= target), np.flatnonzero(l <= stop)
    else:
        it, is_ = np.flatnonzero(l <= target), np.flatnonzero(h >= stop)
    it = it[0] if len(it) else None
    is_ = is_[0] if len(is_) else None
    if is_ is not None and (it is None or is_ <= it):
        esito, xp = "stop", stop
    elif it is not None:
        esito, xp = "target", target - (SLIP_T * TICK_NQ if direz == "long" else -SLIP_T * TICK_NQ)
    else:
        esito, xp = "no_result", c[-1]
    pnl = (xp - entry) if direz == "long" else (entry - xp)
    return dict(entry=entry, stop=stop, target=target, R_punti=R, esito=esito,
                pnl_R=pnl / R, pnl_usd=pnl * USD_PT - COMM)


def stat(df):
    if len(df) == 0:
        return None
    w = (df["esito"] == "target").mean() * 100
    g = df.loc[df.pnl_R > 0, "pnl_R"].sum(); l = df.loc[df.pnl_R < 0, "pnl_R"].sum()
    return dict(n=len(df), win=round(w, 1), exp=round(df.pnl_R.mean(), 3), pnl=round(df.pnl_R.sum(), 1),
                pf=round(g / abs(l), 2) if l else np.inf)


def tab(df, chiavi, titolo):
    rows = []
    for k, g in df.groupby(chiavi, dropna=False):
        s = stat(g)
        if s: rows.append(dict(zip(chiavi, k if isinstance(k, tuple) else (k,)), **s))
    print(f"\n=== {titolo} ===")
    with pd.option_context("display.width", 200, "display.max_rows", 300):
        print(pd.DataFrame(rows).to_string(index=False))


def main():
    nq, es = carica(FILE_NQ), carica(FILE_ES)
    giorni = sorted(set(nq.index.date) & set(es.index.date))
    righe = [r for r in (giornata(nq, es, g) for g in giorni) if r]
    G = pd.DataFrame(righe)
    for tf in ["m1", "m5"]:
        cl = [classifica(r, tf) for _, r in G.iterrows()]
        G[f"chi_{tf}"] = [c[0] for c in cl]
        G[f"ritardo_{tf}"] = [c[1] for c in cl]
        G[f"concordi_{tf}"] = np.where(G[f"nq_{tf}_dir"].notna() & G[f"es_{tf}_dir"].notna(),
                                       G[f"nq_{tf}_dir"] == G[f"es_{tf}_dir"], np.nan)
    G.to_csv(OUT_GIORNI, index=False)

    print(f"Giornate analizzate: {len(G)}")
    for tf in ["m1", "m5"]:
        print(f"\n--- Rottura IVB su {tf.upper()} ---")
        print(G[f"chi_{tf}"].value_counts().to_string())
        both = G[G[f"chi_{tf}"].isin(["es_prima", "nq_prima", "insieme"])]
        print(f"Direzioni concordi quando rompono entrambi: {both[f'concordi_{tf}'].astype(bool).mean()*100:.1f}%  (n={len(both)})")
        ep = G[G[f"chi_{tf}"] == "es_prima"]
        if len(ep):
            print(f"ES prima: ritardo NQ mediano {ep[f'ritardo_{tf}'].median():.0f} min, medio {ep[f'ritardo_{tf}'].mean():.0f}, "
                  f"entro 5 min {(ep[f'ritardo_{tf}']<=5).mean()*100:.0f}%, entro 15 min {(ep[f'ritardo_{tf}']<=15).mean()*100:.0f}%; "
                  f"stessa direzione {ep[f'concordi_{tf}'].astype(bool).mean()*100:.0f}%")
        np_ = G[G[f"chi_{tf}"] == "nq_prima"]
        if len(np_):
            print(f"NQ prima: ritardo ES mediano {-np_[f'ritardo_{tf}'].median():.0f} min; stessa direzione {np_[f'concordi_{tf}'].astype(bool).mean()*100:.0f}%")

    # ---- Simulazioni sul NQ (rotture M1) ----
    trades = []
    for _, r in G.iterrows():
        g = nq[nq.index.date == r["data"]]
        hi, lo = r["nq_ivb_hi"], r["nq_ivb_lo"]
        chi = r["chi_m1"]
        # A) entry alla rottura del NQ, etichettata per chi ha rotto prima
        if pd.notna(r["nq_m1_ts"]):
            for sm in ["opposto", "meta"]:
                for rr in RR:
                    res = simula_nq(g, r["nq_m1_ts"], r["nq_m1_dir"], hi, lo, sm, rr)
                    if res:
                        trades.append(dict(data=r["data"], entry_tipo="A_rottura_NQ", chi=chi,
                                           concordi=r["concordi_m1"], stop_mode=sm, rr=rr, direzione=r["nq_m1_dir"],
                                           ora=r["nq_m1_ts"].hour, **res))
        # B/C) entry alla rottura dell'ES, se il NQ non ha ancora rotto
        if pd.notna(r["es_m1_ts"]) and (pd.isna(r["nq_m1_ts"]) or r["es_m1_ts"] < r["nq_m1_ts"]):
            t, d = r["es_m1_ts"], r["es_m1_dir"]
            bar = g[g.index == t - pd.Timedelta(minutes=1)]
            if bar.empty:
                continue
            c = bar["close"].iloc[0]
            mid = (hi + lo) / 2
            conferma = (c > mid) if d == "long" else (c < mid)
            nq_segue = pd.notna(r["nq_m1_ts"]) and r["nq_m1_dir"] == d
            for sm in ["opposto", "meta"]:
                for rr in RR:
                    res = simula_nq(g, t, d, hi, lo, sm, rr)
                    if res:
                        base = dict(data=r["data"], chi=chi, concordi=r["concordi_m1"], stop_mode=sm, rr=rr,
                                    direzione=d, ora=t.hour, nq_segue=nq_segue, **res)
                        trades.append(dict(entry_tipo="B_anticipo_ES", **base))
                        if conferma:
                            trades.append(dict(entry_tipo="C_anticipo_ES_conf", **base))
    T = pd.DataFrame(trades)
    T.to_parquet(OUT_TRADE)

    print("\n" + "#" * 70 + "\nSIMULAZIONI SUL NQ (rotture su M1)\n" + "#" * 70)
    tab(T[T.entry_tipo == "A_rottura_NQ"], ["stop_mode", "rr", "chi"], "A) entry alla rottura NQ, per chi ha rotto prima")
    tab(T[T.entry_tipo == "A_rottura_NQ"], ["stop_mode", "rr", "concordi"], "A) entry alla rottura NQ, per concordanza di direzione")
    tab(T[T.entry_tipo != "A_rottura_NQ"], ["entry_tipo", "stop_mode", "rr"], "B/C) entry anticipata alla rottura ES (NQ non ancora rotto)")
    tab(T[T.entry_tipo == "B_anticipo_ES"], ["stop_mode", "rr", "nq_segue"], "B) anticipata: il NQ poi ha rotto nella stessa direzione?")
    tab(T[(T.entry_tipo == "A_rottura_NQ") & (T.rr == 2.0) & (T.stop_mode == "opposto")], ["ora"], "A) rottura NQ, RR 2, stop opposto, per ora della rottura")
    tab(T[(T.entry_tipo == "B_anticipo_ES") & (T.rr == 2.0) & (T.stop_mode == "opposto")], ["ora"], "B) anticipata, RR 2, stop opposto, per ora")
    print(f"\nSalvati: {OUT_GIORNI.name}, {OUT_TRADE.name}")


if __name__ == "__main__":
    main()
