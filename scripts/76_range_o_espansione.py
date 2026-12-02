# -*- coding: utf-8 -*-
"""
76_range_o_espansione.py
========================
STUDIO: alle 16:30 (dopo la prima ora di New York) si puo' capire se il resto della sessione
sara' di RANGE (rotazione, chiude vicino a dove era) o di ESPANSIONE (direzionale, va lontano)?

Che cosa si misura sul resto della sessione, dalle 16:30 alle 22:00 (ora italiana):
  EFFICIENZA = |chiusura 22:00 - prezzo 16:30| / (massimo - minimo 16:30-22:00)
               0 = torna da dove era partito (range), 1 = chiude sull'estremo (trend)
  sessione DIREZIONALE se efficienza >= 0,5; di RANGE se < 0,2
  AMPIEZZA  = range 16:30-22:00 diviso il suo normale (mediana delle 20 sedute prima)

Che cosa si guarda alle 16:30 (tutto disponibile in quel momento):
  apertura dentro o fuori dal range della sessione di ieri, e di quanto
  prima ora (15:30-16:30) stretta o larga rispetto al normale, con volume alto o basso
  le due mezz'ore 15:30-16:00 e 16:00-16:30 dello stesso colore o no
  dove sta il prezzo alle 16:30 nel range della prima ora (sull'estremo o in mezzo)
  (solo 2024-25) range della notte rispetto al normale

Input : data/NQ_M1_2024-06-01_2025-06-01.csv, data/forward/m1_*.parquet
Output: data/output_range_o_espansione.txt (stdout), data/range_o_espansione_giorni.csv
Uso:    python scripts/76_range_o_espansione.py > data/output_range_o_espansione.txt
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
TZ_NY = "America/New_York"
N = 390
SEED = 7


def carica():
    a = pd.read_csv(DATA / "NQ_M1_2024-06-01_2025-06-01.csv", usecols=["ts_event", "open", "high", "low", "close", "volume"])
    a["ts"] = pd.to_datetime(a["ts_event"], utc=True).dt.tz_convert(TZ_NY)
    a = a.set_index("ts").drop(columns="ts_event").sort_index()
    a = a[~a.index.duplicated(keep="last")]
    f = []
    for p in sorted((DATA / "forward").glob("m1_*.parquet")):
        m = pd.read_parquet(p)[["open", "high", "low", "close", "volume"]]
        m.index = m.index.tz_convert(TZ_NY)
        f.append(m)
    f = pd.concat(f).sort_index()
    f = f[~f.index.duplicated(keep="last")]
    return a, f


def sessioni(df):
    rth = df.between_time("09:30", "15:59")
    return {d: g for d, g in rth.groupby(rth.index.date) if len(g) == N}


def notte(df, d):
    """range dalle 18:00 New York del giorno prima alle 9:29 (solo dove ci sono i dati 24 ore)"""
    ini = pd.Timestamp(d, tz=TZ_NY) - pd.Timedelta(hours=6)
    fin = pd.Timestamp(d, tz=TZ_NY) + pd.Timedelta(hours=9, minutes=29)
    s = df.loc[ini:fin]
    return s.high.max() - s.low.min() if len(s) > 300 else np.nan


def costruisci(df, campione, con_notte):
    S = sessioni(df)
    giorni = sorted(S)
    righe = []
    for i, d in enumerate(giorni):
        g = S[d]
        O, H, L, C, V = (g[c].to_numpy(float) for c in ("open", "high", "low", "close", "volume"))
        r = {"data": d, "campione": campione}
        if i > 0 and (d - giorni[i - 1]).days <= 4:
            p = S[giorni[i - 1]]
            ph, pl, pc = p.high.max(), p.low.min(), p.close.iloc[-1]
            r["ieri_range"] = ph - pl
            r["apertura_fuori"] = 1 if O[0] > ph else (-1 if O[0] < pl else 0)
            r["gap_rel"] = (O[0] - pc) / (ph - pl)
        ib_h, ib_l = H[:60].max(), L[:60].min()
        r["ib"] = ib_h - ib_l
        r["ib_vol"] = V[:60].sum()
        r["A_dir"] = np.sign(C[29] - O[0])
        r["B_dir"] = np.sign(C[59] - O[30])
        r["pos_1630"] = (C[59] - ib_l) / (ib_h - ib_l) if ib_h > ib_l else np.nan
        resto_h, resto_l = H[60:].max(), L[60:].min()
        r["resto"] = resto_h - resto_l
        r["efficienza"] = abs(C[-1] - C[59]) / r["resto"] if r["resto"] > 0 else np.nan
        r["verso_resto"] = np.sign(C[-1] - C[59])
        r["notte"] = notte(df, d) if con_notte else np.nan
        righe.append(r)
    T = pd.DataFrame(righe).set_index("data")
    norm = lambda s: s.shift(1).rolling(20, min_periods=10).median()
    T["ib_rel"] = T.ib / norm(T.ib)
    T["vol_rel"] = T.ib_vol / norm(T.ib_vol)
    T["resto_rel"] = T.resto / norm(T.resto)
    T["notte_rel"] = T.notte / norm(T.notte)
    return T


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def riga(X, lab, base=None):
    X = X.dropna(subset=["efficienza", "resto_rel"])
    n = len(X)
    if n < 8:
        print(f"   {lab:46s} n={n}")
        return
    kd = int((X.efficienza >= 0.5).sum())
    kr = int((X.efficienza < 0.2).sum())
    lo, hi = wilson(kd, n)
    print(f"   {lab:46s} n={n:3d}  direzionali {kd / n * 100:5.1f}% [{lo * 100:4.1f}-{hi * 100:4.1f}]  di range {kr / n * 100:5.1f}%  "
          f"efficienza mediana {X.efficienza.median():.2f}  ampiezza {X.resto_rel.median():.2f}x")


def report(T):
    for camp in ("2024-25", "autunno 2026"):
        X = T[(T.campione == camp)].dropna(subset=["ib_rel", "resto_rel"])
        print("\n" + "=" * 110 + f"\n{camp}: {len(X)} sessioni\n" + "=" * 110)
        riga(X, "TUTTE")
        print("\n-- apertura rispetto al range di ieri")
        riga(X[X.apertura_fuori == 0], "dentro il range di ieri")
        riga(X[X.apertura_fuori != 0], "fuori dal range di ieri")
        print("\n-- prima ora (15:30-16:30) rispetto al suo normale")
        riga(X[X.ib_rel < 0.8], "stretta (< 0,8 volte)")
        riga(X[(X.ib_rel >= 0.8) & (X.ib_rel < 1.25)], "normale")
        riga(X[X.ib_rel >= 1.25], "larga (>= 1,25 volte)")
        print("\n-- volume della prima ora")
        riga(X[X.vol_rel < 0.9], "basso (< 0,9 volte)")
        riga(X[X.vol_rel >= 1.1], "alto (>= 1,1 volte)")
        print("\n-- colore delle due mezz'ore")
        riga(X[X.A_dir == X.B_dir], "15:30-16:00 e 16:00-16:30 concordi")
        riga(X[X.A_dir == -X.B_dir], "discordi")
        print("\n-- dove sta il prezzo alle 16:30 nella prima ora")
        riga(X[(X.pos_1630 >= 0.8) | (X.pos_1630 <= 0.2)], "su un estremo (20% alto o basso)")
        riga(X[(X.pos_1630 > 0.35) & (X.pos_1630 < 0.65)], "in mezzo")
        print("\n-- combinazioni")
        riga(X[(X.ib_rel < 0.8) & (X.apertura_fuori != 0)], "prima ora stretta + apertura fuori")
        riga(X[(X.ib_rel < 0.8) & (X.apertura_fuori == 0)], "prima ora stretta + apertura dentro")
        riga(X[(X.ib_rel >= 1.25) & (X.apertura_fuori == 0)], "prima ora larga + apertura dentro")
        riga(X[(X.A_dir == X.B_dir) & ((X.pos_1630 >= 0.8) | (X.pos_1630 <= 0.2))], "concordi + prezzo sull'estremo")
        riga(X[(X.A_dir == -X.B_dir) & (X.pos_1630 > 0.35) & (X.pos_1630 < 0.65)], "discordi + prezzo in mezzo")
        if X.notte_rel.notna().sum() > 50:
            print("\n-- range della notte")
            riga(X[X.notte_rel < 0.8], "notte stretta")
            riga(X[X.notte_rel >= 1.25], "notte larga")
        # la direzione dei giorni direzionali: segue la prima ora?
        D = X[X.efficienza >= 0.5]
        conc = D[D.A_dir == D.B_dir]
        k = int((conc.verso_resto == conc.B_dir).sum())
        print(f"\n   nei giorni direzionali con mezz'ore concordi, il resto va nel loro verso: {k}/{len(conc)}")
        print("\n-- correlazioni con l'efficienza (Spearman): " + ", ".join(
            f"{c} {X[c].rank().corr(X.efficienza.rank()):+.2f}" for c in ("ib_rel", "vol_rel", "notte_rel", "gap_rel") if X[c].notna().sum() > 20)
            + f", |gap| {X.gap_rel.abs().rank().corr(X.efficienza.rank()):+.2f}"
            + f", estremo {(X.pos_1630 - 0.5).abs().rank().corr(X.efficienza.rank()):+.2f}")
        print("-- correlazioni con l'ampiezza: " + ", ".join(
            f"{c} {X[c].rank().corr(X.resto_rel.rank()):+.2f}" for c in ("ib_rel", "vol_rel", "notte_rel") if X[c].notna().sum() > 20)
            + f", |gap| {X.gap_rel.abs().rank().corr(X.resto_rel.rank()):+.2f}")


def main():
    a, f = carica()
    T = pd.concat([costruisci(a, "2024-25", True), costruisci(f, "autunno 2026", False)])
    print("RANGE O ESPANSIONE: COSA SI SA ALLE 16:30 SUL RESTO DELLA SESSIONE (NQ)")
    print("direzionale = efficienza >= 0,5; di range = efficienza < 0,2; ampiezza = range 16:30-22:00 / suo normale")
    report(T)
    T.to_csv(DATA / "range_o_espansione_giorni.csv")


if __name__ == "__main__":
    main()
