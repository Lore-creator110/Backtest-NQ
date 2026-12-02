# -*- coding: utf-8 -*-
"""
75_vix_vxn_divergenze.py
========================
STUDIO: in sessione di New York il VIX (e il VXN) si muove di solito al contrario del Nasdaq.
Quando NON lo fa, il Nasdaq si comporta diversamente nei minuti successivi?

Le due divergenze messe alla prova:
  RIALZO CON PAURA     il Nasdaq sale e il VIX sale insieme      (attesa: rialzo fragile)
  RIBASSO SENZA PAURA  il Nasdaq scende e il VIX scende insieme  (attesa: ribasso poco profondo)
confrontate con i casi "normali" (Nasdaq su e VIX giu', Nasdaq giu' e VIX su).
Una versione piu' fine usa lo SCARTO: quanto il VIX si e' mosso in piu' (o in meno) di quanto
ci si aspetterebbe dal movimento del Nasdaq in quella finestra (regressione VIX su Nasdaq).

Per ogni finestra si misura che cosa fa il Nasdaq DOPO:
  - se prosegue nel verso della finestra (percentuale di volte e movimento medio in punti base,
    1 punto base = 0,01%, circa 3 punti di NQ a 30.000)
  - fino alla chiusura delle 22:00
  - quanto range fa nella finestra successiva rispetto al tipico di quell'ora (volatilita')

Due risoluzioni:
  ORARIA   barre da 60 minuti, giugno 2024 - maggio 2025 (anno dei dati NQ) + autunno 2026
  5 MINUTI finestre da 30 minuti, solo autunno 2026 (Yahoo tiene 60 giorni di barre da 5 minuti)
VIX: barre allineate all'ora piena (10:00, 11:00, ... ora di New York).
VXN: barre allineate all'apertura (9:30, 10:30, ...). Il Nasdaq si misura sugli stessi istanti.

Input : data/NQ_M1_2024-06-01_2025-06-01.csv, data/forward/m1_*.parquet,
        data/vix/VIX_60m.csv, VXN_60m.csv, VIX_5m.csv, VXN_5m.csv (da 74_scarica_vix_vxn.py)
Output: data/vix_divergenze_finestre.csv, data/vix_divergenze_grafici.json, report su stdout
Uso:    python scripts/75_vix_vxn_divergenze.py > data/output_vix_divergenze.txt
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
M1_CSV = DATA / "NQ_M1_2024-06-01_2025-06-01.csv"
FWD_DIR = DATA / "forward"
VIX_DIR = DATA / "vix"
TZ_NY = "America/New_York"
BARRE_SESSIONE = 390
N_BOOT = 3000
SEED = 7


# ----------------------------------------------------------------------------------------
# DATI
# ----------------------------------------------------------------------------------------
def carica_nq():
    a = pd.read_csv(M1_CSV, usecols=["ts_event", "open", "high", "low", "close"])
    a["ts"] = pd.to_datetime(a["ts_event"], utc=True).dt.tz_convert(TZ_NY)
    a = a.set_index("ts").drop(columns="ts_event")
    pezzi = [a]
    for f in sorted(FWD_DIR.glob("m1_*.parquet")):
        m = pd.read_parquet(f)[["open", "high", "low", "close"]]
        m.index = m.index.tz_convert(TZ_NY)
        pezzi.append(m)
    df = pd.concat(pezzi).sort_index()
    df = df[~df.index.duplicated(keep="last")].between_time("09:30", "15:59")
    sess = {}
    for d, g in df.groupby(df.index.date):
        if len(g) == BARRE_SESSIONE:
            sess[d] = g
    return sess


def carica_indice(nome, intervallo):
    f = VIX_DIR / f"{nome}_{intervallo}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, index_col="ts")
    d.index = pd.to_datetime(d.index, utc=True).tz_convert(TZ_NY)
    passo = pd.Timedelta(minutes=60 if intervallo == "60m" else 5)
    # valore dell'indice all'istante in cui la barra CHIUDE (l'ultima barra della sessione chiude alle 16:00)
    fine = d.index + passo
    chiusura = d.index.normalize() + pd.Timedelta(hours=16)
    fine = fine.where(~((d.index < chiusura) & (fine > chiusura)), chiusura)
    s = pd.Series(d["close"].to_numpy(float), index=fine)
    return s[~s.index.duplicated(keep="first")].sort_index()


# ----------------------------------------------------------------------------------------
# FINESTRE
# ----------------------------------------------------------------------------------------
def finestre(sess, indice, nome, istanti, campione_di):
    """istanti: lista di orari (minuti dall'apertura 9:30 NY) in cui si legge tutto.
    Una finestra va da un istante al successivo; il "dopo" e' la finestra seguente."""
    righe = []
    idx = indice.groupby(indice.index.date)
    for d, g in sess.items():
        if d not in idx.groups:
            continue
        v = idx.get_group(d)
        C, H, L = g["close"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy()

        def prezzo(m):             # chiusura NQ al minuto m dall'apertura (m=0: apertura)
            return g["open"].iloc[0] if m == 0 else C[m - 1]

        def livello(m):
            t = g.index[0] + pd.Timedelta(minutes=m)
            return v.get(t, np.nan)

        for a, b, c in zip(istanti[:-2], istanti[1:-1], istanti[2:]):
            pa, pb, pc = prezzo(a), prezzo(b), prezzo(c)
            va, vb = livello(a), livello(b)
            if np.isnan(va) or np.isnan(vb):
                continue
            x = (pb / pa - 1) * 1e4                          # Nasdaq nella finestra, punti base
            righe.append({
                "d": d, "campione": campione_di(d), "indice": nome, "ora": f"{(570 + b) // 60}:{(570 + b) % 60:02d}",
                "m": b, "nq": x, "dv": vb - va, "dv_pct": (vb / va - 1) * 100, "livello": va,
                "dopo": (pc / pb - 1) * 1e4, "fine": (C[-1] / pb - 1) * 1e4,
                "range_dopo": (H[b:c].max() - L[b:c].min()) / pb * 1e4,
                "range_prima": (H[a:b].max() - L[a:b].min()) / pa * 1e4,
            })
    return pd.DataFrame(righe)


# ----------------------------------------------------------------------------------------
# STATISTICA
# ----------------------------------------------------------------------------------------
def boot_giorni(X, funz, rng, n=N_BOOT):
    giorni = X.d.unique()
    gruppi = {g: X[X.d == g] for g in giorni}
    stime = []
    for _ in range(n):
        s = pd.concat([gruppi[g] for g in rng.choice(giorni, len(giorni))])
        stime.append(funz(s))
    return np.nanpercentile(stime, 2.5), np.nanpercentile(stime, 97.5)


def prosegue(X, col):
    """quota di finestre in cui il Nasdaq, dopo, va nello stesso verso della finestra"""
    s = np.sign(X["nq"]) * np.sign(X[col])
    s = s[s != 0]
    return (s > 0).mean() * 100 if len(s) else np.nan


def segue_bp(X, col):
    return (np.sign(X["nq"]) * X[col]).mean()


def aggiungi_tipico(X):
    """range della finestra successiva diviso il range tipico di quell'ora nelle 20 sessioni prima"""
    X = X.sort_values(["indice", "m", "d"]).copy()
    X["tipico"] = X.groupby(["indice", "m"])["range_dopo"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).median())
    X["rel_range_dopo"] = X["range_dopo"] / X["tipico"]
    return X


def quadranti(X):
    q = np.where((X.nq > 0) & (X.dv > 0), "rialzo con paura",
        np.where((X.nq > 0) & (X.dv < 0), "rialzo normale",
        np.where((X.nq < 0) & (X.dv < 0), "ribasso senza paura",
        np.where((X.nq < 0) & (X.dv > 0), "ribasso normale", "fermo"))))
    return pd.Series(q, index=X.index)


def tit(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def analizza(X, etichetta, rng, graf):
    tit(etichetta)
    X = aggiungi_tipico(X)
    for camp in X.campione.unique():
        Y = X[X.campione == camp].copy()
        if len(Y) < 50:
            continue
        print(f"\n### {camp}: {Y.d.nunique()} sessioni, {len(Y)} finestre")
        corr = Y.nq.rank().corr(Y.dv.rank())
        lo, hi = boot_giorni(Y, lambda s: s.nq.rank().corr(s.dv.rank()), rng, 500)
        b = np.polyfit(Y.nq, Y.dv_pct, 1)
        print(f"correlazione Nasdaq - indice nella stessa finestra: {corr:.2f} [{lo:.2f}, {hi:.2f}]; "
              f"in media +1% di Nasdaq = {b[0] * 100:+.1f}% di indice")
        Y["q"] = quadranti(Y)
        # scarto: movimento dell'indice non spiegato da quello del Nasdaq (regressione per orario)
        Y["scarto"] = np.nan
        for m, g in Y.groupby("m"):
            bb = np.polyfit(g.nq, g.dv_pct, 1)
            Y.loc[g.index, "scarto"] = g.dv_pct - np.polyval(bb, g.nq)
        print(f"{'situazione':22s} {'quota':>6s}  {'dopo: prosegue':>22s} {'bp nel verso':>20s} {'fino a chiusura':>22s} {'range dopo / tipico':>20s}")
        risultati = {}
        for q in ("rialzo normale", "rialzo con paura", "ribasso normale", "ribasso senza paura"):
            Z = Y[Y.q == q]
            p = prosegue(Z, "dopo")
            plo, phi = boot_giorni(Z, lambda s: prosegue(s, "dopo"), rng, 800)
            bp = segue_bp(Z, "dopo")
            pf = prosegue(Z, "fine")
            rr = Z.rel_range_dopo.median()
            risultati[q] = (Z, p, plo, phi)
            print(f"{q:22s} {len(Z) / len(Y) * 100:5.1f}%  {p:6.1f}% [{plo:4.1f}-{phi:4.1f}] n={len(Z):4d} {bp:+8.1f} bp  {pf:12.1f}%          {rr:6.2f}")
            graf.setdefault("quadranti", []).append({"risoluzione": etichetta.split(" ")[0], "indice": Y.indice.iloc[0], "campione": camp, "situazione": q,
                                                      "prosegue": round(p, 1), "lo": round(plo, 1), "hi": round(phi, 1), "n": int(len(Z)),
                                                      "quota": round(len(Z) / len(Y) * 100, 1), "range_rel": round(float(rr), 2) if not np.isnan(rr) else None})
        for div, norm in (("rialzo con paura", "rialzo normale"), ("ribasso senza paura", "ribasso normale")):
            A, B = risultati[div][0], risultati[norm][0]
            d0 = prosegue(A, "dopo") - prosegue(B, "dopo")
            AB = pd.concat([A.assign(g=1), B.assign(g=0)])
            lo, hi = boot_giorni(AB, lambda s: prosegue(s[s.g == 1], "dopo") - prosegue(s[s.g == 0], "dopo"), rng, 800)
            print(f"   differenza '{div}' - '{norm}' nel proseguire: {d0:+.1f} punti percentuali [{lo:+.1f}, {hi:+.1f}]")
        # versione fine: quinti dello scarto
        Y["quinto"] = pd.qcut(Y.scarto, 5, labels=["1 molta meno paura", "2", "3", "4", "5 molta piu' paura"])
        print("   per quinti dello scarto (indice mosso piu' o meno del previsto dal Nasdaq):")
        for k, Z in Y.groupby("quinto"):
            print(f"      {k:22s} Nasdaq dopo: {Z.dopo.mean():+6.1f} bp medi, sale nel {(Z.dopo > 0).mean() * 100:5.1f}%, range dopo / tipico {Z.rel_range_dopo.median():.2f}")
        c1 = Y.scarto.rank().corr(Y.dopo.rank())
        l1, h1 = boot_giorni(Y, lambda s: s.scarto.rank().corr(s.dopo.rank()), rng, 500)
        c2 = Y.dropna(subset=["rel_range_dopo"]).pipe(lambda s: s.scarto.rank().corr(s.rel_range_dopo.rank()))
        l2, h2 = boot_giorni(Y.dropna(subset=["rel_range_dopo"]), lambda s: s.scarto.rank().corr(s.rel_range_dopo.rank()), rng, 500)
        c3 = Y.dropna(subset=["rel_range_dopo"]).pipe(lambda s: s.dv_pct.rank().corr(s.rel_range_dopo.rank()))
        print(f"   correlazione scarto -> direzione del Nasdaq dopo: {c1:+.2f} [{l1:+.2f}, {h1:+.2f}]")
        print(f"   correlazione scarto -> volatilita' dopo:         {c2:+.2f} [{l2:+.2f}, {h2:+.2f}]   (variazione dell'indice da sola -> volatilita': {c3:+.2f})")
    return X


def main():
    if not M1_CSV.exists():
        sys.exit(f"Non trovo {M1_CSV}")
    sess = carica_nq()
    campione_di = lambda d: "2024-25" if d.year <= 2025 else "autunno 2026"
    rng = np.random.default_rng(SEED)
    graf = {}
    tutte = []
    print("VIX E VXN CONTRO NASDAQ IN SESSIONE DI NEW YORK: LE DIVERGENZE")
    # orario: VIX legge alle ore piene (30, 90, ... minuti dall'apertura), VXN alle mezz'ore (0, 60, ...)
    for nome, istanti in (("VIX", list(range(30, 391, 60))), ("VXN", list(range(60, 391, 60)) + [390])):
        ind = carica_indice(nome, "60m")
        if ind is None:
            continue
        ist = sorted(set(istanti))
        X = finestre(sess, ind, nome, ist, campione_di)
        tutte.append(X.assign(risoluzione="oraria"))
        analizza(X, f"ORARIA - {nome} (finestre di 60 minuti)", rng, graf)
    for nome in ("VIX", "VXN"):
        ind = carica_indice(nome, "5m")
        if ind is None:
            continue
        X = finestre(sess, ind, nome, list(range(0, 391, 30)), campione_di)
        tutte.append(X.assign(risoluzione="30 minuti"))
        analizza(X, f"30MIN - {nome} (finestre di 30 minuti, dati a 5 minuti)", rng, graf)
    pd.concat(tutte).to_csv(DATA / "vix_divergenze_finestre.csv", index=False)
    with open(DATA / "vix_divergenze_grafici.json", "w", encoding="utf-8") as f:
        json.dump(graf, f, ensure_ascii=False, indent=1)
    print("\nSalvati: vix_divergenze_finestre.csv e vix_divergenze_grafici.json")


if __name__ == "__main__":
    main()
