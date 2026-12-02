# -*- coding: utf-8 -*-
"""
72_volatilita_intraday.py
=========================
STUDIO: si puo' misurare la volatilita' DURANTE la sessione del Nasdaq (NQ) e usarla per
prevedere quella dei minuti successivi?

Idea messa alla prova:
  la volatilita' ha un profilo fisso nella giornata (alta all'apertura, bassa a meta' sessione,
  di nuovo alta verso la chiusura). Quindi l'ampiezza delle barre si confronta con quella
  tipica DELLO STESSO ORARIO nelle 20 sedute precedenti, non con le barre appena passate.
  Il rapporto fra le due e' la "volatilita' relativa": 1 = normale per quell'ora, 1,5 = mezza volta di piu'.

Per ogni momento di controllo (ogni 30 minuti dalle 16:30 alle 21:30 italiane) si prevede
il range dei 30 e dei 60 minuti successivi (massimo meno minimo, in punti) con varie regole:
  P0  il range tipico di quell'orario (solo il profilo della giornata)
  P1  il range degli ultimi 30 minuti (come un ATR, senza tener conto dell'orario)
  P2  tipico x volatilita' relativa degli ultimi 30 minuti
  P3  tipico x volatilita' relativa dall'apertura
  P4  tipico x candela 16:00-16:30 rispetto al suo normale
  P5  tipico x combinazione di ultimi 30 minuti e apertura (pesi stimati sul primo semestre)
  P6  P5 + il volume relativo degli ultimi 30 minuti (pesi stimati sul primo semestre)
Errore: scarto percentuale mediano fra previsto e realizzato, e quota di casi entro -25%/+33%.
I pesi di P5 e P6 sono stimati sulla prima meta' del 2024-25 e misurati sulla seconda meta'
e sul 2026, che non hanno contribuito alla stima.

Input : data/NQ_M1_2024-06-01_2025-06-01.csv   barre M1 con volumi CME (campione principale)
        data/forward/m1_*.parquet               sessioni 2026 del forward test (controllo)
Output: data/volatilita_intraday_osservazioni.csv
        data/volatilita_intraday_grafici.json
        report di testo su stdout
Uso:    python scripts/72_volatilita_intraday.py > data/output_volatilita_intraday.txt
"""
import json
import math
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")

# ----------------------------------------------------------------------------------------
# CONFIGURAZIONE
# ----------------------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
M1_CSV = DATA / "NQ_M1_2024-06-01_2025-06-01.csv"
FWD_DIR = DATA / "forward"

TZ_NY = "America/New_York"
BARRE_SESSIONE = 390
BARRA = 5                          # le misure si fanno su barre M5
FINESTRA = 30                      # minuti di "passato" guardati
CONTROLLI = range(60, 361, 30)     # minuti dall'apertura: 16:30, 17:00, ..., 21:30 italiane
ORIZZONTI = (30, 60)               # minuti di "futuro" da prevedere
LOOKBACK, MIN_LOOKBACK = 20, 10
N_BOOT = 2000
SEED = 7


# ----------------------------------------------------------------------------------------
# DATI
# ----------------------------------------------------------------------------------------
def carica_anno():
    df = pd.read_csv(M1_CSV, usecols=["ts_event", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(TZ_NY)
    df = df.set_index("ts").sort_index().drop(columns="ts_event")
    return df[~df.index.duplicated(keep="last")]


def carica_forward():
    pezzi = []
    for f in sorted(FWD_DIR.glob("m1_*.parquet")):
        m = pd.read_parquet(f)[["open", "high", "low", "close", "volume"]]
        m.index = m.index.tz_convert(TZ_NY)
        pezzi.append(m)
    if not pezzi:
        return None
    df = pd.concat(pezzi).sort_index()
    return df[~df.index.duplicated(keep="last")]


def sessioni_complete(df):
    rth = df.between_time("09:30", "15:59")
    out = {}
    for d, g in rth.groupby(rth.index.date):
        if len(g) == BARRE_SESSIONE:
            out[d] = tuple(g[c].to_numpy(float) for c in ("open", "high", "low", "close", "volume"))
    return out


def terzo_venerdi(anno, mese):
    d = date(anno, mese, 1)
    return d + timedelta(days=(4 - d.weekday()) % 7 + 14)


def settimana_roll(d):
    """Lun-gio prima della scadenza trimestrale: il volume del contratto in scadenza non e' confrontabile."""
    return any(1 <= (terzo_venerdi(d.year, m) - d).days <= 4 for m in (3, 6, 9, 12))


def ora_italiana(minuto):
    """Minuti dall'apertura -> ora italiana (con ora legale allineata fra USA ed Europa)."""
    t = 15 * 60 + 30 + minuto
    return f"{t // 60}:{t % 60:02d}"


# ----------------------------------------------------------------------------------------
# MISURE
# ----------------------------------------------------------------------------------------
def tabella_m5(sessioni):
    """Per ogni sessione: range e volume di ognuna delle 78 barre M5."""
    giorni = sorted(sessioni)
    R = np.zeros((len(giorni), BARRE_SESSIONE // BARRA))
    V = np.zeros_like(R)
    for i, d in enumerate(giorni):
        O, H, L, C, Vol = sessioni[d]
        R[i] = H.reshape(-1, BARRA).max(1) - L.reshape(-1, BARRA).min(1)
        V[i] = Vol.reshape(-1, BARRA).sum(1)
    return giorni, R, V


def tipico(M):
    """Per ogni sessione e ogni barra M5: mediana della stessa barra nelle 20 sedute precedenti."""
    out = np.full_like(M, np.nan)
    for i in range(MIN_LOOKBACK, len(M)):
        out[i] = np.median(M[max(0, i - LOOKBACK):i], axis=0)
    return out


def range_finestra(H, L, a, b):
    return H[a:b].max() - L[a:b].min()


def osservazioni(sessioni, campione):
    giorni, R, V = tabella_m5(sessioni)
    TR, TV = tipico(R), tipico(V)
    # range tipico di una finestra di N minuti a una certa ora: mediana delle 20 sedute precedenti
    righe = []
    finestre = {}
    for i, d in enumerate(giorni):
        O, H, L, C, Vol = sessioni[d]
        for t in CONTROLLI:
            for h in (FINESTRA,) + ORIZZONTI:
                finestre[(i, t, h)] = range_finestra(H, L, t, min(t + h, BARRE_SESSIONE))
                finestre[(i, t - FINESTRA, h)] = range_finestra(H, L, t - FINESTRA, t - FINESTRA + h)
    b_range = np.array([range_finestra(sessioni[d][1], sessioni[d][2], 30, 60) for d in giorni])
    for i, d in enumerate(giorni):
        if i < MIN_LOOKBACK:
            continue
        O, H, L, C, Vol = sessioni[d]
        prec = range(max(0, i - LOOKBACK), i)
        norm_b = np.median(b_range[list(prec)])
        for t in CONTROLLI:
            k = t // BARRA
            k0 = (t - FINESTRA) // BARRA
            r = {"d": d, "campione": campione, "t": t, "ora": ora_italiana(t), "roll": settimana_roll(d)}
            # volatilita' relativa: somma dei range M5 contro la somma dei tipici, stesse barre
            r["rel_30"] = R[i, k0:k].sum() / TR[i, k0:k].sum()
            r["rel_aperto"] = R[i, :k].sum() / TR[i, :k].sum()
            r["rel_vol_30"] = V[i, k0:k].sum() / TV[i, k0:k].sum()
            r["rel_b"] = b_range[i] / norm_b
            r["passato_30"] = range_finestra(H, L, t - FINESTRA, t)
            r["atr_m5"] = R[i, k - 14:k].mean() if k >= 14 else R[i, :k].mean()
            for h in ORIZZONTI:
                fine = min(t + h, BARRE_SESSIONE)
                r[f"futuro_{h}"] = range_finestra(H, L, t, fine)
                r[f"tipico_{h}"] = np.median([finestre[(j, t, h)] for j in prec])
                r[f"rel_futuro_{h}"] = R[i, k:fine // BARRA].sum() / TR[i, k:fine // BARRA].sum()
            r["tipico_passato_30"] = np.median([finestre[(j, t - FINESTRA, FINESTRA)] for j in prec])
            righe.append(r)
    return pd.DataFrame(righe)


# ----------------------------------------------------------------------------------------
# STATISTICA
# ----------------------------------------------------------------------------------------
def errore(prev, vero):
    q = prev / vero
    return np.median(np.abs(q - 1)) * 100, np.mean((q > 0.75) & (q < 1.33)) * 100


def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def boot_spearman_giorni(X, cx, cy, rng):
    giorni = X.d.unique()
    gruppi = {g: X[X.d == g] for g in giorni}
    v = []
    for _ in range(N_BOOT // 4):
        s = pd.concat([gruppi[g] for g in rng.choice(giorni, len(giorni))])
        v.append(spearman(s[cx], s[cy]))
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def stima_pesi(X, colonne, h):
    """log(futuro/tipico) = a + somma b_j log(colonna_j), minimi quadrati."""
    y = np.log(X[f"futuro_{h}"] / X[f"tipico_{h}"]).to_numpy()
    M = np.column_stack([np.ones(len(X))] + [np.log(X[c]).to_numpy() for c in colonne])
    b, *_ = np.linalg.lstsq(M, y, rcond=None)
    return b


def applica(X, colonne, b, h):
    return X[f"tipico_{h}"] * np.exp(b[0] + sum(b[j + 1] * np.log(X[c]) for j, c in enumerate(colonne)))


def tit(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


# ----------------------------------------------------------------------------------------
# REPORT
# ----------------------------------------------------------------------------------------
def report(D):
    rng = np.random.default_rng(SEED)
    graf = {}
    A = D[D.campione == "anno"]
    F = D[D.campione == "forward"]
    giorni_a = sorted(A.d.unique())
    meta = giorni_a[len(giorni_a) // 2]
    A1, A2 = A[A.d < meta], A[A.d >= meta]

    tit("0. CAMPIONE")
    for nm, X in (("2024-25", A), ("2026", F)):
        print(f"{nm}: {X.d.nunique()} sessioni ({X.d.min()} - {X.d.max()}), {len(X)} momenti di controllo")
    print(f"stima dei pesi sulla prima meta' (fino al {meta}), verifica sulla seconda meta' e sul 2026")

    tit("1. IL PROFILO DELLA GIORNATA - range tipico di 30 minuti per orario (2024-25, mediana in punti)")
    prof = []
    for t in CONTROLLI:
        s = A[A.t == t]
        prof.append({"ora": ora_italiana(t), "range30": round(float(s.futuro_30.median()), 1)})
        print(f"   {ora_italiana(t)}-{ora_italiana(t + 30)}: {s.futuro_30.median():5.1f} punti")
    graf["profilo"] = prof

    tit("2. PERSISTENZA - la volatilita' relativa degli ultimi 30 minuti dice quella dei 30 successivi?")
    for nm, X in (("2024-25", A), ("2026", F)):
        r = spearman(X.rel_30, X.rel_futuro_30)
        lo, hi = boot_spearman_giorni(X, "rel_30", "rel_futuro_30", rng)
        r2 = spearman(X.rel_aperto, X.rel_futuro_30)
        lo2, hi2 = boot_spearman_giorni(X, "rel_aperto", "rel_futuro_30", rng)
        print(f"   {nm}: correlazione ultimi 30' -> prossimi 30': {r:.2f} [{lo:.2f}, {hi:.2f}]   dall'apertura -> prossimi 30': {r2:.2f} [{lo2:.2f}, {hi2:.2f}]")
    print("\n   prossimi 30 minuti, per fascia di volatilita' relativa degli ultimi 30 (2024-25):")
    fasce = [(0, 0.7, "sotto 0,7"), (0.7, 0.9, "0,7-0,9"), (0.9, 1.1, "0,9-1,1"), (1.1, 1.4, "1,1-1,4"), (1.4, 99, "da 1,4 in su")]
    g = []
    for lo_, hi_, lab in fasce:
        s = A[(A.rel_30 >= lo_) & (A.rel_30 < hi_)]
        s26 = F[(F.rel_30 >= lo_) & (F.rel_30 < hi_)]
        q = s.rel_futuro_30
        print(f"   ultimi 30' {lab:12s} n={len(s):4d} ({len(s) / len(A) * 100:4.1f}%): prossimi 30' a {q.median():.2f} volte il normale "
              f"(meta' dei casi {q.quantile(.25):.2f}-{q.quantile(.75):.2f}) | 2026: {s26.rel_futuro_30.median():.2f} (n={len(s26)})")
        g.append({"fascia": lab, "passato": round(float(s.rel_30.median()), 2), "futuro": round(float(q.median()), 2),
                  "q1": round(float(q.quantile(.25)), 2), "q3": round(float(q.quantile(.75)), 2), "n": int(len(s)),
                  "futuro26": round(float(s26.rel_futuro_30.median()), 2) if len(s26) else None, "n26": int(len(s26))})
    graf["persistenza"] = g
    print("\n   per orario (2024-25), correlazione ultimi 30' -> prossimi 30':")
    for t in CONTROLLI:
        s = A[A.t == t]
        print(f"   {ora_italiana(t)}: {spearman(s.rel_30, s.rel_futuro_30):.2f}")

    tit("3. PREVISIONE DEL RANGE IN PUNTI - errore mediano (minore e' meglio) e quota di casi entro -25%/+33%")
    for h in ORIZZONTI:
        print(f"\n--- range dei prossimi {h} minuti")
        b5 = stima_pesi(A1, ["rel_30", "rel_aperto"], h)
        A1v = A1[~A1.roll]
        b6 = stima_pesi(A1v, ["rel_30", "rel_aperto", "rel_vol_30"], h)
        print(f"   pesi stimati sul primo semestre: P5 = tipico x e^{b5[0]:+.2f} x rel30^{b5[1]:.2f} x relApertura^{b5[2]:.2f}")
        print(f"                                     P6 = tipico x e^{b6[0]:+.2f} x rel30^{b6[1]:.2f} x relApertura^{b6[2]:.2f} x relVolume30^{b6[3]:.2f}")
        righe = []
        for nm, X in (("2024-25 seconda meta'", A2), ("2026", F)):
            v = X[f"futuro_{h}"]
            regole = [
                ("P0 range tipico di quell'orario", X[f"tipico_{h}"]),
                (f"P1 range degli ultimi 30' {'x 2 ' if h == 60 else ''}(senza orario)", X.passato_30 * (h / 30) ** 0.5),
                ("P2 tipico x ultimi 30'", X[f"tipico_{h}"] * X.rel_30),
                ("P3 tipico x dall'apertura", X[f"tipico_{h}"] * X.rel_aperto),
                ("P4 tipico x candela 16:00-16:30", X[f"tipico_{h}"] * X.rel_b),
                ("P5 tipico x ultimi 30' e apertura", applica(X, ["rel_30", "rel_aperto"], b5, h)),
                ("P6 come P5 + volume", applica(X, ["rel_30", "rel_aperto", "rel_vol_30"], b6, h)),
            ]
            print(f"   {nm} (n={len(X)}):")
            for lab, p in regole:
                m = p.notna() & v.gt(0)
                e, q = errore(p[m].to_numpy(), v[m].to_numpy())
                print(f"      {lab:44s} errore {e:4.0f}%   entro: {q:3.0f}%")
                righe.append({"campione": nm, "regola": lab, "errore": round(e, 1), "entro": round(q, 1)})
            # P6 sulle settimane senza scadenza (il volume li' non e' confrontabile)
        graf[f"previsione_{h}"] = righe

    tit("4. IN PRATICA - moltiplicatori pronti (pesi stimati su tutto il 2024-25)")
    b = stima_pesi(A, ["rel_30", "rel_aperto"], 30)
    print(f"   range prossimi 30' = tipico dell'orario x {math.exp(b[0]):.2f} x rel30^{b[1]:.2f} x relApertura^{b[2]:.2f}")
    for r30, rap in ((0.6, 0.8), (1.0, 1.0), (1.5, 1.2), (2.0, 1.5)):
        print(f"   ultimi 30' a {r30} e dall'apertura a {rap} volte il normale -> prossimi 30' a {math.exp(b[0]) * r30 ** b[1] * rap ** b[2]:.2f} volte il tipico")
    graf["formula"] = {"k": round(math.exp(b[0]), 3), "a": round(float(b[1]), 3), "b": round(float(b[2]), 3)}
    return graf


def main():
    if not M1_CSV.exists():
        sys.exit(f"Non trovo {M1_CSV}")
    pezzi = [osservazioni(sessioni_complete(carica_anno()), "anno")]
    fwd = carica_forward()
    if fwd is not None:
        pezzi.append(osservazioni(sessioni_complete(fwd), "forward"))
    D = pd.concat(pezzi, ignore_index=True)
    print("VOLATILITA' DURANTE LA SESSIONE (NQ, sessione di New York, misure su M5)")
    graf = report(D)
    D.to_csv(DATA / "volatilita_intraday_osservazioni.csv", index=False)
    with open(DATA / "volatilita_intraday_grafici.json", "w", encoding="utf-8") as f:
        json.dump(graf, f, ensure_ascii=False, indent=1)
    print(f"\nSalvati: volatilita_intraday_osservazioni.csv e volatilita_intraday_grafici.json in {DATA}")


if __name__ == "__main__":
    main()
