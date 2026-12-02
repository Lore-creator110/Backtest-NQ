# -*- coding: utf-8 -*-
"""
70_candele_16_17.py
===================
STUDIO: quanto contare sulle candele M30 16:00-16:30 e 16:30-17:00 del Nasdaq (NQ)
per il BIAS e per l'AMPIEZZA DELLE STRUTTURE, e se conviene aspettare le 17:00.

Candele (ora italiana, quando Italia e USA hanno lo stesso regime di ora legale):
  A = 15:30-16:00  (9:30-10:00 New York)   la mezz'ora di apertura, visibile a grafico alle 16:00
  B = 16:00-16:30  (10:00-10:30 New York)  la candela su cui si lavora
  C = 16:30-17:00  (10:30-11:00 New York)  la candela successiva
  BC = 16:00-17:00 l'ora intera, vista come una candela sola

Le sessioni seguono l'orologio di New York (9:30-16:00): nelle settimane in cui l'ora legale
americana e quella europea non coincidono tutto cade un'ora prima sull'orologio italiano.

Che cosa misura:
  1. BIAS      quante volte il prezzo, dopo la chiusura della candela, va nel verso indicato
               (a 30, 60, 120 minuti e alle 22:00), con una "gara" fra +x e -x punti e con
               le rotture di struttura M5 a favore e contro.
  2. ESTREMI   quante volte il minimo (o il massimo) della candela regge fino alle 22:00.
  3. AMPIEZZA  quanto sono grandi le gambe della struttura M5 (e M1) dopo le 16:30
               rispetto all'ampiezza della candela.
  4. ATTESA    che cosa si sa in piu' alle 17:00 e quanto movimento resta.

Struttura M5: massimi e minimi "frattali" con PIVOT barre per lato; una rottura di struttura
e' una chiusura M5 oltre l'ultimo massimo (o minimo) confermato. Le "gambe" sono i tratti
dello zigzag fra un pivot e il successivo di segno opposto.

Input : data/NQ_M1_2024-06-01_2025-06-01.csv      barre M1, volumi reali CME (campione principale)
        data/forward/m1_*.parquet                  sessioni 2026 del forward test (controllo)
Output: data/candele_16_17_giorni.csv              una riga per giornata
        data/candele_16_17_grafici.json            dati dei grafici del documento
        report di testo su stdout

Uso:    python scripts/70_candele_16_17.py > data/output_candele_16_17.txt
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
BARRE_SESSIONE = 390                    # 9:30-15:59 New York, una barra al minuto
CANDELE = {"A": (0, 30), "B": (30, 60), "C": (60, 90), "BC": (30, 90)}   # [inizio, fine) in minuti dall'apertura
NOME = {"A": "15:30-16:00", "B": "16:00-16:30", "C": "16:30-17:00", "BC": "ora 16:00-17:00"}
T_1630, T_1700, T_2100 = 60, 90, 330    # minuti dall'apertura
PIVOT = 2                               # barre per lato che definiscono un massimo/minimo di struttura
LOOKBACK, MIN_LOOKBACK = 20, 5          # sedute precedenti che definiscono il "normale"
ORIZZONTI = (30, 60, 120)               # minuti dopo la chiusura della candela
GARE = (0.5, 1.0)                       # ampiezza della gara, in multipli della candela B
ESTREMO = 0.20                          # "chiude vicino all'estremo" = nel 20% alto o basso della candela
N_BOOT = 4000
SEED = 7


# ----------------------------------------------------------------------------------------
# CARICAMENTO DATI
# ----------------------------------------------------------------------------------------
def carica_anno():
    """Barre M1 dell'anno giu-2024 / mag-2025, indice in ora di New York."""
    df = pd.read_csv(M1_CSV, usecols=["ts_event", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(TZ_NY)
    df = df.set_index("ts").sort_index().drop(columns="ts_event")
    return df[~df.index.duplicated(keep="last")]


def carica_forward():
    """Barre M1 delle sessioni 2026 salvate dal forward test."""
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
    """data -> (O, H, L, C, V) delle 390 barre 9:30-15:59 NY. Festivi e mezze giornate restano fuori."""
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
    """Lun-gio prima del terzo venerdi' di mar/giu/set/dic: il contratto in scadenza si svuota
    e i suoi volumi non sono confrontabili con quelli normali (i prezzi restano validi)."""
    for mese in (3, 6, 9, 12):
        if 1 <= (terzo_venerdi(d.year, mese) - d).days <= 4:
            return True
    return False


# ----------------------------------------------------------------------------------------
# STRUTTURA M5
# ----------------------------------------------------------------------------------------
def raggruppa(O, H, L, C, V, k):
    """Da barre M1 a barre di k minuti (allineate all'apertura della sessione)."""
    if k == 1:
        return O, H, L, C, V
    n = len(C) // k
    f = lambda a: a[:n * k].reshape(n, k)
    return f(O)[:, 0], f(H).max(1), f(L).min(1), f(C)[:, -1], f(V).sum(1)


def pivot(H, L, k=PIVOT):
    """Massimi e minimi frattali: (barra, +1 massimo / -1 minimo, prezzo, barra in cui e' confermato)."""
    out = []
    for j in range(k, len(H) - k):
        if H[j] > H[j - k:j].max() and H[j] > H[j + 1:j + k + 1].max():
            out.append((j, 1, H[j], j + k))
        if L[j] < L[j - k:j].min() and L[j] < L[j + 1:j + k + 1].min():
            out.append((j, -1, L[j], j + k))
    return out


def rotture_struttura(H, L, C, k=PIVOT):
    """Elenco delle rotture: (barra, verso). Una rottura e' la chiusura oltre l'ultimo massimo
    (o minimo) gia' confermato; ogni livello vale per una sola rottura."""
    piv = sorted(pivot(H, L, k), key=lambda p: p[3])
    su = giu = None
    ip = 0
    out = []
    for i in range(len(C)):
        while ip < len(piv) and piv[ip][3] <= i:
            if piv[ip][1] == 1:
                su = piv[ip][2]
            else:
                giu = piv[ip][2]
            ip += 1
        if su is not None and C[i] > su:
            out.append((i, 1))
            su = None
        elif giu is not None and C[i] < giu:
            out.append((i, -1))
            giu = None
    return out


def stato_struttura(n, rotture):
    """Per ogni barra: +1 se l'ultima rottura e' stata al rialzo, -1 al ribasso, 0 se non ce ne sono ancora."""
    s = np.zeros(n)
    for i, v in rotture:
        s[i:] = v
    return s


def gambe(H, L, k=PIVOT):
    """Gambe dello zigzag fra pivot alternati: (barra di arrivo, punti). Se due pivot dello stesso
    tipo si susseguono vale il piu' estremo."""
    seq = []
    for p in sorted(pivot(H, L, k)):
        if seq and seq[-1][1] == p[1]:
            if (p[1] == 1 and p[2] > seq[-1][2]) or (p[1] == -1 and p[2] < seq[-1][2]):
                seq[-1] = p
        else:
            seq.append(p)
    return [(seq[i][0], abs(seq[i][2] - seq[i - 1][2])) for i in range(1, len(seq))]


# ----------------------------------------------------------------------------------------
# PASSO 1: UNA RIGA PER GIORNATA
# ----------------------------------------------------------------------------------------
def gara(H, L, C, t0, x):
    """Dalla chiusura della barra t0-1: viene toccato prima +x (ritorna +1) o -x (-1)? 0 = nessuno o stessa barra."""
    p = C[t0 - 1]
    su = np.flatnonzero(H[t0:] >= p + x)
    giu = np.flatnonzero(L[t0:] <= p - x)
    ts = su[0] if su.size else 10 ** 6
    tg = giu[0] if giu.size else 10 ** 6
    return 0 if ts == tg else (1 if ts < tg else -1)


def misura_giornata(d, barre):
    O, H, L, C, V = barre
    r = {"data": d, "roll": settimana_roll(d)}
    for k, (i0, i1) in CANDELE.items():
        o, c, h, l = O[i0], C[i1 - 1], H[i0:i1].max(), L[i0:i1].min()
        r[k + "_high"], r[k + "_low"], r[k + "_close"] = h, l, c
        r[k + "_dir"] = float(np.sign(c - o))
        r[k + "_range"] = h - l
        r[k + "_vol"] = V[i0:i1].sum()
        r[k + "_clv"] = (c - l) / (h - l) if h > l else np.nan      # dove chiude: 0 = sul minimo, 1 = sul massimo
        # tenuta degli estremi fino a fine sessione
        r[k + "_min_regge"] = bool(L[i1:].min() >= l)
        r[k + "_max_regge"] = bool(H[i1:].max() <= h)
        # prima rottura della candela e se la sessione chiude oltre quell'estremo
        su = np.flatnonzero(H[i1:] > h)
        giu = np.flatnonzero(L[i1:] < l)
        ts, tg = (su[0] if su.size else 10 ** 6), (giu[0] if giu.size else 10 ** 6)
        lato = 0 if ts == tg else (1 if ts < tg else -1)
        r[k + "_rott_lato"] = lato
        r[k + "_rott_tiene"] = bool((lato == 1 and C[-1] > h) or (lato == -1 and C[-1] < l)) if lato else np.nan
    # struttura M5
    O5, H5, L5, C5, V5 = raggruppa(O, H, L, C, V, 5)
    rott = rotture_struttura(H5, L5, C5)
    st = stato_struttura(len(C5), rott)
    r["S_1630"], r["S_1700"] = st[T_1630 // 5 - 1], st[T_1700 // 5 - 1]
    g5 = gambe(H5, L5)
    g1 = gambe(H, L)
    for t0, nome in ((T_1630, "1630"), (T_1700, "1700")):
        p = C[t0 - 1]
        for h_ in ORIZZONTI:
            r[f"ret_{nome}_{h_}"] = C[t0 + h_ - 1] - p
        r[f"ret_{nome}_fine"] = C[-1] - p
        r[f"su_{nome}"], r[f"giu_{nome}"] = H[t0:].max() - p, p - L[t0:].min()
        r[f"resto_{nome}"] = H[t0:].max() - L[t0:].min()
        for fr in GARE:
            r[f"gara_{nome}_{fr}"] = gara(H, L, C, t0, fr * r["B_range"])
        dopo = [x[1] for x in g5 if x[0] * 5 >= t0]
        r[f"gamba_{nome}"] = np.median(dopo) if dopo else np.nan
        r[f"gamba_max_{nome}"] = max(dopo) if dopo else np.nan
        r[f"n_gambe_{nome}"] = len(dopo)
        dopo_r = [v for i, v in rott if i >= t0 // 5]
        r[f"bos_primo_{nome}"] = dopo_r[0] if dopo_r else 0
    dopo1 = [x[1] for x in g1 if x[0] >= T_1630]
    r["gamba_m1"] = np.median(dopo1) if dopo1 else np.nan
    r["hod_min"], r["lod_min"] = int(np.argmax(H)), int(np.argmin(L))
    return r, rott


def costruisci(sessioni, campione):
    righe, rotture = [], {}
    for d in sorted(sessioni):
        r, rott = misura_giornata(d, sessioni[d])
        r["campione"] = campione
        righe.append(r)
        rotture[d] = rott
    T = pd.DataFrame(righe).set_index("data")
    # "normale" = mediana delle 20 sedute precedenti (mai la giornata stessa)
    norm = lambda s: s.shift(1).rolling(LOOKBACK, min_periods=MIN_LOOKBACK).median()
    for k in ("A", "B", "C", "BC"):
        T[k + "_rel_range"] = T[k + "_range"] / norm(T[k + "_range"])
        T[k + "_rel_vol"] = T[k + "_vol"] / norm(T[k + "_vol"])
    T["norm_gamba"] = norm(T["gamba_1630"])
    T["norm_B"] = norm(T["B_range"])
    return T, rotture


# ----------------------------------------------------------------------------------------
# STATISTICA (senza librerie esterne)
# ----------------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def binom_p(k, n, p0=0.5):
    if n == 0:
        return np.nan
    pr = [math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(q for q in pr if q <= pr[k] * (1 + 1e-9)))


def fisher_p(k1, n1, k2, n2):
    a, b, c = k1, n1 - k1, k2
    r1, c1, n = a + b, a + c, n1 + n2
    if min(n1, n2) == 0:
        return np.nan
    pr = lambda x: math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
    p_obs = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, r1 - (n - c1)), min(r1, c1) + 1) if pr(x) <= p_obs * (1 + 1e-9)))


def accordo(x, y):
    """Quante volte il segnale x (+1/-1) e l'esito y hanno lo stesso segno. Gli zeri non contano."""
    x, y = pd.Series(x), pd.Series(y)
    m = x.notna() & y.notna() & (x != 0) & (y != 0)
    n = int(m.sum())
    k = int((np.sign(x[m]) == np.sign(y[m])).sum())
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "p": k / n if n else np.nan, "lo": lo, "hi": hi, "pval": binom_p(k, n)}


def fa(r):
    if r["n"] == 0:
        return "       n=0        "
    return f"{r['p'] * 100:5.1f}% [{r['lo'] * 100:4.1f}-{r['hi'] * 100:4.1f}] n={r['n']:3d}"


def spearman_boot(x, y, rng, n_boot=2000):
    m = x.notna() & y.notna()
    a, b = x[m].to_numpy(), y[m].to_numpy()
    r0 = pd.Series(a).rank().corr(pd.Series(b).rank())
    rs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        rs.append(pd.Series(a[i]).rank().corr(pd.Series(b[i]).rank()))
    return r0, np.percentile(rs, 2.5), np.percentile(rs, 97.5), len(a)


def ols(X, y):
    X1 = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1 @ b
    return b, 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()


def boot_media(v, rng):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    m = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def raggruppata(df, col, rng):
    """Media di 'col' su tutte le osservazioni, con intervallo ricavato ricampionando le GIORNATE
    (le osservazioni di una stessa giornata non sono indipendenti)."""
    g = df.groupby("d")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    if len(s) < 3:
        return np.nan, np.nan, np.nan, int(c.sum())
    i = rng.integers(0, len(s), (N_BOOT, len(s)))
    b = s[i].sum(1) / np.maximum(c[i].sum(1), 1)
    return s.sum() / c.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5), int(c.sum())


def differenza_raggruppata(Xa, Xb, col, rng):
    """Differenza fra le medie di due gruppi di osservazioni, ricampionando le giornate."""
    giorni = sorted(set(Xa.d) | set(Xb.d))
    ga = Xa.groupby("d")[col].agg(["sum", "count"]).reindex(giorni).fillna(0).to_numpy()
    gb = Xb.groupby("d")[col].agg(["sum", "count"]).reindex(giorni).fillna(0).to_numpy()
    i = rng.integers(0, len(giorni), (N_BOOT, len(giorni)))
    a, b = ga[i], gb[i]
    dd = a[:, :, 0].sum(1) / np.maximum(a[:, :, 1].sum(1), 1) - b[:, :, 0].sum(1) / np.maximum(b[:, :, 1].sum(1), 1)
    d0 = ga[:, 0].sum() / ga[:, 1].sum() - gb[:, 0].sum() / gb[:, 1].sum()
    return d0, np.percentile(dd, 2.5), np.percentile(dd, 97.5)


def tit(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def sotto(t):
    print("\n--- " + t)


# ----------------------------------------------------------------------------------------
# PASSO 2: REPORT
# ----------------------------------------------------------------------------------------
def eventi_rotture(T, sessioni, rotture):
    """Una riga per ogni rottura di struttura M5 fra le 16:30 e le 21:00, con quello che succede dopo."""
    righe = []
    for d in T.index:
        O, H, L, C, V = sessioni[d]
        x = 0.5 * T.at[d, "B_range"]
        for i, s in rotture[d]:
            t = 5 * (i + 1) - 1                      # minuto in cui chiude la barra M5 della rottura
            if not (T_1630 <= t < T_2100):               # solo rotture dopo la chiusura della candela 16:00-16:30
                continue
            p = C[t]
            su = np.flatnonzero(H[t + 1:] >= p + x)
            giu = np.flatnonzero(L[t + 1:] <= p - x)
            ts, tg = (su[0] if su.size else 10 ** 6), (giu[0] if giu.size else 10 ** 6)
            g = np.nan if ts == tg else float((ts < tg) == (s == 1))
            righe.append({"d": d, "t": t, "s": s, "r30": (C[t + 30] - p) * s, "rfine": (C[-1] - p) * s, "gara": g,
                          "A": T.at[d, "A_dir"], "B": T.at[d, "B_dir"], "C": T.at[d, "C_dir"], "BC": T.at[d, "BC_dir"]})
    E = pd.DataFrame(righe)
    E["ok30"] = np.where(E.r30 == 0, np.nan, (E.r30 > 0).astype(float))
    E["okfine"] = np.where(E.rfine == 0, np.nan, (E.rfine > 0).astype(float))
    return E


def letture_1630(X):
    """Le letture di bias disponibili alle 16:30, ciascuna come serie +1/-1 (NaN = nessuna lettura)."""
    estremo = pd.Series(np.where(X.B_clv >= 1 - ESTREMO, 1.0, np.where(X.B_clv <= ESTREMO, -1.0, np.nan)), index=X.index)
    return [
        ("verso della candela 16:00-16:30", X.B_dir),
        ("verso della candela 15:30-16:00", X.A_dir),
        ("le due concordi (A = B)", X.B_dir.where(X.A_dir == X.B_dir)),
        ("le due discordi: seguo la 16:00-16:30", X.B_dir.where(X.A_dir == -X.B_dir)),
        ("16:00-16:30 chiude nel 20% estremo", estremo),
        ("struttura M5 alle 16:30", X.S_1630.where(X.S_1630 != 0)),
    ]


def letture_1700(X):
    fuori = pd.Series(np.where(X.C_close > X.B_high, 1.0, np.where(X.C_close < X.B_low, -1.0, np.nan)), index=X.index)
    return [
        ("verso della candela 16:30-17:00", X.C_dir),
        ("verso dell'ora 16:00-17:00", X.BC_dir),
        ("verso della candela 16:00-16:30 (vista dalle 17)", X.B_dir),
        ("B e C concordi", X.B_dir.where(X.B_dir == X.C_dir)),
        ("C chiude fuori dalla candela B", fuori),
        ("tre candele concordi (A = B = C)", X.B_dir.where((X.A_dir == X.B_dir) & (X.B_dir == X.C_dir))),
        ("A = B, C contro: seguo A e B", X.B_dir.where((X.A_dir == X.B_dir) & (X.C_dir == -X.B_dir))),
        ("A contro, B = C: seguo B e C", X.B_dir.where((X.A_dir == -X.B_dir) & (X.C_dir == X.B_dir))),
        ("C larga (>= suo normale): seguo C", X.C_dir.where(X.C_rel_range >= 1)),
        ("C stretta (< suo normale): seguo C", X.C_dir.where(X.C_rel_range < 1)),
        ("struttura M5 alle 17:00", X.S_1700.where(X.S_1700 != 0)),
    ]


def tabella_bias(X, letture, nome):
    print(f"{'lettura':48s} {'+30 min':>26s} {'+60 min':>26s} {'+120 min':>26s} {'alle 22:00':>26s} {'gara +-0,5 B':>26s} {'gara +-1 B':>26s} {'1a rottura strutt.':>26s}")
    out = {}
    for lab, s in letture:
        riga = f"{lab:48s}"
        esiti = [X[f"ret_{nome}_{h}"] for h in ORIZZONTI] + [X[f"ret_{nome}_fine"]] + [X[f"gara_{nome}_{fr}"] for fr in GARE] + [X[f"bos_primo_{nome}"]]
        ris = [accordo(s, e) for e in esiti]
        for r in ris:
            riga += " " + fa(r).rjust(26)
        print(riga)
        out[lab] = ris
    return out


def report(T, sessioni, rotture):
    rng = np.random.default_rng(SEED)
    A = T[T.campione == "anno"]
    F = T[T.campione == "forward"]
    campioni = (("2024-25", A), ("2026", F))
    graf = {}

    tit("0. CAMPIONE")
    for nm, X in campioni:
        print(f"{nm}: {len(X)} sessioni complete, dal {X.index.min()} al {X.index.max()}")
        print("   ampiezza mediana (punti): " + "  ".join(f"{NOME[k]} {X[k + '_range'].median():.0f}" for k in CANDELE))
        print(f"   candela 16:00-16:30 verde {np.mean(X.B_dir > 0) * 100:.1f}%, 16:30-17:00 verde {np.mean(X.C_dir > 0) * 100:.1f}%, "
              f"A e B concordi {np.mean(X.A_dir == X.B_dir) * 100:.1f}%, B e C concordi {np.mean(X.B_dir == X.C_dir) * 100:.1f}%, "
              f"A = B = C {np.mean((X.A_dir == X.B_dir) & (X.B_dir == X.C_dir)) * 100:.1f}%")

    # ------------------------------------------------------------------ BIAS 16:30
    tit("1. BIAS ALLE 16:30 - quante volte il prezzo va poi nel verso indicato (percentuale, intervallo al 95%, casi)")
    print("gara = viene toccato prima +x o -x punti dalla chiusura delle 16:30 (x = 0,5 o 1 volta la candela 16:00-16:30)")
    ris_1630 = {}
    for nm, X in campioni:
        sotto(nm)
        ris_1630[nm] = tabella_bias(X, letture_1630(X), "1630")
    sotto("bias di POSIZIONE: il prezzo e' sopra il massimo (o sotto il minimo) della candela 16:00-16:30; rilevato ogni 5 minuti fino alle 21:00")
    for nm, X in campioni:
        righe = []
        for d in X.index:
            O, H, L, C, V = sessioni[d]
            for t in range(T_1630 + 4, T_2100, 5):
                lato = 1 if C[t] > X.at[d, "B_high"] else (-1 if C[t] < X.at[d, "B_low"] else 0)
                if lato:
                    righe.append({"d": d, "r30": (C[t + 30] - C[t]) * lato, "r60": (C[min(t + 60, BARRE_SESSIONE - 1)] - C[t]) * lato})
        P = pd.DataFrame(righe)
        riga = f"   {nm:8s} prezzo fuori dalla candela ({len(P)} rilevazioni):"
        for col, lab in (("r30", "+30'"), ("r60", "+60'")):
            Q = P[P[col] != 0].assign(ok=lambda z: (z[col] > 0).astype(float))
            m, lo, hi, n = raggruppata(Q, "ok", rng)
            riga += f"  prosegue da quel lato a {lab}: {m * 100:.1f}% [{lo * 100:.1f}-{hi * 100:.1f}]"
        print(riga)
    sotto("le due meta' del 2024-25 (tenuta nel tempo), esito alle 22:00")
    meta = len(A) // 2
    for lab, Y in (("prima meta'", A.iloc[:meta]), ("seconda meta'", A.iloc[meta:])):
        for nome_l, s in letture_1630(Y)[:4]:
            print(f"   {lab:14s} {nome_l:40s} {fa(accordo(s, Y.ret_1630_fine))}")

    # ------------------------------------------------------------------ BIAS 17:00
    tit("2. BIAS ALLE 17:00 - stesse misure, partendo dalla chiusura delle 17:00")
    ris_1700 = {}
    for nm, X in campioni:
        sotto(nm)
        ris_1700[nm] = tabella_bias(X, letture_1700(X), "1700")
    k1, n1 = ris_1700["2024-25"]["tre candele concordi (A = B = C)"][3]["k"], ris_1700["2024-25"]["tre candele concordi (A = B = C)"][3]["n"]
    k2, n2 = ris_1700["2024-25"]["A = B, C contro: seguo A e B"][3]["k"], ris_1700["2024-25"]["A = B, C contro: seguo A e B"][3]["n"]
    print(f"\nA = B confermate da C contro A = B smentite da C (esito alle 22:00, 2024-25): {k1}/{n1} contro {k2}/{n2}, Fisher p = {fisher_p(k1, n1, k2, n2):.3f}")

    # grafico 1: letture di bias, esito alle 22:00
    righe = []
    for etichetta, quando, chiave, ris in (
            ("Candela 16:00–16:30 da sola", "alle 16:30", "verso della candela 16:00-16:30", ris_1630),
            ("Candela 15:30–16:00 da sola", "alle 16:30", "verso della candela 15:30-16:00", ris_1630),
            ("Le due concordi", "alle 16:30", "le due concordi (A = B)", ris_1630),
            ("Le due discordi: seguo la 16:00–16:30", "alle 16:30", "le due discordi: seguo la 16:00-16:30", ris_1630),
            ("Candela 16:30–17:00 da sola", "alle 17:00", "verso della candela 16:30-17:00", ris_1700),
            ("Ora 16:00–17:00 intera", "alle 17:00", "verso dell'ora 16:00-17:00", ris_1700),
            ("Tre candele concordi", "alle 17:00", "tre candele concordi (A = B = C)", ris_1700)):
        a, f = ris["2024-25"][chiave][3], ris["2026"][chiave][3]
        righe.append({"lettura": etichetta, "quando": quando, "pct": round(a["p"] * 100, 1), "lo": round(a["lo"] * 100, 1), "hi": round(a["hi"] * 100, 1),
                      "n": a["n"], "pct26": round(f["p"] * 100, 1) if f["n"] else None, "n26": f["n"], "k26": f["k"]})
    graf["bias"] = righe

    # ------------------------------------------------------------------ ROTTURE DI STRUTTURA
    tit("3. ROTTURE DI STRUTTURA M5 (16:30-21:00): quelle a favore della candela vanno meglio di quelle contro?")
    print("per ogni rottura: prezzo 30 minuti dopo e alle 22:00 nel verso della rottura; gara +-0,5 B dalla chiusura della barra di rottura")
    for nm, X in campioni:
        E = eventi_rotture(X, sessioni, rotture)
        sotto(f"{nm}: {len(E)} rotture in {E.d.nunique()} sessioni ({len(E) / E.d.nunique():.1f} a sessione)")
        gruppi = [("tutte", E), ("a favore della 16:00-16:30", E[E.s == E.B]), ("contro la 16:00-16:30", E[E.s == -E.B]),
                  ("a favore della 15:30-16:00", E[E.s == E.A]), ("contro la 15:30-16:00", E[E.s == -E.A]),
                  ("A = B: a favore", E[(E.A == E.B) & (E.s == E.B)]), ("A = B: contro", E[(E.A == E.B) & (E.s == -E.B)]),
                  ("A diverso da B: nel verso di B", E[(E.A == -E.B) & (E.s == E.B)]), ("A diverso da B: contro B", E[(E.A == -E.B) & (E.s == -E.B)])]
        for lab, G in gruppi:
            riga = f"   {lab:34s} n={len(G):4d}"
            for col, nome_c in (("ok30", "+30'"), ("okfine", "22:00"), ("gara", "gara")):
                m, lo, hi, n = raggruppata(G.dropna(subset=[col]), col, rng)
                riga += f" | {nome_c}: {m * 100:5.1f}% [{lo * 100:4.1f}-{hi * 100:4.1f}]"
            print(riga)
        for lab, fav, con in (("candela 16:00-16:30", E.s == E.B, E.s == -E.B), ("candela 15:30-16:00", E.s == E.A, E.s == -E.A),
                              ("A = B", (E.A == E.B) & (E.s == E.B), (E.A == E.B) & (E.s == -E.B))):
            riga = f"   differenza a favore - contro, {lab:22s}"
            for col, nome_c in (("ok30", "+30'"), ("okfine", "22:00"), ("gara", "gara")):
                d0, lo, hi = differenza_raggruppata(E[fav].dropna(subset=[col]), E[con].dropna(subset=[col]), col, rng)
                riga += f" | {nome_c}: {d0 * 100:+5.1f} punti [{lo * 100:+5.1f}, {hi * 100:+5.1f}]"
            print(riga)

    # ------------------------------------------------------------------ ESTREMI
    tit("4. ESTREMI - quale estremo della candela regge fino alle 22:00, e se si puo' sfruttare")
    for nm, X in campioni:
        sotto(nm)
        for k in ("B", "C", "BC"):
            print(f"   {NOME[k]:16s} minimo regge {X[k + '_min_regge'].mean() * 100:5.1f}%  massimo regge {X[k + '_max_regge'].mean() * 100:5.1f}%  "
                  f"rotti entrambi {(~X[k + '_min_regge'] & ~X[k + '_max_regge']).mean() * 100:5.1f}%")
            alto, basso = X[X[k + "_clv"] >= 1 - ESTREMO], X[X[k + "_clv"] <= ESTREMO]
            la, ha = wilson(int(alto[k + "_min_regge"].sum()), len(alto))
            lb, hb = wilson(int(basso[k + "_max_regge"].sum()), len(basso))
            print(f"      chiude nel 20% alto  (n={len(alto):3d}): il minimo regge {alto[k + '_min_regge'].mean() * 100:5.1f}% [{la * 100:.1f}-{ha * 100:.1f}]   "
                  f"chiude nel 20% basso (n={len(basso):3d}): il massimo regge {basso[k + '_max_regge'].mean() * 100:5.1f}% [{lb * 100:.1f}-{hb * 100:.1f}]")
            # si puo' sfruttare? ingresso alla chiusura della candela, stop oltre l'estremo opposto, uscita alle 22:00
            esiti = []
            for d in list(alto.index) + list(basso.index):
                O, H, L, C, V = sessioni[d]
                i1 = CANDELE[k][1]
                verso = 1 if X.at[d, k + "_clv"] >= 1 - ESTREMO else -1
                c = X.at[d, k + "_close"]
                stop = X.at[d, k + "_low"] - 0.5 if verso == 1 else X.at[d, k + "_high"] + 0.5
                R = abs(c - stop)
                preso = (L[i1:].min() <= stop) if verso == 1 else (H[i1:].max() >= stop)
                esiti.append(-1.0 if preso else (C[-1] - c) * verso / R)
            m, lo, hi = boot_media(esiti, rng)
            print(f"      comprare (o vendere) alla chiusura con stop oltre l'estremo opposto, uscita alle 22:00: media {m:+.2f}R [{lo:+.2f}, {hi:+.2f}] su {len(esiti)} casi")
        for k in ("B", "C", "BC"):
            v = X[X[k + "_rott_lato"] != 0]
            kk, n = int(v[k + "_rott_tiene"].astype(bool).sum()), len(v)
            lo, hi = wilson(kk, n)
            print(f"   prima rottura di {NOME[k]:16s}: nel verso della candela {np.mean(v[k + '_rott_lato'] == v[k + '_dir']) * 100:5.1f}%, "
                  f"la sessione chiude oltre quell'estremo {kk / n * 100:5.1f}% [{lo * 100:.1f}-{hi * 100:.1f}] n={n}")
        for m_, lab in ((30, "16:00"), (60, "16:30"), (90, "17:00"), (120, "17:30")):
            print(f"   entro le {lab}: massimo o minimo di giornata gia' fatto nel {((X.hod_min < m_) | (X.lod_min < m_)).mean() * 100:5.1f}% delle sessioni")
    graf["estremi_orario"] = [{"ora": lab, "pct": round(float(((A.hod_min < m_) | (A.lod_min < m_)).mean() * 100), 1),
                               "pct26": round(float(((F.hod_min < m_) | (F.lod_min < m_)).mean() * 100), 1)}
                              for m_, lab in ((30, "16:00"), (60, "16:30"), (90, "17:00"), (120, "17:30"))]

    # ------------------------------------------------------------------ AMPIEZZA
    tit("5. AMPIEZZA DELLE STRUTTURE - gambe M5 (e M1) dopo le 16:30 rispetto alla candela 16:00-16:30")
    for nm, X in campioni:
        sotto(nm)
        print(f"   gamba M5 tipica (mediana delle gambe della sessione): mediana {X.gamba_1630.median():.0f} pt, quartili {X.gamba_1630.quantile(.25):.0f}-{X.gamba_1630.quantile(.75):.0f}; "
              f"gambe a sessione {X.n_gambe_1630.median():.0f}; gamba piu' lunga {X.gamba_max_1630.median():.0f} pt")
        print(f"   gamba M1 tipica: mediana {X.gamba_m1.median():.0f} pt, quartili {X.gamba_m1.quantile(.25):.0f}-{X.gamba_m1.quantile(.75):.0f}")
        for lab, x, y in (("candela B  -> gamba M5", X.B_range, X.gamba_1630), ("candela A  -> gamba M5", X.A_range, X.gamba_1630),
                          ("candela C  -> gamba M5 dopo le 17", X.C_range, X.gamba_1700), ("ora 16-17  -> gamba M5 dopo le 17", X.BC_range, X.gamba_1700),
                          ("candela B  -> gamba M1", X.B_range, X.gamba_m1), ("candela B  -> range 16:30-22:00", X.B_range, X.resto_1630),
                          ("B rispetto al suo normale -> gamba rispetto al suo normale", X.B_range / X.norm_B, X.gamba_1630 / X.norm_gamba)):
            r0, lo, hi, n = spearman_boot(x, y, rng)
            print(f"   correlazione di Spearman {lab:58s} {r0:5.2f} [{lo:5.2f}, {hi:5.2f}] n={n}")
        for lab, r in (("gamba M5 tipica / candela B", X.gamba_1630 / X.B_range), ("gamba M5 piu' lunga / candela B", X.gamba_max_1630 / X.B_range),
                       ("gamba M1 tipica / candela B", X.gamba_m1 / X.B_range), ("range 16:30-22:00 / candela B", X.resto_1630 / X.B_range),
                       ("gamba M5 dopo le 17 / ora 16-17", X.gamba_1700 / X.BC_range), ("range 17:00-22:00 / ora 16-17", X.resto_1700 / X.BC_range)):
            print(f"   {lab:34s} mediana {r.median():.2f}  quartili {r.quantile(.25):.2f}-{r.quantile(.75):.2f}  10-90% {r.quantile(.1):.2f}-{r.quantile(.9):.2f}")
        for lab, m in (("B stretta (< 0,8 x normale)", X.B_rel_range < 0.8), ("B normale", (X.B_rel_range >= 0.8) & (X.B_rel_range < 1.25)), ("B larga (>= 1,25 x normale)", X.B_rel_range >= 1.25)):
            s = X[m]
            if len(s):
                print(f"   {lab:28s} n={len(s):3d}  B {s.B_range.median():4.0f} pt | gamba M5 {s.gamba_1630.median():3.0f} pt = {(s.gamba_1630 / s.B_range).median():.2f} x B | "
                      f"gamba piu' lunga {s.gamba_max_1630.median():3.0f} pt | range 16:30-22:00 {s.resto_1630.median():3.0f} pt = {(s.resto_1630 / s.B_range).median():.2f} x B")
        # regole di previsione della gamba tipica e loro errore
        Y = X.dropna(subset=["norm_gamba"])
        v = Y.gamba_1630.to_numpy()
        for lab, p in (("il normale delle 20 sedute prima", Y.norm_gamba.to_numpy()), ("0,6 x candela B", 0.6 * Y.B_range.to_numpy()),
                       ("meta' normale + 0,3 x candela B", 0.5 * Y.norm_gamba.to_numpy() + 0.3 * Y.B_range.to_numpy())):
            print(f"   previsione = {lab:34s} errore mediano {np.median(np.abs(p / v - 1)) * 100:3.0f}%   giornate entro -25%/+33%: {np.mean((p / v > 0.75) & (p / v < 1.33)) * 100:3.0f}%   (n={len(Y)})")
    Y = A.dropna(subset=["norm_gamba"])
    y = np.log(Y.gamba_1630.to_numpy())
    sotto("2024-25: quanta parte della variabilita' della gamba M5 tipica si spiega (R2, in logaritmi)")
    for lab, cols in (("normale delle 20 sedute prima", ["norm_gamba"]), ("candela A", ["A_range"]), ("candela B", ["B_range"]),
                      ("normale + candela A", ["norm_gamba", "A_range"]), ("normale + candela B", ["norm_gamba", "B_range"]),
                      ("normale + A + B", ["norm_gamba", "A_range", "B_range"])):
        b, r2 = ols(np.log(Y[cols].to_numpy()), y)
        print(f"   {lab:32s} R2 {r2:.3f}   esponenti {np.round(b[1:], 2)}")
    y17 = np.log(Y.gamba_1700.to_numpy())
    for lab, cols in (("gamba dopo le 17: normale + A + B", ["norm_gamba", "A_range", "B_range"]),
                      ("gamba dopo le 17: normale + A + B + C", ["norm_gamba", "A_range", "B_range", "C_range"])):
        b, r2 = ols(np.log(Y[cols].to_numpy()), y17)
        print(f"   {lab:40s} R2 {r2:.3f}   esponenti {np.round(b[1:], 2)}")
    Z = Y[~Y.roll].dropna(subset=["B_rel_vol"])
    Xm = np.log(Z[["norm_gamba", "A_range", "B_range", "B_rel_vol"]].to_numpy())
    yz = np.log(Z.gamba_1630.to_numpy())
    b, r2 = ols(Xm, yz)
    bb = []
    for _ in range(2000):
        i = rng.integers(0, len(yz), len(yz))
        bb.append(ols(Xm[i], yz[i])[0][4])
    print(f"   il volume relativo di B aggiunge qualcosa? esponente {b[4]:+.2f} [{np.percentile(bb, 2.5):+.2f}, {np.percentile(bb, 97.5):+.2f}] (n={len(Z)}, senza settimane di scadenza)")
    # finestre di 38 sedute dentro l'anno: quanto oscilla la correlazione con un campione piccolo come il 2026
    v = [A.iloc[i:i + len(F)].B_range.rank().corr(A.iloc[i:i + len(F)].gamba_1630.rank()) for i in range(0, len(A) - len(F), 5)]
    r26 = F.B_range.rank().corr(F.gamba_1630.rank())
    print(f"   2024-25 a finestre di {len(F)} sedute: correlazione B-gamba mediana {np.median(v):.2f}, 10-90% {np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f}; "
          f"finestre con valore <= quello del 2026 ({r26:.2f}): {np.mean(np.array(v) <= r26) * 100:.0f}%")

    # grafico 2: gamba M5 per fasce di ampiezza della candela B
    q = pd.qcut(A.B_range, 5, labels=False)
    fasce = []
    for i in range(5):
        s = A[q == i]
        fasce.append({"fascia": f"{s.B_range.min():.0f}–{s.B_range.max():.0f}", "b": round(float(s.B_range.median()), 1), "gamba": round(float(s.gamba_1630.median()), 1),
                      "q1": round(float(s.gamba_1630.quantile(.25)), 1), "q3": round(float(s.gamba_1630.quantile(.75)), 1), "n": int(len(s)),
                      "rapporto": round(float((s.gamba_1630 / s.B_range).median()), 2)})
    graf["ampiezza"] = fasce
    sotto("2024-25: gamba M5 tipica per fasce (quintili) di ampiezza della candela 16:00-16:30")
    for f_ in fasce:
        print(f"   B fra {f_['fascia']:>9s} pt (mediana {f_['b']:5.0f}, n={f_['n']}): gamba {f_['gamba']:4.0f} pt, quartili {f_['q1']:.0f}-{f_['q3']:.0f}, rapporto con B {f_['rapporto']:.2f}")

    # ------------------------------------------------------------------ ASPETTARE
    tit("6. ASPETTARE LE 17:00 - che cosa resta e che cosa si sa in piu'")
    for nm, X in campioni:
        sotto(nm)
        print(f"   range ancora da fare: dalle 16:30 mediana {X.resto_1630.median():.0f} pt, dalle 17:00 {X.resto_1700.median():.0f} pt")
        print(f"   escursione massima sul lato migliore: dalle 16:30 mediana {np.maximum(X.su_1630, X.giu_1630).median():.0f} pt, dalle 17:00 {np.maximum(X.su_1700, X.giu_1700).median():.0f} pt")
        mov = X.C_close - X.B_close
        print(f"   movimento 16:30->22:00 mediano {X.ret_1630_fine.abs().median():.0f} pt; la mezz'ora 16:30-17:00 ne percorre {mov.abs().median():.0f} pt (mediana) "
              f"e va nello stesso verso nel {np.mean(np.sign(mov) == np.sign(X.ret_1630_fine)) * 100:.1f}% dei casi")

    # ------------------------------------------------------------------ SFORZO / RISULTATO
    tit("7. AMPIEZZA E VOLUME DELLA CANDELA (sforzo e risultato) - il resto della sessione segue la candela?")
    print("ampia/stretta e volume alto/basso = sopra o sotto il normale delle 20 sedute prima; senza le settimane di scadenza")
    for nm, X in campioni:
        sotto(nm)
        Z = X[~X.roll]
        for k, nome in (("B", "1630"), ("C", "1700"), ("BC", "1700")):
            Y = Z.dropna(subset=[k + "_rel_range", k + "_rel_vol"])
            for lab, m in (("ampia, volume basso", (Y[k + "_rel_range"] >= 1) & (Y[k + "_rel_vol"] < 1)), ("ampia, volume alto", (Y[k + "_rel_range"] >= 1) & (Y[k + "_rel_vol"] >= 1)),
                           ("stretta, volume alto", (Y[k + "_rel_range"] < 1) & (Y[k + "_rel_vol"] >= 1)), ("stretta, volume basso", (Y[k + "_rel_range"] < 1) & (Y[k + "_rel_vol"] < 1))):
                print(f"   {NOME[k]:16s} {lab:22s} {fa(accordo(Y[k + '_dir'].where(m), Y['ret_' + nome + '_fine']))}")
    return graf


# ----------------------------------------------------------------------------------------
def main():
    if not M1_CSV.exists():
        sys.exit(f"Non trovo {M1_CSV}")
    sess_a = sessioni_complete(carica_anno())
    Ta, rott = costruisci(sess_a, "anno")
    sessioni = dict(sess_a)
    fwd = carica_forward()
    if fwd is not None:
        sess_f = sessioni_complete(fwd)
        Tf, rott_f = costruisci(sess_f, "forward")
        sessioni.update(sess_f)
        rott.update(rott_f)
        T = pd.concat([Ta, Tf])
    else:
        T = Ta
    print("STUDIO DELLE CANDELE 16:00-16:30 E 16:30-17:00 (NQ, sessione di New York)")
    graf = report(T, sessioni, rott)
    T.to_csv(DATA / "candele_16_17_giorni.csv")
    with open(DATA / "candele_16_17_grafici.json", "w", encoding="utf-8") as f:
        json.dump(graf, f, ensure_ascii=False, indent=1)
    print(f"\nSalvati: {DATA / 'candele_16_17_giorni.csv'} e {DATA / 'candele_16_17_grafici.json'}")


if __name__ == "__main__":
    main()
