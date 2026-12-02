# -*- coding: utf-8 -*-
"""
71_weis_m1_m5.py
================
STUDIO: le Weis Wave lette come "cambio dei partecipanti" funzionano meglio su M1 o su M5?

La lettura messa alla prova (versione rialzista; quella ribassista e' speculare):
  le onde SELL stanno calando  -> l'ultima onda sell chiusa ha fatto MENO volume della sell precedente
  le onde BUY stanno crescendo -> l'onda buy in corso ha gia' fatto PIU' volume della buy precedente
  => "i venditori escono, entrano i compratori": segnale al rialzo.
Il segnale scatta alla chiusura della prima barra in cui entrambe le condizioni sono vere
(cioe' come lo si vede a grafico in tempo reale, senza aspettare la fine dell'onda).

Come sono costruite le onde: come l'indicatore "Weis Wave Volume" di TradingView (LazyBear,
trend detection length = 2). L'onda gira quando la chiusura cambia verso ed e' oltre le due
chiusure precedenti; il volume delle barre si somma finche' l'onda non gira. Le onde partono
dall'apertura di New York (15:30 italiane) e sono calcolate separatamente su barre M1 e M5.

Che cosa misura, per ogni segnale fra le 16:00 e le 21:00:
  - dove sta il prezzo 5, 15, 30 e 60 minuti dopo, nel verso del segnale (percentuale di volte
    a favore e punti medi)
  - una gara: viene toccato prima +x o -x (x = un quarto della candela 16:00-16:30)
  - dopo quanto arriva il segnale opposto sullo stesso timeframe
  - se il segnale va meglio quando e' nel verso del bias di giornata, e quanto di quel
    vantaggio e' del segnale e quanto del bias (confronto con "ogni minuto nel verso del bias")
E una verifica della premessa: se un'onda cala rispetto alla precedente dello stesso verso,
quella dopo cala ancora? (33% se le onde fossero indipendenti fra loro)

Le percentuali sono calcolate su tutti i segnali; l'intervallo al 95% e' ricavato
ricampionando le GIORNATE, perche' i segnali di una stessa giornata non sono indipendenti.

Input : data/NQ_M1_2024-06-01_2025-06-01.csv      barre M1, volumi reali CME (campione principale)
        data/forward/m1_*.parquet                  sessioni 2026 del forward test (controllo)
Output: data/weis_m1_m5_segnali.csv                un rigo per segnale
        data/weis_m1_m5_grafici.json               dati dei grafici del documento
        report di testo su stdout

Uso:    python scripts/71_weis_m1_m5.py > data/output_weis_m1_m5.txt
"""
import json
import sys
import warnings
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
TIMEFRAME = (1, 5)                      # minuti
LB_LEN = 2                              # "trend detection length" dell'indicatore
T_1600, T_1630, T_2100 = 30, 60, 330    # minuti dall'apertura
ORIZZONTI = (5, 15, 30, 60)             # minuti dopo il segnale
GARA = 0.25                             # gara a +-0,25 volte la candela 16:00-16:30
FORTE_CRESCITA, FORTE_CALO = 1.5, 0.67  # versione "forte" del segnale
N_BOOT = 3000
SEED = 7


# ----------------------------------------------------------------------------------------
# CARICAMENTO DATI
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


def raggruppa(O, H, L, C, V, k):
    if k == 1:
        return O, H, L, C, V
    n = len(C) // k
    f = lambda a: a[:n * k].reshape(n, k)
    return f(O)[:, 0], f(H).max(1), f(L).min(1), f(C)[:, -1], f(V).sum(1)


# ----------------------------------------------------------------------------------------
# ONDE WEIS (regola dell'indicatore di TradingView)
# ----------------------------------------------------------------------------------------
def onde(O, C, V, lung=LB_LEN):
    """Per ogni barra: numero dell'onda, verso (+1 buy / -1 sell), volume cumulato dell'onda fino a li'.
    Ritorna anche, per ogni onda: verso, volume finale, prima e ultima barra."""
    n = len(C)
    prec = np.concatenate(([O[0]], C[:-1]))
    mov = np.sign(C - prec)
    trend = verso = 0
    num = -1
    id_onda = np.zeros(n, int)
    v_barra = np.zeros(n, int)
    cum = np.zeros(n)
    for i in range(n):
        if mov[i] != 0 and (i == 0 or mov[i] != mov[i - 1]):
            trend = int(mov[i])
        sale = i >= lung and all(C[i] > C[i - j] for j in range(1, lung + 1))
        scende = i >= lung and all(C[i] < C[i - j] for j in range(1, lung + 1))
        nuovo = verso
        if trend != 0 and trend != verso and (sale or scende or verso == 0):
            nuovo = trend
        if nuovo != verso or num < 0:
            num += 1
            verso = nuovo
            cum[i] = V[i]
        else:
            cum[i] = cum[i - 1] + V[i]
        id_onda[i] = num
        v_barra[i] = verso if verso != 0 else 1
    n_onde = num + 1
    vol = np.zeros(n_onde)
    dir_onda = np.zeros(n_onde, int)
    prima = np.zeros(n_onde, int)
    for i in range(n):
        if i == 0 or id_onda[i] != id_onda[i - 1]:
            prima[id_onda[i]] = i
        vol[id_onda[i]] = cum[i]
        dir_onda[id_onda[i]] = v_barra[i]
    return id_onda, v_barra, cum, vol, dir_onda, prima


def segnali_giornata(barre, k):
    """Segnali sul timeframe k. Ritorna (lista di segnali, terne di onde per il test di persistenza).
    Ogni segnale: (minuto della chiusura della barra, tipo, verso)."""
    O, H, L, C, V = raggruppa(*barre, k)
    id_onda, v_barra, cum, vol, dir_onda, prima = onde(O, C, V)
    seg = []
    scattato = {}
    for i in range(len(C)):
        w, s = id_onda[i], v_barra[i]
        t = k * (i + 1) - 1
        if i == 0 or id_onda[i - 1] != w:
            scattato = {}
            # "a onde chiuse": l'onda w-1 si e' appena chiusa; e' cresciuta sulla precedente dello stesso verso
            # e l'onda contraria prima di lei era calata -> segnale nel verso dell'onda appena chiusa
            if w >= 4 and vol[w - 1] > vol[w - 3] and vol[w - 2] < vol[w - 4]:
                seg.append((t, "chiuse", -s))
        if w >= 3 and vol[w - 2] > 0 and vol[w - 3] > 0:
            cresce = cum[i] / vol[w - 2]          # onda in corso contro la precedente dello stesso verso
            cala = vol[w - 1] / vol[w - 3]        # ultima onda contraria contro la contraria precedente
            prove = [("base", cresce > 1 and cala < 1), ("forte", cresce >= FORTE_CRESCITA and cala <= FORTE_CALO),
                     ("solo_crescita", cresce > 1 and cala >= 1)]
            if w >= 5:
                prove.append(("tre_onde", cresce > 1 and cala < 1 and vol[w - 2] > vol[w - 4] and vol[w - 3] < vol[w - 5]))
            for nome, vero in prove:
                if vero and nome not in scattato:
                    scattato[nome] = True
                    seg.append((t, nome, s))
    # persistenza: terne di onde dello stesso verso (x1, x2, x3), tutte chiuse fra le 16:00 e le 21:00
    terne = []
    for w in range(4, len(vol) - 1):
        if k * (prima[w + 1]) - 1 >= T_2100 or k * (prima[w - 4] + 1) - 1 < T_1600:
            continue
        terne.append((vol[w - 4], vol[w - 2], vol[w]))
    in_finestra = int(sum(1 for w in range(1, len(vol)) if T_1600 <= k * (prima[w] + 1) - 1 < T_2100))
    return seg, terne, len(vol), in_finestra


# ----------------------------------------------------------------------------------------
# STATISTICA
# ----------------------------------------------------------------------------------------
def raggruppata(df, col, rng):
    g = df.groupby("d")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    if len(s) < 3:
        return np.nan, np.nan, np.nan, int(c.sum())
    i = rng.integers(0, len(s), (N_BOOT, len(s)))
    b = s[i].sum(1) / np.maximum(c[i].sum(1), 1)
    return s.sum() / c.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5), int(c.sum())


def riga(X, etichetta, rng, orizzonti=ORIZZONTI, con_gara=True):
    """Stampa una riga del report e ritorna i numeri: per ogni orizzonte, % a favore e punti medi."""
    out = {"n": len(X), "per_sessione": len(X) / max(X.d.nunique(), 1)}
    if len(X) < 8:
        print(f"   {etichetta:52s} n={len(X)}")
        return out
    testo = f"   {etichetta:52s} n={len(X):5d} ({out['per_sessione']:4.1f}/sess)"
    for h in orizzonti:
        col = f"r{h}"
        Y = X[X[col] != 0].assign(ok=lambda z: (z[col] > 0).astype(float))
        p, lo, hi, _ = raggruppata(Y, "ok", rng)
        m, mlo, mhi, _ = raggruppata(X, col, rng)
        out[h] = {"pct": p * 100, "lo": lo * 100, "hi": hi * 100, "punti": m, "p_lo": mlo, "p_hi": mhi}
        testo += f" | {h:2d}': {p * 100:4.1f}% [{lo * 100:4.1f}-{hi * 100:4.1f}] {m:+5.1f} pt"
    if con_gara:
        Y = X.dropna(subset=["gara"])
        p, lo, hi, _ = raggruppata(Y, "gara", rng)
        out["gara"] = {"pct": p * 100, "lo": lo * 100, "hi": hi * 100}
        testo += f" | gara: {p * 100:4.1f}% [{lo * 100:4.1f}-{hi * 100:4.1f}]"
    print(testo)
    return out


def tit(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def sotto(t):
    print("\n--- " + t)


# ----------------------------------------------------------------------------------------
# COSTRUZIONE DEGLI EVENTI
# ----------------------------------------------------------------------------------------
def costruisci(sessioni, campione):
    segnali, terne, conteggi, base = [], [], [], []
    for d in sorted(sessioni):
        O, H, L, C, V = sessioni[d]
        a_dir = float(np.sign(C[29] - O[0]))            # candela 15:30-16:00
        b_dir = float(np.sign(C[59] - O[30]))           # candela 16:00-16:30
        b_range = H[30:60].max() - L[30:60].min()
        x = GARA * b_range
        for k in TIMEFRAME:
            seg, tr, n_onde, n_finestra = segnali_giornata(sessioni[d], k)
            conteggi.append({"d": d, "campione": campione, "tf": k, "onde": n_onde, "onde_finestra": n_finestra})
            for a, b, c in tr:
                terne.append({"d": d, "campione": campione, "tf": k, "cala": b < a, "cala_ancora": c < b, "cresce": b > a, "cresce_ancora": c > b})
            for t, tipo, s in seg:
                if not (T_1600 <= t < T_2100):
                    continue
                p = C[t]
                r = {"d": d, "campione": campione, "tf": k, "tipo": tipo, "t": t, "verso": s, "A": a_dir, "B": b_dir}
                for h in ORIZZONTI:
                    r[f"r{h}"] = (C[min(t + h, BARRE_SESSIONE - 1)] - p) * s
                su = np.flatnonzero(H[t + 1:] >= p + x)
                giu = np.flatnonzero(L[t + 1:] <= p - x)
                ts, tg = (su[0] if su.size else 10 ** 6), (giu[0] if giu.size else 10 ** 6)
                r["gara"] = np.nan if ts == tg else float((ts < tg) == (s == 1))
                segnali.append(r)
        # riferimento: OGNI minuto dopo le 16:30, rendimento nel verso della candela 16:00-16:30
        if b_dir != 0:
            for t in range(T_1630, T_2100):
                r = {"d": d, "campione": campione, "A": a_dir, "B": b_dir}
                for h in ORIZZONTI:
                    r[f"r{h}"] = (C[min(t + h, BARRE_SESSIONE - 1)] - C[t]) * b_dir
                base.append(r)
    return pd.DataFrame(segnali), pd.DataFrame(terne), pd.DataFrame(conteggi), pd.DataFrame(base)


def tempo_al_contrario(S):
    """Per ogni segnale base: minuti fino al primo segnale base di verso opposto nella stessa sessione."""
    attese, senza = [], 0
    for _, g in S.sort_values(["d", "t"]).groupby("d"):
        t, s = g.t.to_numpy(), g.verso.to_numpy()
        for i in range(len(t)):
            j = np.flatnonzero((np.arange(len(t)) > i) & (s != s[i]))
            if j.size:
                attese.append(t[j[0]] - t[i])
            else:
                senza += 1
    return np.array(attese), senza


# ----------------------------------------------------------------------------------------
# REPORT
# ----------------------------------------------------------------------------------------
def report(S, P, N, Bz):
    rng = np.random.default_rng(SEED)
    graf = {"orizzonti": [], "contrario": []}
    nomi = {"anno": "2024-25", "forward": "2026"}

    tit("0. QUANTE ONDE E QUANTI SEGNALI")
    for camp in ("anno", "forward"):
        for k in TIMEFRAME:
            n = N[(N.campione == camp) & (N.tf == k)]
            s = S[(S.campione == camp) & (S.tf == k) & (S.tipo == "base")]
            print(f"{nomi[camp]:8s} M{k}: {n.d.nunique()} sessioni, onde per sessione (mediana) {n.onde.median():.0f}; "
                  f"segnali fra le 16:00 e le 21:00: {len(s)} = {len(s) / n.d.nunique():.1f} a sessione, "
                  f"cioe' il {len(s) / n.onde_finestra.sum() * 100:.1f}% delle {n.onde_finestra.sum()} onde nate in quell'intervallo (25% = due condizioni vere per caso)")

    tit("1. IL SEGNALE DA SOLO - quante volte il prezzo, dopo, sta nel verso del segnale")
    print("gara = viene toccato prima +x o -x, con x = un quarto della candela 16:00-16:30")
    tabella = {}
    for camp in ("anno", "forward"):
        sotto(nomi[camp])
        for k in TIMEFRAME:
            X = S[(S.campione == camp) & (S.tf == k)]
            tabella[(camp, k)] = riga(X[X.tipo == "base"], f"M{k} segnale (venditori calano, compratori crescono)", rng)
            riga(X[X.tipo == "forte"], f"M{k} versione forte (onda >= 1,5x, calo <= 0,67x)", rng)
            riga(X[X.tipo == "tre_onde"], f"M{k} tre onde di fila", rng)
            riga(X[X.tipo == "chiuse"], f"M{k} letto a onde chiuse", rng)
            riga(X[X.tipo == "solo_crescita"], f"M{k} solo crescita, senza calo dell'altro lato", rng)
            Y = X[X.tipo == "base"]
            riga(Y[Y.t < 90], f"M{k} segnale fra le 16:00 e le 17:00", rng)
            riga(Y[(Y.t >= 90) & (Y.t < 210)], f"M{k} segnale fra le 17:00 e le 19:00", rng)
            riga(Y[Y.t >= 210], f"M{k} segnale fra le 19:00 e le 21:00", rng)
    for k in TIMEFRAME:
        for h in (15, 30, 60):
            a, f = tabella[("anno", k)], tabella[("forward", k)]
            graf["orizzonti"].append({"tf": f"M{k}", "minuti": h, "etichetta": f"{h} min", "pct": round(a[h]["pct"], 1), "lo": round(a[h]["lo"], 1), "hi": round(a[h]["hi"], 1),
                                      "pct26": round(f[h]["pct"], 1), "n": a["n"], "per_sessione": round(a["per_sessione"], 1)})

    tit("2. LA PREMESSA - un'onda che cala (o cresce) rispetto alla precedente dello stesso verso continua a farlo?")
    print("riferimenti: 33% se i volumi delle onde fossero indipendenti fra loro; 50% se seguissero una tendenza casuale")
    for camp in ("anno", "forward"):
        for k in TIMEFRAME:
            X = P[(P.campione == camp) & (P.tf == k)]
            a = X[X.cala].assign(v=lambda z: z.cala_ancora.astype(float))
            b = X[X.cresce].assign(v=lambda z: z.cresce_ancora.astype(float))
            pa, la, ha, na = raggruppata(a, "v", rng)
            pb, lb_, hb, nb = raggruppata(b, "v", rng)
            print(f"   {nomi[camp]:8s} M{k}: dopo un calo, l'onda successiva cala ancora {pa * 100:.1f}% [{la * 100:.1f}-{ha * 100:.1f}] (n={na}); "
                  f"dopo una crescita, cresce ancora {pb * 100:.1f}% [{lb_ * 100:.1f}-{hb * 100:.1f}] (n={nb})")
            if camp == "anno":
                graf.setdefault("persistenza", []).append({"tf": f"M{k}", "cala_ancora": round(pa * 100, 1), "cresce_ancora": round(pb * 100, 1)})

    tit("3. QUANTO DURA - dopo quanto arriva il segnale opposto sullo stesso timeframe")
    for camp in ("anno", "forward"):
        for k in TIMEFRAME:
            X = S[(S.campione == camp) & (S.tf == k) & (S.tipo == "base")]
            att, senza = tempo_al_contrario(X)
            tot = len(att) + senza
            quote = {m: np.sum(att <= m) / tot * 100 for m in (15, 30, 60)}
            print(f"   {nomi[camp]:8s} M{k}: segnale opposto entro 15 min {quote[15]:.0f}%, entro 30 min {quote[30]:.0f}%, entro 60 min {quote[60]:.0f}%; "
                  f"attesa mediana {np.median(att):.0f} min ({tot} segnali)")
            if camp == "anno":
                for m in (15, 30, 60):
                    graf["contrario"].append({"tf": f"M{k}", "entro": f"{m} min", "pct": round(float(quote[m]), 0)})
                graf.setdefault("attesa", []).append({"tf": f"M{k}", "mediana": float(np.median(att))})

    tit("4. CON IL BIAS DI GIORNATA - il segnale aggiunge qualcosa al bias?")
    print("solo segnali dopo le 16:30 (prima la candela 16:00-16:30 non e' chiusa). Riferimento: OGNI minuto nel verso del bias, senza alcun segnale.")
    for camp in ("anno", "forward"):
        sotto(nomi[camp])
        Z = Bz[Bz.campione == camp]
        riga(Z, "ogni minuto, nel verso della 16:00-16:30", rng, orizzonti=(15, 30, 60), con_gara=False)
        riga(Z[Z.A == Z.B], "ogni minuto, nel verso di A = B concordi", rng, orizzonti=(15, 30, 60), con_gara=False)
        for k in TIMEFRAME:
            X = S[(S.campione == camp) & (S.tf == k) & (S.tipo == "base") & (S.t >= T_1630)]
            riga(X[X.verso == X.B], f"M{k} segnale nel verso della 16:00-16:30", rng, orizzonti=(15, 30, 60))
            riga(X[X.verso == -X.B], f"M{k} segnale contro la 16:00-16:30", rng, orizzonti=(15, 30, 60))
            riga(X[(X.A == X.B) & (X.verso == X.B)], f"M{k} segnale nel verso di A = B concordi", rng, orizzonti=(15, 30, 60))
            riga(X[(X.A == X.B) & (X.verso == -X.B)], f"M{k} segnale contro A = B concordi", rng, orizzonti=(15, 30, 60))
    return graf


def main():
    if not M1_CSV.exists():
        sys.exit(f"Non trovo {M1_CSV}")
    pezzi = [costruisci(sessioni_complete(carica_anno()), "anno")]
    fwd = carica_forward()
    if fwd is not None:
        pezzi.append(costruisci(sessioni_complete(fwd), "forward"))
    S, P, N, Bz = (pd.concat([p[i] for p in pezzi], ignore_index=True) for i in range(4))
    print("WEIS WAVE SU M1 E SU M5: IL SEGNALE DI CAMBIO DEI PARTECIPANTI (NQ, sessione di New York)")
    graf = report(S, P, N, Bz)
    S.to_csv(DATA / "weis_m1_m5_segnali.csv", index=False)
    with open(DATA / "weis_m1_m5_grafici.json", "w", encoding="utf-8") as f:
        json.dump(graf, f, ensure_ascii=False, indent=1)
    print(f"\nSalvati: {DATA / 'weis_m1_m5_segnali.csv'} e {DATA / 'weis_m1_m5_grafici.json'}")


if __name__ == "__main__":
    main()
