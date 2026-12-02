# -*- coding: utf-8 -*-
"""
69_prima_m30.py
===============
STUDIO: che cosa predice la prima mezz'ora della sessione di New York sul Nasdaq (NQ).

Candele studiate (ora italiana, quando Italia e USA hanno lo stesso regime di ora legale):
  A = 15:30-16:00  (9:30-10:00 New York)   prima candela M30 della sessione (coincide con l'IVB)
  B = 16:00-16:30  (10:00-10:30 New York)  seconda candela M30
  H = 15:30-16:30  la prima ora intera (A + B), usata solo per confronto

Le sessioni sono ancorate all'orologio di New York (9:30-16:00). Nelle ~4 settimane l'anno in
cui l'ora legale americana e quella europea non coincidono l'apertura cade alle 14:30 italiane:
lo studio segue New York, non l'orologio italiano.

Per ogni giornata lo script misura la candela (ampiezza, corpo, chiusura, volume, delta,
onde Weis sulle M1) e quello che succede DOPO la sua chiusura, fino alle 22:00 (16:00 NY).

PASSO 1 (questo file, parte alta): costruisce la tabella "una riga per giornata".
PASSO 2 (parte bassa): statistiche e report di testo.

Input : data/NQ_M1_2024-06-01_2025-06-01.csv        barre M1, volumi reali CME
        data/footprint_m1_2024-08_2025-06.parquet    volumi buy/sell per minuto (delta)
        data/forward/m1_*.parquet e fp_*.parquet      sessioni 2026 del forward test (controllo)
Output: data/prima_m30_giorni.csv     una riga per giornata, tutte le misure
        data/prima_m30_grafici.json   dati dei grafici del documento
        report di testo su stdout

Uso:    python scripts/69_prima_m30.py > data/output_prima_m30.txt
"""
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

# ----------------------------------------------------------------------------------------
# CONFIGURAZIONE
# ----------------------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
M1_CSV = DATA / "NQ_M1_2024-06-01_2025-06-01.csv"
FP_PARQUET = DATA / "footprint_m1_2024-08_2025-06.parquet"
FWD_DIR = DATA / "forward"

TZ_NY = "America/New_York"
BARRE_SESSIONE = 390                 # 9:30-15:59 New York, una barra al minuto
CANDELE = {"A": (0, 30), "B": (30, 60), "H": (0, 60)}   # indici di barra [inizio, fine); H = prima ora intera
LOOKBACK = 20                        # sessioni precedenti usate per definire il "normale"
MIN_LOOKBACK = 5                     # minimo di sessioni precedenti per avere un "normale"
SOGLIA_ONDA = 0.10                   # inversione minima di un'onda Weis = 10% dell'ampiezza normale
SOGLIA_ONDA_ALT = 0.15               # soglia alternativa (controllo di robustezza)
LB_LEN = 2                           # "trend detection length" della Weis Wave di TradingView (LazyBear)
N_BOOT = 10000                       # ricampionamenti per gli intervalli di confidenza
SEED = 7
TICK, USD_PT, COMMISSIONE = 0.25, 20.0, 5.0   # attriti: gli stessi dei test precedenti
ETICHETTA = {"A": "15:30-16:00", "B": "16:00-16:30", "H": "prima ora 15:30-16:30"}


# ----------------------------------------------------------------------------------------
# CARICAMENTO DATI
# ----------------------------------------------------------------------------------------
def carica_anno():
    """Barre M1 dell'anno giu-2024 / mag-2025, indice in ora di New York."""
    df = pd.read_csv(M1_CSV, usecols=["ts_event", "instrument_id", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(TZ_NY)
    df = df.set_index("ts").sort_index().drop(columns="ts_event")
    return df[~df.index.duplicated(keep="last")]


def carica_forward():
    """Barre M1 delle sessioni 2026 salvate dal forward test (solo 15:30-22:00 italiane)."""
    pezzi = []
    for f in sorted(FWD_DIR.glob("m1_*.parquet")):
        m = pd.read_parquet(f)[["open", "high", "low", "close", "volume"]]
        m.index = m.index.tz_convert(TZ_NY)
        pezzi.append(m)
    if not pezzi:
        return None
    df = pd.concat(pezzi).sort_index()
    df["instrument_id"] = -1
    return df[~df.index.duplicated(keep="last")]


def delta_anno():
    """Volume in acquisto e in vendita per minuto (dal footprint), indice in ora di New York."""
    if not FP_PARQUET.exists():
        return None
    fp = pd.read_parquet(FP_PARQUET, columns=["bar_m1", "volume_buy", "volume_sell"])
    d = fp.groupby("bar_m1")[["volume_buy", "volume_sell"]].sum()
    d.index = d.index.tz_convert(TZ_NY)
    return d


def delta_forward():
    pezzi = []
    for f in sorted(FWD_DIR.glob("fp_*.parquet")):
        fp = pd.read_parquet(f, columns=["bar_m1", "volume_buy", "volume_sell"])
        pezzi.append(fp.groupby("bar_m1")[["volume_buy", "volume_sell"]].sum())
    if not pezzi:
        return None
    d = pd.concat(pezzi).sort_index()
    d.index = d.index.tz_convert(TZ_NY)
    return d


# ----------------------------------------------------------------------------------------
# CALENDARIO: settimana di scadenza del contratto
# ----------------------------------------------------------------------------------------
def terzo_venerdi(anno, mese):
    d = date(anno, mese, 1)
    return d + timedelta(days=(4 - d.weekday()) % 7 + 14)


def settimana_roll(d):
    """True nei 4 giorni (lun-gio) prima del terzo venerdì di mar/giu/set/dic.
    In quei giorni il contratto in scadenza si svuota: i prezzi restano validi, ma i volumi
    del contratto 'front month' crollano e non sono confrontabili con quelli normali."""
    for mese in (3, 6, 9, 12):
        tv = terzo_venerdi(d.year, mese)
        if 1 <= (tv - d).days <= 4:
            return True
    return False


# ----------------------------------------------------------------------------------------
# ONDE WEIS
# ----------------------------------------------------------------------------------------
def onde_soglia(O, C, V, soglia):
    """Onde a soglia d'inversione sulle chiusure M1 (la costruzione classica di Weis):
    l'onda prosegue finché le chiusure non tornano indietro di almeno 'soglia' punti
    dall'estremo; a quel punto l'onda si chiude sull'estremo e ne parte una contraria.
    Il volume di ogni barra viene sommato all'onda a cui la barra appartiene.
    Ritorna una lista di dizionari: dir (+1/-1), punti, volume, barre, i0, i1, p0, p1."""
    n = len(C)
    ref = O[0]
    direz = 0
    ext, i_ext = ref, -1
    p_ini, i_ini = ref, 0
    onde = []
    for i in range(n):
        c = C[i]
        if direz == 0:
            if c - ref >= soglia:
                direz, ext, i_ext = 1, c, i
            elif ref - c >= soglia:
                direz, ext, i_ext = -1, c, i
        elif direz == 1:
            if c >= ext:
                ext, i_ext = c, i
            elif ext - c >= soglia:
                onde.append({"dir": 1, "p0": p_ini, "p1": ext, "i0": i_ini, "i1": i_ext})
                p_ini, i_ini = ext, i_ext + 1
                direz, ext, i_ext = -1, c, i
        else:
            if c <= ext:
                ext, i_ext = c, i
            elif c - ext >= soglia:
                onde.append({"dir": -1, "p0": p_ini, "p1": ext, "i0": i_ini, "i1": i_ext})
                p_ini, i_ini = ext, i_ext + 1
                direz, ext, i_ext = 1, c, i
    if direz == 0:
        direz = 1 if C[-1] >= ref else -1
    onde.append({"dir": direz, "p0": p_ini, "p1": C[-1], "i0": i_ini, "i1": n - 1})
    for w in onde:
        w["punti"] = abs(w["p1"] - w["p0"])
        w["volume"] = float(V[w["i0"]:w["i1"] + 1].sum())
        w["barre"] = w["i1"] - w["i0"] + 1
    return onde


def onde_lazybear(O, C, V, lung=LB_LEN):
    """Onde come le disegna l'indicatore 'Weis Wave Volume' di LazyBear su TradingView:
    l'onda gira quando la barra cambia verso e la chiusura è sopra (o sotto) le 'lung'
    chiusure precedenti. Molto più sensibile della versione a soglia."""
    n = len(C)
    prev = np.concatenate(([O[0]], C[:-1]))
    mov = np.sign(C - prev)
    trend = 0
    wave = 0
    onde = []
    for i in range(n):
        if mov[i] != 0 and (i == 0 or mov[i] != mov[i - 1]):
            trend = int(mov[i])
        sale = i >= lung and all(C[i] > C[i - k] for k in range(1, lung + 1))
        scende = i >= lung and all(C[i] < C[i - k] for k in range(1, lung + 1))
        nuova = wave
        if trend != 0 and trend != wave and (sale or scende or wave == 0):
            nuova = trend
        if nuova != wave or not onde:
            p0 = prev[i]
            onde.append({"dir": nuova if nuova != 0 else 1, "p0": p0, "p1": C[i], "i0": i, "i1": i})
            wave = nuova
        else:
            onde[-1]["p1"] = C[i]
            onde[-1]["i1"] = i
    for w in onde:
        w["punti_netti"] = (w["p1"] - w["p0"]) * w["dir"]
        w["punti"] = abs(w["p1"] - w["p0"])
        w["volume"] = float(V[w["i0"]:w["i1"] + 1].sum())
        w["barre"] = w["i1"] - w["i0"] + 1
    return onde


def misure_onde(onde, pref):
    """Riassume una lista di onde in poche misure 'leggibili' alla Weis."""
    su = [w for w in onde if w["dir"] == 1]
    giu = [w for w in onde if w["dir"] == -1]
    v_su, v_giu = sum(w["volume"] for w in su), sum(w["volume"] for w in giu)
    p_su, p_giu = sum(w["punti"] for w in su), sum(w["punti"] for w in giu)
    r = {}
    r[pref + "n"] = len(onde)
    r[pref + "vol_su"] = v_su
    r[pref + "vol_giu"] = v_giu
    r[pref + "quota_vol_su"] = v_su / (v_su + v_giu) if (v_su + v_giu) > 0 else np.nan
    r[pref + "pti_su"] = p_su
    r[pref + "pti_giu"] = p_giu
    # efficienza = punti percorsi ogni 1000 contratti scambiati, per verso
    e_su = p_su / v_su * 1000 if v_su > 0 else np.nan
    e_giu = p_giu / v_giu * 1000 if v_giu > 0 else np.nan
    r[pref + "eff_su"] = e_su
    r[pref + "eff_giu"] = e_giu
    # lato dello sforzo: dove è passato più volume
    r[pref + "lato_sforzo"] = float(np.sign(v_su - v_giu))
    # lato facile (path of least resistance): dove il prezzo ha fatto più strada per contratto
    if not giu and su:
        facile = 1.0
    elif not su and giu:
        facile = -1.0
    elif np.isnan(e_su) or np.isnan(e_giu):
        facile = np.nan
    else:
        facile = float(np.sign(e_su - e_giu))
    r[pref + "lato_facile"] = facile
    r[pref + "rapporto_eff"] = (e_su / e_giu) if (e_giu and not np.isnan(e_giu) and e_giu > 0 and not np.isnan(e_su)) else np.nan
    # onda con più volume e ultima onda
    big = max(onde, key=lambda w: w["volume"])
    r[pref + "onda_max_dir"] = float(big["dir"])
    r[pref + "onda_max_quota"] = big["volume"] / (v_su + v_giu) if (v_su + v_giu) > 0 else np.nan
    r[pref + "ultima_dir"] = float(onde[-1]["dir"])
    return r


# ----------------------------------------------------------------------------------------
# PASSO 1: UNA RIGA PER GIORNATA
# ----------------------------------------------------------------------------------------
def sessioni_complete(df):
    """Dizionario data -> barre M1 9:30-15:59 NY, solo per le sessioni con tutte le 390 barre
    (festivi e mezze giornate restano fuori da soli)."""
    rth = df.between_time("09:30", "15:59")
    out = {}
    for d, g in rth.groupby(rth.index.date):
        if len(g) == BARRE_SESSIONE:
            out[d] = g
    return out


def misura_giornata(d, g, dlt):
    O = g["open"].to_numpy(float)
    H = g["high"].to_numpy(float)
    L = g["low"].to_numpy(float)
    C = g["close"].to_numpy(float)
    V = g["volume"].to_numpy(float)
    r = {"data": d, "giorno_sett": d.weekday(), "roll": settimana_roll(d)}
    r["sess_open"], r["sess_close"] = O[0], C[-1]
    r["sess_high"], r["sess_low"] = H.max(), L.min()
    r["sess_range"] = H.max() - L.min()
    r["sess_vol"] = V.sum()
    r["sess_ret"] = C[-1] - O[0]
    r["hod_min"], r["lod_min"] = int(H.argmax()), int(L.argmin())
    r["ultima_mezzora"] = C[389] - C[359]
    r["prima_ora_ret"] = C[59] - O[0]
    for k, (i0, i1) in CANDELE.items():
        o, c = O[i0], C[i1 - 1]
        h, l, v = H[i0:i1].max(), L[i0:i1].min(), V[i0:i1].sum()
        rng = h - l
        r[k + "_open"], r[k + "_high"], r[k + "_low"], r[k + "_close"], r[k + "_vol"] = o, h, l, c, v
        r[k + "_dir"] = float(np.sign(c - o))
        r[k + "_range"] = rng
        r[k + "_body"] = abs(c - o)
        r[k + "_body_frac"] = abs(c - o) / rng if rng > 0 else np.nan
        r[k + "_clv"] = (c - l) / rng if rng > 0 else np.nan
        # ---- resto della sessione, dalla chiusura della candela alle 16:00 NY
        Hr, Lr, Cr = H[i1:], L[i1:], C[i1:]
        rh, rl = Hr.max(), Lr.min()
        r[k + "_rest_high"], r[k + "_rest_low"] = rh, rl
        r[k + "_rest_range"] = rh - rl
        r[k + "_rest_ret"] = C[-1] - c
        r[k + "_rest_medio"] = Cr.mean() - c              # livello medio del resto rispetto alla chiusura
        r[k + "_su_max"] = rh - c                         # massima escursione sopra la chiusura
        r[k + "_giu_max"] = c - rl                        # massima escursione sotto la chiusura
        r[k + "_ext_su"] = max(0.0, rh - h)               # estensione oltre il massimo della candela
        r[k + "_ext_giu"] = max(0.0, l - rl)              # estensione oltre il minimo della candela
        r[k + "_chiude"] = 1.0 if C[-1] > h else (-1.0 if C[-1] < l else 0.0)
        # ---- prima rottura di un estremo della candela
        su, giu = np.flatnonzero(Hr > h), np.flatnonzero(Lr < l)
        t_su = int(su[0]) if su.size else None
        t_giu = int(giu[0]) if giu.size else None
        if t_su is None and t_giu is None:
            lato, t = 0.0, np.nan
        elif t_giu is None or (t_su is not None and t_su < t_giu):
            lato, t = 1.0, t_su + 1
        elif t_su is None or t_giu < t_su:
            lato, t = -1.0, t_giu + 1
        else:
            lato, t = 2.0, t_su + 1                       # stessa barra: verso non determinabile
        r[k + "_rott_lato"] = lato
        r[k + "_rott_min"] = t
        r[k + "_rott_doppia"] = (t_su is not None) and (t_giu is not None)
        r[k + "_rott_tiene"] = (lato == 1.0 and C[-1] > h) or (lato == -1.0 and C[-1] < l)
        # ---- delta (volume in acquisto meno volume in vendita) dentro la candela
        r[k + "_delta"] = np.nan
        r[k + "_delta_pct"] = np.nan
        if dlt is not None:
            x = dlt.reindex(g.index[i0:i1]).dropna()
            if len(x) >= (i1 - i0) - 2:
                tot = x["volume_buy"].sum() + x["volume_sell"].sum()
                r[k + "_delta"] = x["volume_buy"].sum() - x["volume_sell"].sum()
                r[k + "_delta_pct"] = r[k + "_delta"] / tot * 100 if tot > 0 else np.nan
    return r, (O, H, L, C, V)


def normale(serie):
    """Mediana delle LOOKBACK sessioni precedenti (la giornata in corso è esclusa)."""
    return serie.shift(1).rolling(LOOKBACK, min_periods=MIN_LOOKBACK).median()


def costruisci(df, dlt, campione):
    sess = sessioni_complete(df)
    righe, barre = [], {}
    for d in sorted(sess):
        r, arr = misura_giornata(d, sess[d], dlt)
        righe.append(r)
        barre[d] = arr
    T = pd.DataFrame(righe).set_index("data")
    T["campione"] = campione

    # ---- contesto prima dell'apertura (solo dove i dati lo permettono)
    rth = df.between_time("09:30", "15:59")
    ultimo = rth.groupby(rth.index.date).agg(close=("close", "last"), iid=("instrument_id", "last"))
    primo_iid = rth.groupby(rth.index.date)["instrument_id"].first()
    date_rth = list(ultimo.index)
    prev_close, stesso = {}, {}
    for i, d in enumerate(date_rth):
        if i == 0:
            continue
        p = date_rth[i - 1]
        prev_close[d] = ultimo.loc[p, "close"]
        stesso[d] = (ultimo.loc[p, "iid"] == primo_iid.loc[d]) and (d - p).days <= 5
    T["prev_close"] = pd.Series(prev_close)
    ok = pd.Series(stesso).reindex(T.index).fillna(False).astype(bool)
    if campione == "forward":
        # nel forward manca l'identificativo del contratto: il cambio di contratto si riconosce
        # dal calendario (la seduta precedente cadeva nella settimana di scadenza)
        prec = {d: date_rth[i - 1] for i, d in enumerate(date_rth) if i > 0}
        ok &= pd.Series({d: not settimana_roll(prec[d]) for d in T.index if d in prec}).reindex(T.index).fillna(False).astype(bool)
    T.loc[~ok, "prev_close"] = np.nan
    T["gap"] = T["sess_open"] - T["prev_close"]
    T["prima_mezzora_da_ieri"] = T["A_close"] - T["prev_close"]      # definizione di Gao et al. (2018)

    # notte (18:00 del giorno prima - 9:29): esiste solo nel file dell'anno
    T["notte_range"] = np.nan
    if campione == "anno":
        ora = df.index.hour * 60 + df.index.minute
        dopo18 = ora >= 18 * 60
        data_sess = pd.Series(np.where(dopo18, (df.index + pd.Timedelta(days=1)).date, df.index.date), index=df.index)
        notte = df[(dopo18) | (ora < 9 * 60 + 30)]
        ds = data_sess[notte.index]
        agg = notte.groupby(ds.values).agg(h=("high", "max"), l=("low", "min"))
        T["notte_range"] = (agg["h"] - agg["l"]).reindex(T.index)

    # ---- "normale": mediana delle 20 sessioni precedenti
    T["sess_range_ieri"] = T["sess_range"].shift(1)
    T["norm_sess_range"] = normale(T["sess_range"])
    T["norm_notte_range"] = normale(T["notte_range"])
    for k in CANDELE:
        T[k + "_norm_range"] = normale(T[k + "_range"])
        T[k + "_norm_rest_range"] = normale(T[k + "_rest_range"])
        vol_pulito = T[k + "_vol"].where(~T["roll"])
        T[k + "_norm_vol"] = normale(vol_pulito)
        T[k + "_rel_range"] = T[k + "_range"] / T[k + "_norm_range"]
        T[k + "_rel_vol"] = (T[k + "_vol"] / T[k + "_norm_vol"]).where(~T["roll"])
        T[k + "_facilita"] = T[k + "_rel_range"] / T[k + "_rel_vol"]     # risultato per unità di sforzo

    # ---- onde Weis dentro ogni candela (serve il "normale" per fissare la soglia)
    extra = []
    for d in T.index:
        O, H, L, C, V = barre[d]
        r = {"data": d}
        for k, (i0, i1) in CANDELE.items():
            nr = T.at[d, k + "_norm_range"]
            if not np.isnan(nr):
                w = onde_soglia(O[i0:i1], C[i0:i1], V[i0:i1], SOGLIA_ONDA * nr)
                r.update(misure_onde(w, k + "_w_"))
                w2 = onde_soglia(O[i0:i1], C[i0:i1], V[i0:i1], SOGLIA_ONDA_ALT * nr)
                r.update(misure_onde(w2, k + "_w15_"))
            w3 = onde_lazybear(O[i0:i1], C[i0:i1], V[i0:i1])
            r.update(misure_onde(w3, k + "_wlb_"))
        extra.append(r)
    T = T.join(pd.DataFrame(extra).set_index("data"))
    return T, barre


# ----------------------------------------------------------------------------------------
# SEGUIRE LA PRIMA ROTTURA (misura del bias in R)
# ----------------------------------------------------------------------------------------
def segui_rottura(T, barre, k):
    """Seguire meccanicamente la prima rottura della candela k: ingresso con stop order un tick
    oltre l'estremo rotto (+1 tick di slippage), stop un tick oltre l'estremo opposto
    (+2 tick di slippage), uscita alla chiusura di sessione, 5 $ di commissioni.
    Risultato in R, dove R = distanza fra ingresso e stop. Se nella barra d'ingresso viene
    toccato anche lo stop, conta come stop."""
    i1 = CANDELE[k][1]
    out = {}
    for d, r in T.iterrows():
        O, H, L, C, V = barre[d]
        lato = r[k + "_rott_lato"]
        if lato not in (1.0, -1.0):
            out[d] = np.nan
            continue
        t0 = i1 + int(r[k + "_rott_min"]) - 1
        if lato == 1.0:
            ingresso = r[k + "_high"] + 2 * TICK
            stop = r[k + "_low"] - TICK
            rischio = ingresso - (stop - 2 * TICK)
            pl = -rischio if (L[t0:] <= stop).any() else C[-1] - ingresso
        else:
            ingresso = r[k + "_low"] - 2 * TICK
            stop = r[k + "_high"] + TICK
            rischio = (stop + 2 * TICK) - ingresso
            pl = -rischio if (H[t0:] >= stop).any() else ingresso - C[-1]
        out[d] = (pl - COMMISSIONE / USD_PT) / rischio
    return pd.Series(out)


# ----------------------------------------------------------------------------------------
# STATISTICA DI BASE (senza librerie esterne)
# ----------------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """Intervallo di confidenza al 95% di una percentuale (metodo di Wilson)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def binom_p(k, n, p0=0.5):
    """Probabilità di vedere uno scarto dal 50% almeno così grande per puro caso (test binomiale)."""
    if n == 0:
        return np.nan
    pr = [math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(q for q in pr if q <= pr[k] * (1 + 1e-9)))


def fisher_p(k1, n1, k2, n2):
    """Test esatto di Fisher a due code: due percentuali sono diverse per caso?"""
    a, b, c, d = k1, n1 - k1, k2, n2 - k2
    r1, c1, n = a + b, a + c, a + b + c + d
    if min(n1, n2) == 0:
        return np.nan

    def pr(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)

    p_obs = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, r1 - (n - c1)), min(r1, c1) + 1) if pr(x) <= p_obs * (1 + 1e-9)))


def boot_media(v, rng):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    m = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def spearman(x, y):
    m = x.notna() & y.notna()
    return x[m].rank().corr(y[m].rank()), int(m.sum())


def boot_spearman(x, y, rng, n_boot=2000):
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


def r2_fuori_campione(X_pieno, X_base, y, n0=80):
    """Previsione a finestra crescente: ogni giornata è prevista con un modello stimato solo sulle
    giornate precedenti. Ritorna la riduzione dell'errore quadratico del modello pieno rispetto
    al modello base (R2 fuori campione)."""
    e_p, e_b = 0.0, 0.0
    for t in range(n0, len(y)):
        b, _ = ols(X_pieno[:t], y[:t])
        e_p += (y[t] - np.r_[1, X_pieno[t]] @ b) ** 2
        if X_base is None:
            e_b += (y[t] - y[:t].mean()) ** 2
        else:
            bb, _ = ols(X_base[:t], y[:t])
            e_b += (y[t] - np.r_[1, X_base[t]] @ bb) ** 2
    return 1 - e_p / e_b


def accordo(x, y):
    """Quante volte il segnale x (+1/-1) ha lo stesso segno dell'esito y (+1/-1)."""
    m = x.notna() & y.notna() & (x != 0) & (y != 0)
    n = int(m.sum())
    k = int((x[m] == y[m]).sum())
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "p": k / n if n else np.nan, "lo": lo, "hi": hi, "pval": binom_p(k, n)}


def continuazione(D, k):
    """Il resto della sessione chiude nel verso della candela k?"""
    return accordo(D[k + "_dir"], np.sign(D[k + "_rest_ret"]))


def tiene(D, k):
    """Dopo la prima rottura di un estremo, la sessione chiude oltre quell'estremo?"""
    d = D[D[k + "_rott_lato"].abs() == 1]
    n, kk = len(d), int(d[k + "_rott_tiene"].sum())
    lo, hi = wilson(kk, n)
    return {"n": n, "k": kk, "p": kk / n if n else np.nan, "lo": lo, "hi": hi, "pval": binom_p(kk, n)}


def fp(r):
    if not r["n"]:
        return "n=0"
    return f"{r['p'] * 100:5.1f}%  [{r['lo'] * 100:4.1f}-{r['hi'] * 100:4.1f}]  n={r['n']:3d}  p={r['pval']:.3f}"


def tit(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def sotto(t):
    print("\n--- " + t)


def gruppi_candela(D, k):
    """Le famiglie di candele confrontate nel report (stessi tagli per tutte le finestre)."""
    q, v, b = D[k + "_rel_range"], D[k + "_rel_vol"], D[k + "_body_frac"]
    return [
        ("tutte", pd.Series(True, index=D.index)),
        ("corpo pieno (>=60% dell'ampiezza)", b >= 0.6),
        ("corpo piccolo (<30%)", b < 0.3),
        ("stretta (<0,8x il normale)", q < 0.8),
        ("normale (0,8-1,25x)", (q >= 0.8) & (q < 1.25)),
        ("larga (>=1,25x)", q >= 1.25),
        ("volume basso (<0,9x)", v < 0.9),
        ("volume medio (0,9-1,1x)", (v >= 0.9) & (v < 1.1)),
        ("volume alto (>=1,1x)", v >= 1.1),
    ]


def quadranti(D, k):
    q, v = D[k + "_rel_range"], D[k + "_rel_vol"]
    return [
        ("larga + volume basso  (movimento facile)", (q >= 1) & (v < 1)),
        ("larga + volume alto   (sforzo con risultato)", (q >= 1) & (v >= 1)),
        ("stretta + volume alto (sforzo a vuoto)", (q < 1) & (v >= 1)),
        ("stretta + volume basso (apertura quieta)", (q < 1) & (v < 1)),
    ]


# ----------------------------------------------------------------------------------------
# REPORT
# ----------------------------------------------------------------------------------------
def report(T, barre):
    rng = np.random.default_rng(SEED)
    A = T[T["campione"] == "anno"]
    F = T[T["campione"] == "forward"]
    meta = pd.Timestamp("2024-12-01").date()
    H1, H2 = A[A.index < meta], A[A.index >= meta]
    G = {}   # dati per i grafici

    print("STUDIO - LA PRIMA MEZZ'ORA DEL NASDAQ (NQ) NELLA SESSIONE DI NEW YORK")
    print("Orari in ora italiana quando Italia e USA hanno la stessa ora legale; lo studio segue l'orologio di New York.")
    tit("0. DATI")
    print(f"Campione principale : {len(A)} sessioni complete dal {A.index.min()} al {A.index.max()} (future NQ, volumi reali CME)")
    print(f"Campione di controllo: {len(F)} sessioni complete dal {F.index.min()} al {F.index.max()} (dati del forward test, mai usati per cercare i risultati)")
    print(f"Sessioni in settimana di scadenza del contratto (escluse da tutte le misure di volume): anno {int(A['roll'].sum())}, controllo {int(F['roll'].sum())}")
    print(f"Sessioni con delta disponibile: anno {int(A['A_delta'].notna().sum())}, controllo {int(F['A_delta'].notna().sum())}")
    sfasate = sum(1 for d in A.index if pd.Timestamp(f"{d} 09:30", tz=TZ_NY).tz_convert("Europe/Rome").hour != 15)
    print(f"Sessioni dell'anno in cui l'apertura di New York cade alle 14:30 italiane (ora legale sfasata): {sfasate}")
    print("'Normale' = mediana delle 20 sessioni precedenti (minimo 5). 'Resto della sessione' = dalla chiusura della candela alle 22:00.")
    print(f"NQ nel campione principale: da {A['sess_open'].iloc[0]:.0f} a {A['sess_close'].iloc[-1]:.0f}; sessioni chiuse sopra l'apertura {(A['sess_ret'] > 0).mean() * 100:.1f}%")
    print(f"Riferimenti 2026 (NQ attorno a {F['sess_close'].median():.0f}): candela 15:30-16:00 mediana {F['A_range'].median():.0f} pt, resto {F['A_rest_range'].median():.0f} pt, sessione intera {F['sess_range'].median():.0f} pt;"
          f" 'normale' all'ultima seduta ({F.index[-1]}): ampiezza {F['A_norm_range'].iloc[-1]:.0f} pt, volume {F['A_norm_vol'].iloc[-1]:.0f} contratti")
    for k in CANDELE:
        print(f"  candela {ETICHETTA[k]:22s} ampiezza mediana {A[k + '_range'].median():6.1f} pt (media {A[k + '_range'].mean():6.1f})   volume mediano {A.loc[~A['roll'], k + '_vol'].median():8.0f} contratti"
              f"   | 2026: ampiezza mediana {F[k + '_range'].median():6.1f} pt")

    # =====================================================================================
    tit("1. VOLATILITA': l'ampiezza della candela e l'ampiezza del resto della sessione")
    for k in CANDELE:
        sotto(f"candela {ETICHETTA[k]}")
        for nome, D in (("anno", A), ("1a meta'", H1), ("2a meta'", H2), ("2026", F)):
            r0, lo, hi, n = boot_spearman(D[k + "_range"], D[k + "_rest_range"], rng)
            print(f"  correlazione (Spearman) ampiezza candela / ampiezza resto   {nome:9s} {r0:+.2f}  [{lo:+.2f},{hi:+.2f}]  n={n}")
        m = A[k + "_rest_range"] / A[k + "_range"]
        print(f"  resto della sessione in multipli della candela (anno): mediana {m.median():.2f}  quartili {m.quantile(.25):.2f}-{m.quantile(.75):.2f}  10%-90% {m.quantile(.1):.2f}-{m.quantile(.9):.2f}")
        print(f"  il resto della sessione e' piu' ampio della candela nel {(m > 1).mean() * 100:.1f}% delle giornate (anno)")
        mf = F[k + "_rest_range"] / F[k + "_range"]
        print(f"  idem 2026: mediana {mf.median():.2f}  quartili {mf.quantile(.25):.2f}-{mf.quantile(.75):.2f}")
        print(f"  quota dell'ampiezza di giornata fatta dalla candela: mediana {(A[k + '_range'] / A['sess_range']).median() * 100:.0f}%  quartili {(A[k + '_range'] / A['sess_range']).quantile(.25) * 100:.0f}-{(A[k + '_range'] / A['sess_range']).quantile(.75) * 100:.0f}%")
        r0, n = spearman(A[k + "_vol"].where(~A["roll"]), A[k + "_rest_range"])
        print(f"  correlazione volume candela / ampiezza resto (anno, senza settimane di scadenza): {r0:+.2f}  n={n}")
        r0, n = spearman(A[k + "_rel_range"], A[k + "_rest_range"] / A[k + "_norm_rest_range"])
        r1, n1 = spearman(A[k + "_rel_vol"], A[k + "_rest_range"] / A[k + "_norm_rest_range"])
        print(f"  in termini relativi (candela/normale contro resto/normale): ampiezza {r0:+.2f} (n={n})   volume {r1:+.2f} (n={n1})")

    sotto("quanto aggiunge la candela a quello che si sapeva gia' prima dell'apertura (anno)")
    D = A.dropna(subset=["sess_range_ieri", "norm_sess_range", "notte_range"])
    pre = np.column_stack([np.log(D["sess_range_ieri"]), np.log(D["norm_sess_range"]), np.log(D["notte_range"])])
    for k in ("A", "B"):
        y = np.log(D[k + "_rest_range"].to_numpy())
        xa = np.log(D["A_range"].to_numpy())[:, None]
        r2_pre = ols(pre, y)[1]
        r2_cand = ols(np.log(D[k + "_range"].to_numpy())[:, None], y)[1]
        b_cand = ols(np.log(D[k + "_range"].to_numpy())[:, None], y)[0]
        if k == "A":
            pieno = np.column_stack([pre, xa])
            base = pre
        else:
            base = np.column_stack([pre, xa])
            pieno = np.column_stack([base, np.log(D["B_range"])])
        r2_pieno = ols(pieno, y)[1]
        r2_base = ols(base, y)[1]
        print(f"  resto dopo la candela {ETICHETTA[k]} (n={len(D)}):")
        print(f"     R2 con le sole informazioni pre-apertura (range di ieri, normale a 20 sedute, range della notte): {r2_pre:.3f}")
        print(f"     R2 con la sola candela: {r2_cand:.3f}   (elasticita' {b_cand[1]:.2f}: candela larga il doppio -> resto x{2 ** b_cand[1]:.2f})")
        print(f"     R2 del modello di partenza {r2_base:.3f} -> aggiungendo la candela {r2_pieno:.3f}  (correlazione parziale {math.sqrt(max(0, (r2_pieno - r2_base) / (1 - r2_base))):.2f})")
        print(f"     fuori campione (finestra crescente): errore ridotto del {r2_fuori_campione(pieno, base, y) * 100:.1f}% rispetto al modello di partenza")
    D2 = D[D["A_rel_vol"].notna()]
    pre2 = np.column_stack([np.log(D2["sess_range_ieri"]), np.log(D2["norm_sess_range"]), np.log(D2["notte_range"])])
    y2 = np.log(D2["A_rest_range"].to_numpy())
    la, lv = np.log(D2["A_range"]), np.log(D2["A_vol"])
    print(f"  ruolo del volume (candela 15:30-16:00, n={len(D2)}): R2 pre-apertura {ols(pre2, y2)[1]:.3f} | + ampiezza {ols(np.column_stack([pre2, la]), y2)[1]:.3f}"
          f" | + volume {ols(np.column_stack([pre2, lv]), y2)[1]:.3f} | + ampiezza e volume {ols(np.column_stack([pre2, la, lv]), y2)[1]:.3f}")
    senza_apr = ~((D.index >= pd.Timestamp("2025-04-02").date()) & (D.index <= pd.Timestamp("2025-04-30").date()))
    ya = np.log(D["A_rest_range"].to_numpy())
    print(f"  senza aprile 2025 (shock dei dazi): R2 pre-apertura {ols(pre[senza_apr], ya[senza_apr])[1]:.3f} -> con la candela {ols(np.column_stack([pre, np.log(D['A_range'])])[senza_apr], ya[senza_apr])[1]:.3f}")
    # modello relativo, senza unita' di misura, applicabile al 2026
    Dr = A.dropna(subset=["A_rel_range", "A_norm_rest_range"])
    yr = np.log(Dr["A_rest_range"] / Dr["A_norm_rest_range"]).to_numpy()
    br, r2r = ols(np.log(Dr["A_rel_range"]).to_numpy()[:, None], yr)
    Fr = F.dropna(subset=["A_rel_range", "A_norm_rest_range"])
    yf = np.log(Fr["A_rest_range"] / Fr["A_norm_rest_range"]).to_numpy()
    pf = br[0] + br[1] * np.log(Fr["A_rel_range"]).to_numpy()
    print(f"  regola relativa: resto/normale = {math.exp(br[0]):.2f} x (candela/normale)^{br[1]:.2f}   R2 anno {r2r:.3f}"
          f"   applicata al 2026 (n={len(Fr)}): errore ridotto del {(1 - ((yf - pf) ** 2).sum() / (yf ** 2).sum()) * 100:.1f}% rispetto a 'resto = normale'")

    sotto("che cosa aspettarsi dal resto della sessione, per larghezza della candela (anno)")
    for k in CANDELE:
        print(f"  candela {ETICHETTA[k]}")
        e = np.maximum(A[k + "_ext_su"], A[k + "_ext_giu"]) / A[k + "_range"]
        q = A[k + "_rel_range"]
        for nome, m in (("tutte", q.notna() | q.isna()), ("stretta (<0,8x)", q < 0.8), ("normale (0,8-1,25x)", (q >= 0.8) & (q < 1.25)), ("larga (>=1,25x)", q >= 1.25)):
            d = A[m]
            mult = d[k + "_rest_range"] / d[k + "_range"]
            print(f"     {nome:20s} n={len(d):3d}  candela {d[k + '_range'].median():5.0f} pt  resto {d[k + '_rest_range'].median():5.0f} pt  multiplo {mult.median():.2f} [{mult.quantile(.25):.2f}-{mult.quantile(.75):.2f}]"
                  f"  estensione oltre la candela >=1x: {(e[m] >= 1).mean() * 100:3.0f}%  >=2x: {(e[m] >= 2).mean() * 100:3.0f}%  rotti entrambi gli estremi: {d[k + '_rott_doppia'].mean() * 100:3.0f}%"
                  f"  un estremo di giornata gia' fatto: {((d[k + '_ext_su'] == 0) | (d[k + '_ext_giu'] == 0)).mean() * 100:3.0f}%  quota del range di giornata {(d[k + '_range'] / d['sess_range']).median() * 100:3.0f}%")
        print(f"     estensione massima oltre la candela (in multipli della candela): mediana {e.median():.2f}  >=0,5x {(e >= 0.5).mean() * 100:.0f}%  >=1x {(e >= 1).mean() * 100:.0f}%  >=1,5x {(e >= 1.5).mean() * 100:.0f}%  >=2x {(e >= 2).mean() * 100:.0f}%")
        v = A[k + "_rel_vol"]
        for nome, m in (("volume basso (<0,9x)", v < 0.9), ("volume medio", (v >= 0.9) & (v < 1.1)), ("volume alto (>=1,1x)", v >= 1.1)):
            d = A[m]
            print(f"     {nome:20s} n={len(d):3d}  resto/normale {(d[k + '_rest_range'] / d[k + '_norm_rest_range']).median():.2f}  resto {d[k + '_rest_range'].median():5.0f} pt"
                  f"  spostamento netto del resto (|chiusura 22:00 - chiusura candela|, in ampiezze normali) {(d[k + '_rest_ret'].abs() / d[k + '_norm_range']).median():.2f}"
                  f"  rotti entrambi gli estremi {d[k + '_rott_doppia'].mean() * 100:3.0f}%")

    sotto("quando si formano massimo e minimo di giornata (anno), per mezz'ora")
    slot = [f"{15 + (30 + 30 * i) // 60}:{(30 + 30 * i) % 60:02d}" for i in range(13)]
    hod = (A["hod_min"] // 30).value_counts().reindex(range(13), fill_value=0)
    lod = (A["lod_min"] // 30).value_counts().reindex(range(13), fill_value=0)
    for i in range(13):
        print(f"     {slot[i]}  massimo {hod[i] / len(A) * 100:5.1f}%   minimo {lod[i] / len(A) * 100:5.1f}%   almeno uno dei due {((A['hod_min'] // 30 == i) | (A['lod_min'] // 30 == i)).mean() * 100:5.1f}%")
    print(f"  nella prima mezz'ora: massimo di giornata {(A['hod_min'] < 30).mean() * 100:.1f}%, minimo {(A['lod_min'] < 30).mean() * 100:.1f}%, almeno uno {((A['hod_min'] < 30) | (A['lod_min'] < 30)).mean() * 100:.1f}%, entrambi {((A['hod_min'] < 30) & (A['lod_min'] < 30)).mean() * 100:.1f}%")
    print(f"  nella prima ora     : massimo {(A['hod_min'] < 60).mean() * 100:.1f}%, minimo {(A['lod_min'] < 60).mean() * 100:.1f}%, almeno uno {((A['hod_min'] < 60) | (A['lod_min'] < 60)).mean() * 100:.1f}%, entrambi {((A['hod_min'] < 60) & (A['lod_min'] < 60)).mean() * 100:.1f}%")
    print(f"  2026, prima mezz'ora: almeno uno {((F['hod_min'] < 30) | (F['lod_min'] < 30)).mean() * 100:.1f}%   prima ora: almeno uno {((F['hod_min'] < 60) | (F['lod_min'] < 60)).mean() * 100:.1f}%")
    G["estremi"] = [{"ora": slot[i], "massimo": round(hod[i] / len(A) * 100, 1), "minimo": round(lod[i] / len(A) * 100, 1)} for i in range(13)]
    G["dispersione"] = [{"data": str(d), "candela": float(r["A_range"]), "resto": float(r["A_rest_range"]), "campione": "2024-25" if r["campione"] == "anno" else "2026"} for d, r in T.iterrows()]
    # la stessa relazione riassunta per fasce di ampiezza (fasce con lo stesso numero di sessioni)
    G["fasce"] = []
    for nome, D, nb in (("2024-25", A, 8), ("2026", F, 3)):
        fascia = pd.qcut(D["A_range"], nb, labels=False)
        for i in range(nb):
            d = D[fascia == i]
            G["fasce"].append({"campione": nome, "sessioni": len(d), "candela": round(float(d["A_range"].median()), 1), "resto": round(float(d["A_rest_range"].median()), 1),
                               "resto_basso": round(float(d["A_rest_range"].quantile(.25)), 1), "resto_alto": round(float(d["A_rest_range"].quantile(.75)), 1),
                               "multiplo": round(float((d["A_rest_range"] / d["A_range"]).median()), 2)})
    print("\n  la relazione per fasce di ampiezza della candela 15:30-16:00 (stesso numero di sessioni per fascia):")
    for g in G["fasce"]:
        print(f"     {g['campione']:8s} n={g['sessioni']:3d}  candela {g['candela']:6.1f} pt  resto {g['resto']:6.1f} pt  [{g['resto_basso']:6.1f}-{g['resto_alto']:6.1f}]  multiplo {g['multiplo']:.2f}")

    # =====================================================================================
    tit("2. BIAS: la candela dice in che verso andra' il resto della sessione?")
    for k in CANDELE:
        sotto(f"candela {ETICHETTA[k]}")
        print(f"  base: il resto della sessione chiude sopra la chiusura della candela nel {(A[k + '_rest_ret'] > 0).mean() * 100:.1f}% delle giornate (anno); candela verde nel {(A[k + '_dir'] > 0).mean() * 100:.1f}%")
        for nome, D in (("anno", A), ("1a meta'", H1), ("2a meta'", H2), ("2026", F), ("anno + 2026", T)):
            print(f"  il resto chiude nel verso della candela   {nome:12s} {fp(continuazione(D, k))}")
        v, r = A[A[k + "_dir"] > 0], A[A[k + "_dir"] < 0]
        ku, kd = int((v[k + "_rest_ret"] > 0).sum()), int((r[k + "_rest_ret"] > 0).sum())
        print(f"  resto in salita dopo candela verde {ku / len(v) * 100:.1f}% (n={len(v)}), dopo candela rossa {kd / len(r) * 100:.1f}% (n={len(r)})   differenza: p={fisher_p(ku, len(v), kd, len(r)):.3f}")
        f = A[k + "_dir"] * A[k + "_rest_ret"]
        mm, lo, hi = boot_media(f, rng)
        print(f"  punti medi del resto nel verso della candela: {mm:+.1f} [{lo:+.1f},{hi:+.1f}]  mediana {f.median():+.1f}")
        fav = np.where(A[k + "_dir"] > 0, A[k + "_su_max"], A[k + "_giu_max"])
        con = np.where(A[k + "_dir"] > 0, A[k + "_giu_max"], A[k + "_su_max"])
        print(f"  escursione massima del resto: a favore della candela {np.median(fav):.0f} pt, contro {np.median(con):.0f} pt (mediane); a favore > contro nel {(fav > con).mean() * 100:.1f}%")
        print(f"  livello medio del resto sopra/sotto la chiusura della candela, nel verso della candela: {fp(accordo(A[k + '_dir'], np.sign(A[k + '_rest_medio'])))}")
        print("  per tipo di candela (anno):")
        for nome, m in gruppi_candela(A, k):
            d = A[m]
            segu = (d[k + "_dir"] * d[k + "_rest_ret"] / d[k + "_norm_range"]).mean()
            print(f"     {nome:36s} {fp(continuazione(d, k))}   seguito medio {segu:+.2f} ampiezze normali")
        print("  correlazione (Spearman) fra caratteristiche della candela e seguito nel suo verso (anno):")
        fn = A[k + "_dir"] * A[k + "_rest_ret"] / A[k + "_norm_range"]
        print("     " + "   ".join(f"{nome} {spearman(A[k + c], fn)[0]:+.3f}" for nome, c in (("corpo/ampiezza", "_body_frac"), ("ampiezza relativa", "_rel_range"), ("volume relativo", "_rel_vol"), ("facilita'", "_facilita"), ("posizione chiusura", "_clv"))))

    sotto("quale estremo della candela regge fino a fine sessione (anno)")
    for k in CANDELE:
        print(f"  candela {ETICHETTA[k]}")
        reg_min, reg_max = A[k + "_ext_giu"] == 0, A[k + "_ext_su"] == 0
        c = A[k + "_clv"]
        print(f"     tutte: il minimo regge {reg_min.mean() * 100:.1f}%, il massimo regge {reg_max.mean() * 100:.1f}%, rotti entrambi {(~reg_min & ~reg_max).mean() * 100:.1f}%")
        for nome, m in (("verde", A[k + "_dir"] > 0), ("rossa", A[k + "_dir"] < 0), ("chiude nel 20% alto", c >= 0.8), ("chiude fra 60 e 80%", (c >= 0.6) & (c < 0.8)), ("chiude al centro (40-60%)", (c >= 0.4) & (c < 0.6)),
                        ("chiude fra 20 e 40%", (c >= 0.2) & (c < 0.4)), ("chiude nel 20% basso", c < 0.2)):
            n = int(m.sum())
            lo1, hi1 = wilson(int(reg_min[m].sum()), n)
            lo2, hi2 = wilson(int(reg_max[m].sum()), n)
            print(f"     {nome:26s} n={n:3d}  minimo regge {reg_min[m].mean() * 100:5.1f}% [{lo1 * 100:4.1f}-{hi1 * 100:4.1f}]  massimo regge {reg_max[m].mean() * 100:5.1f}% [{lo2 * 100:4.1f}-{hi2 * 100:4.1f}]"
                  f"  rotti entrambi {(~reg_min & ~reg_max)[m].mean() * 100:5.1f}%  | resto in salita {(A[k + '_rest_ret'] > 0)[m].mean() * 100:5.1f}%"
                  f"  | sessione chiude sopra il massimo {(A[k + '_chiude'] > 0)[m].mean() * 100:5.1f}%, sotto il minimo {(A[k + '_chiude'] < 0)[m].mean() * 100:5.1f}%")
        c2 = T[k + "_clv"]
        rm2, rx2 = T[k + "_ext_giu"] == 0, T[k + "_ext_su"] == 0
        cf = F[k + "_clv"]
        print(f"     controllo 2026: chiusura nel 20% alto (n={int((cf >= 0.8).sum())}) minimo regge {(F[k + '_ext_giu'] == 0)[cf >= 0.8].mean() * 100:.0f}% | chiusura nel 20% basso (n={int((cf < 0.2).sum())}) massimo regge {(F[k + '_ext_su'] == 0)[cf < 0.2].mean() * 100:.0f}%")

    sotto("prima rottura di un estremo della candela")
    for k in CANDELE:
        print(f"  candela {ETICHETTA[k]}")
        d = A[A[k + "_rott_lato"].abs() == 1]
        t = A[k + "_rott_min"]
        print(f"     tempo dalla chiusura della candela alla prima rottura: mediana {t.median():.0f} min, 75% entro {t.quantile(.75):.0f} min, 90% entro {t.quantile(.9):.0f} min; nessuna rottura {(A[k + '_rott_lato'] == 0).mean() * 100:.1f}%")
        print(f"     la prima rottura avviene nel verso della candela: {fp(accordo(d[k + '_rott_lato'], d[k + '_dir']))}")
        for nome, D in (("anno", A), ("1a meta'", H1), ("2a meta'", H2), ("2026", F), ("anno + 2026", T)):
            x = D[k + "_segui_R"].dropna()
            mm, lo, hi = boot_media(x, rng)
            print(f"     {nome:12s} la sessione chiude oltre l'estremo rotto per primo: {fp(tiene(D, k))}   | seguirla: {mm:+.3f} R [{lo:+.2f},{hi:+.2f}]  vincenti {np.mean(x > 0) * 100:4.1f}%  stop {np.mean(x <= -0.99) * 100:4.1f}%  totale {x.sum():+.1f} R")
        print("     per tipo di candela (anno):")
        for nome, m in gruppi_candela(A, k)[3:] + quadranti(A, k):
            dd = A[m]
            x = dd[k + "_segui_R"].dropna()
            mm, lo, hi = boot_media(x, rng)
            print(f"        {nome:44s} tiene {fp(tiene(dd, k))}   seguirla {mm:+.3f} R [{lo:+.2f},{hi:+.2f}]  rotti entrambi {dd[k + '_rott_doppia'].mean() * 100:3.0f}%")
        q, v = A[k + "_rel_range"], A[k + "_rel_vol"]
        a, b = tiene(A[(q < 1) & (v < 1)], k), tiene(A[(q >= 1) & (v >= 1)], k)
        print(f"     apertura quieta contro apertura larga e carica di volume: {a['p'] * 100:.1f}% (n={a['n']}) contro {b['p'] * 100:.1f}% (n={b['n']}), differenza p={fisher_p(a['k'], a['n'], b['k'], b['n']):.3f}")
        a, b = tiene(A[q < 1], k), tiene(A[q >= 1], k)
        print(f"     candela sotto il normale contro sopra il normale: {a['p'] * 100:.1f}% (n={a['n']}) contro {b['p'] * 100:.1f}% (n={b['n']}), differenza p={fisher_p(a['k'], a['n'], b['k'], b['n']):.3f}")
        for nome, D in (("1a meta'", H1), ("2a meta'", H2), ("2026", F)):
            q, v = D[k + "_rel_range"], D[k + "_rel_vol"]
            print(f"        {nome:9s} apertura quieta: tiene {fp(tiene(D[(q < 1) & (v < 1)], k))}   | larga e carica: {fp(tiene(D[(q >= 1) & (v >= 1)], k))}")
        if k == "A":
            q, v = A[k + "_rel_range"], A[k + "_rel_vol"]
            print("     la stessa lettura con soglie diverse (ampiezza relativa < a e volume relativo < b):")
            for a_, b_ in ((0.8, 0.9), (0.9, 0.9), (0.9, 1.0), (1.0, 1.0), (1.0, 1.1), (1.1, 1.1), (1.2, 1.2)):
                print(f"        a={a_:.1f} b={b_:.1f}   quieta {fp(tiene(A[(q < a_) & (v < b_)], k))}   | larga e carica {fp(tiene(A[(q >= a_) & (v >= b_)], k))}")
            quiete = -(np.log(q) + np.log(v)) / 2
            ok = quiete.notna()
            r_obs = quiete[ok].rank().corr(A.loc[ok, k + "_rott_tiene"].astype(float).rank())
            yv = A.loc[ok, k + "_rott_tiene"].astype(float).to_numpy()
            rk = quiete[ok].rank().to_numpy()
            perm = np.array([np.corrcoef(rk, pd.Series(rng.permutation(yv)).rank().to_numpy())[0, 1] for _ in range(5000)])
            print(f"     correlazione fra 'quiete' dell'apertura e tenuta della prima rottura: {r_obs:+.3f}  (p da permutazioni {np.mean(np.abs(perm) >= abs(r_obs)):.3f}, n={int(ok.sum())})")
            qf = F[k + "_rel_range"]
            print(f"     2026, sola ampiezza (non serve il volume): candela sotto il normale {fp(tiene(F[qf < 1], k))}   | sopra {fp(tiene(F[qf >= 1], k))}")

    sotto("momentum intraday (Gao, Han, Li, Zhou 2018): la prima mezz'ora predice l'ultima?")
    for nome, D in (("anno", A), ("2026", F)):
        print(f"  {nome:5s} segno(chiusura di ieri -> 16:00) = segno(ultima mezz'ora 21:30-22:00): {fp(accordo(np.sign(D['prima_mezzora_da_ieri']), np.sign(D['ultima_mezzora'])))}")
        print(f"  {nome:5s} segno(candela 15:30-16:00)      = segno(ultima mezz'ora)            : {fp(accordo(D['A_dir'], np.sign(D['ultima_mezzora'])))}")
    m = A["prima_mezzora_da_ieri"].notna()
    print(f"  correlazione fra i due rendimenti (anno): {np.corrcoef(A.loc[m, 'prima_mezzora_da_ieri'] / A.loc[m, 'prev_close'], A.loc[m, 'ultima_mezzora'] / A.loc[m, 'sess_close'])[0, 1]:+.3f}")
    print(f"  gap d'apertura: stesso verso della candela 15:30-16:00 {fp(accordo(np.sign(A['gap']), A['A_dir']))}   | stesso verso del resto {fp(accordo(np.sign(A['gap']), np.sign(A['A_rest_ret'])))}")

    G["bias"] = []
    for nome, m in gruppi_candela(A, "A"):
        r = continuazione(A[m], "A")
        G["bias"].append({"gruppo": nome, "n": r["n"], "pct": round(r["p"] * 100, 1), "basso": round(r["lo"] * 100, 1), "alto": round(r["hi"] * 100, 1)})

    # =====================================================================================
    tit("3. SFORZO E RISULTATO: ampiezza contro volume (il 'path of least resistance')")
    for k in ("A", "B"):
        sotto(f"candela {ETICHETTA[k]} - quadranti: ampiezza sopra/sotto il normale x volume sopra/sotto il normale")
        for nome, D in (("anno", A), ("anno + 2026", T)):
            print(f"  {nome}")
            for qn, m in quadranti(D, k):
                d = D[m]
                segu = (d[k + "_dir"] * d[k + "_rest_ret"] / d[k + "_norm_range"]).mean()
                mult = (d[k + "_rest_range"] / d[k + "_range"]).median()
                print(f"     {qn:44s} continuazione {fp(continuazione(d, k))}   seguito {segu:+.2f}   multiplo del resto {mult:.2f}   prima rottura tiene {tiene(d, k)['p'] * 100:4.1f}%")
        qd = quadranti(A, k)
        a, b = continuazione(A[qd[0][1]], k), continuazione(A[qd[1][1]], k)
        print(f"  'movimento facile' contro 'sforzo con risultato': {a['p'] * 100:.1f}% contro {b['p'] * 100:.1f}%  differenza p={fisher_p(a['k'], a['n'], b['k'], b['n']):.3f}")
        fa = A[k + "_facilita"]
        t1, t2 = fa.quantile(1 / 3), fa.quantile(2 / 3)
        print(f"  facilita' (ampiezza relativa / volume relativo) in terzili, tagli {t1:.2f} e {t2:.2f}:")
        for nome, m in (("bassa (molto volume, poca strada)", fa < t1), ("media", (fa >= t1) & (fa < t2)), ("alta (poca fatica, tanta strada)", fa >= t2)):
            print(f"     {nome:36s} continuazione {fp(continuazione(A[m], k))}")
        dl = A[k + "_delta_pct"]
        print(f"  delta della candela: mediana {dl.median():+.2f}%  quartili {dl.quantile(.25):+.2f}% / {dl.quantile(.75):+.2f}%;  delta dello stesso segno della candela nel {(np.sign(dl) == A[k + '_dir'])[dl.notna()].mean() * 100:.1f}% dei casi")
        print(f"     il resto segue il segno del delta: {fp(accordo(np.sign(dl), np.sign(A[k + '_rest_ret'])))}")
        print(f"     solo delta forte (|delta| >= 2%):    {fp(accordo(np.sign(dl.where(dl.abs() >= 2)), np.sign(A[k + '_rest_ret'])))}")
        print(f"     delta contrario alla candela (assorbimento): continuazione della candela {fp(continuazione(A[np.sign(dl) == -A[k + '_dir']], k))}")
    qa = quadranti(A, "A")
    G["quadranti_punti"] = [{"data": str(d), "volume": round(float(r["A_rel_vol"]), 3), "ampiezza": round(float(r["A_rel_range"]), 3),
                             "esito": "continua" if np.sign(r["A_rest_ret"]) == r["A_dir"] else "inverte"}
                            for d, r in A.iterrows() if not (np.isnan(r["A_rel_vol"]) or np.isnan(r["A_rel_range"]) or r["A_dir"] == 0 or r["A_rest_ret"] == 0)]
    G["quadranti"] = []
    for k in ("A", "B"):
        for (qn, m), amp, vol in zip(quadranti(A, k), ("larga", "larga", "stretta", "stretta"), ("basso", "alto", "alto", "basso")):
            r = continuazione(A[m], k)
            G["quadranti"].append({"candela": ETICHETTA[k], "quadrante": qn.split("(")[1].rstrip(")").strip(), "ampiezza": amp, "volume": vol,
                                   "n": r["n"], "pct": round(r["p"] * 100, 1), "basso": round(r["lo"] * 100, 1), "alto": round(r["hi"] * 100, 1)})

    # =====================================================================================
    tit("4. WEIS WAVE: le onde di volume della candela predicono il resto della sessione?")
    print(f"Onde costruite sulle chiusure M1 dentro la candela. Tre varianti: soglia d'inversione {SOGLIA_ONDA:.0%} dell'ampiezza normale (principale),")
    print(f"soglia {SOGLIA_ONDA_ALT:.0%}, e la regola dell'indicatore 'Weis Wave Volume' di LazyBear su TradingView (lunghezza {LB_LEN}).")
    print("lato dello sforzo = verso in cui e' passato piu' volume; lato facile = verso in cui il prezzo ha fatto piu' punti per contratto.")
    for k in ("A", "B"):
        for var, nome_var in (("_w_", f"soglia {SOGLIA_ONDA:.0%}"), ("_w15_", f"soglia {SOGLIA_ONDA_ALT:.0%}"), ("_wlb_", "LazyBear")):
            p = k + var
            sotto(f"candela {ETICHETTA[k]} - variante {nome_var}: onde per candela {A[p + 'n'].median():.0f} (mediana)")
            y = np.sign(A[k + "_rest_ret"])
            print(f"  lato dello sforzo coincide col verso della candela nel {accordo(A[p + 'lato_sforzo'], A[k + '_dir'])['p'] * 100:.1f}% dei casi; lato facile nel {accordo(A[p + 'lato_facile'], A[k + '_dir'])['p'] * 100:.1f}%")
            print(f"  il resto segue il lato facile          : {fp(accordo(A[p + 'lato_facile'], y))}")
            print(f"  il resto segue il lato dello sforzo    : {fp(accordo(A[p + 'lato_sforzo'], y))}")
            print(f"  il resto segue l'onda con piu' volume  : {fp(accordo(A[p + 'onda_max_dir'], y))}")
            print(f"  il resto segue l'ultima onda           : {fp(accordo(A[p + 'ultima_dir'], y))}")
            arm, div = A[A[p + "lato_facile"] == A[k + "_dir"]], A[A[p + "lato_facile"] == -A[k + "_dir"]]
            print(f"  candela e lato facile concordi  -> continuazione della candela: {fp(continuazione(arm, k))}")
            print(f"  candela e lato facile discordi  -> continuazione della candela: {fp(continuazione(div, k))}")
            re_ = A[p + "rapporto_eff"]
            forte = (re_ >= 1.5) | (re_ <= 1 / 1.5)
            print(f"  squilibrio netto di efficienza (>=1,5 volte) -> il resto segue il lato facile: {fp(accordo(A[p + 'lato_facile'].where(forte), y))}")
            if var == "_w_":
                print(f"  controllo 2026: lato facile {fp(accordo(F[p + 'lato_facile'], np.sign(F[k + '_rest_ret'])))}   lato dello sforzo {fp(accordo(F[p + 'lato_sforzo'], np.sign(F[k + '_rest_ret'])))}")
    # il volume per onda come misura di volatilita'
    r0, n = spearman(A["A_w_n"], A["A_rest_range"] / A["A_norm_rest_range"])
    print(f"\n  numero di onde nella candela 15:30-16:00 contro ampiezza relativa del resto: correlazione {r0:+.2f} (n={n})")
    G["weis"] = []
    for nome, col in (("lato facile", "lato_facile"), ("lato dello sforzo", "lato_sforzo"), ("onda con più volume", "onda_max_dir"), ("ultima onda", "ultima_dir")):
        r = accordo(A["A_w_" + col], np.sign(A["A_rest_ret"]))
        G["weis"].append({"lettura": nome, "n": r["n"], "pct": round(r["p"] * 100, 1), "basso": round(r["lo"] * 100, 1), "alto": round(r["hi"] * 100, 1)})

    # =====================================================================================
    tit("5. LE DUE CANDELE INSIEME (prima ora)")
    for nome, D in (("anno", A), ("2026", F), ("anno + 2026", T)):
        print(f"  {nome}")
        st, op = D[D["A_dir"] == D["B_dir"]], D[D["A_dir"] == -D["B_dir"]]
        print(f"     le due candele hanno lo stesso verso (n={len(st)}): il resto dalle 16:30 lo segue  {fp(continuazione(st, 'B'))}")
        print(f"     verso opposto (n={len(op)}): il resto segue la seconda {fp(continuazione(op, 'B'))}")
        acc = pd.Series(np.where(D["B_close"] > D["A_high"], 1.0, np.where(D["B_close"] < D["A_low"], -1.0, np.nan)), index=D.index)
        print(f"     la seconda chiude fuori dalla prima (n={int(acc.notna().sum())}): il resto prosegue in quel verso {fp(accordo(acc, np.sign(D['B_rest_ret'])))}")
        su, giu = D[acc == 1], D[acc == -1]
        if len(su) and len(giu):
            print(f"        sopra il massimo della prima (n={len(su)}): la sessione chiude sopra quel massimo {(su['sess_close'] > su['A_high']).mean() * 100:.1f}%   | sotto il minimo (n={len(giu)}): chiude sotto {(giu['sess_close'] < giu['A_low']).mean() * 100:.1f}%")
        print(f"     verso della prima ora (apertura -> 16:30) = verso del resto: {fp(accordo(np.sign(D['prima_ora_ret']), np.sign(D['B_rest_ret'])))}")

    # =====================================================================================
    tit("6. ESEMPIO PER IL GRAFICO DELLE ONDE")
    es = ESEMPIO_ONDE if ESEMPIO_ONDE in barre else sorted(barre)[-1]
    O, H, L, C, V = barre[es]
    soglia = SOGLIA_ONDA * T.at[es, "A_norm_range"]
    w = onde_soglia(O[:60], C[:60], V[:60], soglia)
    print(f"  giornata {es}: soglia d'inversione {soglia:.1f} punti, {len(w)} onde nella prima ora")
    righe = []
    for j, o in enumerate(w, 1):
        print(f"     onda {j:2d} {'su ' if o['dir'] == 1 else 'giu'}  {o['barre']:2d} min  {o['punti']:6.1f} pt  {o['volume']:7.0f} contratti  {o['punti'] / o['volume'] * 1000:5.2f} pt ogni 1000 contratti")
        cum = 0.0
        for i in range(o["i0"], o["i1"] + 1):
            cum += V[i]
            hh, mi = divmod(15 * 60 + 30 + i, 60)
            righe.append({"ora": f"{hh}:{mi:02d}", "minuto": i, "chiusura": float(C[i]), "volume": float(V[i]), "onda": j, "verso": "su" if o["dir"] == 1 else "giù", "volume_onda": cum})
    G["esempio_onde"] = {"data": str(es), "apertura": float(O[0]), "soglia": round(float(soglia), 1), "barre": righe,
                         "onde": [{"onda": j, "verso": "su" if o["dir"] == 1 else "giù", "minuti": o["barre"], "punti": round(o["punti"], 1), "volume": o["volume"]} for j, o in enumerate(w, 1)]}
    return G


ESEMPIO_ONDE = date(2026, 10, 7)    # giornata disegnata nel documento come esempio di onde Weis

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Carico i dati e misuro le giornate...", file=sys.stderr)
    df_anno = carica_anno()
    T_anno, barre = costruisci(df_anno, delta_anno(), "anno")
    df_fwd = carica_forward()
    if df_fwd is not None:
        T_fwd, barre_fwd = costruisci(df_fwd, delta_forward(), "forward")
        T = pd.concat([T_anno, T_fwd])
        barre.update(barre_fwd)
    else:
        T = T_anno
    for k in CANDELE:
        T[k + "_segui_R"] = segui_rottura(T, barre, k)
    T.to_csv(DATA / "prima_m30_giorni.csv")
    grafici = report(T, barre)
    with open(DATA / "prima_m30_grafici.json", "w", encoding="utf-8") as fh:
        json.dump(grafici, fh, ensure_ascii=False, indent=1)
    print(f"\nSalvati: data/prima_m30_giorni.csv ({len(T)} giornate) e data/prima_m30_grafici.json")
