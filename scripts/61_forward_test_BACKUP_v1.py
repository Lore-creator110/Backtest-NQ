"""
Script 61 — Forward test giornaliero delle tre configurazioni scelte

Ogni sera (o quando lo lanci) processa tutte le sessioni NY non ancora nel registro:
1. scarica da Databento i trade della giornata (una sola volta: cache in data/forward/)
2. ricostruisce il footprint M1 e il profilo della sessione (POC / VAH / VAL)
3. costruisce barre M1/M2/M3 con POC di candela e VWAP ancorato a ieri 15:30
   (solo barre delle due sessioni NY, overnight escluso — come nel backtest)
4. cerca i trigger delle tre configurazioni e simula il trade
5. aggiunge i risultati a data/forward_log.csv e scrive data/forward_report.txt

Configurazioni monitorate (stesse regole e frizioni del backtest, script 56-59):
  CFG1  VWAP di ieri, M3, pattern POC a 3 candele, RR 3, entry dalle 17:00
  CFG2  Retest del bordo della VA di ieri, solo long, M2, RR 2
  CFG3  Retest del bordo della VA di ieri, solo long, M1+M2+M3, RR 2

Uso:   python scripts/61_forward_test.py            (tutte le sessioni mancanti fino a oggi)
       python scripts/61_forward_test.py 2026-10-06 (una data precisa)

Richiede data/../databento_key.txt con la API key (una riga).
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date, timedelta

# === CONFIGURAZIONE ===

BASE          = Path(__file__).parent.parent
CARTELLA_DATI = BASE / "data"
CARTELLA_FWD  = CARTELLA_DATI / "forward"
FILE_KEY      = BASE / "databento_key.txt"
FILE_LOG      = CARTELLA_DATI / "forward_log.csv"
FILE_REPORT   = CARTELLA_DATI / "forward_report.txt"

PRIMA_SESSIONE_FORWARD = date(2026, 9, 1)   # da dove parte il registro se vuoto (ogni sessione costa ~0,3 $ di dati)

SESS_INI, SESS_FIN = "15:30", "22:00"
TICK_SIZE = 0.25
PCT_VA = 0.70
TOL_ZONA = 5.0
ORA_MIN_CFG1 = 17

BUFFER_TICK = {5: 2, 3: 4, 2: 6, 1: 8}
SLIP_ENTRY_TICKS, SLIP_STOP_TICKS, SLIP_TARGET_TICKS = 1, 2, 1
COMM_USD_RT, USD_PER_POINT = 5.0, 20.0

CONFIG = {
    "CFG1_vwap_M3_rr3_h17": dict(rr=3.0),
    "CFG2_bordo_long_M2_rr2": dict(rr=2.0),
    "CFG3_bordo_long_allTF_rr2": dict(rr=2.0),
}

T_INI = pd.Timestamp(SESS_INI).time()
T_FIN = pd.Timestamp(SESS_FIN).time()


# === DATI ===

def ts_rome(d, t):
    return pd.Timestamp.combine(d, t).tz_localize("Europe/Rome")


def scarica_footprint_giorno(giorno):
    """Footprint M1 della sessione NY di `giorno`. Cache su disco, download solo la prima volta."""
    CARTELLA_FWD.mkdir(parents=True, exist_ok=True)
    f = CARTELLA_FWD / f"fp_{giorno}.parquet"
    if f.exists():
        return pd.read_parquet(f)

    import databento as db
    key = FILE_KEY.read_text().strip()
    client = db.Historical(key)
    start = ts_rome(giorno, T_INI).tz_convert("UTC")
    end = ts_rome(giorno, T_FIN).tz_convert("UTC")
    try:
        dati = client.timeseries.get_range(
            dataset="GLBX.MDP3", symbols=["NQ.c.0"], schema="trades",
            stype_in="continuous", start=start, end=end,
        )
    except Exception as e:
        print(f"  {giorno}: download fallito ({type(e).__name__}: {str(e)[:120]})")
        return None
    df = dati.to_df()
    if len(df) == 0:
        print(f"  {giorno}: nessun trade (festivo o dati non ancora disponibili)")
        return None
    df = df[["price", "size", "side"]]
    df = df[df["side"].isin(["A", "B"])].copy()
    df.index = df.index.tz_convert("Europe/Rome")
    df["bar_m1"] = df.index.floor("1min")
    df["price_level"] = (df["price"] / TICK_SIZE).round() * TICK_SIZE
    df["volume_buy"] = np.where(df["side"] == "B", df["size"], 0).astype("int64")
    df["volume_sell"] = np.where(df["side"] == "A", df["size"], 0).astype("int64")
    fp = df.groupby(["bar_m1", "price_level"]).agg(
        volume_buy=("volume_buy", "sum"), volume_sell=("volume_sell", "sum")).reset_index()
    fp["volume"] = fp["volume_buy"] + fp["volume_sell"]
    fp.to_parquet(f)
    print(f"  {giorno}: scaricati {len(df):,} trade, {len(fp):,} celle footprint")
    return fp


def value_area(prof):
    prof = prof.sort_index()
    lv, vol = prof.index.to_numpy(float), prof.to_numpy(float)
    i = int(np.argmax(vol)); lo = hi = i; acc = vol[i]; target = vol.sum() * PCT_VA
    while acc < target:
        v_lo = vol[lo - 1] if lo > 0 else -1.0
        v_hi = vol[hi + 1] if hi < len(vol) - 1 else -1.0
        if v_lo < 0 and v_hi < 0:
            break
        if v_hi >= v_lo:
            hi += 1; acc += vol[hi]
        else:
            lo -= 1; acc += vol[lo]
    return lv[i], lv[hi], lv[lo]


def barre_da_footprint(fp, tf):
    """POC (livello con piu' volume) per barra del timeframe tf, dal footprint M1."""
    g = fp.assign(bar=fp["bar_m1"].dt.floor(f"{tf}min"))
    prof = g.groupby(["bar", "price_level"])["volume"].sum().reset_index()
    poc = prof.loc[prof.groupby("bar")["volume"].idxmax()].set_index("bar")["price_level"].rename("poc")
    return poc


def barre_ohlc(m1, tf):
    return m1.resample(f"{tf}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"])


# === LOGICA DEI SETUP (identica agli script 57-59) ===

def pattern_poc(df, tf):
    ts = df.index.to_series()
    contigue = (ts - ts.shift(2)) == pd.Timedelta(minutes=2 * tf)
    p1, p2 = df["poc"].shift(1), df["poc"].shift(2)
    df = df.copy()
    df["pat_long"] = contigue & (df["poc"] > p1) & (df["poc"] > p2)
    df["pat_short"] = contigue & (df["poc"] < p1) & (df["poc"] < p2)
    df["pat_low"] = pd.concat([df["low"], df["low"].shift(1), df["low"].shift(2)], axis=1).min(axis=1)
    df["pat_high"] = pd.concat([df["high"], df["high"].shift(1), df["high"].shift(2)], axis=1).max(axis=1)
    return df


def zona(estremo, vah, val, regime):
    bordo, opposto = (vah, val) if regime == "sopra" else (val, vah)
    if abs(estremo - bordo) <= TOL_ZONA:
        return "bordo"
    if abs(estremo - opposto) <= TOL_ZONA:
        return "opposto"
    if val + TOL_ZONA < estremo < vah - TOL_ZONA:
        return "dentro"
    return None


def dedup(trig, tf):
    """Scarta i pattern sovrapposti: nuovo trigger solo se almeno 3 candele dopo il precedente."""
    out, ultimo = [], None
    for t in trig:
        if ultimo is not None and (t["trigger_time"] - ultimo) < pd.Timedelta(minutes=3 * tf):
            continue
        ultimo = t["trigger_time"]; out.append(t)
    return out


def trigger_cfg1(b3, regime):
    direz = {"sopra": "long", "sotto": "short"}.get(regime)
    if direz is None or b3["vwap"].isna().all():
        return []
    df = pattern_poc(b3, 3)
    touch = (df["low"] <= df["vwap"]) & (df["high"] >= df["vwap"])
    touch3 = touch | touch.shift(1).fillna(False) | touch.shift(2).fillna(False)
    ok = touch3 & (df["pat_long"] if direz == "long" else df["pat_short"])
    out = []
    for ts, r in df[ok].iterrows():
        stop_ref = r["pat_low"] if direz == "long" else r["pat_high"]
        out.append(dict(trigger_time=ts, tf=3, direzione=direz, close=r["close"], stop_ref=stop_ref))
    out = dedup(out, 3)
    return [t for t in out if t["trigger_time"].hour >= ORA_MIN_CFG1]


def trigger_bordo_long(b, tf, regime, vah, val):
    if regime != "sopra":
        return []
    df = pattern_poc(b, tf)
    out = []
    for ts, r in df[df["pat_long"]].iterrows():
        if zona(r["pat_low"], vah, val, regime) == "bordo":
            out.append(dict(trigger_time=ts, tf=tf, direzione="long", close=r["close"], stop_ref=r["pat_low"]))
    return dedup(out, tf)


def simula(t, m1, rr, giorno):
    tf, direz = t["tf"], t["direzione"]
    buf = BUFFER_TICK[tf] * TICK_SIZE
    se, ss, st = SLIP_ENTRY_TICKS * TICK_SIZE, SLIP_STOP_TICKS * TICK_SIZE, SLIP_TARGET_TICKS * TICK_SIZE
    if direz == "long":
        entry = t["close"] + se; stop = t["stop_ref"] - buf; R = entry - stop; target = entry + rr * R
    else:
        entry = t["close"] - se; stop = t["stop_ref"] + buf; R = stop - entry; target = entry - rr * R
    if R <= 0:
        return None
    bars = m1.loc[t["trigger_time"] + pd.Timedelta(minutes=tf): ts_rome(giorno, T_FIN)]
    if len(bars) == 0:
        return None
    hi, lo, cl = bars["high"].to_numpy(), bars["low"].to_numpy(), bars["close"].to_numpy()
    if direz == "long":
        i_t = np.flatnonzero(hi >= target); i_s = np.flatnonzero(lo <= stop)
    else:
        i_t = np.flatnonzero(lo <= target); i_s = np.flatnonzero(hi >= stop)
    i_t = i_t[0] if len(i_t) else None; i_s = i_s[0] if len(i_s) else None
    if i_s is not None and (i_t is None or i_s <= i_t):
        esito, i_x = "stop", i_s; exit_p = stop - ss if direz == "long" else stop + ss
    elif i_t is not None:
        esito, i_x = "target", i_t; exit_p = target - st if direz == "long" else target + st
    else:
        esito, i_x = "no_result", len(bars) - 1; exit_p = cl[-1]
    pnl = (exit_p - entry) if direz == "long" else (entry - exit_p)
    return dict(entry=round(entry, 2), stop=round(stop, 2), target=round(target, 2), R_punti=round(R, 2),
                esito=esito, exit_time=bars.index[i_x], exit_price=round(exit_p, 2),
                pnl_punti=round(pnl, 2), pnl_R=round(pnl / R, 3),
                pnl_usd=round(pnl * USD_PER_POINT - COMM_USD_RT, 2))


# === UNA GIORNATA ===

def scarica_m1(giorno):
    """Barre ohlcv-1m della sessione NY (serve per open/close esatti). Cache su disco."""
    f = CARTELLA_FWD / f"m1_{giorno}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    import databento as db
    client = db.Historical(FILE_KEY.read_text().strip())
    start = ts_rome(giorno, T_INI).tz_convert("UTC")
    end = (ts_rome(giorno, T_FIN) + pd.Timedelta(minutes=1)).tz_convert("UTC")   # include la barra delle 22:00
    try:
        df = client.timeseries.get_range(dataset="GLBX.MDP3", symbols=["NQ.c.0"], schema="ohlcv-1m",
                                         stype_in="continuous", start=start, end=end).to_df()
    except Exception as e:
        print(f"  {giorno}: download M1 fallito ({type(e).__name__})"); return None
    if len(df) == 0:
        return None
    df = df[["open", "high", "low", "close", "volume"]]
    df.index = df.index.tz_convert("Europe/Rome"); df.index.name = "ts"
    df.to_parquet(f)
    return df


def processa(giorno, ieri):
    fp_i, fp_o = scarica_footprint_giorno(ieri), scarica_footprint_giorno(giorno)
    m1_i, m1_o = scarica_m1(ieri), scarica_m1(giorno)
    if fp_i is None or fp_o is None or m1_i is None or m1_o is None:
        return None, None

    poc, vah, val = value_area(fp_i.groupby("price_level")["volume"].sum())
    open_sess = m1_o["open"].iloc[0]
    regime = "sopra" if open_sess > vah else "sotto" if open_sess < val else "dentro"

    # VWAP: ieri 15:30-22:00 + oggi 15:30-22:00, overnight escluso
    m1 = pd.concat([m1_i, m1_o])
    tp = (m1["high"] + m1["low"] + m1["close"]) / 3
    vwap = (tp * m1["volume"]).cumsum() / m1["volume"].cumsum().replace(0, np.nan)
    m1_o = m1_o.copy(); m1_o["vwap"] = vwap.loc[m1_o.index]

    barre = {}
    for tf in (1, 2, 3):
        b = barre_ohlc(m1_o, tf).join(barre_da_footprint(fp_o, tf), how="left")
        b["vwap"] = m1_o["vwap"].resample(f"{tf}min", label="left", closed="left").last()
        barre[tf] = b[b["poc"].notna()]

    info = dict(data=giorno, prev_data=ieri, regime=regime, open_sess=open_sess,
                prev_poc=poc, prev_vah=vah, prev_val=val)
    righe = []
    for nome, t in [("CFG1_vwap_M3_rr3_h17", x) for x in trigger_cfg1(barre[3], regime)] + \
                   [("CFG2_bordo_long_M2_rr2", x) for x in trigger_bordo_long(barre[2], 2, regime, vah, val)] + \
                   [("CFG3_bordo_long_allTF_rr2", x) for tf in (1, 2, 3)
                    for x in trigger_bordo_long(barre[tf], tf, regime, vah, val)]:
        res = simula(t, m1_o, CONFIG[nome]["rr"], giorno)
        if res is None:
            continue
        righe.append(dict(config=nome, **info, trigger_time=t["trigger_time"], tf=t["tf"],
                          direzione=t["direzione"], **res))
    return info, righe


# === MAIN ===

def sessioni_da_fare(fino_a):
    if FILE_LOG.exists():
        log = pd.read_csv(FILE_LOG)
        fatte = set(pd.to_datetime(log["data"]).dt.date)
        ultima = max(fatte) if fatte else PRIMA_SESSIONE_FORWARD - timedelta(days=1)
    else:
        fatte, ultima = set(), PRIMA_SESSIONE_FORWARD - timedelta(days=1)
    d = ultima + timedelta(days=1)
    out = []
    while d <= fino_a:
        if d.weekday() < 5 and d not in fatte:
            out.append(d)
        d += timedelta(days=1)
    return out


def sessione_precedente(d):
    p = d - timedelta(days=1)
    while p.weekday() >= 5:
        p -= timedelta(days=1)
    return p


def main():
    if len(sys.argv) > 1:
        giorni = [date.fromisoformat(sys.argv[1])]
    else:
        giorni = sessioni_da_fare(date.today())
    if not giorni:
        print("Nessuna sessione nuova da processare."); return
    print(f"Sessioni da processare: {[str(g) for g in giorni]}")

    nuove, infos = [], []
    for g in giorni:
        info, righe = processa(g, sessione_precedente(g))
        if info is None:
            continue
        infos.append(info)
        if righe:
            nuove += righe
        else:  # riga vuota per segnare che la giornata e' stata fatta
            nuove.append(dict(config="(nessun trigger)", **info))
        print(f"  {g}: regime {info['regime']}, {len(righe)} trigger")

    if not nuove:
        print("Nessun dato nuovo (sessioni non ancora disponibili su Databento?)."); return
    df = pd.DataFrame(nuove)
    if FILE_LOG.exists():
        df = pd.concat([pd.read_csv(FILE_LOG), df], ignore_index=True)
    df.to_csv(FILE_LOG, index=False)

    # Report
    df["data"] = pd.to_datetime(df["data"]).dt.date
    righe_rep = [f"FORWARD TEST — aggiornato al {max(df['data'])}  ({df['data'].nunique()} sessioni)", ""]
    for info in infos:
        g = df[(df["data"] == info["data"]) & (df["config"] != "(nessun trigger)")]
        righe_rep.append(f"{info['data']}  apertura {info['regime'].upper()} la VA di ieri "
                         f"(VAH {info['prev_vah']:.2f} / VAL {info['prev_val']:.2f}, open {info['open_sess']:.2f})")
        if g.empty:
            righe_rep.append("  nessun trigger")
        for _, r in g.iterrows():
            righe_rep.append(f"  {r['config']:<28} {str(r['trigger_time'])[11:16]} {r['direzione']:<5} "
                             f"entry {r['entry']:.2f} stop {r['stop']:.2f} -> {r['esito']:<9} {r['pnl_R']:+.2f} R")
        righe_rep.append("")
    righe_rep.append("TOTALI DAL " + str(min(df["data"])))
    for cfg in CONFIG:
        g = df[df["config"] == cfg]
        if g.empty:
            righe_rep.append(f"  {cfg:<28} 0 trade"); continue
        wr = (g["esito"] == "target").mean() * 100
        righe_rep.append(f"  {cfg:<28} {len(g):>3} trade  win rate {wr:5.1f}%  "
                         f"expectancy {g['pnl_R'].mean():+.3f} R  totale {g['pnl_R'].sum():+.1f} R ({g['pnl_usd'].sum():+.0f} USD)")
    FILE_REPORT.write_text("\n".join(righe_rep), encoding="utf-8")
    print("\n" + "\n".join(righe_rep))


if __name__ == "__main__":
    main()
