"""
Script 59 — Simulazione dei trigger "volume profile" con RR multipli

Per ogni trigger:
- entry  = close della candela trigger + slippage
- stop   = stop_ref -/+ buffer in tick (dipende dal timeframe: piu' basso il TF, piu' largo)
- R      = |entry - stop|
- target = entry +/- RR * R, per ogni RR in RR_DA_TESTARE
- uscita forzata alle 22:00 se ne' stop ne' target vengono colpiti

Modalita' stop:
- "intrabar": stop colpito se il prezzo lo tocca (camminata sulle M1). Tutti i trigger.
- "chiusura": solo per i trigger M5 del test A. Lo stop scatta se una candela M5
  CHIUDE oltre il livello di stop; il target resta intrabar.

Output: data/trade_vp.parquet, data/riepilogo_vp.csv (una riga per cella di
stratificazione) e il report a video (reindirizzalo su file: > data/output_vp.txt)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_TRIGGER  = CARTELLA_DATI / "trigger_vp.parquet"
FILE_OUTPUT   = CARTELLA_DATI / "trade_vp.parquet"
FILE_RIEPILOGO = CARTELLA_DATI / "riepilogo_vp.csv"

RR_DA_TESTARE = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

# Buffer dello stop oltre la wick, in tick (1 tick = 0.25 pt)
BUFFER_TICK = {5: 2, 3: 4, 2: 6, 1: 8}

SLIP_ENTRY_TICKS  = 1
SLIP_STOP_TICKS   = 2
SLIP_TARGET_TICKS = 1
COMM_USD_RT       = 5.00
TICK_SIZE         = 0.25
USD_PER_POINT     = 20.0

ORA_SESS_FINE = "22:00"


# === FUNZIONI ===

def carica():
    trig = pd.read_parquet(FILE_TRIGGER)
    trig["trigger_time"] = pd.to_datetime(trig["trigger_time"], utc=True).dt.tz_convert("Europe/Rome")
    m1 = pd.read_parquet(CARTELLA_DATI / "barre_M1.parquet")[["high", "low", "close"]]
    m5 = pd.read_parquet(CARTELLA_DATI / "barre_M5.parquet")[["high", "low", "close"]]
    return trig, m1, m5


def barre_successive(bars, ts_trigger, tf_trigger, giorno):
    """Barre dopo la chiusura della candela trigger, fino alle 22:00 dello stesso giorno."""
    inizio = ts_trigger + pd.Timedelta(minutes=tf_trigger)
    fine = pd.Timestamp.combine(giorno, pd.Timestamp(ORA_SESS_FINE).time()).tz_localize("Europe/Rome")
    return bars.loc[inizio:fine]


def simula(r, bars, rr, modo_stop):
    tf = int(r["tf"])
    direz = r["direzione"]
    buffer = BUFFER_TICK[tf] * TICK_SIZE
    slip_e = SLIP_ENTRY_TICKS * TICK_SIZE
    slip_s = SLIP_STOP_TICKS * TICK_SIZE
    slip_t = SLIP_TARGET_TICKS * TICK_SIZE

    if direz == "long":
        entry = r["close"] + slip_e
        stop_lv = r["stop_ref"] - buffer
        R = entry - stop_lv
        target = entry + rr * R
    else:
        entry = r["close"] - slip_e
        stop_lv = r["stop_ref"] + buffer
        R = stop_lv - entry
        target = entry - rr * R
    if R <= 0:
        return None

    if len(bars) == 0:
        return None

    hi = bars["high"].to_numpy(); lo = bars["low"].to_numpy(); cl = bars["close"].to_numpy()

    if direz == "long":
        hit_t = np.flatnonzero(hi >= target)
        hit_s = np.flatnonzero(cl < stop_lv) if modo_stop == "chiusura" else np.flatnonzero(lo <= stop_lv)
    else:
        hit_t = np.flatnonzero(lo <= target)
        hit_s = np.flatnonzero(cl > stop_lv) if modo_stop == "chiusura" else np.flatnonzero(hi >= stop_lv)

    i_t = hit_t[0] if len(hit_t) else None
    i_s = hit_s[0] if len(hit_s) else None

    if i_s is not None and (i_t is None or i_s <= i_t):   # stessa barra -> stop (caso peggiore)
        esito, i_exit = "stop", i_s
        base = cl[i_s] if modo_stop == "chiusura" else stop_lv
        exit_price = base - slip_s if direz == "long" else base + slip_s
    elif i_t is not None:
        esito, i_exit = "target", i_t
        exit_price = target - slip_t if direz == "long" else target + slip_t
    else:
        esito, i_exit = "no_result", len(bars) - 1
        exit_price = cl[-1]

    pnl_pt = (exit_price - entry) if direz == "long" else (entry - exit_price)
    return {
        "test": r["test"], "tf": tf, "tipo": r["tipo"], "zona": r["zona"], "variante": r["variante"],
        "direzione": direz, "regime": r["regime"], "trigger_time": r["trigger_time"], "data": r["data"],
        "rr": rr, "modo_stop": modo_stop,
        "entry": entry, "stop": stop_lv, "target": target, "R_punti": R,
        "esito": esito, "exit_price": exit_price, "bars_in_trade": int(i_exit) + 1,
        "pnl_punti": pnl_pt, "pnl_R": pnl_pt / R,
        "pnl_usd_netto": pnl_pt * USD_PER_POINT - COMM_USD_RT,
        "mese": pd.Timestamp(r["data"]).strftime("%Y-%m"),
    }


def statistiche(df):
    n = len(df)
    if n == 0:
        return None
    wins = int((df["esito"] == "target").sum())
    gains = df.loc[df["pnl_R"] > 0, "pnl_R"].sum()
    loss = df.loc[df["pnl_R"] < 0, "pnl_R"].sum()
    eq = df.sort_values("trigger_time")["pnl_R"].cumsum()
    return {
        "n": n, "win_rate": wins / n * 100, "expectancy_R": df["pnl_R"].mean(),
        "pnl_R": df["pnl_R"].sum(), "pnl_usd": df["pnl_usd_netto"].sum(),
        "profit_factor": gains / abs(loss) if loss != 0 else np.inf,
        "max_dd_R": (eq - eq.cummax()).min(),
    }


def stampa(df, etichetta):
    s = statistiche(df)
    if s is None:
        return
    print(f"\n--- {etichetta} ({s['n']} trade) ---")
    print(f"  Win rate: {s['win_rate']:.1f}%   Expectancy: {s['expectancy_R']:+.3f} R   "
          f"PF: {s['profit_factor']:.2f}   PnL: {s['pnl_R']:+.1f} R ({s['pnl_usd']:+.0f} USD)   "
          f"MaxDD: {s['max_dd_R']:.1f} R")


def tabella(df, chiavi, titolo):
    """Tabella compatta: una riga per combinazione di chiavi."""
    righe = []
    for k, g in df.groupby(chiavi, dropna=False):
        s = statistiche(g)
        if s is None:
            continue
        k = k if isinstance(k, tuple) else (k,)
        righe.append(dict(zip(chiavi, k), **s))
    t = pd.DataFrame(righe)
    if t.empty:
        return
    print(f"\n=== {titolo} ===")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(t.round(3).to_string(index=False))


def main():
    trig, m1, m5 = carica()
    print(f"Trigger: {len(trig)}  |  RR testati: {RR_DA_TESTARE}")

    risultati = []
    for _, r in trig.iterrows():
        modi = ["intrabar"]
        if r["test"] == "A_vwap" and int(r["tf"]) == 5:
            modi.append("chiusura")
        for modo in modi:
            bars = barre_successive(m5 if modo == "chiusura" else m1, r["trigger_time"], int(r["tf"]), r["data"])
            for rr in RR_DA_TESTARE:
                res = simula(r, bars, rr, modo)
                if res is not None:
                    risultati.append(res)

    df = pd.DataFrame(risultati)
    df.to_parquet(FILE_OUTPUT)
    print(f"Trade simulati (trigger x RR x modo stop): {len(df)}")
    print(f"Salvato in: {FILE_OUTPUT}")

    # Riepilogo completo per cella (per il grafico 3D e per esplorare a mano)
    chiavi = ["test", "tf", "modo_stop", "zona", "variante", "tipo", "direzione", "rr"]
    righe = []
    for k, g in df.groupby(chiavi, dropna=False):
        s = statistiche(g)
        if s:
            righe.append(dict(zip(chiavi, k), **s))
    pd.DataFrame(righe).to_csv(FILE_RIEPILOGO, index=False)
    print(f"Riepilogo per cella: {FILE_RIEPILOGO}")

    # ---------- REPORT ----------
    print("\n" + "#" * 70)
    print("TEST A — TOCCO VWAP ANCORATO ALLA SESSIONE PRECEDENTE")
    print("#" * 70)
    a = df[df["test"] == "A_vwap"]
    tabella(a, ["tf", "modo_stop", "rr"], "A: timeframe x modo stop x RR")
    tabella(a, ["tf", "direzione", "rr"], "A: timeframe x direzione x RR")

    print("\n" + "#" * 70)
    print("TEST B — PATTERN POC SULLE ZONE DELLA VALUE AREA DI IERI")
    print("#" * 70)
    b = df[df["test"] == "B_zone_poc"]
    tabella(b, ["zona", "rr"], "B: zona (bordo = retest del lato di apertura) x RR")
    tabella(b, ["tf", "zona", "rr"], "B: timeframe x zona x RR")
    tabella(b, ["zona", "direzione", "rr"], "B: zona x direzione x RR")

    print("\n" + "#" * 70)
    print("TEST C — ASSORBIMENTO SUGLI ESTREMI CON VALUE AREA COINCIDENTE")
    print("#" * 70)
    c = df[df["test"] == "C_coincidenza"]
    tabella(c, ["variante", "rr"], "C: coincidenza misurata a 30 vs 60 min x RR")
    tabella(c, ["variante", "tipo", "tf", "rr"], "C: variante x tipo trigger x timeframe x RR")

    print("\n" + "#" * 70)
    print("ANDAMENTO MENSILE (RR = 2, stop intrabar)")
    print("#" * 70)
    m = df[(df["rr"] == 2.0) & (df["modo_stop"] == "intrabar")]
    tabella(m, ["test", "mese"], "mensile per test")


if __name__ == "__main__":
    main()
