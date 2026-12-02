"""
Script 19 - Analisi STOP: stop prematuri, MAE dei vincenti, sweep dello stop
============================================================================
Risponde alla domanda: "lo stop e' troppo stretto? il mercato gira e va a target
dopo avermi stoppato?"

Riusa gli eventi di ri-assorbimento (Studio 1, footprint) gia' salvati in
studio1_anno.csv e ricalcola tutto dalle barre M1.

Definizioni (long; short simmetrico):
  entry   = close(candela evento) + 1 tick
  R0      = entry - low(candela evento)           # rischio "alla wick"
  target  = entry + 2*R0 - 1 tick                 # PREZZO fisso del target
  stop(k) = entry - k*R0                           # stop a k volte la wick
Poi cammina sulle barre M1 fino a fine sessione.
"""
from pathlib import Path
import numpy as np
import pandas as pd

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_EVENTI = CARTELLA_DATI / "studio1_anno.csv"     # eventi footprint (800)
FILE_M1 = CARTELLA_DATI / "m1_con_vwap.parquet"
TICK = 0.25
USD = 20.0
ORA_FINE = "22:00"
TARGET_R = 2.0
K_STOP = [1.0, 1.5, 2.0, 2.5, 3.0]   # multipli della wick per lo sweep


def carica():
    ev = pd.read_csv(FILE_EVENTI)
    ev["bar"] = pd.to_datetime(ev["bar"], utc=True).dt.tz_convert("Europe/Rome")
    ev["giorno"] = pd.to_datetime(ev["giorno"]).dt.date
    m1 = pd.read_parquet(FILE_M1).reset_index().rename(columns={"ts_event": "bar"})
    m1["giorno"] = pd.to_datetime(m1["data"]).dt.date
    return ev, m1


def simula(candele, event_bar, bias, k):
    """Ritorna dict con esito, pnl in punti, MAE/MFE in R, e premature (bool)."""
    idx = candele.index
    if event_bar not in idx:
        return None
    pos = idx.get_loc(event_bar)
    c = candele.iloc[pos]
    if bias == "long":
        entry = c["close"] + TICK
        R0 = entry - c["low"]
        if R0 <= 0:
            return None
        target = entry + TARGET_R * R0 - TICK
        stop = entry - k * R0
    else:
        entry = c["close"] - TICK
        R0 = c["high"] - entry
        if R0 <= 0:
            return None
        target = entry - TARGET_R * R0 + TICK
        stop = entry + k * R0

    fwd = candele.iloc[pos + 1:]
    esito, exit_price = "no_result", None
    hit_bar = None
    mae = 0.0  # escursione avversa massima (in punti) prima dell'uscita
    mfe = 0.0
    for i, (_, b) in enumerate(fwd.iterrows()):
        if bias == "long":
            mae = max(mae, entry - b["low"])
            mfe = max(mfe, b["high"] - entry)
            hs = b["low"] <= stop
            ht = b["high"] >= target
        else:
            mae = max(mae, b["high"] - entry)
            mfe = max(mfe, entry - b["low"])
            hs = b["high"] >= stop
            ht = b["low"] <= target
        if hs:
            esito, exit_price, hit_bar = "stop", stop, i
            break
        if ht:
            esito, exit_price, hit_bar = "target", target, i
            break
    if esito == "no_result":
        if len(fwd) == 0:
            return None
        exit_price = fwd.iloc[-1]["close"]

    # stop prematuro: se sono uscito a stop, il target sarebbe arrivato dopo?
    premature = False
    if esito == "stop":
        resto = fwd.iloc[hit_bar + 1:]
        for _, b in resto.iterrows():
            if bias == "long" and b["high"] >= target:
                premature = True; break
            if bias == "short" and b["low"] <= target:
                premature = True; break

    pnl = (exit_price - entry) if bias == "long" else (entry - exit_price)
    return {"esito": esito, "pnl_punti": pnl, "R0": R0,
            "mae_R": mae / R0, "mfe_R": mfe / R0, "premature": premature}


def analizza(ev, m1, etichetta, filtro=None):
    if filtro is not None:
        ev = ev[filtro]
    # candele per giorno
    print("\n" + "#" * 66)
    print(f"#  {etichetta}   (eventi: {len(ev)})")
    print("#" * 66)

    # --- (1)+(2): con stop attuale (k=1 sulla wick) analisi prematuri e MAE ---
    base = []
    for _, e in ev.iterrows():
        cand = m1[m1["giorno"] == e["giorno"]].set_index("bar")[["open", "high", "low", "close"]].sort_index()
        r = simula(cand, e["bar"], e["bias"], k=1.0)
        if r:
            base.append(r)
    base = pd.DataFrame(base)
    if base.empty:
        print("  Nessun trade valido."); return

    stops = base[base["esito"] == "stop"]
    prem = int(stops["premature"].sum())
    print(f"\n(1) STOP PREMATURI (stop k=1 = alla wick)")
    print(f"    Trade andati a stop      : {len(stops)}")
    print(f"    ...che poi toccavano target: {prem}  -> {100*prem/len(stops):.1f}% degli stop")

    wins = base[base["esito"] == "target"]
    print(f"\n(2) MAE dei VINCENTI (quanto vanno contro prima di andare a target)")
    if len(wins):
        for q in [50, 75, 90, 100]:
            print(f"    MAE {q}o percentile      : {np.percentile(wins['mae_R'], q):.2f} R")
        print(f"    -> se lo stop e' a 1R, i vincenti con MAE>1R sarebbero stati stoppati.")
        print(f"       Vincenti con MAE>1.0R    : {(wins['mae_R']>1.0).sum()}/{len(wins)}")

    # --- (3): sweep dello stop ---
    print(f"\n(3) SWEEP STOP (target fisso 2R, expectancy in PUNTI e USD/contratto)")
    print(f"    {'k*wick':>7} | {'winrate':>7} | {'exp punti':>9} | {'exp USD':>8} | {'PF':>5}")
    for k in K_STOP:
        res = []
        for _, e in ev.iterrows():
            cand = m1[m1["giorno"] == e["giorno"]].set_index("bar")[["open", "high", "low", "close"]].sort_index()
            r = simula(cand, e["bar"], e["bias"], k=k)
            if r:
                res.append(r)
        res = pd.DataFrame(res)
        n = len(res)
        wr = 100 * (res["esito"] == "target").mean()
        exp_pt = res["pnl_punti"].mean()
        gains = res.loc[res["pnl_punti"] > 0, "pnl_punti"].sum()
        loss = abs(res.loc[res["pnl_punti"] < 0, "pnl_punti"].sum())
        pf = gains / loss if loss else float("inf")
        print(f"    {k:>7.1f} | {wr:>6.1f}% | {exp_pt:>+8.2f} | {exp_pt*USD:>+7.0f} | {pf:>5.2f}")


if __name__ == "__main__":
    ev, m1 = carica()
    analizza(ev, m1, "TUTTI i ri-assorbimenti (footprint)")
    analizza(ev, m1, "Solo ri-assorbimenti con bolla >= 500", filtro=(ev["vol"] >= 500))
