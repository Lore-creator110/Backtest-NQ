"""
Script 15 - Studi sugli ASSORBIMENTI dei big trades (sessione NY)
================================================================

Implementa i DUE studi richiesti, su base order-flow corretta:

  STUDIO 1 - "assorbimento su assorbimento" (entry precisa):
     il prezzo torna su un LIVELLO dove c'era gia' stato un assorbimento e
     li' viene RI-ASSORBITO (nuovo big trade >= 50 sulla stessa wick/livello).
     Si misura la probabilita' di proseguimento del trend nel verso della bias.

  STUDIO 2 - colore della candela successiva:
     dopo un assorbimento, con che probabilita' la candela SUCCESSIVA e' del
     colore OPPOSTO al lato dei big trade assorbiti (cioe' a favore della bias).

Basi (coerenti con la tua pipeline esistente):
  - BIAS: presa da data/bias_giornaliera.csv (prima M5 dopo le 16:00 IT col
          corpo oltre l'IVB). Merge per data.
  - SIDE: convenzione CORRETTA verificata sui dati -> B = BUY aggressivo,
          A = SELL aggressivo.  (NB: lo script 13 la aveva invertita.)
  - ASSORBIMENTO: big trade singolo con size >= 50, sulla wick coerente con la
          bias e con il lato aggressore assorbito:
            bias LONG  -> SELL (side 'A') sulla WICK INFERIORE
            bias SHORT -> BUY  (side 'B') sulla WICK SUPERIORE

Input trades: CSV (time&sales Databento) oppure .dbn.zst (via databento).
================================================================
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# === CONFIGURAZIONE ===
CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_BIAS = CARTELLA_DATI / "bias_giornaliera.csv"

TICK_SIZE = 0.25
USD_PER_POINT = 20.0

BIG_TRADE_MIN_SIZE = 50          # filtro big trade (size del SINGOLO trade)
TIMEFRAME = "1min"               # granularita' candele per definire le wick

# Orari sessione (ora italiana). La detection parte dopo che la bias e' attiva.
ORA_FINE_SESSIONE = "22:00"      # cash close NY = 16:00 ET

# Richiedere che il lato aggressore sia coerente col verso della wick?
#   True  = assorbimento "vero" (sell sul minimo per long, buy sul massimo per short)
#   False = solo posizione sulla wick (qualsiasi lato)
REQUIRE_SIDE = True

# --- STUDIO 1 ---
LEVEL_TOL_TICKS = 4              # tolleranza per "stesso livello" (ri-assorbimento)
# misura del proseguimento (riusa la logica target/stop 2R del tuo script 07)
TARGET_R = 2.0
SLIP_ENTRY_TICKS = 1
SLIP_STOP_TICKS = 2
SLIP_TARGET_TICKS = 1


# ============================================================
# CARICAMENTO
# ============================================================
def carica_trades(path):
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path, usecols=["ts_event", "side", "price", "size"])
        df["ts_event"] = pd.to_datetime(df["ts_event"], format="ISO8601", utc=True)
    elif path.suffix == ".zst" or path.suffixes[-2:] == [".dbn", ".zst"] or path.suffix == ".dbn":
        import databento as dbn
        store = dbn.DBNStore.from_file(path)
        df = store.to_df()
        df = df.reset_index()[["ts_event", "side", "price", "size"]]
        df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True)
    else:
        sys.exit(f"Formato non riconosciuto: {path.suffix}")

    df = df[df["side"].isin(["A", "B"])].copy()
    df = df.sort_values("ts_event").reset_index(drop=True)
    # tutto in ora italiana, coerente col resto della pipeline
    df["ts_event"] = df["ts_event"].dt.tz_convert("Europe/Rome")
    return df


def carica_bias():
    b = pd.read_csv(FILE_BIAS)
    b["data"] = pd.to_datetime(b["data"]).dt.date
    b["bias_time"] = pd.to_datetime(b["bias_time"], utc=True, errors="coerce")
    # bias_time salvato con offset +02:00 -> riportiamo a Europe/Rome
    b["bias_time"] = b["bias_time"].dt.tz_convert("Europe/Rome")
    return b


# ============================================================
# CANDELE
# ============================================================
def costruisci_candele(trades_giorno, tf=TIMEFRAME):
    df = trades_giorno.copy()
    df["bar"] = df["ts_event"].dt.floor(tf)
    candele = df.groupby("bar").agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
    )
    candele["body_min"] = candele[["open", "close"]].min(axis=1)
    candele["body_max"] = candele[["open", "close"]].max(axis=1)
    candele["bullish"] = candele["close"] > candele["open"]
    return candele


# ============================================================
# DETECTOR ASSORBIMENTI
# ============================================================
def rileva_assorbimenti(trades_giorno, candele, bias, bias_time, fine_sessione):
    """Ritorna un DataFrame con un assorbimento per candela qualificante."""
    if bias not in ("long", "short") or pd.isna(bias_time):
        return pd.DataFrame()

    df = trades_giorno[(trades_giorno["ts_event"] >= bias_time) &
                       (trades_giorno["ts_event"] < fine_sessione)].copy()
    big = df[df["size"] >= BIG_TRADE_MIN_SIZE].copy()
    if big.empty:
        return pd.DataFrame()

    # lato aggressore che deve essere ASSORBITO
    #   long : venditori assorbiti sul minimo -> side 'A' (SELL)
    #   short: compratori assorbiti sul massimo -> side 'B' (BUY)
    side_assorbito = "A" if bias == "long" else "B"
    if REQUIRE_SIDE:
        big = big[big["side"] == side_assorbito]
        if big.empty:
            return pd.DataFrame()

    big["bar"] = big["ts_event"].dt.floor(TIMEFRAME)
    righe = []
    for bar, grp in big.groupby("bar"):
        if bar not in candele.index:
            continue
        c = candele.loc[bar]
        if bias == "long":
            on_wick = grp[grp["price"] < c["body_min"]]      # wick inferiore
        else:
            on_wick = grp[grp["price"] > c["body_max"]]      # wick superiore
        if on_wick.empty:
            continue

        level = on_wick["price"].min() if bias == "long" else on_wick["price"].max()
        righe.append({
            "bar": bar,
            "bias": bias,
            "level": level,
            "size_tot": int(on_wick["size"].sum()),
            "size_max": int(on_wick["size"].max()),
            "n_big": len(on_wick),
            "side_assorbito": side_assorbito,
        })
    return pd.DataFrame(righe)


# ============================================================
# STUDIO 2 - colore candela successiva
# ============================================================
def studio2(assorbimenti, candele):
    rows = []
    idx = candele.index
    for _, a in assorbimenti.iterrows():
        if a["bar"] not in idx:
            continue
        pos = idx.get_loc(a["bar"])
        if pos + 1 >= len(idx):
            continue
        nxt = candele.iloc[pos + 1]
        if a["bias"] == "long":
            in_bias = bool(nxt["bullish"])       # verde = opposto ai venditori assorbiti
        else:
            in_bias = bool(not nxt["bullish"])   # rossa = opposto ai compratori assorbiti
        rows.append({
            "bar": a["bar"], "bias": a["bias"], "level": a["level"],
            "size_tot": a["size_tot"],
            "next_in_bias": in_bias,
        })
    return pd.DataFrame(rows)


# ============================================================
# STUDIO 1 - ri-assorbimento + proseguimento
# ============================================================
def _misura_trade(candele, event_bar, bias):
    """Entry alla chiusura della candela evento, stop oltre la wick, target 2R.
    Cammina in avanti fino a fine giornata. Ritorna esito e R."""
    idx = candele.index
    pos = idx.get_loc(event_bar)
    c = candele.iloc[pos]
    slip_e = SLIP_ENTRY_TICKS * TICK_SIZE
    if bias == "long":
        entry = c["close"] + slip_e
        R = entry - c["low"]
        if R <= 0:
            return None
        stop = c["low"] - SLIP_STOP_TICKS * TICK_SIZE
        target = entry + TARGET_R * R - SLIP_TARGET_TICKS * TICK_SIZE
    else:
        entry = c["close"] - slip_e
        R = c["high"] - entry
        if R <= 0:
            return None
        stop = c["high"] + SLIP_STOP_TICKS * TICK_SIZE
        target = entry - TARGET_R * R + SLIP_TARGET_TICKS * TICK_SIZE

    fwd = candele.iloc[pos + 1:]
    esito, exit_price = "no_result", None
    for _, b in fwd.iterrows():
        if bias == "long":
            if b["low"] <= stop:
                esito, exit_price = "stop", stop; break
            if b["high"] >= target:
                esito, exit_price = "target", target; break
        else:
            if b["high"] >= stop:
                esito, exit_price = "stop", stop; break
            if b["low"] <= target:
                esito, exit_price = "target", target; break
    if esito == "no_result":
        if len(fwd) == 0:
            return None
        exit_price = fwd.iloc[-1]["close"]

    pnl_punti = (exit_price - entry) if bias == "long" else (entry - exit_price)
    return {"esito": esito, "pnl_R": pnl_punti / R, "pnl_punti": pnl_punti,
            "R_punti": R, "entry": entry, "stop": stop, "target": target}


def studio1(assorbimenti, candele):
    """Trova i ri-assorbimenti (livello gia' visto in giornata) e misura l'esito."""
    if assorbimenti.empty:
        return pd.DataFrame()
    tol = LEVEL_TOL_TICKS * TICK_SIZE
    a = assorbimenti.sort_values("bar").reset_index(drop=True)
    prior = []
    rows = []
    for _, ev in a.iterrows():
        match = next((p for p in prior if abs(ev["level"] - p["level"]) <= tol), None)
        if match is not None:
            res = _misura_trade(candele, ev["bar"], ev["bias"])
            if res is not None:
                rows.append({
                    "bar": ev["bar"], "bias": ev["bias"], "level": ev["level"],
                    "prior_level": match["level"], "prior_bar": match["bar"],
                    "size_tot": ev["size_tot"], "prior_size_tot": match["size_tot"],
                    **res,
                })
        prior.append({"level": ev["level"], "bar": ev["bar"], "size_tot": ev["size_tot"]})
    return pd.DataFrame(rows)


# ============================================================
# PIPELINE
# ============================================================
def run(file_trades):
    print(f"Carico trades: {file_trades}")
    trades = carica_trades(file_trades)
    print(f"  {len(trades):,} trade (side valido). "
          f"Periodo {trades['ts_event'].min()} -> {trades['ts_event'].max()}")
    bias_df = carica_bias()

    trades["giorno"] = trades["ts_event"].dt.date
    giorni = sorted(trades["giorno"].unique())

    tutti_ass, tutti_s1, tutti_s2 = [], [], []
    n_giorni_bias = 0

    for g in giorni:
        info = bias_df[bias_df["data"] == g]
        if info.empty:
            continue
        info = info.iloc[0]
        bias = info["bias"]
        if bias not in ("long", "short"):
            continue
        n_giorni_bias += 1

        tg = trades[trades["giorno"] == g]
        candele = costruisci_candele(tg)
        fine = pd.Timestamp(f"{g} {ORA_FINE_SESSIONE}", tz="Europe/Rome")

        ass = rileva_assorbimenti(tg, candele, bias, info["bias_time"], fine)
        if ass.empty:
            continue
        ass["giorno"] = g
        tutti_ass.append(ass)

        s2 = studio2(ass, candele)
        if not s2.empty:
            s2["giorno"] = g; tutti_s2.append(s2)
        s1 = studio1(ass, candele)
        if not s1.empty:
            s1["giorno"] = g; tutti_s1.append(s1)

    assorbimenti = pd.concat(tutti_ass, ignore_index=True) if tutti_ass else pd.DataFrame()
    s1 = pd.concat(tutti_s1, ignore_index=True) if tutti_s1 else pd.DataFrame()
    s2 = pd.concat(tutti_s2, ignore_index=True) if tutti_s2 else pd.DataFrame()

    report(giorni, n_giorni_bias, assorbimenti, s1, s2)

    # salvataggio
    if not assorbimenti.empty:
        assorbimenti.to_csv(CARTELLA_DATI / "assorbimenti.csv", index=False)
    if not s1.empty:
        s1.to_csv(CARTELLA_DATI / "studio1_riassorbimenti.csv", index=False)
    if not s2.empty:
        s2.to_csv(CARTELLA_DATI / "studio2_candela_succ.csv", index=False)
    return assorbimenti, s1, s2


def _pct(x, n):
    return f"{100.0*x/n:.1f}%" if n else "n/d"


def report(giorni, n_giorni_bias, ass, s1, s2):
    print("\n" + "=" * 66)
    print("  STUDI ASSORBIMENTI - NASDAQ (sessione NY)")
    print("=" * 66)
    print(f"Giorni con dati            : {len(giorni)}")
    print(f"Giorni con bias valida     : {n_giorni_bias}")
    print(f"Filtro big trade           : size >= {BIG_TRADE_MIN_SIZE}")
    print(f"Timeframe candele          : {TIMEFRAME}   | require_side = {REQUIRE_SIDE}")
    print(f"Assorbimenti totali        : {0 if ass.empty else len(ass)}")
    if not ass.empty:
        print(f"   - bias long             : {(ass['bias']=='long').sum()}")
        print(f"   - bias short            : {(ass['bias']=='short').sum()}")

    print("\n[STUDIO 2] Colore candela successiva (opposto al big trade = a favore bias)")
    if s2.empty:
        print("  Nessun evento.")
    else:
        n = len(s2); k = int(s2["next_in_bias"].sum())
        print(f"  Eventi                   : {n}")
        print(f"  Candela succ. a favore   : {k}/{n}  -> {_pct(k, n)}")
        for b in ("long", "short"):
            sub = s2[s2["bias"] == b]
            if len(sub):
                kk = int(sub["next_in_bias"].sum())
                print(f"     - {b:<5}               : {kk}/{len(sub)}  -> {_pct(kk, len(sub))}")

    print("\n[STUDIO 1] Ri-assorbimento su livello precedente + proseguimento (target 2R)")
    if s1.empty:
        print("  Nessun evento di ri-assorbimento.")
    else:
        n = len(s1)
        wins = int((s1["esito"] == "target").sum())
        loss = int((s1["esito"] == "stop").sum())
        nores = int((s1["esito"] == "no_result").sum())
        exp = s1["pnl_R"].mean()
        pf_num = s1.loc[s1["pnl_R"] > 0, "pnl_R"].sum()
        pf_den = abs(s1.loc[s1["pnl_R"] < 0, "pnl_R"].sum())
        pf = pf_num / pf_den if pf_den else float("inf")
        print(f"  Eventi ri-assorbimento   : {n}")
        print(f"  Target / Stop / No-res   : {wins} / {loss} / {nores}")
        print(f"  Win rate                 : {_pct(wins, wins+loss)} (sui decisi)")
        print(f"  Expectancy               : {exp:+.3f} R/trade")
        print(f"  Profit factor            : {pf:.2f}")
        print(f"  PnL totale               : {s1['pnl_R'].sum():+.1f} R "
              f"({s1['pnl_punti'].sum()*USD_PER_POINT:+.0f} USD, 1 contratto)")
    print("=" * 66)
    print("Salvati: assorbimenti.csv, studio1_riassorbimenti.csv, studio2_candela_succ.csv\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV o .dbn.zst dei trades")
    ap.add_argument("--tf", help="timeframe candele (default 1min)")
    ap.add_argument("--min-size", type=int, help="filtro big trade")
    ap.add_argument("--no-side", action="store_true",
                    help="non richiedere il lato aggressore (solo posizione wick)")
    args = ap.parse_args()
    if args.tf:
        TIMEFRAME = args.tf
    if args.min_size:
        BIG_TRADE_MIN_SIZE = args.min_size
    if args.no_side:
        REQUIRE_SIDE = False
    run(args.input)
