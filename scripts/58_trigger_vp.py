"""
Script 58 — Identificazione trigger per i tre test "volume profile"

TEST A — tocco del VWAP ancorato alla sessione precedente
  Direzione: long se oggi apre SOPRA la VA di ieri, short se apre SOTTO (dentro: niente).
  Tocco = la candela attraversa il VWAP (low <= vwap <= high). Conta solo la prima
  candela di ogni "episodio" di tocco (la precedente non toccava), per non contare
  venti volte lo stesso trade.
  - M5: trigger = la candela che tocca, se chiude dal lato giusto del VWAP.
        Stop sotto/sopra la sua wick.
  - M3 / M1: trigger = pattern POC a tre candele (vedi sotto) in cui almeno una delle
        tre ha toccato il VWAP. Stop sotto/sopra il minimo/massimo delle tre.

TEST B — pattern POC a tre candele sulle zone della VA di ieri (regime sopra/sotto)
  Pattern long: il POC della terza candela e' il PIU' ALTO delle tre.
  Pattern short: il POC della terza candela e' il PIU' BASSO delle tre.
  Timeframe M3, M2, M1. Zona classificata sull'estremo del pattern:
  "VAH" / "dentro" / "VAL" (per il long apre sopra: VAH = retest del bordo,
  VAL = estremo opposto). Simmetrico per lo short.

TEST C — value area di oggi coincidente con quella di ieri (misurata a 30 o 60 min)
  Trigger di assorbimento sugli estremi della VA di ieri: candela M1/M3 che tocca
  VAL (long) o VAH (short), chiude dentro, e mostra
  - "wick70": wick di rifiuto >= 70% del range, oppure
  - "bigtrade": almeno un trade >= 50 contratti (da big_trades_anno.parquet, script 17) assorbito nella wick
    (sell aggressivi sulla wick inferiore per il long, buy sulla superiore per lo short).

Output: data/trigger_vp.parquet
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI   = Path(__file__).parent.parent / "data"
FILE_BIG_TRADES = CARTELLA_DATI / "big_trades_anno.parquet"
FILE_OUTPUT     = CARTELLA_DATI / "trigger_vp.parquet"

ORA_SESS_INIZIO = "15:30"
ORA_SESS_FINE   = "22:00"
ORA_DOPO_30     = "16:00"
ORA_DOPO_60     = "16:30"

TOL_ZONA   = 5.0    # punti: quanto vicino a VAH/VAL per considerare "sulla" linea
WICK_MIN   = 0.70   # test C: wick >= 70% del range


# === FUNZIONI ===

def carica_barre(tf):
    df = pd.read_parquet(CARTELLA_DATI / f"barre_M{tf}.parquet")
    ora = df.index.time
    t_ini = pd.Timestamp(ORA_SESS_INIZIO).time()
    t_fin = pd.Timestamp(ORA_SESS_FINE).time()
    df = df[(ora >= t_ini) & (ora < t_fin)].copy()
    df = df[df["regime"].notna() & df["poc"].notna()]
    df["tf"] = tf
    return df


def aggiungi_pattern_poc(df, tf):
    """Pattern POC a tre candele consecutive, calcolato dentro ogni giornata."""
    g = df.groupby("data")
    ts = df.index.to_series()
    ts_prev2 = ts.groupby(df["data"]).shift(2)
    contigue = (ts - ts_prev2) == pd.Timedelta(minutes=2 * tf)

    poc1 = g["poc"].shift(1)
    poc2 = g["poc"].shift(2)
    df["pat_long"]  = contigue & (df["poc"] > poc1) & (df["poc"] > poc2)
    df["pat_short"] = contigue & (df["poc"] < poc1) & (df["poc"] < poc2)
    df["pat_low"]  = pd.concat([df["low"],  g["low"].shift(1),  g["low"].shift(2)],  axis=1).min(axis=1)
    df["pat_high"] = pd.concat([df["high"], g["high"].shift(1), g["high"].shift(2)], axis=1).max(axis=1)
    return df


def direzione_da_regime(df):
    return df["regime"].map({"sopra": "long", "sotto": "short"})


def base_record(r, ts, test, tipo, zona, variante, direzione, stop_ref):
    return {
        "test": test, "tf": int(r["tf"]), "tipo": tipo, "zona": zona, "variante": variante,
        "direzione": direzione, "trigger_time": ts, "data": r["data"],
        "close": r["close"], "stop_ref": stop_ref,
        "regime": r["regime"], "prev_vah": r["prev_vah"], "prev_val": r["prev_val"],
        "prev_poc": r["prev_poc"], "vwap": r["vwap"], "poc": r["poc"],
    }


# ---------- TEST A ----------

def trigger_test_a(df, tf):
    df = df.copy()
    df["dir"] = direzione_da_regime(df)
    df = df[df["dir"].notna() & df["vwap"].notna()]
    if df.empty:
        return []
    touch = (df["low"] <= df["vwap"]) & (df["high"] >= df["vwap"])
    touch_prev = touch.groupby(df["data"]).shift(1).fillna(False).astype(bool)
    episodio = touch & ~touch_prev
    out = []

    if tf == 5:
        ok = episodio & (((df["dir"] == "long") & (df["close"] > df["vwap"])) |
                         ((df["dir"] == "short") & (df["close"] < df["vwap"])))
        for ts, r in df[ok].iterrows():
            stop_ref = r["low"] if r["dir"] == "long" else r["high"]
            out.append(base_record(r, ts, "A_vwap", "chiusura_M5", None, None, r["dir"], stop_ref))
    else:
        df = aggiungi_pattern_poc(df, tf)
        touch_nel_pattern = (touch | touch.groupby(df["data"]).shift(1).fillna(False).astype(bool)
                             | touch.groupby(df["data"]).shift(2).fillna(False).astype(bool))
        ok = touch_nel_pattern & (((df["dir"] == "long") & df["pat_long"]) |
                                  ((df["dir"] == "short") & df["pat_short"]))
        for ts, r in df[ok].iterrows():
            stop_ref = r["pat_low"] if r["dir"] == "long" else r["pat_high"]
            out.append(base_record(r, ts, "A_vwap", "poc3", None, None, r["dir"], stop_ref))
    return out


# ---------- TEST B ----------

def classifica_zona(estremo, vah, val, lato_apertura):
    """
    estremo = low del pattern (long) o high del pattern (short).
    lato_apertura = "sopra" (long) o "sotto" (short).
    Ritorna "bordo" (retest del bordo di apertura), "dentro", "opposto", oppure None.
    """
    if lato_apertura == "sopra":
        bordo, opposto = vah, val
    else:
        bordo, opposto = val, vah
    if abs(estremo - bordo) <= TOL_ZONA:
        return "bordo"
    if abs(estremo - opposto) <= TOL_ZONA:
        return "opposto"
    if val + TOL_ZONA < estremo < vah - TOL_ZONA:
        return "dentro"
    return None


def trigger_test_b(df, tf):
    df = df.copy()
    df["dir"] = direzione_da_regime(df)
    df = df[df["dir"].notna()]
    if df.empty:
        return []
    df = aggiungi_pattern_poc(df, tf)
    ok = ((df["dir"] == "long") & df["pat_long"]) | ((df["dir"] == "short") & df["pat_short"])
    out = []
    for ts, r in df[ok].iterrows():
        if r["dir"] == "long":
            estremo, stop_ref = r["pat_low"], r["pat_low"]
        else:
            estremo, stop_ref = r["pat_high"], r["pat_high"]
        zona = classifica_zona(estremo, r["prev_vah"], r["prev_val"], r["regime"])
        if zona is None:
            continue
        # Nome del livello effettivo (per leggibilita'): apre sopra -> bordo=VAH, opposto=VAL
        if zona == "dentro":
            livello = "VA"
        elif (zona == "bordo") == (r["regime"] == "sopra"):
            livello = "VAH"
        else:
            livello = "VAL"
        out.append(base_record(r, ts, "B_zone_poc", "poc3", zona, livello, r["dir"], stop_ref))
    return out


# ---------- TEST C ----------

def carica_big_trades():
    if not FILE_BIG_TRADES.exists():
        print("  (big_trades.parquet non trovato: test C solo con wick70)")
        return None
    bt = pd.read_parquet(FILE_BIG_TRADES)
    if "ts_event" in bt.columns:          # formato dello script 17 (timestamp in colonna)
        bt = bt.set_index("ts_event")
    if bt.index.tz is None:
        bt.index = bt.index.tz_localize("Europe/Rome")
    else:
        bt.index = bt.index.tz_convert("Europe/Rome")
    print(f"  Big trades caricati: {len(bt):,}")
    return bt


def big_trades_nelle_wick(df, bt, tf):
    """Per ogni barra: volume dei big trade sell nella wick inferiore e buy nella superiore."""
    if bt is None:
        return pd.Series(0, index=df.index), pd.Series(0, index=df.index)
    b = bt.copy()
    b["bar"] = b.index.floor(f"{tf}min")
    b = b.merge(df[["corpo_min", "corpo_max"]], left_on="bar", right_index=True, how="inner")
    sell_wick = b[(b["side"] == "A") & (b["price"] < b["corpo_min"])].groupby("bar")["size"].sum()
    buy_wick  = b[(b["side"] == "B") & (b["price"] > b["corpo_max"])].groupby("bar")["size"].sum()
    return (sell_wick.reindex(df.index).fillna(0), buy_wick.reindex(df.index).fillna(0))


def trigger_test_c(df, tf, bt):
    out = []
    big_sell, big_buy = big_trades_nelle_wick(df, bt, tf)
    ora = df.index.time
    for variante, col_coinc, ora_min in [("coinc30", "coincide30", ORA_DOPO_30),
                                          ("coinc60", "coincide60", ORA_DOPO_60)]:
        t_min = pd.Timestamp(ora_min).time()
        base = df[col_coinc].fillna(False).astype(bool) & (ora >= t_min)

        # LONG su VAL: tocca VAL (entro tolleranza), chiude sopra
        tocca_val = (df["low"] <= df["prev_val"] + TOL_ZONA) & (df["close"] > df["prev_val"])
        long_wick = base & tocca_val & (df["wick_inf_ratio"] >= WICK_MIN)
        long_big  = base & tocca_val & (big_sell > 0)
        # SHORT su VAH
        tocca_vah = (df["high"] >= df["prev_vah"] - TOL_ZONA) & (df["close"] < df["prev_vah"])
        short_wick = base & tocca_vah & (df["wick_sup_ratio"] >= WICK_MIN)
        short_big  = base & tocca_vah & (big_buy > 0)

        for mask, tipo, direz, zona in [(long_wick, "wick70", "long", "VAL"),
                                        (long_big, "bigtrade", "long", "VAL"),
                                        (short_wick, "wick70", "short", "VAH"),
                                        (short_big, "bigtrade", "short", "VAH")]:
            for ts, r in df[mask].iterrows():
                stop_ref = r["low"] if direz == "long" else r["high"]
                out.append(base_record(r, ts, "C_coincidenza", tipo, zona, variante, direz, stop_ref))
    return out


# ---------- MAIN ----------

def main():
    bt = carica_big_trades()
    tutti = []

    print("\nTEST A — tocco VWAP (M5 chiusura; M3/M1 pattern POC)")
    for tf in [5, 3, 1]:
        df = carica_barre(tf)
        t = trigger_test_a(df, tf)
        print(f"  M{tf}: {len(t)} trigger")
        tutti += t

    print("\nTEST B — pattern POC sulle zone della VA di ieri (M3/M2/M1)")
    for tf in [3, 2, 1]:
        df = carica_barre(tf)
        t = trigger_test_b(df, tf)
        print(f"  M{tf}: {len(t)} trigger")
        tutti += t

    print("\nTEST C — assorbimento sugli estremi con VA coincidente (M3/M1)")
    for tf in [3, 1]:
        df = carica_barre(tf)
        t = trigger_test_c(df, tf, bt)
        print(f"  M{tf}: {len(t)} trigger")
        tutti += t

    trig = pd.DataFrame(tutti)
    if trig.empty:
        print("\nNessun trigger trovato.")
        return
    trig = trig.sort_values("trigger_time").reset_index(drop=True)

    # De-duplica i pattern che si sovrappongono: dentro lo stesso test/tf/tipo/direzione,
    # un nuovo trigger e' valido solo se arriva almeno 3 candele dopo il precedente accettato
    # (altrimenti due pattern consecutivi condividono le stesse candele e contano due volte).
    n_prima = len(trig)
    tenuti = []
    ultimo = {}
    for i, r in trig.iterrows():
        k = (r["test"], r["tf"], r["tipo"], r["direzione"], r["variante"])
        if k in ultimo and (r["trigger_time"] - ultimo[k]) < pd.Timedelta(minutes=3 * int(r["tf"])):
            continue
        ultimo[k] = r["trigger_time"]
        tenuti.append(i)
    trig = trig.loc[tenuti].reset_index(drop=True)
    print(f"\nDe-duplicazione pattern sovrapposti: {n_prima} -> {len(trig)}")
    trig.to_parquet(FILE_OUTPUT)

    print(f"\nTrigger totali: {len(trig)}")
    print("\nPer test / timeframe:")
    print(trig.groupby(["test", "tf"]).size().to_string())
    print("\nPer test / zona / tipo:")
    print(trig.groupby(["test", "zona", "tipo", "variante"], dropna=False).size().to_string())
    print(f"\nSalvato in: {FILE_OUTPUT}")


if __name__ == "__main__":
    main()
