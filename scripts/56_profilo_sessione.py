"""
Script 56 — Profilo volumetrico della sessione NY (15:30-22:00 ora italiana)

Per ogni giornata calcola, dal footprint M1:
- POC / VAH / VAL della sessione intera (value area = 70% del volume)
- POC / VAH / VAL delle prime 30 e 60 minuti (15:30-16:00, 15:30-16:30)
- apertura di sessione (open della barra M1 delle 15:30)

Poi confronta ogni giornata con la sessione PRECEDENTE disponibile
(per il lunedi' e' automaticamente il venerdi'):
- regime di apertura: "sopra" (open > VAH di ieri), "sotto" (open < VAL di ieri), "dentro"
- coincidenza value area: quanta parte della VA di oggi (misurata a 30 / 60 min) sta
  DENTRO la VA di ieri, in frazione dell'ampiezza di oggi. >= SOGLIA_COINCIDENZA = coincide
  (cioe' il valore di oggi si sta formando dentro il valore di ieri).

Output: data/sessioni.csv (una riga per giornata)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI  = Path(__file__).parent.parent / "data"
FILE_FOOTPRINT = CARTELLA_DATI / "footprint_m1_2024-08_2025-06.parquet"
FILE_M1        = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
FILE_OUTPUT    = CARTELLA_DATI / "sessioni.csv"

ORA_SESS_INIZIO = "15:30"
ORA_SESS_FINE   = "22:00"
ORA_FINE_30     = "16:00"
ORA_FINE_60     = "16:30"

PCT_VALUE_AREA     = 0.70
SOGLIA_COINCIDENZA = 0.70


# === FUNZIONI ===

def value_area(profilo, pct=PCT_VALUE_AREA):
    """
    profilo: Series indice=price_level, valori=volume.
    Ritorna (poc, vah, val). Algoritmo classico: parte dal POC e si espande
    verso il lato con piu' volume fino a coprire pct del volume totale.
    """
    if profilo.empty:
        return np.nan, np.nan, np.nan
    prof = profilo.sort_index()
    livelli = prof.index.to_numpy(dtype=float)
    vol = prof.to_numpy(dtype=float)
    i_poc = int(np.argmax(vol))
    target = vol.sum() * pct
    lo = hi = i_poc
    acc = vol[i_poc]
    while acc < target:
        v_lo = vol[lo - 1] if lo > 0 else -1.0
        v_hi = vol[hi + 1] if hi < len(vol) - 1 else -1.0
        if v_lo < 0 and v_hi < 0:
            break
        if v_hi >= v_lo:
            hi += 1
            acc += vol[hi]
        else:
            lo -= 1
            acc += vol[lo]
    return livelli[i_poc], livelli[hi], livelli[lo]


def coincidenza(vah_oggi, val_oggi, vah_ieri, val_ieri):
    """Frazione della VA di oggi che sta dentro la VA di ieri (0 = fuori, 1 = tutta dentro)."""
    if any(pd.isna(x) for x in (vah_oggi, val_oggi, vah_ieri, val_ieri)):
        return np.nan
    ov = min(vah_oggi, vah_ieri) - max(val_oggi, val_ieri)
    if ov <= 0:
        return 0.0
    ampiezza = vah_oggi - val_oggi
    return ov / ampiezza if ampiezza > 0 else np.nan


def carica_footprint():
    print(f"Carico footprint: {FILE_FOOTPRINT.name}")
    fp = pd.read_parquet(FILE_FOOTPRINT, columns=["bar_m1", "price_level", "volume"])
    if fp["bar_m1"].dt.tz is None:
        fp["bar_m1"] = fp["bar_m1"].dt.tz_localize("Europe/Rome")
    else:
        fp["bar_m1"] = fp["bar_m1"].dt.tz_convert("Europe/Rome")
    print(f"  {len(fp):,} celle")
    return fp


def carica_open_sessione():
    print(f"Carico M1: {FILE_M1.name}")
    df = pd.read_csv(FILE_M1, usecols=["ts_event", "open"])
    df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("Europe/Rome")
    df = df.set_index("ts_event").sort_index()
    t0 = pd.Timestamp(ORA_SESS_INIZIO).time()
    ap = df[df.index.time == t0]["open"]
    ap.index = ap.index.date
    return ap  # Series indice=date, valore=open 15:30


def main():
    fp = carica_footprint()
    aperture = carica_open_sessione()

    ora = fp["bar_m1"].dt.time
    t_ini = pd.Timestamp(ORA_SESS_INIZIO).time()
    t_fin = pd.Timestamp(ORA_SESS_FINE).time()
    t_30  = pd.Timestamp(ORA_FINE_30).time()
    t_60  = pd.Timestamp(ORA_FINE_60).time()

    sess = fp[(ora >= t_ini) & (ora < t_fin)].copy()
    sess["data"] = sess["bar_m1"].dt.date
    sess["ora"] = sess["bar_m1"].dt.time
    print(f"\nCelle in sessione NY: {len(sess):,}")

    righe = []
    for giorno, g in sess.groupby("data"):
        prof_tot = g.groupby("price_level")["volume"].sum()
        prof_30  = g[g["ora"] < t_30].groupby("price_level")["volume"].sum()
        prof_60  = g[g["ora"] < t_60].groupby("price_level")["volume"].sum()
        poc, vah, val = value_area(prof_tot)
        poc30, vah30, val30 = value_area(prof_30)
        poc60, vah60, val60 = value_area(prof_60)
        righe.append({
            "data": giorno,
            "open_sess": aperture.get(giorno, np.nan),
            "poc": poc, "vah": vah, "val": val,
            "vol_sess": float(prof_tot.sum()),
            "poc30": poc30, "vah30": vah30, "val30": val30,
            "poc60": poc60, "vah60": vah60, "val60": val60,
        })

    df = pd.DataFrame(righe).sort_values("data").reset_index(drop=True)
    print(f"Giornate con sessione: {len(df)}")

    # Sessione precedente disponibile (lunedi' -> venerdi' in automatico)
    for col in ["poc", "vah", "val", "data"]:
        df[f"prev_{col}"] = df[col].shift(1)

    # Regime di apertura rispetto alla VA di ieri
    df["regime"] = np.select(
        [df["open_sess"] > df["prev_vah"], df["open_sess"] < df["prev_val"]],
        ["sopra", "sotto"],
        default="dentro",
    )
    df.loc[df["prev_vah"].isna() | df["open_sess"].isna(), "regime"] = None

    # Coincidenza VA di oggi (30/60 min) con VA di ieri
    df["coinc30"] = [coincidenza(a, b, c, d) for a, b, c, d in
                     zip(df["vah30"], df["val30"], df["prev_vah"], df["prev_val"])]
    df["coinc60"] = [coincidenza(a, b, c, d) for a, b, c, d in
                     zip(df["vah60"], df["val60"], df["prev_vah"], df["prev_val"])]
    df["coincide30"] = df["coinc30"] >= SOGLIA_COINCIDENZA
    df["coincide60"] = df["coinc60"] >= SOGLIA_COINCIDENZA

    df.to_csv(FILE_OUTPUT, index=False)

    print("\n" + "=" * 50)
    print("REGIME DI APERTURA (vs VA sessione precedente)")
    print("=" * 50)
    print(df["regime"].value_counts(dropna=False))
    print(f"\nAmpiezza VA media:    {(df['vah'] - df['val']).mean():.1f} punti")
    print(f"Ampiezza VA mediana:  {(df['vah'] - df['val']).median():.1f} punti")
    print(f"\nGiornate con VA coincidente (>= {SOGLIA_COINCIDENZA:.0%}):")
    print(f"  dopo 30 min: {int(df['coincide30'].sum())}")
    print(f"  dopo 60 min: {int(df['coincide60'].sum())}")
    print(f"\nSalvato in: {FILE_OUTPUT}")


if __name__ == "__main__":
    main()
