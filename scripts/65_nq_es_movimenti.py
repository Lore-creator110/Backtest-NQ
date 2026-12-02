"""
Script 65 — NQ vs ES: i grossi movimenti al minuto di uno anticipano l'altro?

Dati: barre M1 di NQ ed ES, sessione NY 15:30-22:00.
Un "grosso movimento" su un indice e' un minuto in cui il rendimento (close/close precedente)
supera K deviazioni standard della sua volatilita' recente (rolling 60 minuti), con K = 3.
Variante con il volume: lo stesso minuto deve avere anche volume > 2x la media rolling.

Per ogni evento sull'ES misuro il NQ:
- rendimento del NQ nello STESSO minuto (concorde con la direzione del movimento ES?)
- rendimento del NQ nei minuti precedenti (-1, -3): il NQ aveva gia' mosso? -> allora e' il NQ che anticipa
- rendimento del NQ nei minuti successivi (+1, +3, +5, +15), in direzione del movimento ES, in
  unita' della sua deviazione standard rolling (z-score), confrontato con la media di tutti i minuti
E simmetrico: eventi sul NQ, reazione dell'ES.

In piu' la cross-correlazione dei rendimenti a 1 minuto con lag da -5 a +5: dice in media chi guida.

Output: report a video + data/nq_es_eventi.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_NQ = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
FILE_ES = CARTELLA_DATI / "ES_M1_2024-06-01_2025-06-01.csv"
OUT = CARTELLA_DATI / "nq_es_eventi.csv"

K_SIGMA = 3.0
VOL_MULT = 2.0
ROLL = 60
LAGS = [1, 3, 5, 15]


def carica(path):
    df = pd.read_csv(path, usecols=["ts_event", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("Europe/Rome")
    df = df.set_index("ts").sort_index().drop(columns="ts_event")
    df = df[~df.index.duplicated(keep="last")]
    t0, t1 = pd.Timestamp("15:30").time(), pd.Timestamp("22:00").time()
    return df[(df.index.time >= t0) & (df.index.time < t1)]


def prepara(df):
    df = df.copy()
    df["ret"] = np.log(df["close"]).groupby(df.index.date).diff()
    df["sigma"] = df["ret"].groupby(df.index.date).transform(lambda s: s.rolling(ROLL, min_periods=20).std())
    df["z"] = df["ret"] / df["sigma"]
    df["vol_rel"] = df["volume"] / df["volume"].groupby(df.index.date).transform(lambda s: s.rolling(ROLL, min_periods=20).mean())
    return df


def eventi(df, con_volume):
    m = df["z"].abs() >= K_SIGMA
    if con_volume:
        m &= df["vol_rel"] >= VOL_MULT
    return df[m]


def reazione(ev, altro, nome_altro):
    """Per ogni evento, z-score dell'altro indice a vari lag, orientato nella direzione dell'evento."""
    righe = []
    z = altro["z"]
    ret = altro["ret"]
    idx = altro.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    for ts, r in ev.iterrows():
        if ts not in pos.index:
            continue
        i = pos[ts]
        segno = np.sign(r["ret"])
        d = {"ts": ts, "segno": segno, "z_evento": r["z"]}
        day = ts.date()
        for lag in [-3, -1, 0] + LAGS:
            j0, j1 = (i + 1, i + lag) if lag > 0 else (i + lag, i - 1) if lag < 0 else (i, i)
            if j0 < 0 or j1 >= len(idx) or idx[j0].date() != day or idx[j1].date() != day:
                d[f"{nome_altro}_{lag:+d}"] = np.nan
                continue
            r_cum = ret.iloc[j0:j1 + 1].sum()
            sig = altro["sigma"].iloc[i]
            n = abs(j1 - j0) + 1
            d[f"{nome_altro}_{lag:+d}"] = segno * r_cum / (sig * np.sqrt(n)) if sig and sig > 0 else np.nan
        righe.append(d)
    return pd.DataFrame(righe)


def riassunto(R, nome_altro, titolo):
    print(f"\n--- {titolo} (n={len(R)}) ---")
    print("z medio dell'altro indice, orientato nella direzione dell'evento (0 = nessuna reazione, >0 = segue):")
    for lag in [-3, -1, 0] + LAGS:
        c = f"{nome_altro}_{lag:+d}"
        s = R[c].dropna()
        if len(s) == 0:
            continue
        quota = (s > 0).mean() * 100
        print(f"  minuti {lag:+3d}: z medio {s.mean():+.2f}   stessa direzione {quota:4.1f}%   (n={len(s)})")


def main():
    nq, es = prepara(carica(FILE_NQ)), prepara(carica(FILE_ES))
    comune = nq.index.intersection(es.index)
    nq, es = nq.loc[comune], es.loc[comune]
    print(f"Minuti in sessione NY comuni: {len(comune):,}")

    # Cross-correlazione dei rendimenti a 1 minuto
    print("\n=== Cross-correlazione rendimenti 1 min: corr(NQ_t, ES_t+lag) ===")
    print("lag > 0: ES dopo il NQ (NQ anticipa); lag < 0: ES prima del NQ (ES anticipa)")
    for lag in range(-5, 6):
        c = nq["ret"].corr(es["ret"].groupby(es.index.date).shift(-lag))
        print(f"  lag {lag:+d}: {c:+.3f}")

    tutti = []
    for con_vol in [False, True]:
        tag = "con volume" if con_vol else "solo prezzo"
        ev_es = eventi(es, con_vol)
        ev_nq = eventi(nq, con_vol)
        print(f"\n########## Eventi {tag}: |z| >= {K_SIGMA}" + (f", volume >= {VOL_MULT}x" if con_vol else "") + " ##########")
        print(f"Eventi ES: {len(ev_es)}  ({len(ev_es)/es.index.normalize().nunique():.1f} al giorno)   Eventi NQ: {len(ev_nq)}")
        R1 = reazione(ev_es, nq, "nq"); R1["evento_su"] = "ES"; R1["variante"] = tag
        R2 = reazione(ev_nq, es, "es"); R2["evento_su"] = "NQ"; R2["variante"] = tag
        riassunto(R1, "nq", f"Movimento sull'ES -> cosa fa il NQ [{tag}]")
        riassunto(R2, "es", f"Movimento sul NQ -> cosa fa l'ES [{tag}]")
        # eventi "solitari": l'altro indice NON si e' mosso nello stesso minuto (|z| < 1)
        sol1 = R1[R1["nq_+0"].abs() < 1.0]
        sol2 = R2[R2["es_+0"].abs() < 1.0]
        riassunto(sol1, "nq", f"Movimento sull'ES SENZA movimento NQ nello stesso minuto -> NQ dopo [{tag}]")
        riassunto(sol2, "es", f"Movimento sul NQ SENZA movimento ES nello stesso minuto -> ES dopo [{tag}]")
        tutti += [R1, R2]
    pd.concat(tutti).to_csv(OUT, index=False)
    print(f"\nSalvato: {OUT.name}")


if __name__ == "__main__":
    main()
