# -*- coding: utf-8 -*-
"""
73_aggiorna_profilo.py
======================
Ricalcola il RANGE TIPICO di ogni mezz'ora della sessione di New York (NQ) sulle ultime
20 sessioni complete scaricate dal forward test, per aggiornare il foglio
"Volatilita' NQ durante la sessione" (scheda Profilo, colonna C).

Range di una mezz'ora = massimo meno minimo delle sue barre M1.
Range tipico = mediana delle ultime 20 sessioni complete (390 barre, 9:30-16:00 New York).
Le mezz'ore seguono l'orologio di New York: le etichette sono l'ora italiana quando USA ed
Europa hanno la stessa ora legale.

Input : data/forward/m1_*.parquet   (li salva il forward test ogni sera)
Output: data/profilo_volatilita.csv e la tabella a video, da copiare nella colonna C del foglio

Uso:    python scripts/73_aggiorna_profilo.py
        python scripts/73_aggiorna_profilo.py 30     (usa le ultime 30 sessioni invece di 20)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
FWD_DIR = BASE / "data" / "forward"
OUT = BASE / "data" / "profilo_volatilita.csv"
TZ_NY = "America/New_York"
BARRE_SESSIONE = 390
SESSIONI = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def sessioni_complete():
    pezzi = []
    for f in sorted(FWD_DIR.glob("m1_*.parquet")):
        m = pd.read_parquet(f)[["high", "low"]]
        m.index = m.index.tz_convert(TZ_NY)
        pezzi.append(m)
    if not pezzi:
        sys.exit(f"Nessun file m1_*.parquet in {FWD_DIR}")
    df = pd.concat(pezzi).sort_index()
    df = df[~df.index.duplicated(keep="last")].between_time("09:30", "15:59")
    out = {}
    for d, g in df.groupby(df.index.date):
        if len(g) == BARRE_SESSIONE:
            out[d] = (g["high"].to_numpy(float), g["low"].to_numpy(float))
    return out


def main():
    sess = sessioni_complete()
    giorni = sorted(sess)[-SESSIONI:]
    if len(giorni) < SESSIONI:
        print(f"Attenzione: solo {len(giorni)} sessioni complete disponibili.")
    righe = []
    for k in range(BARRE_SESSIONE // 30):
        ranges = [sess[d][0][k * 30:(k + 1) * 30].max() - sess[d][1][k * 30:(k + 1) * 30].min() for d in giorni]
        t0, t1 = 15 * 60 + 30 + k * 30, 15 * 60 + 60 + k * 30
        righe.append({"dalle": f"{t0 // 60}:{t0 % 60:02d}", "alle": f"{t1 // 60}:{t1 % 60:02d}",
                      "range_tipico": round(float(np.median(ranges)), 1)})
    T = pd.DataFrame(righe)
    T.to_csv(OUT, index=False)
    print(f"Range tipico per mezz'ora: mediana delle ultime {len(giorni)} sessioni, dal {giorni[0]} al {giorni[-1]}\n")
    for r in righe:
        print(f"   {r['dalle']:>5s}-{r['alle']:<5s}  {r['range_tipico']:6.1f} punti")
    print("\nDa copiare nella colonna C della scheda Profilo, una riga per valore:")
    print("\n".join(f"{r['range_tipico']:.1f}".replace(".", ",") for r in righe))
    print(f"\nSalvato anche in {OUT}")


if __name__ == "__main__":
    main()
