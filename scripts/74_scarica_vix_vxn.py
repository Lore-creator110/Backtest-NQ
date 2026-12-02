# -*- coding: utf-8 -*-
"""
74_scarica_vix_vxn.py
=====================
Scarica GRATIS da Yahoo Finance le barre intraday del VIX (^VIX, opzioni S&P 500) e del
VXN (^VXN, opzioni Nasdaq-100), per lo studio delle divergenze con il Nasdaq.

Yahoo tiene solo una finestra recente, che si sposta ogni giorno:
  barre da 60 minuti  ultimi ~730 giorni
  barre da 5 minuti   ultimi 60 giorni
  barre da 1 minuto   ultimi 30 giorni (scaricati a blocchi di 7)
Per questo lo script NON sovrascrive: unisce i dati nuovi a quelli gia' salvati.
Lanciandolo una volta a settimana lo storico a 1 e 5 minuti si allunga invece di perdersi.

Prima volta:   pip install yfinance
Uso:           python scripts/74_scarica_vix_vxn.py
Output:        data/vix/VIX_60m.csv, VIX_5m.csv, VIX_1m.csv e gli stessi per VXN
               (ora di New York, colonne open high low close)
Non costa nulla e non usa la chiave Databento.
"""
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    sys.exit("Manca yfinance: lancia prima   pip install yfinance")

BASE = Path(__file__).resolve().parent.parent
CARTELLA = BASE / "data" / "vix"
SIMBOLI = {"VIX": "^VIX", "VXN": "^VXN"}
TZ_NY = "America/New_York"


def scarica(simbolo, intervallo, **finestra):
    for tentativo in range(3):
        try:
            df = yf.Ticker(simbolo).history(interval=intervallo, auto_adjust=False, prepost=False, **finestra)
            if df is not None and len(df):
                df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
                df.index = pd.to_datetime(df.index).tz_convert(TZ_NY)
                df.index.name = "ts"
                return df
            return pd.DataFrame()
        except Exception as e:
            print(f"      tentativo {tentativo + 1} fallito: {e}")
            time.sleep(5)
    return pd.DataFrame()


def unisci_e_salva(nome, intervallo, nuovo):
    f = CARTELLA / f"{nome}_{intervallo}.csv"
    if f.exists():
        vecchio = pd.read_csv(f, index_col="ts")
        vecchio.index = pd.to_datetime(vecchio.index, utc=True).tz_convert(TZ_NY)
        tutto = pd.concat([vecchio, nuovo])
    else:
        tutto = nuovo
    if len(tutto) == 0:
        print(f"   {nome} {intervallo:>3s}: nessun dato ricevuto (riprova piu' tardi)")
        return
    tutto = tutto[~tutto.index.duplicated(keep="last")].sort_index()
    tutto.index.name = "ts"
    tutto.to_csv(f)
    giorni = tutto.index.normalize().nunique()
    print(f"   {nome} {intervallo:>3s}: {len(tutto):6d} barre, {giorni} giorni, dal {tutto.index.min():%Y-%m-%d} al {tutto.index.max():%Y-%m-%d}")


def main():
    CARTELLA.mkdir(parents=True, exist_ok=True)
    print("Scarico VIX e VXN da Yahoo Finance (gratis)...")
    for nome, simbolo in SIMBOLI.items():
        unisci_e_salva(nome, "60m", scarica(simbolo, "60m", period="730d"))
        unisci_e_salva(nome, "5m", scarica(simbolo, "5m", period="60d"))
        oggi = datetime.now()
        blocchi = []
        for k in range(0, 28, 7):           # 1 minuto: Yahoo ne da' al massimo 7 giorni per richiesta
            fine = oggi - timedelta(days=k)
            blocchi.append(scarica(simbolo, "1m", start=(fine - timedelta(days=7)).strftime("%Y-%m-%d"),
                                   end=(fine + timedelta(days=1)).strftime("%Y-%m-%d")))
            time.sleep(1)
        blocchi = [b for b in blocchi if len(b)]
        unisci_e_salva(nome, "1m", pd.concat(blocchi) if blocchi else pd.DataFrame(columns=["open", "high", "low", "close"]))
    print(f"\nFatto. I file sono in {CARTELLA}")


if __name__ == "__main__":
    main()
