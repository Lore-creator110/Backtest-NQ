"""
Script 04 — Download tick NQ da Databento (MBP-1)

Scarica i trade con bid/ask al momento dell'esecuzione, necessari per
ricostruire il delta vero (volume aggressivo buy vs sell).

Schema scelto: 'trades' con join al book MBP-1 per ottenere il lato aggressore.
Usiamo lo schema 'mbp-1' che include trade events + best bid/ask aggiornati.
"""

import databento as db
from pathlib import Path

# === CONFIGURAZIONE ===

# La tua API key Databento
API_KEY = "db-9QUjtneXSH6bPCTGGdbPcxcccxpbU"

# Periodo da scaricare — partiamo con 1 mese per validare la pipeline
DATA_INIZIO = "2024-09-01"
DATA_FINE   = "2024-10-01"

# Simbolo continuous front month
SIMBOLO = "NQ.c.0"

# Cartella output
CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_OUTPUT = CARTELLA_DATI / f"NQ_TRADES_{DATA_INIZIO}_{DATA_FINE}.dbn.zst"


# === MAIN ===

def main():
    print("Connessione a Databento...")
    client = db.Historical(API_KEY)

    print(f"\nStima costo download tick NQ dal {DATA_INIZIO} al {DATA_FINE}...")
    costo = client.metadata.get_cost(
        dataset="GLBX.MDP3",
        symbols=[SIMBOLO],
        schema="trades",
        stype_in="continuous",
        start=DATA_INIZIO,
        end=DATA_FINE,
    )
    print(f"Costo stimato schema 'trades': ${costo:.4f}")

    # Stima anche dimensione record
    record_count = client.metadata.get_record_count(
        dataset="GLBX.MDP3",
        symbols=[SIMBOLO],
        schema="trades",
        stype_in="continuous",
        start=DATA_INIZIO,
        end=DATA_FINE,
    )
    print(f"Numero record stimato: {record_count:,}")

    risposta = input("\nProcedere con il download? (s/n): ").strip().lower()
    if risposta != "s":
        print("Download annullato.")
        return

    print("\nDownload in corso (puo' richiedere qualche minuto)...")
    CARTELLA_DATI.mkdir(exist_ok=True)

    dati = client.timeseries.get_range(
        dataset="GLBX.MDP3",
        symbols=[SIMBOLO],
        schema="trades",
        stype_in="continuous",
        start=DATA_INIZIO,
        end=DATA_FINE,
        path=str(FILE_OUTPUT),
    )

    print(f"\nDati salvati in: {FILE_OUTPUT}")
    print(f"Dimensione file: {FILE_OUTPUT.stat().st_size / 1024 / 1024:.2f} MB")
    print("\nNota: il file e' in formato DBN compresso (.dbn.zst).")
    print("Lo apriremo con lo script successivo per ricostruire il footprint.")


if __name__ == "__main__":
    main()