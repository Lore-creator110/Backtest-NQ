"""
Script 08 — Download tick NQ per 1 anno completo

Scarica i trade del periodo 2024-06-01 -> 2025-06-01 (allineato alle barre M1).
Schema 'trades' come per settembre.
"""

import databento as db
from pathlib import Path

# === CONFIGURAZIONE ===

API_KEY = "db-9QUjtneXSH6bPCTGGdbPcxcccxpbU"

DATA_INIZIO = "2024-08-01"
DATA_FINE   = "2025-06-01"

SIMBOLO = "NQ.c.0"

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_OUTPUT = CARTELLA_DATI / f"NQ_TRADES_{DATA_INIZIO}_{DATA_FINE}.dbn.zst"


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
    print(f"Costo stimato: ${costo:.4f}")

    record_count = client.metadata.get_record_count(
        dataset="GLBX.MDP3",
        symbols=[SIMBOLO],
        schema="trades",
        stype_in="continuous",
        start=DATA_INIZIO,
        end=DATA_FINE,
    )
    print(f"Numero record stimato: {record_count:,}")

    print(f"\nDimensione file attesa: ~{record_count * 0.000008:.0f} MB compressi.")

    risposta = input("\nProcedere con il download? (s/n): ").strip().lower()
    if risposta != "s":
        print("Download annullato.")
        return

    print("\nDownload in corso (puo' richiedere 5-15 minuti, sii paziente)...")
    CARTELLA_DATI.mkdir(exist_ok=True)

    client.timeseries.get_range(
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


if __name__ == "__main__":
    main()