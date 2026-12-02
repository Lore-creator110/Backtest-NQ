"""
Script 14 - Backtest Big Trades esteso a più giorni di sessione
Riusa le funzioni del modulo 13_backtest_bigtrades.
"""

import pandas as pd
import importlib.util
from pathlib import Path

# Import dinamico del modulo 13 (nome con numero, non importabile normalmente)
spec = importlib.util.spec_from_file_location(
    "backtest_bt",
    Path(__file__).parent / "13_backtest_bigtrades.py"
)
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)


def analizza_giorno(df_completo, giorno):
    """
    Esegue l'intera pipeline di detection per un singolo giorno.
    Ritorna DataFrame dei trigger + statistiche diagnostiche.
    """
    print(f"\n{'='*60}")
    print(f"  GIORNO: {giorno}")
    print(f"{'='*60}")
    
    sessione = bt.filtra_sessione(df_completo, giorno)
    if len(sessione) < 1000:
        print(f"  Sessione troppo corta ({len(sessione)} trades), skip.")
        return pd.DataFrame()
    
    candele = bt.costruisci_candele_m1(sessione)
    snapshots = bt.genera_snapshot_dinamici(sessione, candele)
    candele_m5 = bt.costruisci_candele_m5(sessione)
    ivb_high, ivb_low, bias_df = bt.calcola_bias_serie(sessione, giorno, candele_m5)
    
    if bias_df is None:
        print("  Nessun bias generato, skip.")
        return pd.DataFrame()
    
    triggers = bt.rileva_trigger(sessione, candele, snapshots, bias_df)
    
    if len(triggers) > 0:
        triggers['giorno'] = giorno
    
    return triggers


if __name__ == "__main__":
    df = bt.carica_trades(bt.FILE_INPUT)
    
    # Giorni di trading nella settimana scaricata (lun-ven)
    giorni = [
        "2024-06-03",
        "2024-06-04",
        "2024-06-05",
        "2024-06-06",
        "2024-06-07",
    ]
    
    triggers_totali = []
    for g in giorni:
        try:
            tr = analizza_giorno(df, g)
            if len(tr) > 0:
                triggers_totali.append(tr)
        except Exception as e:
            print(f"  ERRORE su {g}: {e}")
    
    print(f"\n\n{'#'*60}")
    print(f"  RIEPILOGO SETTIMANA")
    print(f"{'#'*60}")
    
    if len(triggers_totali) == 0:
        print("\nNessun trigger trovato in tutta la settimana.")
    else:
        tutti = pd.concat(triggers_totali, ignore_index=True)
        print(f"\nTrigger totali: {len(tutti)}")
        print(f"\nTrigger per giorno:")
        print(tutti.groupby('giorno').size())
        print(f"\nTrigger per bias:")
        print(tutti['bias'].value_counts())
        print(f"\nTrigger per tipo di zona:")
        print(f"  Su zona delta forte:  {tutti['zona_delta'].sum()}")
        print(f"  Su VAH/VAL:           {tutti['zona_valval'].sum()}")
        print(f"  Su entrambe:          {(tutti['zona_delta'] & tutti['zona_valval']).sum()}")
        
        # Salva su CSV
        output_path = bt.CARTELLA_DATI / "trigger_settimana.csv"
        tutti.to_csv(output_path, index=False)
        print(f"\nTrigger salvati in: {output_path}")