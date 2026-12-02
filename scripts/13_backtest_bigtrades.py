"""
Script 13 - Backtest Big Trades su Wick + Delta Profile + VAH/VAL
Fase attuale: setup + caricamento dati + costruzione volume/delta profile statico
"""

import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIGURAZIONE ===

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_INPUT = CARTELLA_DATI / "NQ_TRADES_2024-06-01_2024-06-08.csv"

# Sessione da analizzare (orario italiano 15:30 - 21:00)
# Giugno = UTC+2 (ora legale italiana), quindi in UTC: 13:30 - 19:00
SESSIONE_START_UTC = "13:30"
SESSIONE_END_UTC = "19:00"

TICK_SIZE = 0.25

# === CARICAMENTO DATI ===

def carica_trades(file_path):
    """Carica il CSV dei trades e prepara il dataframe."""
    print(f"Caricamento {file_path.name}...")
    
    df = pd.read_csv(
        file_path,
        usecols=['ts_event', 'side', 'price', 'size']
    )
    
    df['ts_event'] = pd.to_datetime(df['ts_event'], format='ISO8601', utc=True)
    df = df.sort_values('ts_event').reset_index(drop=True)
    
    print(f"Caricati {len(df):,} trades")
    print(f"Periodo: dal {df['ts_event'].min()} al {df['ts_event'].max()}")
    print(f"Distribuzione side:\n{df['side'].value_counts()}")
    
    return df


def filtra_sessione(df, giorno):
    """Filtra i trade di un singolo giorno di sessione (orario italiano 15:30-21:00)."""
    start = pd.Timestamp(f"{giorno} {SESSIONE_START_UTC}", tz='UTC')
    end = pd.Timestamp(f"{giorno} {SESSIONE_END_UTC}", tz='UTC')
    
    mask = (df['ts_event'] >= start) & (df['ts_event'] < end)
    sessione = df[mask].copy().reset_index(drop=True)
    
    print(f"\nSessione {giorno}: {len(sessione):,} trades tra {start} e {end}")
    
    return sessione


# === COSTRUZIONE VOLUME/DELTA PROFILE ===

def costruisci_profile(sessione):
    """
    Costruisce il volume/delta profile aggregato della sessione.
    Ritorna DataFrame con colonne: price_bin, volume, buy_vol, sell_vol, delta
    """
    df = sessione.copy()
    
    df['price_bin'] = (df['price'] / TICK_SIZE).round() * TICK_SIZE
    df['buy_vol'] = np.where(df['side'] == 'A', df['size'], 0)
    df['sell_vol'] = np.where(df['side'] == 'B', df['size'], 0)
    
    profile = df.groupby('price_bin').agg(
        volume=('size', 'sum'),
        buy_vol=('buy_vol', 'sum'),
        sell_vol=('sell_vol', 'sum')
    ).reset_index()
    
    profile['delta'] = profile['buy_vol'] - profile['sell_vol']
    profile = profile.sort_values('price_bin', ascending=False).reset_index(drop=True)
    
    return profile


def calcola_poc_vah_val(profile, value_area_pct=0.70):
    """
    Calcola POC (Point of Control), VAH (Value Area High) e VAL (Value Area Low).
    """
    poc_idx = profile['volume'].idxmax()
    poc_price = profile.loc[poc_idx, 'price_bin']
    poc_volume = profile.loc[poc_idx, 'volume']
    
    volume_totale = profile['volume'].sum()
    target_volume = volume_totale * value_area_pct
    
    prof_sorted = profile.sort_values('price_bin').reset_index(drop=True)
    poc_pos = prof_sorted[prof_sorted['price_bin'] == poc_price].index[0]
    
    idx_low = poc_pos
    idx_high = poc_pos
    va_volume = prof_sorted.loc[poc_pos, 'volume']
    
    while va_volume < target_volume:
        vol_up = prof_sorted.loc[idx_high + 1, 'volume'] if idx_high + 1 < len(prof_sorted) else 0
        vol_down = prof_sorted.loc[idx_low - 1, 'volume'] if idx_low - 1 >= 0 else 0
        
        if vol_up == 0 and vol_down == 0:
            break
        
        if vol_up >= vol_down:
            idx_high += 1
            va_volume += vol_up
        else:
            idx_low -= 1
            va_volume += vol_down
    
    val_price = prof_sorted.loc[idx_low, 'price_bin']
    vah_price = prof_sorted.loc[idx_high, 'price_bin']
    
    return {
        'poc': poc_price,
        'poc_volume': int(poc_volume),
        'vah': vah_price,
        'val': val_price,
        'va_volume_pct': va_volume / volume_totale
    }
# === PROFILE DINAMICO (SNAPSHOT PER CANDELA M1) ===

# Configurazione classificazione bin
DELTA_SOGLIA_ASSOLUTA = 10   # bin verde forte se delta >= +10, viola forte se delta <= -10

# Warm-up per il detector (non per il profile, che parte da 15:30)
DETECTOR_START_UTC = "13:45"


def costruisci_candele_m1(sessione):
    """
    Aggrega i trade in candele M1.
    Ritorna DataFrame con: minute (timestamp), open, high, low, close, volume
    """
    df = sessione.copy()
    df['minute'] = df['ts_event'].dt.floor('1min')
    
    candele = df.groupby('minute').agg(
        open=('price', 'first'),
        high=('price', 'max'),
        low=('price', 'min'),
        close=('price', 'last'),
        volume=('size', 'sum')
    ).reset_index()
    
    return candele


def genera_snapshot_dinamici(sessione, candele):
    """
    Costruisce il profile dinamico: per ogni minuto della sessione, uno snapshot
    del profile cumulativo fino alla fine di quel minuto.
    
    Ritorna: dict {timestamp_minuto: snapshot}
    dove snapshot = {
        'profile': DataFrame con colonne price_bin, volume, buy_vol, sell_vol, delta
        'poc': float,
        'vah': float,
        'val': float,
        'delta_soglia_verde': float,  # sopra questo delta → verde forte
        'delta_soglia_viola': float,  # sotto questo delta → viola forte
    }
    """
    df = sessione.copy()
    df['price_bin'] = (df['price'] / TICK_SIZE).round() * TICK_SIZE
    df['buy_vol'] = np.where(df['side'] == 'A', df['size'], 0)
    df['sell_vol'] = np.where(df['side'] == 'B', df['size'], 0)
    df['minute'] = df['ts_event'].dt.floor('1min')
    
    # Stato cumulativo del profile: dict {price_bin: {volume, buy_vol, sell_vol}}
    stato = {}
    snapshots = {}
    
    minuti_sessione = candele['minute'].tolist()
    
    for minuto in minuti_sessione:
        # Trade di questo minuto
        trades_minuto = df[df['minute'] == minuto]
        
        # Aggiornamento incrementale dello stato
        for _, row in trades_minuto.iterrows():
            pb = row['price_bin']
            if pb not in stato:
                stato[pb] = {'volume': 0, 'buy_vol': 0, 'sell_vol': 0}
            stato[pb]['volume'] += row['size']
            stato[pb]['buy_vol'] += row['buy_vol']
            stato[pb]['sell_vol'] += row['sell_vol']
        
        # Costruisci snapshot dal stato corrente
        if not stato:
            continue
        
        profile_snap = pd.DataFrame([
            {'price_bin': pb, 'volume': v['volume'], 'buy_vol': v['buy_vol'], 
             'sell_vol': v['sell_vol'], 'delta': v['buy_vol'] - v['sell_vol']}
            for pb, v in stato.items()
        ])
        profile_snap = profile_snap.sort_values('price_bin', ascending=False).reset_index(drop=True)
        
        # POC / VAH / VAL
        try:
            metriche = calcola_poc_vah_val(profile_snap)
        except (IndexError, KeyError):
            continue
        
        # Soglie delta estremo (percentile 10/90) sui bin con volume >= soglia
        # Soglia delta assoluta (fissa)
        delta_soglia_verde = DELTA_SOGLIA_ASSOLUTA
        delta_soglia_viola = -DELTA_SOGLIA_ASSOLUTA

        snapshots[minuto] = {
            'profile': profile_snap,
            'poc': metriche['poc'],
            'vah': metriche['vah'],
            'val': metriche['val'],
            'delta_soglia_verde': delta_soglia_verde,
            'delta_soglia_viola': delta_soglia_viola,
        }
    
    return snapshots
# === BIAS IVB ===

IVB_START_UTC = "13:30"    # inizio range IVB (15:30 italiane)
IVB_END_UTC = "14:00"      # fine range IVB (16:00 italiane)


def calcola_range_ivb(sessione, giorno):
    """
    Calcola il range IVB (high/low tra 15:30 e 16:00 ora italiana).
    Ritorna (ivb_high, ivb_low) oppure (None, None) se dati insufficienti.
    """
    start = pd.Timestamp(f"{giorno} {IVB_START_UTC}", tz='UTC')
    end = pd.Timestamp(f"{giorno} {IVB_END_UTC}", tz='UTC')
    
    mask = (sessione['ts_event'] >= start) & (sessione['ts_event'] < end)
    trades_ivb = sessione[mask]
    
    if len(trades_ivb) == 0:
        return None, None
    
    ivb_high = trades_ivb['price'].max()
    ivb_low = trades_ivb['price'].min()
    
    return ivb_high, ivb_low


def costruisci_candele_m5(sessione):
    """
    Aggrega i trade in candele M5.
    Ritorna DataFrame con: minute (timestamp inizio candela), open, high, low, close, volume
    """
    df = sessione.copy()
    df['minute'] = df['ts_event'].dt.floor('5min')
    
    candele = df.groupby('minute').agg(
        open=('price', 'first'),
        high=('price', 'max'),
        low=('price', 'min'),
        close=('price', 'last'),
        volume=('size', 'sum')
    ).reset_index()
    
    return candele


def calcola_bias_serie(sessione, giorno, candele_m5):
    """
    Calcola la serie temporale del bias IVB per la sessione.
    Il bias si aggiorna a ogni chiusura M5 con corpo oltre il range IVB (opzione Y).
    
    Ritorna DataFrame con colonne: minute, bias
    - bias = 'LONG', 'SHORT', o None (nessuna rottura ancora avvenuta)
    - Il bias vale a partire dalla chiusura M5 in cui è stato generato
    """
    ivb_high, ivb_low = calcola_range_ivb(sessione, giorno)
    
    if ivb_high is None:
        print(f"ATTENZIONE: nessun dato IVB per {giorno}")
        return None, None, None
    
    # Bias attivo solo dopo la fine del range IVB (16:00 italiane / 14:00 UTC)
    ivb_end_ts = pd.Timestamp(f"{giorno} {IVB_END_UTC}", tz='UTC')
    
    bias_serie = []
    bias_corrente = None
    
    for _, candela in candele_m5.iterrows():
        # La candela M5 va da candela['minute'] a candela['minute'] + 5min
        # La rottura si valuta alla CHIUSURA della candela
        close_time = candela['minute'] + pd.Timedelta(minutes=5)
        
        # Ignora candele che chiudono prima o dentro il range IVB
        if close_time <= ivb_end_ts:
            bias_serie.append({'minute': candela['minute'], 'bias': None})
            continue
        
        body_min = min(candela['open'], candela['close'])
        body_max = max(candela['open'], candela['close'])
        
        # Verifica rottura al rialzo (corpo interamente sopra IVB_high)
        if body_min > ivb_high:
            bias_corrente = 'LONG'
        # Verifica rottura al ribasso (corpo interamente sotto IVB_low)
        elif body_max < ivb_low:
            bias_corrente = 'SHORT'
        # Altrimenti mantiene il bias precedente
        
        bias_serie.append({'minute': candela['minute'], 'bias': bias_corrente})
    
    bias_df = pd.DataFrame(bias_serie)
    
    return ivb_high, ivb_low, bias_df


def bias_al_minuto(bias_df, timestamp_m1):
    """
    Restituisce il bias attivo a un dato timestamp M1.
    Il bias attivo è quello dell'ultima candela M5 chiusa prima o al momento del timestamp.
    """
    if bias_df is None or len(bias_df) == 0:
        return None
    
    # Trova l'ultima candela M5 che ha chiuso prima o all'apertura del minuto M1
    # Una candela M5 con 'minute' = T chiude a T+5min
    # Il bias è disponibile per l'M1 a partire da T+5min
    bias_disponibili = bias_df[bias_df['minute'] + pd.Timedelta(minutes=5) <= timestamp_m1]
    
    if len(bias_disponibili) == 0:
        return None
    
    return bias_disponibili.iloc[-1]['bias']
# === DETECTOR TRIGGER ===

BIG_TRADE_MIN_SIZE = 50           # size minima per essere considerato "big trade"
TOLLERANZA_VAH_VAL_TICK = 1       # tolleranza in tick per considerare prezzo "su VAH/VAL"
TOLLERANZA_VAH_VAL = TOLLERANZA_VAH_VAL_TICK * TICK_SIZE


def rileva_trigger(sessione, candele_m1, snapshots, bias_df):
    """
    Versione con contatori di debug per capire dove si perdono i trigger.
    """
    detector_start_ts = pd.Timestamp(f"{candele_m1.iloc[0]['minute'].strftime('%Y-%m-%d')} {DETECTOR_START_UTC}", tz='UTC')
    
    df = sessione.copy()
    df['minute'] = df['ts_event'].dt.floor('1min')
    df['price_bin'] = (df['price'] / TICK_SIZE).round() * TICK_SIZE
    
    triggers = []
    
    # === CONTATORI DIAGNOSTICI ===
    cnt_candele_valutate = 0
    cnt_bias_attivo = 0
    cnt_snapshot_valido = 0
    cnt_ha_big_trade = 0
    cnt_ha_big_contrario = 0
    cnt_big_su_wick = 0
    cnt_zona_delta = 0
    cnt_zona_valval = 0
    cnt_trigger_finali = 0
    
    for _, candela in candele_m1.iterrows():
        minuto = candela['minute']
        
        if minuto < detector_start_ts:
            continue
        cnt_candele_valutate += 1
        
        bias = bias_al_minuto(bias_df, minuto)
        if bias is None:
            continue
        cnt_bias_attivo += 1
        
        minuto_precedente = minuto - pd.Timedelta(minutes=1)
        if minuto_precedente not in snapshots:
            continue
        snap = snapshots[minuto_precedente]
        
        if snap['delta_soglia_verde'] is None or snap['delta_soglia_viola'] is None:
            continue
        cnt_snapshot_valido += 1
        
        trades_candela = df[df['minute'] == minuto]
        big_trades = trades_candela[trades_candela['size'] >= BIG_TRADE_MIN_SIZE]
        
        if len(big_trades) == 0:
            continue
        cnt_ha_big_trade += 1
        
        side_richiesto = 'B' if bias == 'LONG' else 'A'
        big_trades_contrari = big_trades[big_trades['side'] == side_richiesto]
        
        if len(big_trades_contrari) == 0:
            continue
        cnt_ha_big_contrario += 1
        
        body_min = min(candela['open'], candela['close'])
        body_max = max(candela['open'], candela['close'])
        
        found_wick = False
        found_zona_delta = False
        found_zona_valval = False
        
        for _, bt in big_trades_contrari.iterrows():
            prezzo_bt = bt['price']
            
            if bias == 'LONG':
                if prezzo_bt >= body_min:
                    continue
                found_wick = True
                zona_delta_ok = False
                zona_valval_ok = False
                bin_price = round(prezzo_bt / TICK_SIZE) * TICK_SIZE
                prof = snap['profile']
                riga = prof[prof['price_bin'] == bin_price]
                if len(riga) > 0 and riga.iloc[0]['delta'] <= snap['delta_soglia_viola']:
                    zona_delta_ok = True
                    found_zona_delta = True
                if abs(prezzo_bt - snap['val']) <= TOLLERANZA_VAH_VAL:
                    zona_valval_ok = True
                    found_zona_valval = True
            else:  # SHORT
                if prezzo_bt <= body_max:
                    continue
                found_wick = True
                zona_delta_ok = False
                zona_valval_ok = False
                bin_price = round(prezzo_bt / TICK_SIZE) * TICK_SIZE
                prof = snap['profile']
                riga = prof[prof['price_bin'] == bin_price]
                if len(riga) > 0 and riga.iloc[0]['delta'] >= snap['delta_soglia_verde']:
                    zona_delta_ok = True
                    found_zona_delta = True
                if abs(prezzo_bt - snap['vah']) <= TOLLERANZA_VAH_VAL:
                    zona_valval_ok = True
                    found_zona_valval = True
            
            if not (zona_delta_ok or zona_valval_ok):
                continue
            
            triggers.append({
                'minuto': minuto,
                'bias': bias,
                'prezzo_bt': prezzo_bt,
                'size_bt': bt['size'],
                'side_bt': bt['side'],
                'ts_bt': bt['ts_event'],
                'candela_open': candela['open'],
                'candela_high': candela['high'],
                'candela_low': candela['low'],
                'candela_close': candela['close'],
                'zona_delta': zona_delta_ok,
                'zona_valval': zona_valval_ok,
                'vah_snap': snap['vah'],
                'val_snap': snap['val'],
                'poc_snap': snap['poc'],
            })
            cnt_trigger_finali += 1
        
        if found_wick:
            cnt_big_su_wick += 1
        if found_zona_delta:
            cnt_zona_delta += 1
        if found_zona_valval:
            cnt_zona_valval += 1
    
    
    
    # === STAMPA DIAGNOSTICA ===
    print("\n--- DIAGNOSTICA DETECTOR ---")
    print(f"Candele valutate (dopo detector_start):      {cnt_candele_valutate}")
    print(f"  di cui con bias attivo:                     {cnt_bias_attivo}")
    print(f"    di cui con snapshot valido:               {cnt_snapshot_valido}")
    print(f"      di cui con big trade >=50:              {cnt_ha_big_trade}")
    print(f"        di cui con big trade CONTRARIO:       {cnt_ha_big_contrario}")
    print(f"          di cui con big su wick contraria:   {cnt_big_su_wick}")
    print(f"            di cui in zona delta forte:       {cnt_zona_delta}")
    print(f"            di cui su VAH/VAL:                {cnt_zona_valval}")
    print(f"TRIGGER FINALI (delta OR valval):             {cnt_trigger_finali}")
    print("----------------------------")
    
    return pd.DataFrame(triggers)
# === MAIN ===

if __name__ == "__main__":
    df = carica_trades(FILE_INPUT)
    sessione = filtra_sessione(df, "2024-06-03")
    
    print("\n=== COSTRUZIONE CANDELE M1 ===")
    candele = costruisci_candele_m1(sessione)
    print(f"Candele M1: {len(candele)}")
    
    print("\n=== GENERAZIONE SNAPSHOT DINAMICI ===")
    snapshots = genera_snapshot_dinamici(sessione, candele)
    print(f"Snapshot: {len(snapshots)}")
    
    print("\n=== BIAS IVB ===")
    candele_m5 = costruisci_candele_m5(sessione)
    ivb_high, ivb_low, bias_df = calcola_bias_serie(sessione, "2024-06-03", candele_m5)
    print(f"IVB: [{ivb_low}, {ivb_high}]")
    bias_attivi = bias_df[bias_df['bias'].notna()]
    if len(bias_attivi) > 0:
        print(f"Primo bias: {bias_attivi.iloc[0]['bias']} da {bias_attivi.iloc[0]['minute']}")
    
    print("\n=== RILEVAMENTO TRIGGER ===")
    triggers = rileva_trigger(sessione, candele, snapshots, bias_df)
    print(f"\nTrigger totali trovati: {len(triggers)}")
    
    if len(triggers) > 0:
        print(f"\nTrigger per bias:")
        print(triggers['bias'].value_counts())
        print(f"\nTrigger per tipo di zona:")
        print(f"  Su zona delta forte:  {triggers['zona_delta'].sum()}")
        print(f"  Su VAH/VAL:           {triggers['zona_valval'].sum()}")
        print(f"  Su entrambe:          {(triggers['zona_delta'] & triggers['zona_valval']).sum()}")
        
        print(f"\nDettaglio dei primi 10 trigger:")
        print(triggers[['minuto', 'bias', 'prezzo_bt', 'size_bt', 'side_bt', 
                        'candela_low', 'candela_high', 'zona_delta', 'zona_valval']].head(10).to_string())