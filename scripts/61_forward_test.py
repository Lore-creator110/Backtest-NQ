"""
Script 61 - Forward test giornaliero delle tre configurazioni scelte        (versione 2, novembre 2026)

Che cosa fa
-----------
Processa le sessioni di New York non ancora nel registro:
1. scarica da Databento i trade e le barre M1 della sessione (una sola volta: cache in data/forward/)
2. ricostruisce il footprint M1 e il profilo della sessione (POC / VAH / VAL)
3. costruisce barre M1/M2/M3 con POC di candela e VWAP ancorato all'apertura di ieri
   (solo barre delle due sessioni NY, overnight escluso - come nel backtest)
4. cerca i trigger delle tre configurazioni e simula il trade
5. salva SUBITO la sessione in data/forward_log.csv e aggiorna data/forward_report.txt

Configurazioni monitorate (stesse regole e frizioni del backtest, script 56-59):
  CFG1  VWAP di ieri, M3, pattern POC a 3 candele, RR 3, entry da 90 minuti dopo l'apertura (le 17:00)
  CFG2  Retest del bordo della VA di ieri, solo long, M2, RR 2
  CFG3  Retest del bordo della VA di ieri, solo long, M1+M2+M3, RR 2

Perche' la versione 2
---------------------
La prima versione scriveva il risultato solo alla fine: se veniva interrotta a meta' (finestra chiusa,
PC spento) non restava traccia di niente. Dal 27 ottobre 2026 non era piu' riuscita a finire. Ora:
- ogni sessione viene salvata appena finita: un'interruzione non fa perdere il lavoro gia' fatto
- lo script scrive da solo in data/forward_run.log, riga per riga: si vede sempre dove e' arrivato
- puo' girare senza finestra (run_forward.bat lo lancia in background)
- al massimo MAX_SESSIONI sessioni e MAX_USD dollari per esecuzione; il resto alla volta successiva
- prima di scaricare chiede a Databento fino a che ora ha i dati (le ultime 24 ore non sono disponibili)
- ogni download ha un tempo massimo: se la rete si blocca lo script si chiude e riprova la volta dopo
- la sessione segue l'orologio di New York (9:30-16:00): di norma 15:30-22:00 italiane, 14:30-21:00
  nelle settimane in cui l'ora legale americana e quella europea non coincidono

Uso
---
  python scripts/61_forward_test.py                  sessioni mancanti (al massimo MAX_SESSIONI), avanzamento a video
  python scripts/61_forward_test.py --tutte          tutte le mancanti in una volta (mostra il costo e chiede conferma)
  python scripts/61_forward_test.py --da 2026-11-16  lascia perdere le sessioni mancanti prima di quella data
  python scripts/61_forward_test.py 2026-10-06       una data precisa
  python scripts/61_forward_test.py --automatico     come lo lancia l'Utilita' di pianificazione (nessuna domanda)

Richiede databento_key.txt nella cartella del progetto, con la API key (una riga). Non condividere quel file.
"""

import json
import os
import sys
import threading
import time as _time
import traceback
import warnings
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", FutureWarning)

# === CONFIGURAZIONE ===

BASE          = Path(__file__).resolve().parent.parent
CARTELLA_DATI = BASE / "data"
CARTELLA_FWD  = CARTELLA_DATI / "forward"
FILE_KEY      = BASE / "databento_key.txt"
FILE_LOG      = CARTELLA_DATI / "forward_log.csv"
FILE_REPORT   = CARTELLA_DATI / "forward_report.txt"
FILE_RUN_LOG  = CARTELLA_DATI / "forward_run.log"
FILE_STATO    = CARTELLA_DATI / "forward_stato.json"
FILE_BLOCCO   = CARTELLA_DATI / "forward.lock"

PRIMA_SESSIONE_FORWARD = date(2026, 9, 1)   # da dove parte il registro se vuoto
MAX_SESSIONI = 5            # sessioni nuove per esecuzione (ogni sessione costa circa 0,3 $ di dati)
MAX_USD = 2.50              # spesa massima stimata per esecuzione
TEMPO_MAX_DOWNLOAD = 240    # secondi: oltre, il download e' considerato bloccato
MINUTI_BLOCCO = 30          # un'altra esecuzione partita da meno di cosi' viene rispettata

TZ_NY, TZ_IT = "America/New_York", "Europe/Rome"
APERTURA_NY, CHIUSURA_NY = time(9, 30), time(16, 0)
MINUTI_MIN_CFG1 = 90        # CFG1 entra da 90 minuti dopo l'apertura (le 17:00 italiane in regime normale)

TICK_SIZE = 0.25
PCT_VA = 0.70
TOL_ZONA = 5.0

BUFFER_TICK = {5: 2, 3: 4, 2: 6, 1: 8}
SLIP_ENTRY_TICKS, SLIP_STOP_TICKS, SLIP_TARGET_TICKS = 1, 2, 1
COMM_USD_RT, USD_PER_POINT = 5.0, 20.0

CONFIG = {
    "CFG1_vwap_M3_rr3_h17": dict(rr=3.0),
    "CFG2_bordo_long_M2_rr2": dict(rr=2.0),
    "CFG3_bordo_long_allTF_rr2": dict(rr=2.0),
}
COLONNE = ["config", "data", "prev_data", "regime", "open_sess", "prev_poc", "prev_vah", "prev_val",
           "trigger_time", "tf", "direzione", "entry", "stop", "target", "R_punti", "esito",
           "exit_time", "exit_price", "pnl_punti", "pnl_R", "pnl_usd"]
SENZA_TRIGGER, SENZA_DATI, SALTATA = "(nessun trigger)", "(senza dati)", "(saltata)"


# === ORARI ===

def sessione(giorno):
    """Inizio e fine della sessione di New York di `giorno`, in ora italiana."""
    ini = pd.Timestamp.combine(giorno, APERTURA_NY).tz_localize(TZ_NY).tz_convert(TZ_IT)
    fin = pd.Timestamp.combine(giorno, CHIUSURA_NY).tz_localize(TZ_NY).tz_convert(TZ_IT)
    return ini, fin


def giorno_feriale_precedente(d):
    p = d - timedelta(days=1)
    while p.weekday() >= 5:
        p -= timedelta(days=1)
    return p


# === REGISTRO DELL'ESECUZIONE (video + file, riga per riga) ===

class Registro:
    """Tutto quello che lo script stampa finisce subito sia a video (se c'e' una finestra)
    sia in data/forward_run.log. Cosi' un'interruzione lascia sempre scritto dov'era arrivato."""

    def __init__(self, percorso):
        self.video = sys.__stdout__ if sys.__stdout__ is not None else None
        self.file = None
        for _ in range(10):                      # OneDrive a volte tiene il file occupato per qualche secondo
            try:
                self.file = open(percorso, "a", encoding="cp1252", errors="replace")
                break
            except OSError:
                _time.sleep(3)

    def write(self, testo):
        for dest in (self.video, self.file):
            if dest is None:
                continue
            try:
                dest.write(testo)
                dest.flush()
            except Exception:
                pass
        return len(testo)

    def flush(self):
        pass


class TempoScaduto(Exception):
    pass


def con_tempo_massimo(funzione, secondi, descrizione):
    """Esegue funzione() ma non aspetta piu' di `secondi`: una connessione morta non blocca tutto."""
    esito = {}

    def lavoro():
        try:
            esito["valore"] = funzione()
        except BaseException as e:               # l'errore viene riportato a chi ha chiamato
            esito["errore"] = e

    t = threading.Thread(target=lavoro, daemon=True)
    t.start()
    t.join(secondi)
    if t.is_alive():
        raise TempoScaduto(descrizione)
    if "errore" in esito:
        raise esito["errore"]
    return esito["valore"]


def scrivi_stato(**campi):
    try:
        stato = json.loads(FILE_STATO.read_text(encoding="utf-8")) if FILE_STATO.exists() else {}
    except Exception:
        stato = {}
    stato.update(campi)
    try:
        FILE_STATO.write_text(json.dumps(stato, indent=1, default=str), encoding="utf-8")
    except Exception:
        pass


# === DATI ===

class Dati:
    """Accesso a Databento con cache su disco, stima del costo e controllo di disponibilita'."""

    def __init__(self):
        self.client = None
        self.fine_disponibile = None     # ultimo istante per cui Databento ha i dati (UTC)
        self.spesa = 0.0                 # dollari stimati spesi in questa esecuzione

    def collega(self):
        if self.client is not None:
            return
        import databento as db
        self.client = db.Historical(FILE_KEY.read_text().strip())
        try:
            r = con_tempo_massimo(lambda: self.client.metadata.get_dataset_range(dataset="GLBX.MDP3"), 60, "intervallo disponibile")
            fine = r.get("end") if isinstance(r, dict) else None
            if fine and len(str(fine)) > 10:
                self.fine_disponibile = pd.Timestamp(fine).tz_convert("UTC")
                print(f"  Databento ha i dati fino alle {self.fine_disponibile.tz_convert(TZ_IT):%H:%M del %d/%m/%Y} (ora italiana)")
        except TempoScaduto:
            raise
        except Exception as e:
            print(f"  (non riesco a leggere l'intervallo disponibile: {type(e).__name__}; provo comunque)")

    def disponibile(self, giorno):
        """La sessione di `giorno` e' gia' scaricabile per intero?"""
        if self.fine_disponibile is None:
            return True
        _, fin = sessione(giorno)
        return fin.tz_convert("UTC") + pd.Timedelta(minutes=1) <= self.fine_disponibile

    def in_cache(self, giorno):
        """Footprint e barre M1 gia' su disco e allineati all'apertura di New York."""
        f_fp, f_m1 = CARTELLA_FWD / f"fp_{giorno}.parquet", CARTELLA_FWD / f"m1_{giorno}.parquet"
        if not (f_fp.exists() and f_m1.exists()):
            return False
        try:
            m1 = pd.read_parquet(f_m1)
            return len(m1) > 0 and abs((m1.index[0] - sessione(giorno)[0]).total_seconds()) <= 300
        except Exception:
            return False

    def _scarica(self, schema, start, end):
        costo = float("nan")
        try:
            costo = float(con_tempo_massimo(lambda: self.client.metadata.get_cost(
                dataset="GLBX.MDP3", symbols=["NQ.c.0"], schema=schema, stype_in="continuous", start=start, end=end),
                60, f"costo {schema}"))
        except TempoScaduto:
            raise
        except Exception:
            pass
        df = con_tempo_massimo(lambda: self.client.timeseries.get_range(
            dataset="GLBX.MDP3", symbols=["NQ.c.0"], schema=schema, stype_in="continuous", start=start, end=end).to_df(),
            TEMPO_MAX_DOWNLOAD, f"download {schema}")
        if costo == costo:
            self.spesa += costo
        return df, costo

    def carica(self, giorno):
        """Ritorna (footprint, barre M1) della sessione, da cache o da Databento.
        Ritorna "non_disponibile" se i dati non ci sono ancora, None se quel giorno non ha dati."""
        CARTELLA_FWD.mkdir(parents=True, exist_ok=True)
        f_fp, f_m1 = CARTELLA_FWD / f"fp_{giorno}.parquet", CARTELLA_FWD / f"m1_{giorno}.parquet"
        if self.in_cache(giorno):
            return pd.read_parquet(f_fp), pd.read_parquet(f_m1)
        self.collega()
        if not self.disponibile(giorno):
            return "non_disponibile"
        ini, fin = sessione(giorno)
        start, end = ini.tz_convert("UTC"), fin.tz_convert("UTC")
        try:
            # barre M1 (file piccolo): servono open/close esatti; +1 minuto per includere la barra di chiusura
            m1, c1 = self._scarica("ohlcv-1m", start, end + pd.Timedelta(minutes=1))
            tr, c2 = self._scarica("trades", start, end)
        except TempoScaduto:
            raise
        except Exception as e:
            testo = f"{type(e).__name__}: {str(e)[:160]}"
            if "unavailable_range" in testo or "license" in testo.lower():
                return "non_disponibile"
            print(f"  {giorno}: download fallito ({testo})")
            return "errore"
        if len(m1) == 0 or len(tr) == 0:
            return None
        m1 = m1[["open", "high", "low", "close", "volume"]]
        m1.index = m1.index.tz_convert(TZ_IT)
        m1.index.name = "ts"
        tr = tr[["price", "size", "side"]]
        tr = tr[tr["side"].isin(["A", "B"])].copy()
        tr.index = tr.index.tz_convert(TZ_IT)
        tr.index.name = "ts"
        tr["bar_m1"] = tr.index.floor("1min")
        tr["price_level"] = (tr["price"] / TICK_SIZE).round() * TICK_SIZE
        tr["volume_buy"] = np.where(tr["side"] == "B", tr["size"], 0).astype("int64")
        tr["volume_sell"] = np.where(tr["side"] == "A", tr["size"], 0).astype("int64")
        fp = tr.groupby(["bar_m1", "price_level"]).agg(
            volume_buy=("volume_buy", "sum"), volume_sell=("volume_sell", "sum")).reset_index()
        fp["volume"] = fp["volume_buy"] + fp["volume_sell"]
        for df, f in ((fp, f_fp), (m1, f_m1)):       # scrittura in due tempi: mai un file a meta'
            tmp = f.with_suffix(".tmp")
            df.to_parquet(tmp)
            os.replace(tmp, f)
        costo = sum(c for c in (c1, c2) if c == c)
        print(f"  {giorno}: scaricati {len(tr):,} trade e {len(m1)} barre M1 (costo stimato {costo:.2f} $)")
        return fp, m1


# === LOGICA DEI SETUP (identica agli script 57-59 e alla prima versione) ===

def value_area(prof):
    prof = prof.sort_index()
    lv, vol = prof.index.to_numpy(float), prof.to_numpy(float)
    i = int(np.argmax(vol)); lo = hi = i; acc = vol[i]; target = vol.sum() * PCT_VA
    while acc < target:
        v_lo = vol[lo - 1] if lo > 0 else -1.0
        v_hi = vol[hi + 1] if hi < len(vol) - 1 else -1.0
        if v_lo < 0 and v_hi < 0:
            break
        if v_hi >= v_lo:
            hi += 1; acc += vol[hi]
        else:
            lo -= 1; acc += vol[lo]
    return lv[i], lv[hi], lv[lo]


def barre_da_footprint(fp, tf):
    """POC (livello con piu' volume) per barra del timeframe tf, dal footprint M1."""
    g = fp.assign(bar=fp["bar_m1"].dt.floor(f"{tf}min"))
    prof = g.groupby(["bar", "price_level"])["volume"].sum().reset_index()
    poc = prof.loc[prof.groupby("bar")["volume"].idxmax()].set_index("bar")["price_level"].rename("poc")
    return poc


def barre_ohlc(m1, tf):
    return m1.resample(f"{tf}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"])


# === LOGICA DEI SETUP (identica agli script 57-59) ===

def pattern_poc(df, tf):
    ts = df.index.to_series()
    contigue = (ts - ts.shift(2)) == pd.Timedelta(minutes=2 * tf)
    p1, p2 = df["poc"].shift(1), df["poc"].shift(2)
    df = df.copy()
    df["pat_long"] = contigue & (df["poc"] > p1) & (df["poc"] > p2)
    df["pat_short"] = contigue & (df["poc"] < p1) & (df["poc"] < p2)
    df["pat_low"] = pd.concat([df["low"], df["low"].shift(1), df["low"].shift(2)], axis=1).min(axis=1)
    df["pat_high"] = pd.concat([df["high"], df["high"].shift(1), df["high"].shift(2)], axis=1).max(axis=1)
    return df


def zona(estremo, vah, val, regime):
    bordo, opposto = (vah, val) if regime == "sopra" else (val, vah)
    if abs(estremo - bordo) <= TOL_ZONA:
        return "bordo"
    if abs(estremo - opposto) <= TOL_ZONA:
        return "opposto"
    if val + TOL_ZONA < estremo < vah - TOL_ZONA:
        return "dentro"
    return None


def dedup(trig, tf):
    """Scarta i pattern sovrapposti: nuovo trigger solo se almeno 3 candele dopo il precedente."""
    out, ultimo = [], None
    for t in trig:
        if ultimo is not None and (t["trigger_time"] - ultimo) < pd.Timedelta(minutes=3 * tf):
            continue
        ultimo = t["trigger_time"]; out.append(t)
    return out


def trigger_cfg1(b3, regime, ini):
    direz = {"sopra": "long", "sotto": "short"}.get(regime)
    if direz is None or b3["vwap"].isna().all():
        return []
    df = pattern_poc(b3, 3)
    touch = (df["low"] <= df["vwap"]) & (df["high"] >= df["vwap"])
    touch3 = touch | touch.shift(1).fillna(False) | touch.shift(2).fillna(False)
    ok = touch3 & (df["pat_long"] if direz == "long" else df["pat_short"])
    out = []
    for ts, r in df[ok].iterrows():
        stop_ref = r["pat_low"] if direz == "long" else r["pat_high"]
        out.append(dict(trigger_time=ts, tf=3, direzione=direz, close=r["close"], stop_ref=stop_ref))
    out = dedup(out, 3)
    return [t for t in out if t["trigger_time"] >= ini + pd.Timedelta(minutes=MINUTI_MIN_CFG1)]


def trigger_bordo_long(b, tf, regime, vah, val):
    if regime != "sopra":
        return []
    df = pattern_poc(b, tf)
    out = []
    for ts, r in df[df["pat_long"]].iterrows():
        if zona(r["pat_low"], vah, val, regime) == "bordo":
            out.append(dict(trigger_time=ts, tf=tf, direzione="long", close=r["close"], stop_ref=r["pat_low"]))
    return dedup(out, tf)


def simula(t, m1, rr, fin):
    tf, direz = t["tf"], t["direzione"]
    buf = BUFFER_TICK[tf] * TICK_SIZE
    se, ss, st = SLIP_ENTRY_TICKS * TICK_SIZE, SLIP_STOP_TICKS * TICK_SIZE, SLIP_TARGET_TICKS * TICK_SIZE
    if direz == "long":
        entry = t["close"] + se; stop = t["stop_ref"] - buf; R = entry - stop; target = entry + rr * R
    else:
        entry = t["close"] - se; stop = t["stop_ref"] + buf; R = stop - entry; target = entry - rr * R
    if R <= 0:
        return None
    bars = m1.loc[t["trigger_time"] + pd.Timedelta(minutes=tf): fin]
    if len(bars) == 0:
        return None
    hi, lo, cl = bars["high"].to_numpy(), bars["low"].to_numpy(), bars["close"].to_numpy()
    if direz == "long":
        i_t = np.flatnonzero(hi >= target); i_s = np.flatnonzero(lo <= stop)
    else:
        i_t = np.flatnonzero(lo <= target); i_s = np.flatnonzero(hi >= stop)
    i_t = i_t[0] if len(i_t) else None; i_s = i_s[0] if len(i_s) else None
    if i_s is not None and (i_t is None or i_s <= i_t):
        esito, i_x = "stop", i_s; exit_p = stop - ss if direz == "long" else stop + ss
    elif i_t is not None:
        esito, i_x = "target", i_t; exit_p = target - st if direz == "long" else target + st
    else:
        esito, i_x = "no_result", len(bars) - 1; exit_p = cl[-1]
    pnl = (exit_p - entry) if direz == "long" else (entry - exit_p)
    return dict(entry=round(entry, 2), stop=round(stop, 2), target=round(target, 2), R_punti=round(R, 2),
                esito=esito, exit_time=bars.index[i_x], exit_price=round(exit_p, 2),
                pnl_punti=round(pnl, 2), pnl_R=round(pnl / R, 3),
                pnl_usd=round(pnl * USD_PER_POINT - COMM_USD_RT, 2))


# === UNA GIORNATA ===

def processa(giorno, ieri, fp_i, m1_i, fp_o, m1_o):
    ini, fin = sessione(giorno)
    poc, vah, val = value_area(fp_i.groupby("price_level")["volume"].sum())
    open_sess = m1_o["open"].iloc[0]
    regime = "sopra" if open_sess > vah else "sotto" if open_sess < val else "dentro"

    # VWAP: sessione di ieri + sessione di oggi, overnight escluso
    m1 = pd.concat([m1_i, m1_o])
    tp = (m1["high"] + m1["low"] + m1["close"]) / 3
    vwap = (tp * m1["volume"]).cumsum() / m1["volume"].cumsum().replace(0, np.nan)
    m1_o = m1_o.copy(); m1_o["vwap"] = vwap.loc[m1_o.index]

    barre = {}
    for tf in (1, 2, 3):
        b = barre_ohlc(m1_o, tf).join(barre_da_footprint(fp_o, tf), how="left")
        b["vwap"] = m1_o["vwap"].resample(f"{tf}min", label="left", closed="left").last()
        barre[tf] = b[b["poc"].notna()]

    info = dict(data=giorno, prev_data=ieri, regime=regime, open_sess=open_sess,
                prev_poc=poc, prev_vah=vah, prev_val=val)
    righe = []
    for nome, t in [("CFG1_vwap_M3_rr3_h17", x) for x in trigger_cfg1(barre[3], regime, ini)] + \
                   [("CFG2_bordo_long_M2_rr2", x) for x in trigger_bordo_long(barre[2], 2, regime, vah, val)] + \
                   [("CFG3_bordo_long_allTF_rr2", x) for tf in (1, 2, 3)
                    for x in trigger_bordo_long(barre[tf], tf, regime, vah, val)]:
        res = simula(t, m1_o, CONFIG[nome]["rr"], fin)
        if res is None:
            continue
        righe.append(dict(config=nome, **info, trigger_time=t["trigger_time"], tf=t["tf"],
                          direzione=t["direzione"], **res))
    return info, righe


# === REGISTRO DEI RISULTATI ===

def leggi_log():
    if not FILE_LOG.exists():
        return pd.DataFrame(columns=COLONNE)
    log = pd.read_csv(FILE_LOG)
    log["data"] = pd.to_datetime(log["data"]).dt.date
    return log


def salva_sessione(giorno, righe):
    """Aggiunge (o sostituisce) le righe di una sessione nel registro, subito e senza file a meta'."""
    log = leggi_log()
    log = log[log["data"] != giorno]
    nuovo = pd.DataFrame(righe)
    tutto = nuovo if log.empty else pd.concat([log, nuovo], ignore_index=True)
    tutto = tutto.reindex(columns=COLONNE)
    tutto["data"] = pd.to_datetime(tutto["data"]).dt.date
    tutto = tutto.sort_values("data", kind="stable")
    tmp = FILE_LOG.with_suffix(".tmp")
    tutto.to_csv(tmp, index=False)
    os.replace(tmp, FILE_LOG)


def scrivi_report(giorni_nuovi):
    df = leggi_log()
    if df.empty:
        return ""
    veri = df[~df["config"].isin([SENZA_DATI, SALTATA])]
    righe = [f"FORWARD TEST — aggiornato al {max(veri['data'])}  ({veri['data'].nunique()} sessioni)", ""]
    for g in (giorni_nuovi or [max(veri["data"])]):
        del_giorno = df[df["data"] == g]
        if del_giorno.empty:
            continue
        r0 = del_giorno.iloc[0]
        if r0["config"] == SENZA_DATI:
            righe += [f"{g}  nessun dato su Databento (festivo o scadenza del contratto)", ""]
            continue
        if r0["config"] == SALTATA:
            righe += [f"{g}  saltata: la sessione precedente non ha dati (cambio di contratto o festivo)", ""]
            continue
        righe.append(f"{g}  apertura {str(r0['regime']).upper()} la VA di ieri "
                     f"(VAH {r0['prev_vah']:.2f} / VAL {r0['prev_val']:.2f}, open {r0['open_sess']:.2f})")
        trade = del_giorno[del_giorno["config"].isin(list(CONFIG))]
        if trade.empty:
            righe.append("  nessun trigger")
        for _, r in trade.iterrows():
            righe.append(f"  {r['config']:<28} {str(r['trigger_time'])[11:16]} {r['direzione']:<5} "
                         f"entry {r['entry']:.2f} stop {r['stop']:.2f} -> {r['esito']:<9} {r['pnl_R']:+.2f} R")
        righe.append("")
    righe.append("TOTALI DAL " + str(min(veri["data"])))
    for cfg in CONFIG:
        g = df[df["config"] == cfg]
        if g.empty:
            righe.append(f"  {cfg:<28} 0 trade"); continue
        wr = (g["esito"] == "target").mean() * 100
        righe.append(f"  {cfg:<28} {len(g):>3} trade  win rate {wr:5.1f}%  "
                     f"expectancy {g['pnl_R'].mean():+.3f} R  totale {g['pnl_R'].sum():+.1f} R ({g['pnl_usd'].sum():+.0f} USD)")
    testo = "\n".join(righe)
    FILE_REPORT.write_text(testo, encoding="utf-8")
    return testo


# === MAIN ===

def sessioni_da_fare(fino_a, da=None):
    """Sessioni feriali dopo l'ultima registrata, piu' quelle gia' registrate ma scaricate con
    l'orario sbagliato (settimane con l'ora legale sfasata: vanno rifatte una volta)."""
    log = leggi_log()
    fatte = set(log["data"])
    ultima = max(fatte) if fatte else PRIMA_SESSIONE_FORWARD - timedelta(days=1)
    out = []
    if da is None:
        for d in sorted(fatte):
            f_m1 = CARTELLA_FWD / f"m1_{d}.parquet"
            if sessione(d)[0].strftime("%H:%M") != "15:30" and f_m1.exists():
                try:
                    primo = pd.read_parquet(f_m1).index[0]
                    if abs((primo - sessione(d)[0]).total_seconds()) > 300:
                        out.append(d)
                except Exception:
                    pass
    d = ultima + timedelta(days=1)
    while d <= fino_a:
        if d.weekday() < 5 and d not in fatte and (da is None or d >= da):
            out.append(d)
        d += timedelta(days=1)
    return out


def blocco_attivo():
    try:
        return FILE_BLOCCO.exists() and (_time.time() - FILE_BLOCCO.stat().st_mtime) < MINUTI_BLOCCO * 60
    except OSError:
        return False


def main():
    argomenti = sys.argv[1:]
    automatico = "--automatico" in argomenti
    tutte = "--tutte" in argomenti
    da = None
    if "--da" in argomenti:
        da = date.fromisoformat(argomenti[argomenti.index("--da") + 1])
    data_singola = next((date.fromisoformat(a) for a in argomenti
                         if len(a) == 10 and a[4] == "-" and (not argomenti.index(a) or argomenti[argomenti.index(a) - 1] != "--da")), None)

    registro = Registro(FILE_RUN_LOG)
    sys.stdout = sys.stderr = registro
    adesso = datetime.now()
    print(f"===== {adesso:%d/%m/%Y %H:%M:%S} ===== forward test v2{' (automatico)' if automatico else ''}")

    if blocco_attivo():
        print("Un'altra esecuzione e' partita da poco: questa si ferma qui.")
        return
    FILE_BLOCCO.write_text(f"{os.getpid()} {adesso:%Y-%m-%d %H:%M:%S}")
    scrivi_stato(ultimo_avvio=f"{adesso:%Y-%m-%d %H:%M:%S}", esito="in corso", messaggio="")

    esito, messaggio, fatte_ora = "ok", "", []
    dati = Dati()
    try:
        giorni = [data_singola] if data_singola else sessioni_da_fare(date.today(), da)
        if not giorni:
            print("Nessuna sessione nuova da processare.")
        else:
            print(f"Sessioni mancanti: {len(giorni)}  (dal {giorni[0]} al {giorni[-1]})")
            limite = None if (tutte or data_singola) else MAX_SESSIONI
            if tutte and not automatico and sys.stdin is not None and sys.stdin.isatty():
                print(f"Costo stimato: circa {0.3 * len(giorni):.1f} $ di dati Databento ({len(giorni)} sessioni x ~0,3 $).")
                if input("Procedo? (s/n) ").strip().lower() != "s":
                    print("Annullato.")
                    giorni = []
            for g in giorni:
                if limite is not None and len(fatte_ora) >= limite:
                    print(f"Raggiunto il limite di {limite} sessioni per esecuzione: le altre alla prossima.")
                    break
                if limite is not None and dati.spesa >= MAX_USD:
                    print(f"Raggiunto il limite di spesa per esecuzione ({MAX_USD:.2f} $): le altre alla prossima.")
                    break
                ieri = giorno_feriale_precedente(g)
                oggi_d = dati.carica(g)
                if isinstance(oggi_d, str):
                    if oggi_d == "non_disponibile":
                        print(f"  {g}: dati non ancora disponibili su Databento (servono 24 ore dalla chiusura). Riprovo alla prossima esecuzione.")
                    break                                        # errore o non disponibile: inutile insistere sulle successive
                if oggi_d is None:
                    salva_sessione(g, [dict(config=SENZA_DATI, data=g)])
                    fatte_ora.append(g)
                    print(f"  {g}: nessun dato (festivo o scadenza del contratto), segnata e saltata")
                    continue
                ieri_d = dati.carica(ieri)
                if isinstance(ieri_d, str):
                    print(f"  {g}: non riesco ad avere i dati di ieri ({ieri}): riprovo alla prossima esecuzione.")
                    break
                if ieri_d is None:
                    salva_sessione(g, [dict(config=SALTATA, data=g, prev_data=ieri)])
                    fatte_ora.append(g)
                    print(f"  {g}: saltata, la sessione precedente ({ieri}) non ha dati")
                    continue
                info, righe = processa(g, ieri, ieri_d[0], ieri_d[1], oggi_d[0], oggi_d[1])
                salva_sessione(g, righe if righe else [dict(config=SENZA_TRIGGER, **info)])
                fatte_ora.append(g)
                print(f"  {g}: regime {info['regime']}, {len(righe)} trigger  -> salvata")
        testo = scrivi_report(fatte_ora)
        if fatte_ora and testo:
            print("\n" + testo.replace("—", "-"))
        mancanti = sessioni_da_fare(date.today(), da) if not data_singola else []
        messaggio = (f"{len(fatte_ora)} sessioni nuove; spesa stimata {dati.spesa:.2f} $; ancora da fare: {len(mancanti)}")
        print(messaggio)
    except KeyboardInterrupt:
        esito, messaggio = "interrotto", "fermato a mano (Ctrl+C); il lavoro fatto e' salvato"
        print("Interrotto: le sessioni gia' fatte sono salvate, le altre alla prossima esecuzione.")
    except TempoScaduto as e:
        esito, messaggio = "tempo scaduto", f"bloccato su: {e}"
        print(f"TEMPO SCADUTO ({e}): la rete non risponde. Mi fermo; il lavoro fatto e' salvato.")
    except Exception as e:
        esito, messaggio = "errore", f"{type(e).__name__}: {str(e)[:200]}"
        print("ERRORE:\n" + traceback.format_exc())
    finally:
        log = leggi_log()
        scrivi_stato(ultima_fine=f"{datetime.now():%Y-%m-%d %H:%M:%S}", esito=esito, messaggio=messaggio,
                     sessioni_nuove=[str(g) for g in fatte_ora], spesa_stimata_usd=round(dati.spesa, 2),
                     ultima_sessione_nel_registro=str(max(log["data"])) if len(log) else None)
        try:
            FILE_BLOCCO.unlink()
        except OSError:
            pass
    if esito == "tempo scaduto":
        os._exit(3)                     # un thread di rete potrebbe essere ancora appeso: chiusura netta


if __name__ == "__main__":
    main()
