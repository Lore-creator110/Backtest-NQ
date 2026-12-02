"""
Script 66 — Limit order sul livello del big trade (senza trigger)

Regole:
- big trade >= SIZE (60; variante 100) il cui prezzo sta DENTRO IL CORPO della candela (M1; variante M5)
  che lo contiene. Direzione congruente al lato aggressore: B (buy) -> limit LONG, A (sell) -> limit SHORT.
- l'ordine si piazza alla chiusura della candela del big trade e resta valido fino alle 22:00;
  si richiede che la candela abbia chiuso dal lato giusto del livello (long: close > livello).
- fill: il prezzo deve passare OLTRE il livello di almeno 1 tick (long: low <= livello - 1 tick).
- stop: 2 tick oltre l'estremo della candela del big trade (long: sotto il low).
- invalidazione: prima del fill, una candela che CHIUDE oltre l'estremo della candela del big trade
  (long: close < low della candela) cancella l'ordine.
- rientro: se lo stop viene preso ma quella candela chiude dal lato giusto del livello (long: close > livello),
  si rientra a market alla chiusura di quella candela con stop 2 tick sotto la sua wick. Una volta sola.
- target: RR 1.5 / 2 / 3 sul rischio dell'entry corrente. Uscita forzata 22:00.
- frizioni: limit senza slippage; market/rientro 1 tick; stop 2 tick; target 1 tick; 5 $ round trip.

Contesto IVB (15:30-16:00): bias = prima chiusura M5 con corpo oltre l'IVB dopo le 16:00 (script 02).
Per ogni setup si registra: prima/dopo la bias, con/contro bias. "Senza IVB" = tutti; "con IVB" = dopo
la bias e nella sua direzione.

Output: data/bigtrade_limit_trade.parquet, data/output_bigtrade_limit.txt
"""

import numpy as np
import pandas as pd
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_M1 = CARTELLA_DATI / "NQ_M1_2024-06-01_2025-06-01.csv"
FILE_BT = CARTELLA_DATI / "big_trades_anno.parquet"
OUT_TRADE = CARTELLA_DATI / "bigtrade_limit_trade.parquet"
OUT_SETUP = CARTELLA_DATI / "bigtrade_limit_setup.parquet"

T_SESS_INI, T_IVB_FIN, T_FINE = "15:30", "16:00", "22:00"
TICK = 0.25
BUF_TICK, SLIP_MKT, SLIP_STOP, SLIP_TGT = 2, 1, 2, 1
COMM, USD_PT = 5.0, 20.0
RR = [1.5, 2.0, 3.0]
SOGLIE = [60, 100]
TFS = [1, 5]


def carica_m1():
    df = pd.read_csv(FILE_M1, usecols=["ts_event", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("Europe/Rome")
    df = df.set_index("ts").sort_index().drop(columns="ts_event")
    return df[~df.index.duplicated(keep="last")]


def bias_giornaliera(m1):
    """Replica dello script 02: IVB 15:30-16:00, bias = prima M5 con corpo oltre, fino alle 22:30."""
    m5 = m1.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    out = {}
    for g, d in m5.groupby(m5.index.date):
        ivb = d[(d.index.time >= pd.Timestamp(T_SESS_INI).time()) & (d.index.time < pd.Timestamp(T_IVB_FIN).time())]
        if ivb.empty:
            continue
        hi, lo = ivb.high.max(), ivb.low.min()
        post = d[(d.index.time >= pd.Timestamp(T_IVB_FIN).time()) & (d.index.time <= pd.Timestamp("22:30").time())]
        b, bt = None, pd.NaT
        for ts, c in post.iterrows():
            if min(c.open, c.close) > hi:
                b, bt = "long", ts + pd.Timedelta(minutes=5); break
            if max(c.open, c.close) < lo:
                b, bt = "short", ts + pd.Timedelta(minutes=5); break
        out[g] = (b, bt, hi, lo)
    return out


def setups(m1, bt, tf, soglia):
    """Un setup per (candela, lato, livello): big trade sul corpo, chiusura dal lato giusto."""
    bars = m1 if tf == 1 else m1.resample(f"{tf}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    b = bt[(bt["size"] >= soglia)].copy()
    b = b[(b.index.time >= pd.Timestamp(T_SESS_INI).time()) & (b.index.time < pd.Timestamp(T_FINE).time())]
    b["bar"] = b.index.floor(f"{tf}min")
    b = b.join(bars, on="bar", how="inner")
    cmin, cmax = b[["open", "close"]].min(axis=1), b[["open", "close"]].max(axis=1)
    b = b[(b.price >= cmin) & (b.price <= cmax)]
    b["direzione"] = np.where(b.side == "B", "long", "short")
    # (nessun filtro sulla chiusura: i due gruppi effort/assorbito vengono confrontati)
    # EFFORT: lato del big trade concorde con il colore della candela (buy su candela verde, sell su rossa)
    # ASSORBITO: lato contrario al colore della candela
    b["tipo"] = np.where(((b.direzione == "long") & (b.close > b.open)) | ((b.direzione == "short") & (b.close < b.open)),
                         "effort", "assorbito")
    s = b.groupby(["bar", "direzione", "price"]).agg(size=("size", "sum"), n_bt=("size", "size"),
                                                     high=("high", "first"), low=("low", "first"),
                                                     open=("open", "first"), close=("close", "first"),
                                                     tipo=("tipo", "first")).reset_index()
    s["corpo"] = (s.close - s.open).abs()
    s["range"] = s.high - s.low
    s["tf"] = tf; s["soglia"] = soglia
    s["t_ordine"] = s["bar"] + pd.Timedelta(minutes=tf)
    return s


def simula(s, m1, rr):
    d, L = s.direzione, s.price
    sgn = 1 if d == "long" else -1
    estremo = s.low if d == "long" else s.high
    stop = estremo - sgn * BUF_TICK * TICK
    fine = pd.Timestamp.combine(s.t_ordine.date(), pd.Timestamp(T_FINE).time()).tz_localize("Europe/Rome")
    bars = m1.loc[s.t_ordine:fine]
    if bars.empty:
        return None
    stato = "attesa"
    entry = R = target = None
    rientrato = False
    esito, exit_p, exit_t = "non_eseguito", None, None
    for ts, c in bars.iterrows():
        if stato == "attesa":
            # invalidazione: chiusura oltre l'estremo della candela del big trade
            if sgn * (c.close - estremo) < 0:
                esito = "invalidato"; break
            tocca = (c.low <= L - TICK) if d == "long" else (c.high >= L + TICK)
            if not tocca:
                continue
            entry = L; R = sgn * (entry - stop); target = entry + sgn * rr * R
            stato = "in_trade"; t_fill = ts
            # stessa candela: stop e/o target
        # in trade (anche la candela del fill)
        hit_stop = (c.low <= stop) if d == "long" else (c.high >= stop)
        hit_tgt = (c.high >= target) if d == "long" else (c.low <= target)
        if hit_stop:
            chiude_bene = sgn * (c.close - L) > 0
            if chiude_bene and not rientrato:
                # perdita sul primo tentativo, poi rientro a market alla chiusura
                perdita1 = -(R + SLIP_STOP * TICK) / R
                rientrato = True
                entry = c.close + sgn * SLIP_MKT * TICK
                nuovo_estremo = c.low if d == "long" else c.high
                stop = nuovo_estremo - sgn * BUF_TICK * TICK
                R2 = sgn * (entry - stop)
                if R2 <= 0:
                    esito, exit_p, exit_t = "stop", stop, ts; break
                target = entry + sgn * rr * R2
                R_pre, R = R, R2
                continue
            esito, exit_p, exit_t = "stop", stop - sgn * SLIP_STOP * TICK, ts; break
        if hit_tgt:
            esito, exit_p, exit_t = "target", target - sgn * SLIP_TGT * TICK, ts; break
    if stato == "attesa":
        return dict(esito=esito, rientro=False)
    if esito == "non_eseguito":  # fill ma ne' stop ne' target: chiusura 22:00
        esito, exit_p, exit_t = "no_result", bars.close.iloc[-1], bars.index[-1]
    pnl_pt = sgn * (exit_p - entry)
    pnl_R = pnl_pt / R
    usd = pnl_pt * USD_PT - COMM
    if rientrato:
        pnl_R += perdita1          # somma in R del primo tentativo (perso) e del rientro
        usd += perdita1 * R_pre * USD_PT - COMM
    return dict(esito=esito, rientro=rientrato, entry=entry, stop=stop, R_punti=R, t_fill=t_fill,
                exit_time=exit_t, pnl_R=pnl_R, pnl_usd=usd,
                minuti_attesa=(t_fill - s.t_ordine).total_seconds() / 60)


def stat(df):
    if len(df) == 0:
        return None
    w = (df.esito == "target").mean() * 100
    g = df.loc[df.pnl_R > 0, "pnl_R"].sum(); l = df.loc[df.pnl_R < 0, "pnl_R"].sum()
    eq = df.sort_values("t_fill").pnl_R.cumsum()
    return dict(n=len(df), win=round(w, 1), exp=round(df.pnl_R.mean(), 3), pnl=round(df.pnl_R.sum(), 1),
                pf=round(g / abs(l), 2) if l else np.inf, dd=round((eq - eq.cummax()).min(), 1))


def tab(df, chiavi, titolo, out):
    rows = []
    for k, g in df.groupby(chiavi, dropna=False):
        s = stat(g)
        if s:
            rows.append(dict(zip(chiavi, k if isinstance(k, tuple) else (k,)), **s))
    out.append(f"\n=== {titolo} ===")
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        out.append(pd.DataFrame(rows).to_string(index=False))


def main():
    m1 = carica_m1()
    bt = pd.read_parquet(FILE_BT).set_index("ts_event")
    bias = bias_giornaliera(m1)
    out = []

    tutti_setup, trades = [], []
    for tf in TFS:
        for soglia in SOGLIE:
            S = setups(m1, bt, tf, soglia)
            for _, s in S.iterrows():
                g = s.t_ordine.date()
                b, btime, hi, lo = bias.get(g, (None, pd.NaT, np.nan, np.nan))
                dopo = pd.notna(btime) and s.t_ordine >= btime
                ctx = "pre_bias" if not dopo else ("con_bias" if b == s.direzione else "contro_bias")
                base = dict(tf=tf, soglia=soglia, data=g, t_ordine=s.t_ordine, direzione=s.direzione,
                            livello=s.price, size=s.size, contesto=ctx, bias=b, tipo=s.tipo,
                            corpo=s.corpo, corpo_pct=(s.corpo / s.range if s.range > 0 else 0),
                            ora=s.t_ordine.hour, dentro_ivb=(lo <= s.price <= hi) if pd.notna(hi) else False)
                tutti_setup.append(base)
                for rr in RR:
                    r = simula(s, m1, rr)
                    if r is None:
                        continue
                    trades.append(dict(base, rr=rr, **r))
    T = pd.DataFrame(trades)
    T.to_parquet(OUT_TRADE)
    pd.DataFrame(tutti_setup).to_parquet(OUT_SETUP)

    E = T[T.esito.isin(["target", "stop", "no_result"])]  # solo eseguiti
    out.append(f"Setup totali (per tf x soglia): {len(tutti_setup)}")
    out.append("\nEsito degli ordini (RR 2, per tf/soglia):")
    out.append(T[T.rr == 2].groupby(["tf", "soglia"]).esito.value_counts(normalize=True).round(3).unstack().to_string())
    out.append("\nTempo di attesa del fill (minuti, mediana) per tf/soglia:")
    out.append(E[E.rr == 2].groupby(["tf", "soglia"]).minuti_attesa.median().round(0).to_string())
    out.append(f"\nQuota di trade con rientro (RR 2): {E[E.rr == 2].rientro.mean()*100:.1f}%")

    tab(E, ["tf", "soglia", "tipo", "rr"], "EFFORT vs ASSORBITO: per candela di riferimento / soglia / RR", out)
    ef = E[E.tipo == "effort"]
    tab(ef, ["tf", "soglia", "rr", "contesto"], "SOLO EFFORT: per contesto IVB", out)
    tab(ef, ["tf", "soglia", "rr", "direzione"], "SOLO EFFORT: per direzione", out)
    tab(ef[(ef.rr == 2)], ["tf", "soglia", "rientro"], "SOLO EFFORT RR 2: con e senza rientro", out)
    ef1 = ef[(ef.tf == 1) & (ef.soglia == 60) & (ef.rr == 2)].copy()
    ef1["corpo_bucket"] = pd.cut(ef1.corpo_pct, [0, 0.4, 0.6, 0.8, 1.0], labels=["<40%", "40-60%", "60-80%", ">80%"])
    tab(ef1, ["corpo_bucket"], "SOLO EFFORT RR 2 M1 60: per corpo/range della candela (quanto risultato ha prodotto)", out)
    ef1["attesa"] = pd.cut(ef1.minuti_attesa, [-1, 0, 5, 15, 1000], labels=["subito", "1-5 min", "6-15", ">15"])
    tab(ef1, ["attesa", "contesto"], "SOLO EFFORT RR 2 M1 60: tempo di attesa del fill x contesto", out)
    tab(ef1, ["contesto", "direzione"], "SOLO EFFORT RR 2 M1 60: contesto x direzione", out)
    tab(E, ["tf", "soglia", "rr"], "SENZA IVB: tutti i setup, per candela di riferimento / soglia / RR", out)
    tab(E, ["tf", "soglia", "rr", "direzione"], "SENZA IVB: per direzione", out)
    tab(E, ["tf", "soglia", "rr", "contesto"], "CONTESTO IVB: prima della bias / con bias / contro bias", out)
    con = E[E.contesto == "con_bias"]
    tab(con, ["tf", "soglia", "rr"], "CON IVB: solo dopo la bias e nella sua direzione", out)
    tab(E[(E.rr == 2)], ["tf", "soglia", "dentro_ivb"], "RR 2: livello del big trade dentro o fuori l'IVB", out)
    tab(E[(E.rr == 2) & (E.tf == 1) & (E.soglia == 60)], ["contesto", "ora"], "RR 2, M1, >=60: per contesto e ora", out)
    tab(E[(E.rr == 2) & (E.tf == 1) & (E.soglia == 60)], ["rientro"], "RR 2, M1, >=60: trade con e senza rientro", out)
    E2 = E.copy(); E2["mese"] = pd.to_datetime(E2.data).dt.strftime("%Y-%m")
    tab(E2[(E2.rr == 2) & (E2.tf == 1) & (E2.soglia == 60)], ["contesto", "mese"], "RR 2, M1, >=60: mensile per contesto", out)
    E2["bucket_R"] = pd.cut(E2.R_punti, [0, 10, 20, 35, 1000], labels=["<10 pt", "10-20", "20-35", ">35"])
    tab(E2[(E2.rr == 2) & (E2.tf == 1) & (E2.soglia == 60)], ["bucket_R"], "RR 2, M1, >=60: per ampiezza dello stop", out)

    testo = "\n".join(out)
    (CARTELLA_DATI / "output_bigtrade_limit.txt").write_text(testo, encoding="utf-8")
    print(testo)


if __name__ == "__main__":
    main()
