"""
Script 60 — Grafici 3D dei risultati "volume profile"

Tre superfici (expectancy in R, piano grigio = zero):
- Test A: timeframe/modo stop  x  RR
- Test B: zona  x  RR
- Test C: variante+tipo  x  RR

Output: data/grafico_3d_vp.html (si apre nel browser, interattivo)
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_INPUT  = CARTELLA_DATI / "trade_vp.parquet"
FILE_OUTPUT = CARTELLA_DATI / "grafico_3d_vp.html"


def superficie(fig, df, colonna_x, riga, col, titolo):
    if df.empty:
        return
    piv = df.pivot_table(index="rr", columns=colonna_x, values="pnl_R", aggfunc="mean")
    cnt = df.pivot_table(index="rr", columns=colonna_x, values="pnl_R", aggfunc="count")
    x = [str(c) for c in piv.columns]
    y = [str(i) for i in piv.index]
    z = piv.values
    hover = [[f"{colonna_x}: {x[j]}<br>RR: {y[i]}<br>Expectancy: {z[i, j]:+.3f} R<br>N: {int(cnt.values[i, j])}"
              for j in range(len(x))] for i in range(len(y))]
    fig.add_trace(go.Surface(x=x, y=y, z=z, text=hover, hoverinfo="text",
                             colorscale="RdYlGn", cmid=0, showscale=(riga == 1 and col == 1),
                             colorbar=dict(title="Exp (R)")), row=riga, col=col)
    fig.add_trace(go.Surface(x=x, y=y, z=np.zeros_like(z), showscale=False, opacity=0.3,
                             colorscale=[[0, "gray"], [1, "gray"]], hoverinfo="skip"), row=riga, col=col)
    print(f"\n{titolo}\n{piv.round(3).to_string()}")


def main():
    df = pd.read_parquet(FILE_INPUT)
    print(f"Caricati {len(df)} trade simulati.")

    a = df[df["test"] == "A_vwap"].copy()
    a["tf_modo"] = "M" + a["tf"].astype(str) + "_" + a["modo_stop"]
    b = df[df["test"] == "B_zone_poc"].copy()
    c = df[df["test"] == "C_coincidenza"].copy()
    c["var_tipo"] = c["variante"].astype(str) + "_" + c["tipo"].astype(str)

    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "surface"}] * 3],
                        subplot_titles=("A: VWAP (TF/modo stop x RR)",
                                        "B: zone VA (zona x RR)",
                                        "C: coincidenza (variante+tipo x RR)"))
    superficie(fig, a, "tf_modo", 1, 1, "TEST A — expectancy (R) per TF/modo stop x RR")
    superficie(fig, b, "zona", 1, 2, "TEST B — expectancy (R) per zona x RR")
    superficie(fig, c, "var_tipo", 1, 3, "TEST C — expectancy (R) per variante/tipo x RR")

    fig.update_layout(title="Expectancy (R) — test volume profile NQ", height=650, width=1800)
    fig.write_html(FILE_OUTPUT)
    print(f"\nGrafico salvato in: {FILE_OUTPUT}")
    fig.show()


if __name__ == "__main__":
    main()
