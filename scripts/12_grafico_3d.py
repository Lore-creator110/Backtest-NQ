"""
Script 12 — Grafico 3D delle stratificazioni
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

CARTELLA_DATI = Path(__file__).parent.parent / "data"
FILE_INPUT = CARTELLA_DATI / "trade_simulati_anno.parquet"
FILE_OUTPUT_HTML = CARTELLA_DATI / "grafico_3d_expectancy.html"


def main():
    df = pd.read_parquet(FILE_INPUT)
    print(f"Caricati {len(df)} trade.")

    df["delta_bucket"] = pd.cut(
        df["delta_pct"],
        bins=[13, 15, 17, 19],
        labels=["13-15", "15-17", "17-19"],
        include_lowest=True
    )

    pivot_exp = df.pivot_table(
        index="delta_bucket",
        columns="dev_std_tocco",
        values="pnl_R",
        aggfunc="mean",
        observed=True,
    )
    pivot_n = df.pivot_table(
        index="delta_bucket",
        columns="dev_std_tocco",
        values="pnl_R",
        aggfunc="count",
        observed=True,
    )

    col_order = [c for c in ["dn2", "dn1", "up1", "up2"] if c in pivot_exp.columns]
    pivot_exp = pivot_exp[col_order]
    pivot_n = pivot_n[col_order]

    print("\nExpectancy per cella (R/trade):")
    print(pivot_exp.round(3))
    print("\nNumero trade per cella:")
    print(pivot_n)

    x_labels = pivot_exp.columns.tolist()
    y_labels = [str(l) for l in pivot_exp.index.tolist()]
    z_values = pivot_exp.values

    hover_text = []
    for i, row_lab in enumerate(y_labels):
        riga_hover = []
        for j, col_lab in enumerate(x_labels):
            n = pivot_n.values[i, j]
            riga_hover.append(
                f"DevStd: {col_lab}<br>Delta%: {row_lab}<br>"
                f"Expectancy: {z_values[i,j]:.3f} R<br>N trade: {n}"
            )
        hover_text.append(riga_hover)

    fig = go.Figure(data=[
        go.Surface(
            x=x_labels,
            y=y_labels,
            z=z_values,
            text=hover_text,
            hoverinfo="text",
            colorscale="RdYlGn",
            cmid=0,
            colorbar=dict(title="Expectancy (R)"),
        )
    ])

    zero_plane = np.zeros_like(z_values)
    fig.add_trace(go.Surface(
        x=x_labels, y=y_labels, z=zero_plane,
        showscale=False, opacity=0.3,
        colorscale=[[0, "gray"], [1, "gray"]],
        hoverinfo="skip",
    ))

    fig.update_layout(
        title="Expectancy (R) per Dev Std x Delta% - 10 mesi NQ",
        scene=dict(
            xaxis_title="Dev Std toccata",
            yaxis_title="Delta% bucket",
            zaxis_title="Expectancy (R)",
        ),
        width=1000,
        height=700,
    )

    fig.write_html(FILE_OUTPUT_HTML)
    print(f"\nGrafico salvato in: {FILE_OUTPUT_HTML}")
    fig.show()


if __name__ == "__main__":
    main()