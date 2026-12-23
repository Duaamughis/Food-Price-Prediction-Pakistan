
"""
visualizations.py
Interactive and statistical charts for Pakistan Price Atlas.
All existing function names and arguments are preserved.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

import config


# --------------------------------------------------------- visual theme ----

COLORS = config.THEME

CHART_COLORS = [
    "#315C50",
    "#B28D50",
    "#718B78",
    "#9A765D",
    "#8C879C",
    "#A5A18C",
    "#526D75",
]

LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    margin=dict(l=18, r=18, t=65, b=45),
    font=dict(family="Arial, sans-serif", size=12, color=COLORS["text"]),
    title=dict(
        font=dict(size=17, color=COLORS["primary"]),
        x=0.02,
        xanchor="left",
    ),
    legend=dict(
        orientation="h",
        y=-0.22,
        x=0,
        bgcolor="rgba(255,255,255,0)",
        font=dict(size=11),
    ),
    hoverlabel=dict(
        bgcolor="#FFFFFF",
        bordercolor=COLORS["border"],
        font=dict(color=COLORS["text"], size=12),
    ),
    xaxis=dict(
        showgrid=False,
        showline=True,
        linecolor=COLORS["border"],
        ticks="outside",
        tickfont=dict(color=COLORS["muted"]),
        title_font=dict(color=COLORS["muted"]),
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="#EEECE6",
        zeroline=False,
        showline=False,
        tickfont=dict(color=COLORS["muted"]),
        title_font=dict(color=COLORS["muted"]),
    ),
)

sns.set_theme(
    style="whitegrid",
    font="sans-serif",
    rc={
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#E5E2D9",
        "grid.color": "#EEECE6",
        "text.color": "#252D29",
        "axes.labelcolor": "#747C75",
        "xtick.color": "#747C75",
        "ytick.color": "#747C75",
    },
)


def _fig(fig, title=None, height=420):
    """Apply the shared project chart theme."""
    fig.update_layout(
        **LAYOUT,
        height=height,
        **({"title": title} if title else {}),
    )
    return fig


# -------------------------------------------------------------- trends ----

def trend_lines(df, item, unit, cities):
    d = df[(df["item"] == item) & df["city"].isin(cities)]

    fig = px.line(
        d,
        x="date",
        y="price_std",
        color="city",
        markers=True,
        color_discrete_map=config.CITY_COLORS,
        labels={
            "price_std": f"PKR per {unit}",
            "date": "Week ending",
            "city": "City",
        },
    )

    fig.update_traces(line=dict(width=2.5), marker=dict(size=5))
    return _fig(fig, f"{item}: weekly price by city")


def trend_with_jumps(df, item, unit, city):
    d = df[
        (df["item"] == item) & (df["city"] == city)
    ].sort_values("date")

    city_color = config.CITY_COLORS.get(city, COLORS["primary"])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=d["date"],
            y=d["price_std"],
            mode="lines+markers",
            name="Observed price",
            line=dict(color=city_color, width=2.5),
            marker=dict(size=5),
        )
    )

    j = d[d["is_large_jump"]]

    fig.add_trace(
        go.Scatter(
            x=j["date"],
            y=j["price_std"],
            mode="markers",
            name="Large jump (>40%)",
            marker=dict(
                color=COLORS["gold"],
                size=11,
                symbol="diamond",
                line=dict(width=1, color="#FFFFFF"),
            ),
        )
    )

    fig.update_layout(
        yaxis_title=f"PKR per {unit}",
        xaxis_title="Week ending",
    )

    return _fig(fig, f"{item} in {city}: flagged weekly price changes")


def weekly_change_bars(df, item, cities):
    d = df[
        (df["item"] == item) & df["city"].isin(cities)
    ].copy()

    d["chg"] = d["weekly_change"] * 100

    fig = px.bar(
        d,
        x="date",
        y="chg",
        color="city",
        barmode="group",
        color_discrete_map=config.CITY_COLORS,
        labels={
            "chg": "Week-on-week change (%)",
            "date": "Week ending",
            "city": "City",
        },
    )

    fig.update_traces(marker_line_width=0, opacity=0.9)
    return _fig(fig, f"{item}: week-on-week percentage change")


def national_index(df, items, cities):
    """Average price relative to the first week (=100)."""

    d = df[
        df["item"].isin(items) & df["city"].isin(cities)
    ]

    w = (
        d.pivot_table(
            index="date",
            columns="item",
            values="price_std",
            aggfunc="mean",
        )
        .sort_index()
    )

    idx = w.div(w.iloc[0]).mul(100)

    fig = px.line(
        idx,
        color_discrete_sequence=CHART_COLORS,
        labels={
            "value": "Index (first week = 100)",
            "date": "Week ending",
            "item": "Commodity",
        },
    )

    fig.update_traces(line=dict(width=2.3))
    return _fig(fig, "Price index of selected commodities", 460)


# --------------------------------------------------------- comparison ----

def city_bar(avg_series, item, unit):
    s = avg_series.dropna().sort_values()

    fig = px.bar(
        x=s.index,
        y=s.values,
        color=s.index,
        color_discrete_map=config.CITY_COLORS,
        labels={
            "x": "City",
            "y": f"Average PKR per {unit}",
        },
        text=s.round(1),
    )

    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
        textfont=dict(color=COLORS["text"], size=11),
    )

    fig.update_layout(showlegend=False)
    return _fig(fig, f"Average {item} price by city")


def pct_diff_heatmap(pct_table, ref_label):
    t = pct_table.dropna(how="all")

    fig = px.imshow(
        t,
        color_continuous_scale=[
            "#B56D5C",
            "#E8D8B8",
            "#F7F5EF",
            "#B7C9B9",
            "#527B68",
        ],
        zmin=-30,
        zmax=30,
        aspect="auto",
        labels=dict(color="% difference"),
        text_auto=".1f",
    )

    return _fig(
        fig,
        f"% difference from {ref_label}",
        height=max(420, 26 * len(t) + 120),
    )


def city_index_lines(index_df):
    fig = px.line(
        index_df,
        color_discrete_map=config.CITY_COLORS,
        labels={
            "value": "Price level (5-city average = 100)",
            "date": "Week ending",
            "city": "City",
        },
    )

    fig.update_traces(line=dict(width=2.4))
    return _fig(fig, "Overall food price level by city")


def box_by_city(df, item, unit, cities):
    d = df[
        (df["item"] == item) & df["city"].isin(cities)
    ]

    fig = px.box(
        d,
        x="city",
        y="price_std",
        color="city",
        points="outliers",
        color_discrete_map=config.CITY_COLORS,
        labels={
            "price_std": f"PKR per {unit}",
            "city": "City",
        },
    )

    fig.update_layout(showlegend=False)
    fig.update_traces(line_width=1.5)

    return _fig(fig, f"{item}: distribution of weekly prices")


def category_bar(df):
    d = (
        df.groupby(["category", "city"])["price_std"]
        .mean()
        .reset_index()
    )

    d["rel"] = (
        d["price_std"]
        / d.groupby("category")["price_std"].transform("mean")
        * 100
    )

    fig = px.bar(
        d,
        x="category",
        y="rel",
        color="city",
        barmode="group",
        color_discrete_map=config.CITY_COLORS,
        labels={
            "rel": "Relative price (category average = 100)",
            "category": "",
            "city": "City",
        },
    )

    fig.update_traces(marker_line_width=0)
    return _fig(fig, "Relative price level by food category")


# --------------------------------------------------------- statistics ----

def corr_heatmap(r):
    fig, ax = plt.subplots(
        figsize=(max(5, 0.8 * len(r)), max(4, 0.7 * len(r)))
    )

    sns.heatmap(
        r.astype(float),
        annot=True,
        fmt=".2f",
        cmap=sns.diverging_palette(15, 150, s=65, l=65, as_cmap=True),
        vmin=-1,
        vmax=1,
        ax=ax,
        linewidths=0.5,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Pearson r"},
    )

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=9)
    fig.tight_layout()

    return fig


def anova_means_chart(means: dict, item: str, unit: str):
    s = pd.Series(means).sort_values()

    fig = px.bar(
        x=s.index,
        y=s.values,
        color=s.index,
        color_discrete_map=config.CITY_COLORS,
        labels={
            "x": "City",
            "y": f"Mean PKR per {unit}",
        },
        text=s.round(1),
    )

    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
    )

    fig.update_layout(showlegend=False)
    return _fig(fig, f"{item}: city means compared in ANOVA", 340)


# ------------------------------------------------------------ models ----

def metric_bars(metrics: pd.DataFrame, metric: str):
    d = metrics.sort_values(
        metric,
        ascending=(metric != "R2"),
    )

    fig = px.bar(
        d,
        x="model",
        y=metric,
        color="type",
        color_discrete_map={
            "ML model": COLORS["primary"],
            "baseline": "#A8A69E",
        },
        text=d[metric].round(3),
        labels={
            "model": "Model",
            metric: metric,
        },
    )

    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
    )

    return _fig(
        fig,
        f"Test-set {metric} (lower is better)"
        if metric != "R2"
        else "Test-set R2",
        380,
    )


def actual_vs_predicted(preds, item, city, models):
    d = preds[
        (preds["item"] == item) & (preds["city"] == city)
    ].sort_values("date")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=d["date"],
            y=d["target"],
            mode="lines+markers",
            name="Actual",
            line=dict(color=COLORS["primary"], width=3),
        )
    )

    for i, model in enumerate(models):
        if model in d:
            fig.add_trace(
                go.Scatter(
                    x=d["date"],
                    y=d[model],
                    mode="lines+markers",
                    name=model,
                    line=dict(
                        color=CHART_COLORS[(i + 1) % len(CHART_COLORS)],
                        width=2,
                        dash="dot",
                    ),
                )
            )

    fig.update_layout(
        yaxis_title="PKR per standard unit",
        xaxis_title="Week (test period)",
    )

    return _fig(
        fig,
        f"{item} in {city}: actual vs predicted on unseen weeks",
    )


def residual_plot(preds, model):
    r = (
        (preds["target"] - preds[model])
        / preds["target"]
        * 100
    )

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))

    sns.histplot(
        r.clip(-30, 30),
        bins=40,
        ax=ax[0],
        color=COLORS["primary"],
    )

    ax[0].axvline(0, color=COLORS["gold"], lw=1.5)
    ax[0].set_xlabel("Percentage error (clipped at +/-30%)")
    ax[0].set_title(f"{model}: error distribution")

    ax[1].scatter(
        preds[model],
        preds["target"],
        s=10,
        alpha=0.55,
        color=COLORS["sage"],
    )

    lim = [
        0,
        max(preds[model].max(), preds["target"].max()),
    ]

    ax[1].plot(
        lim,
        lim,
        linestyle="--",
        color=COLORS["gold"],
        lw=1.5,
    )

    ax[1].set_xscale("symlog")
    ax[1].set_yscale("symlog")
    ax[1].set_xlabel("Predicted")
    ax[1].set_ylabel("Actual")
    ax[1].set_title("Predicted vs actual (log scale)")

    fig.tight_layout()
    return fig


def importance_bar(imp):
    fig = px.bar(
        imp.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=[COLORS["primary"]],
        labels={
            "importance": "Permutation importance (drop in score when shuffled)",
            "feature": "Feature",
        },
    )

    fig.update_traces(marker_line_width=0)

    return _fig(
        fig,
        "Random Forest feature importance (test weeks)",
        380,
    )


def forecast_chart(history, fc, item, city, unit):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["date"],
            y=history["price_std"],
            mode="lines+markers",
            name="Observed",
            line=dict(color=COLORS["primary"], width=2.5),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc["date"],
            y=fc["high_80"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc["date"],
            y=fc["low_80"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(130,151,138,0.22)",
            name="80% band (from test errors)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc["date"],
            y=fc["forecast"],
            mode="lines+markers",
            name="Forecast",
            line=dict(
                color=COLORS["gold"],
                width=2.5,
                dash="dash",
            ),
        )
    )

    fig.update_layout(
        yaxis_title=f"PKR per {unit}",
        xaxis_title="Week",
    )

    return _fig(fig, f"{item} in {city}: forecast")


def pca_chart(pca_df):
    fig = px.bar(
        pca_df,
        x="component",
        y="explained_variance_%",
        color_discrete_sequence=[COLORS["primary"]],
    )

    fig.add_scatter(
        x=pca_df["component"],
        y=pca_df["cumulative_%"],
        mode="lines+markers",
        name="Cumulative %",
        line=dict(color=COLORS["gold"], width=2.5),
    )

    return _fig(fig, "PCA of numeric features", 340)


# ------------------------------------------------------ affordability ----

def basket_line(totals):
    fig = px.line(
        totals,
        color_discrete_map=config.CITY_COLORS,
        labels={
            "value": "Monthly basket cost (PKR)",
            "date": "Week ending",
            "city": "City",
        },
    )

    fig.update_traces(line=dict(width=2.4))
    return _fig(fig, "Essential food basket cost by city")


def contribution_stack(contrib):
    fig = px.bar(
        contrib,
        x="city",
        y="cost",
        color="item",
        color_discrete_sequence=CHART_COLORS,
        labels={
            "cost": "Average monthly cost (PKR)",
            "city": "City",
            "item": "Food item",
        },
    )

    fig.update_traces(marker_line_width=0)
    return _fig(fig, "What the household food basket costs", 480)


def affordability_lines(aff):
    fig = px.line(
        aff,
        color_discrete_map=config.CITY_COLORS,
        labels={
            "value": "Basket cost as % of monthly minimum wage",
            "date": "Week ending",
            "city": "City",
        },
    )

    fig.update_traces(line=dict(width=2.4))
    return _fig(fig, "Affordability ratio over time")
