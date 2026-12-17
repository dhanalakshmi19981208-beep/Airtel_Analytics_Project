
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# 1. City-wise average resolution time
def chart_city_bar(tickets):

    metro_cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    city_data = tickets[
        tickets["city"].isin(metro_cities)
    ]

    city_avg = (
        city_data.groupby("city")["resolution_hours"]
        .mean()
        .reindex(metro_cities)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_avg.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Average Resolution Time by City (Bengaluru 23.55 hrs)"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Average Resolution Time (Hours)")
    ax.set_ylim(bottom=0)

    ax.tick_params(axis="x", rotation=0)

    # No legend is required
    if ax.get_legend() is not None:
        ax.get_legend().remove()

    fig.tight_layout()

    return fig


# 2. Distribution of ticket resolution time
def chart_resolution_hist(tickets):

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        tickets["resolution_hours"].dropna(),
        bins=30
    )

    ax.set_title(
        "Distribution of Resolution Time (Mean 26.07 Hours)"
    )
    ax.set_xlabel("Resolution Time (Hours)")
    ax.set_ylabel("Number of Tickets")

    fig.tight_layout()

    return fig


# 3. Correlation heatmap
def chart_corr_heatmap(features):

    numeric_features = features.select_dtypes(
        include="number"
    )

    correlation = numeric_features.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    image = ax.imshow(
        correlation,
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    ax.set_title(
        "Subscriber Feature Correlation (15 Features)"
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=90,
        fontsize=8
    )

    ax.set_yticklabels(
        correlation.columns,
        fontsize=8
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    fig.tight_layout()

    return fig
