
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap
)


def load_data():

    tickets = pd.read_csv(
        "data/clean/tickets.csv"
    )

    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"],
        errors="coerce"
    )

    tickets = tickets.dropna(
        subset=["resolution_hours"]
    )

    features = pd.read_csv(
        "outputs/subscriber_features.csv"
    )

    return tickets, features


def test_city_bar_chart():

    tickets, features = load_data()

    fig = chart_city_bar(tickets)

    ax = fig.axes[0]

    assert any(
        char.isdigit()
        for char in ax.get_title()
    )

    assert ax.get_ylim()[0] == 0

    assert ax.get_legend() is None

    plt.close(fig)


def test_resolution_histogram():

    tickets, features = load_data()

    fig = chart_resolution_hist(tickets)

    ax = fig.axes[0]

    assert any(
        char.isdigit()
        for char in ax.get_title()
    )

    assert len(ax.patches) > 5

    plt.close(fig)


def test_correlation_heatmap():

    tickets, features = load_data()

    fig = chart_corr_heatmap(features)

    ax = fig.axes[0]

    assert any(
        char.isdigit()
        for char in ax.get_title()
    )

    assert len(ax.images) > 0

    plt.close(fig)
