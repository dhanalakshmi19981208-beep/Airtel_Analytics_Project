
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)


def find_column(df, candidates, description):

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not find {description}. "
        f"Available columns: {list(df.columns)}"
    )


def load_data():

    extraction = pd.read_csv(
        OUTPUTS / "extraction_results.csv"
    )

    tickets = pd.read_csv(
        DATA / "clean" / "tickets.csv"
    )

    churn_scores = pd.read_csv(
        OUTPUTS / "churn_scores.csv"
    )

    features = pd.read_csv(
        OUTPUTS / "subscriber_features.csv"
    )

    return extraction, tickets, churn_scores, features


def prepare_ticket_data(
    extraction,
    tickets,
    churn_scores
):

    # Keep only accepted extraction results.
    accepted = extraction[
        extraction["status"] == "accepted"
    ].copy()

    # Attach ticket details.
    ticket_details = tickets[
        [
            "ticket_id",
            "subscriber_id",
            "created_at"
        ]
    ].copy()

    merged = accepted.merge(
        ticket_details,
        on="ticket_id",
        how="left",
        validate="one_to_one"
    )

    # Attach churn probability and risk band.
    score_columns = [
        "subscriber_id",
        "churn_probability",
        "risk_band"
    ]

    score_details = churn_scores[score_columns].copy()

    merged = merged.merge(
        score_details,
        on="subscriber_id",
        how="left",
        validate="many_to_one"
    )

    if merged[
        ["subscriber_id", "created_at",
         "churn_probability", "risk_band"]
    ].isna().any().any():

        raise ValueError(
            "Missing ticket or churn score information. "
            "Check the source CSV files."
        )

    # Normalize urgency and risk values.
    merged["urgency"] = (
        merged["urgency"].astype(str).str.lower().str.strip()
    )

    merged["risk_band"] = (
        merged["risk_band"].astype(str).str.title().str.strip()
    )

    merged["created_at"] = pd.to_datetime(
        merged["created_at"],
        errors="raise"
    )

    merged["churn_probability"] = pd.to_numeric(
        merged["churn_probability"],
        errors="raise"
    )

    return merged


def build_queues(merged):

    urgency_order = {
        "urgent": 0,
        "normal": 1,
        "low": 2
    }

    risk_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    merged = merged.copy()

    merged["urgency_order"] = (
        merged["urgency"].map(urgency_order)
    )

    merged["risk_order"] = (
        merged["risk_band"].map(risk_order)
    )

    if merged["urgency_order"].isna().any():
        raise ValueError("Unknown urgency value found.")

    if merged["risk_order"].isna().any():
        raise ValueError("Unknown risk band found.")

    # Queue 1: Urgency only.
    urgency_queue = merged.sort_values(
        by=[
            "urgency_order",
            "created_at",
            "ticket_id"
        ],
        ascending=True,
        kind="stable"
    ).head(25).copy()

    # Queue 2: Urgency + churn risk.
    risk_queue = merged.sort_values(
        by=[
            "urgency_order",
            "risk_order",
            "created_at",
            "ticket_id"
        ],
        ascending=True,
        kind="stable"
    ).head(25).copy()

    return urgency_queue, risk_queue


def find_churn_column(features):

    return find_column(
        features,
        [
            "Churn_Yes",
            "churned",
            "churn",
            "Churn"
        ],
        "churn label column in subscriber_features.csv"
    )


def calculate_queue_churn_rate(queue, features, churn_column):

    # Use distinct subscribers only.
    distinct_ids = queue[
        "subscriber_id"
    ].astype(str).drop_duplicates()

    subscriber_data = features[
        ["subscriber_id", churn_column]
    ].copy()

    subscriber_data["subscriber_id"] = (
        subscriber_data["subscriber_id"].astype(str)
    )

    selected = subscriber_data[
        subscriber_data["subscriber_id"].isin(distinct_ids)
    ].drop_duplicates("subscriber_id")

    churn_values = pd.to_numeric(
        selected[churn_column],
        errors="coerce"
    )

    if churn_values.isna().any():
        raise ValueError(
            "Churn label contains missing or non-numeric values."
        )

    return len(selected), float((churn_values == 1).mean())


def main():

    extraction, tickets, churn_scores, features = load_data()

    print("Extraction rows:", len(extraction))
    print(
        "Accepted extraction rows:",
        (extraction["status"] == "accepted").sum()
    )

    # Prepare accepted tickets with subscriber risk details.
    merged = prepare_ticket_data(
        extraction,
        tickets,
        churn_scores
    )

    print("Merged accepted tickets:", len(merged))

    # Build both queues.
    urgency_queue, risk_queue = build_queues(merged)

    # Save risk-aware priority queue.
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]

    risk_queue[output_columns].to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False
    )

    # Find churn label column.
    churn_column = find_churn_column(features)

    # Base churn rate across all distinct subscribers.
    base_churn = pd.to_numeric(
        features[churn_column],
        errors="coerce"
    )

    if base_churn.isna().any():
        raise ValueError("Base churn labels contain missing values.")

    base_churn_rate = float((base_churn == 1).mean())

    # Evaluate urgency-only queue.
    urgency_distinct, urgency_churn_rate = (
        calculate_queue_churn_rate(
            urgency_queue,
            features,
            churn_column
        )
    )

    # Evaluate risk-aware queue.
    risk_distinct, risk_churn_rate = (
        calculate_queue_churn_rate(
            risk_queue,
            features,
            churn_column
        )
    )

    # Risk-aware lift over the base churn rate.
    risk_aware_lift = (
        risk_churn_rate / base_churn_rate
        if base_churn_rate > 0
        else 0
    )

    # Count low-risk tickets in urgency-only queue.
    urgency_low_band_tickets = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": urgency_distinct,
        "urgency_only_churn_rate": round(
            urgency_churn_rate, 4
        ),
        "risk_aware_distinct_subscribers": risk_distinct,
        "risk_aware_churn_rate": round(
            risk_churn_rate, 4
        ),
        "risk_aware_lift": round(
            risk_aware_lift, 2
        ),
        "urgency_only_low_band_tickets": (
            urgency_low_band_tickets
        )
    }

    with open(
        OUTPUTS / "queue_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4
        )

    print("\nQUEUE EVALUATION")

    for key, value in evaluation.items():
        print(f"{key}: {value}")

    print("\nRISK-AWARE PRIORITY QUEUE - FIRST 5 ROWS")

    print(
        risk_queue[output_columns]
        .head()
        .to_string(index=False)
    )

    print("\nE5 Priority Queue completed.")

    print("Created:")
    print("outputs/priority_queue.csv")
    print("outputs/queue_evaluation.json")


if __name__ == "__main__":
    main()
