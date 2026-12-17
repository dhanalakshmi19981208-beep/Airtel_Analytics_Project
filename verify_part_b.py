
from pathlib import Path
import pandas as pd
import shutil

OUTPUT = Path("outputs")

# 1. Check database counts
counts = pd.read_csv(OUTPUT / "db_counts.csv")

expected_counts = {
    "plans": 8,
    "subscribers": 2388,
    "agents": 30,
    "tickets": 3568,
    "monthly_usage": 14328
}

print("\nDATABASE COUNT CHECK")

for table, expected in expected_counts.items():
    actual = int(
        counts.loc[counts["table"] == table, "rows"].iloc[0]
    )
    print(table, actual, "PASS" if actual == expected else "FAIL")


# 2. Check constraint tests
tests = pd.read_csv(OUTPUT / "constraint_tests.csv")

print("\nCONSTRAINT TEST CHECK")

required_tests = [
    "fk_unknown_plan",
    "pk_duplicate",
    "unique_phone",
    "not_null_name",
    "fk_unknown_subscriber"
]

for test_name in required_tests:
    row = tests[tests["test"] == test_name]

    passed = (
        len(row) == 1
        and str(row.iloc[0]["raised"]).lower() == "true"
    )

    print(test_name, "PASS" if passed else "FAIL")

defaults = tests[tests["test"] == "defaults"]

defaults_pass = (
    len(defaults) == 1
    and str(defaults.iloc[0]["raised"]).lower() == "false"
    and "country=India" in str(defaults.iloc[0]["message"])
    and "support_calls_30d=0" in str(defaults.iloc[0]["message"])
)

print("defaults", "PASS" if defaults_pass else "FAIL")


# 3. Check q09 feature output
features = pd.read_csv(
    OUTPUT / "sql_q09_features.csv"
)

expected_columns = [
    "subscriber_id",
    "line",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
    "cancellation_reason",
    "retention_offer_declined",
    "churned"
]

print("\nQ09 FEATURE CHECK")

print("Rows:", len(features))
print("Columns:", len(features.columns))
print("Column order correct:", list(features.columns) == expected_columns)

print("tickets_90d sum:", features["tickets_90d"].sum())
print("tickets_90d nulls:", features["tickets_90d"].isna().sum())

print("high_priority_tickets sum:",
      features["high_priority_tickets"].sum())

print("high_priority_tickets nulls:",
      features["high_priority_tickets"].isna().sum())

print("avg_resolution_hours nulls:",
      features["avg_resolution_hours"].isna().sum())

print("churned sum:", features["churned"].sum())


# 4. Check first subscriber
first = features.iloc[0]

print("\nFIRST SUBSCRIBER CHECK")
print(first.to_string())


# 5. Create required subscriber_features.csv
shutil.copyfile(
    OUTPUT / "sql_q09_features.csv",
    OUTPUT / "subscriber_features.csv"
)

print("\nsubscriber_features.csv created successfully!")

print("\nPart B verification inspection completed!")
