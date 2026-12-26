
import pandas as pd
import os
import json
import random
import hashlib

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


# ============================================================
# STEP 1: READ RAW DATA AND CREATE AUDIT REPORT
# ============================================================

os.makedirs("outputs", exist_ok=True)
os.makedirs("data/clean", exist_ok=True)

df = pd.read_csv(
    "data/raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)

print("\nAvailable columns:")
print(df.columns.tolist())


def is_missing(value):
    return str(value).strip() in ["", "NA", "null", "None"]


plans = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)

df_without_exact_duplicates = df.drop_duplicates()

tenure = pd.to_numeric(
    df["tenure_months"],
    errors="coerce"
)

charges = pd.to_numeric(
    df["monthly_charges_inr"],
    errors="coerce"
)

total_billed = pd.to_numeric(
    df["total_billed_inr"],
    errors="coerce"
)

missing_tenure = df["tenure_months"].apply(is_missing).sum()
missing_charges = df["monthly_charges_inr"].apply(is_missing).sum()
missing_support = df["support_calls_30d"].apply(is_missing).sum()
missing_plan_count = df["plan_id"].apply(is_missing).sum()

valid_billing = (
    tenure.between(1, 72)
    & (charges > 0)
    & total_billed.notna()
)

billing_mismatch = (
    (total_billed != tenure * charges)
    & valid_billing
).sum()

signup_dates = pd.to_datetime(
    df["signup_date"],
    errors="coerce"
)

non_empty_plans = df.loc[
    ~df["plan_id"].apply(is_missing),
    "plan_id"
]

valid_plan_ids = set(plans["plan_id"].str.strip())

unknown_plans = (
    ~non_empty_plans.str.strip().isin(valid_plan_ids)
).sum()

audit_results = [
    ("rows", len(df)),
    ("exact_duplicate_rows", df.duplicated().sum()),
    (
        "key_duplicate_rows_after_exact",
        df_without_exact_duplicates.duplicated(
            subset=["subscriber_id"]
        ).sum()
    ),
    ("missing_tenure_months", missing_tenure),
    ("missing_monthly_charges_inr", missing_charges),
    ("missing_support_calls_30d", missing_support),
    ("missing_plan_id", missing_plan_count),
    ("contract_distinct_raw", df["contract"].nunique()),
    ("city_distinct_raw", df["city"].nunique()),
    (
        "tenure_out_of_range",
        ((tenure < 1) | (tenure > 72)).sum()
    ),
    ("monthly_charges_not_positive", (charges <= 0).sum()),
    ("billing_total_mismatch", billing_mismatch),
    ("unparseable_signup_date", signup_dates.isna().sum()),
    ("unknown_plan_id", unknown_plans)
]

audit_report = pd.DataFrame(
    audit_results,
    columns=["check", "value"]
)

audit_report.to_csv(
    "outputs/audit_report.csv",
    index=False
)

print("\nAudit report:")
print(audit_report)


# ============================================================
# STEP 2: TEXT CLEANING
# ============================================================

clean_df = df.copy()

for column in clean_df.columns:
    clean_df[column] = (
        clean_df[column]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

for column in clean_df.columns:
    if column != "cancellation_reason":
        clean_df[column] = clean_df[column].replace(
            ["", "NA", "null", "None"],
            pd.NA
        )

print("\nText cleaning completed!")


# ============================================================
# STEP 3: STANDARDIZE TEXT COLUMNS
# ============================================================

clean_df["name"] = clean_df["name"].str.title()

clean_df["phone"] = (
    clean_df["phone"]
    .str.replace(r"\D", "", regex=True)
    .str[-10:]
)

clean_df["contract"] = (
    clean_df["contract"]
    .str.lower()
    .str.replace(r"\s+", "-", regex=True)
)

clean_df["contract"] = clean_df["contract"].replace(
    "mnth-to-month",
    "month-to-month"
)

clean_df["city"] = clean_df["city"].str.title()

print("Text standardization completed!")


# ============================================================
# STEP 4: REMOVE DUPLICATES
# ============================================================

rows_before = len(clean_df)

clean_df = clean_df.drop_duplicates()

exact_duplicates_removed = rows_before - len(clean_df)

clean_df["last_updated"] = pd.to_datetime(
    clean_df["last_updated"],
    errors="coerce"
)

rows_before_key = len(clean_df)

clean_df = clean_df.sort_values(
    by="last_updated",
    ascending=True,
    na_position="first",
    kind="mergesort"
)

clean_df = clean_df.drop_duplicates(
    subset=["subscriber_id"],
    keep="last"
)

key_duplicates_removed = rows_before_key - len(clean_df)

print("Exact duplicates removed:", exact_duplicates_removed)
print("Subscriber ID duplicates removed:", key_duplicates_removed)


# ============================================================
# STEP 5: REJECT MISSING AND UNKNOWN PLAN IDs
# ============================================================

plans_df = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)

valid_plan_ids = set(plans_df["plan_id"].str.strip())

plan_values = clean_df["plan_id"].astype(str).str.strip()

missing_plan = (
    clean_df["plan_id"].isna()
    | plan_values.isin(["", "NA", "null", "None"])
)

unknown_plan = (
    ~missing_plan
    & ~plan_values.isin(valid_plan_ids)
)

rejected_subscribers_df = clean_df.loc[
    missing_plan | unknown_plan
].copy()

rejected_subscribers_df["reason"] = "unknown_plan_id"

rejected_subscribers_df.loc[
    missing_plan.loc[rejected_subscribers_df.index],
    "reason"
] = "missing_plan_id"

clean_df = clean_df.loc[
    ~(missing_plan | unknown_plan)
].copy()

print("Missing plan IDs:", missing_plan.sum())
print("Unknown plan IDs:", unknown_plan.sum())
print("Rejected subscribers:", len(rejected_subscribers_df))


# ============================================================
# STEP 6: NUMERIC CONVERSION
# ============================================================

numeric_columns = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d"
]

for col in numeric_columns:
    clean_df[col] = pd.to_numeric(
        clean_df[col],
        errors="coerce"
    )

clean_df.loc[
    (clean_df["tenure_months"] < 1)
    | (clean_df["tenure_months"] > 72),
    "tenure_months"
] = pd.NA

clean_df.loc[
    clean_df["monthly_charges_inr"] <= 0,
    "monthly_charges_inr"
] = pd.NA

print("Numeric conversion completed!")


# ============================================================
# STEP 7: IMPUTATION EXPERIMENT
# ============================================================

# Experiment uses valid original charges before normal imputation.
# Sort by subscriber_id for reproducibility.

experiment_df = clean_df.copy()

experiment_df["monthly_charges_inr"] = pd.to_numeric(
    experiment_df["monthly_charges_inr"],
    errors="coerce"
)

experiment_df = experiment_df.loc[
    experiment_df["monthly_charges_inr"] > 0
].copy()

experiment_df = experiment_df.sort_values(
    "subscriber_id",
    kind="mergesort"
).reset_index(drop=True)

if len(experiment_df) < 200:
    raise ValueError(
        "Not enough valid monthly charge records for the 200-row experiment."
    )

rng = random.Random(7)

hidden_positions = rng.sample(
    range(len(experiment_df)),
    200
)

actual_values = experiment_df.loc[
    hidden_positions,
    "monthly_charges_inr"
]

remaining_df = experiment_df.drop(
    index=hidden_positions
)

# Strategy 1: Global mean
global_mean = remaining_df["monthly_charges_inr"].mean()

global_mean_predictions = pd.Series(
    global_mean,
    index=hidden_positions
)

# Strategy 2: Global median
global_median = remaining_df["monthly_charges_inr"].median()

global_median_predictions = pd.Series(
    global_median,
    index=hidden_positions
)

# Strategy 3: Plan-wise median
plan_medians = remaining_df.groupby("plan_id")[
    "monthly_charges_inr"
].median()

plan_median_predictions = (
    experiment_df.loc[hidden_positions, "plan_id"]
    .map(plan_medians)
    .fillna(global_median)
)

# Calculate MAE
experiment_results = pd.DataFrame([
    {
        "strategy": "global_mean",
        "mae_inr": (
            actual_values - global_mean_predictions
        ).abs().mean()
    },
    {
        "strategy": "global_median",
        "mae_inr": (
            actual_values - global_median_predictions
        ).abs().mean()
    },
    {
        "strategy": "plan_median",
        "mae_inr": (
            actual_values - plan_median_predictions
        ).abs().mean()
    }
])

experiment_results.to_csv(
    "outputs/imputation_experiment.csv",
    index=False
)

print("\nImputation experiment:")
print(experiment_results)


# ============================================================
# STEP 8: NORMAL IMPUTATION
# ============================================================

clean_df["tenure_months_imputed"] = (
    clean_df["tenure_months"].isna()
)

clean_df["monthly_charges_inr_imputed"] = (
    clean_df["monthly_charges_inr"].isna()
)

clean_df["support_calls_30d_imputed"] = (
    clean_df["support_calls_30d"].isna()
)

# Tenure: overall median
tenure_median = clean_df["tenure_months"].median()

clean_df["tenure_months"] = (
    clean_df["tenure_months"].fillna(tenure_median)
)

# Monthly charges: plan median, with global median fallback
global_charges_median = clean_df["monthly_charges_inr"].median()

plan_medians = clean_df.groupby("plan_id")[
    "monthly_charges_inr"
].transform("median")

plan_medians = plan_medians.fillna(global_charges_median)

clean_df["monthly_charges_inr"] = (
    clean_df["monthly_charges_inr"].fillna(plan_medians)
)

# Support calls: overall median
support_median = clean_df["support_calls_30d"].median()

clean_df["support_calls_30d"] = (
    clean_df["support_calls_30d"].fillna(support_median)
)

print("Imputation completed!")

print(
    "Tenure imputed:",
    clean_df["tenure_months_imputed"].sum()
)

print(
    "Charges imputed:",
    clean_df["monthly_charges_inr_imputed"].sum()
)

print(
    "Support calls imputed:",
    clean_df["support_calls_30d_imputed"].sum()
)


# ============================================================
# STEP 9: SIGNUP DATE CLEANING
# ============================================================

clean_df["signup_date"] = pd.to_datetime(
    clean_df["signup_date"],
    errors="coerce"
)

clean_df["signup_date_invalid"] = (
    clean_df["signup_date"].isna()
)

clean_df["signup_date"] = (
    clean_df["signup_date"].dt.strftime("%Y-%m-%d")
)

clean_df["signup_date"] = (
    clean_df["signup_date"].fillna("")
)

print(
    "Invalid signup dates:",
    clean_df["signup_date_invalid"].sum()
)


# ============================================================
# STEP 10: BILLING MISMATCH DETECTION
# ============================================================

total_billed = pd.to_numeric(
    clean_df["total_billed_inr"],
    errors="coerce"
)

expected_billing = (
    clean_df["tenure_months"]
    * clean_df["monthly_charges_inr"]
)

clean_df["billing_mismatch"] = (
    total_billed.ne(expected_billing)
    & ~clean_df["tenure_months_imputed"]
    & ~clean_df["monthly_charges_inr_imputed"]
)

print(
    "Billing mismatches:",
    clean_df["billing_mismatch"].sum()
)


# ============================================================
# STEP 11: SAVE CLEANED SUBSCRIBERS
# ============================================================

final_columns = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid"
]

final_df = clean_df[final_columns].copy()

final_df = final_df.sort_values(
    "subscriber_id",
    kind="mergesort"
).reset_index(drop=True)

integer_columns = [
    "tenure_months",
    "support_calls_30d",
    "retention_offer_declined",
    "churned"
]

for col in integer_columns:
    final_df[col] = final_df[col].astype(int)

final_df.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("\nCleaned subscribers saved!")
print("Rows:", len(final_df))
print("Columns:", len(final_df.columns))


# ============================================================
# STEP 12: VERIFY CLEANED SUBSCRIBERS
# ============================================================

check_df = pd.read_csv(
    "data/clean/subscribers.csv",
    keep_default_na=False
)

print("\nFINAL SUBSCRIBER VERIFICATION")

print("Total rows:", len(check_df))
print("Total columns:", len(check_df.columns))

print(
    "Duplicate subscriber IDs:",
    check_df["subscriber_id"].duplicated().sum()
)

print(
    "Invalid phone numbers:",
    (check_df["phone"].astype(str).str.len() != 10).sum()
)

print("Contract values:", check_df["contract"].unique())

print(
    "Churned customers:",
    pd.to_numeric(check_df["churned"]).sum()
)

print(
    "Autopay Yes:",
    (check_df["autopay"].str.lower() == "yes").sum()
)


# ============================================================
# STEP 13: TICKETS DATA CLEANING
# ============================================================

api = MockTicketAPI()

result = fetch_all(
    api,
    per_page=50,
    sleep=lambda seconds: None
)

if len(result) == 3:
    ticket_rows, ticket_stats, raw_rows_fetched = result
else:
    ticket_rows, ticket_stats = result
    raw_rows_fetched = len(ticket_rows)

tickets_df = pd.DataFrame(ticket_rows)

print("Tickets fetched:", len(tickets_df))

tickets_df = tickets_df.drop_duplicates(
    subset=["ticket_id"],
    keep="first"
)

valid_subscriber_ids = set(
    final_df["subscriber_id"].astype(str)
)

orphan_mask = ~tickets_df["subscriber_id"].astype(str).isin(
    valid_subscriber_ids
)

rejected_tickets_df = tickets_df[orphan_mask].copy()

clean_tickets_df = tickets_df[~orphan_mask].copy()

clean_tickets_df["created_at"] = pd.to_datetime(
    clean_tickets_df["created_at"],
    errors="coerce"
)

clean_tickets_df["resolution_hours"] = (
    clean_tickets_df["resolution_hours"].replace("", pd.NA)
)

clean_tickets_df = clean_tickets_df.sort_values(
    "ticket_id"
).reset_index(drop=True)

clean_tickets_df.to_csv(
    "data/clean/tickets.csv",
    index=False
)

print("Clean tickets:", len(clean_tickets_df))
print("Rejected tickets:", len(rejected_tickets_df))

print(
    "Open tickets:",
    clean_tickets_df["resolution_hours"].isna().sum()
)


# ============================================================
# STEP 14: MONTHLY USAGE CLEANING
# ============================================================

usage_df = pd.read_csv(
    "data/monthly_usage.csv",
    dtype=str,
    keep_default_na=False
)

print("Raw usage rows:", len(usage_df))

valid_subscriber_ids = set(
    final_df["subscriber_id"].astype(str)
)

usage_orphan_mask = ~usage_df["subscriber_id"].astype(str).isin(
    valid_subscriber_ids
)

rejected_usage_df = usage_df[usage_orphan_mask].copy()

clean_usage_df = usage_df[~usage_orphan_mask].copy()

clean_usage_df["data_gb"] = pd.to_numeric(
    clean_usage_df["data_gb"],
    errors="coerce"
)

clean_usage_df = clean_usage_df.sort_values(
    ["subscriber_id", "month"]
).reset_index(drop=True)

clean_usage_df.to_csv(
    "data/clean/monthly_usage.csv",
    index=False
)

print("Clean usage rows:", len(clean_usage_df))
print("Rejected usage rows:", len(rejected_usage_df))


# ============================================================
# STEP 15: COMBINE REJECTED RECORDS
# ============================================================

subscriber_rejected = pd.DataFrame({
    "entity": ["subscriber"] * len(rejected_subscribers_df),
    "record_id": rejected_subscribers_df["subscriber_id"].astype(str),
    "reason": rejected_subscribers_df["reason"]
})

ticket_rejected = pd.DataFrame({
    "entity": ["ticket"] * len(rejected_tickets_df),
    "record_id": rejected_tickets_df["ticket_id"].astype(str),
    "reason": ["orphan_subscriber"] * len(rejected_tickets_df)
})

usage_rejected = pd.DataFrame({
    "entity": ["monthly_usage"] * len(rejected_usage_df),
    "record_id": (
        rejected_usage_df["subscriber_id"].astype(str)
        + "|"
        + rejected_usage_df["month"].astype(str)
    ),
    "reason": ["orphan_subscriber"] * len(rejected_usage_df)
})

rejected_rows = pd.concat(
    [
        subscriber_rejected,
        ticket_rejected,
        usage_rejected
    ],
    ignore_index=True
)

rejected_rows.to_csv(
    "outputs/rejected_rows.csv",
    index=False
)

print("Total rejected records:", len(rejected_rows))
print(rejected_rows["entity"].value_counts())


# ============================================================
# STEP 16: SHA-256 REPRODUCIBILITY CHECK
# ============================================================

files_to_hash = [
    "outputs/audit_report.csv",
    "data/clean/subscribers.csv",
    "data/clean/tickets.csv",
    "data/clean/monthly_usage.csv",
    "outputs/rejected_rows.csv",
    "outputs/imputation_experiment.csv"
]


def calculate_output_hash(file_paths):
    """Create one deterministic SHA-256 digest for all cleaning outputs."""
    hasher = hashlib.sha256()

    for file_path in sorted(file_paths):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"Required cleaning output is missing: {file_path}"
            )

        file_hasher = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                file_hasher.update(chunk)

        # Include the path and file digest so file boundaries are unambiguous.
        hasher.update(file_path.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(file_hasher.hexdigest().encode("ascii"))
        hasher.update(b"\n")

    return hasher.hexdigest()


current_hash = calculate_output_hash(files_to_hash)
clean_log_path = "outputs/clean_log.json"

previous_log = {}

if os.path.exists(clean_log_path):
    try:
        with open(clean_log_path, "r", encoding="utf-8") as file:
            previous_log = json.load(file)
    except (json.JSONDecodeError, OSError):
        previous_log = {}

previous_hash = (
    previous_log.get("sha256_run1")
    if previous_log.get("sha256_algorithm") == "multi_file_v1"
    else None
)

if previous_hash:
    # Keep the first run fixed and compare every later complete run against it.
    sha256_run1 = previous_hash
    sha256_run2 = current_hash
    sha256_match = (sha256_run1 == sha256_run2)
else:
    # First execution establishes the baseline. Run this script again to compare.
    sha256_run1 = current_hash
    sha256_run2 = ""
    sha256_match = None


# ============================================================
# STEP 17: CREATE CLEAN LOG
# ============================================================

clean_log = {
    "exact_duplicates_dropped": int(exact_duplicates_removed),
    "stale_key_duplicates_dropped": int(key_duplicates_removed),
    "rejected_subscribers": int(len(rejected_subscribers_df)),

    "imputed_tenure_months": int(
        final_df["tenure_months_imputed"].sum()
    ),

    "imputed_monthly_charges_inr": int(
        final_df["monthly_charges_inr_imputed"].sum()
    ),

    "imputed_support_calls_30d": int(
        final_df["support_calls_30d_imputed"].sum()
    ),

    "billing_mismatch_flagged": int(
        final_df["billing_mismatch"].sum()
    ),

    "signup_date_invalid_flagged": int(
        final_df["signup_date_invalid"].sum()
    ),

    "subscribers_out": int(len(final_df)),
    "tickets_out": int(len(clean_tickets_df)),
    "usage_rows_out": int(len(clean_usage_df)),

    "rejected_tickets": int(len(rejected_tickets_df)),
    "rejected_usage_rows": int(len(rejected_usage_df)),

    "sha256_algorithm": "multi_file_v1",
    "sha256_run1": sha256_run1,
    "sha256_run2": sha256_run2,
    "sha256_match": sha256_match
}

with open(clean_log_path, "w", encoding="utf-8") as file:
    json.dump(clean_log, file, indent=4)

print("\nClean log created!")
print(json.dumps(clean_log, indent=4))

if sha256_match is None:
    print("\nSHA-256 baseline saved. Run part_a_clean.py once more to verify reproducibility.")
elif sha256_match:
    print("\nSHA-256 verification PASSED: both complete cleaning runs match.")
else:
    print("\nSHA-256 verification FAILED: the two cleaning runs produced different outputs.")

print("\nPart A cleaning completed successfully.")
print("Then run schema_check.py to regenerate validation_report.csv.")
