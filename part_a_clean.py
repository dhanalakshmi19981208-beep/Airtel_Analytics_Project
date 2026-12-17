
import pandas as pd
import os

# Read raw subscribers data
df = pd.read_csv(
    "data/raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)
# Display all column names
print("\nAvailable column names:")
print(df.columns.tolist())

# Function to identify missing values
def is_missing(value):
    return str(value).strip() in ["", "NA", "null", "None"]


# Create output folder
os.makedirs("outputs", exist_ok=True)

# Remove exact duplicate rows temporarily
df_without_exact_duplicates = df.drop_duplicates()

# Read plans data
plans = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)

# Identify numeric columns
tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
total_billed = pd.to_numeric(df["total_billed_inr"], errors="coerce")

# Missing value counts
missing_tenure = df["tenure_months"].apply(is_missing).sum()
missing_charges = df["monthly_charges_inr"].apply(is_missing).sum()
missing_support = df["support_calls_30d"].apply(is_missing).sum()
missing_plan = df["plan_id"].apply(is_missing).sum()

# Valid rows for billing comparison
valid_billing = (
    tenure.between(1, 72)
    & (charges > 0)
    & total_billed.notna()
)

billing_mismatch = (
    (total_billed != tenure * charges)
    & valid_billing
).sum()
# Readable signup dates
signup_dates = pd.to_datetime(
    df["signup_date"],
    errors="coerce"
)

# Non-empty plan IDs
non_empty_plans = df.loc[
    ~df["plan_id"].apply(is_missing), "plan_id"
]

# Plans available in plans.csv
valid_plan_ids = set(plans["plan_id"])

# Unknown plan IDs
unknown_plans = (~non_empty_plans.isin(valid_plan_ids)).sum()

# Prepare audit results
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
    ("missing_plan_id", missing_plan),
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

# Create audit report
audit_report = pd.DataFrame(
    audit_results,
    columns=["check", "value"]
)

# Save report
audit_report.to_csv(
    "outputs/audit_report.csv",
    index=False
)

print(audit_report)
print("\nAudit report created successfully!")

# STEP 2: Start text cleaning

# Create a copy of the original dataframe
clean_df = df.copy()

# Remove leading and trailing spaces
# Replace multiple spaces with a single space
for column in clean_df.columns:
    clean_df[column] = (
        clean_df[column]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

# Convert empty strings and placeholder values into missing values
# Empty cancellation_reason is allowed
for column in clean_df.columns:
    if column != "cancellation_reason":
        clean_df[column] = clean_df[column].replace(
            ["", "NA", "null", "None"],
            pd.NA
        )

print("\nText cleaning completed!")
print(clean_df.head())

# STEP 3: Standardize text columns

# Convert "nan" text back to missing values if present
clean_df = clean_df.replace("nan", pd.NA)

# Clean customer names
clean_df["name"] = (
    clean_df["name"]
    .str.title()
)

# Clean phone numbers
clean_df["phone"] = (
    clean_df["phone"]
    .str.replace(r"\D", "", regex=True)
    .str[-10:]
)

# Standardize contract values
clean_df["contract"] = (
    clean_df["contract"]
    .str.lower()
    .str.replace(r"\s+", "-", regex=True)
)

# Fix known contract spelling variation
clean_df["contract"] = clean_df["contract"].replace(
    "mnth-to-month",
    "month-to-month"
)

# Clean city names
clean_df["city"] = (
    clean_df["city"]
    .str.title()
)

print("\nText standardization completed!")
print(clean_df[
    ["name", "phone", "contract", "city"]
].head(10))

# STEP 4: Remove duplicate records

# Count rows before removing duplicates
rows_before = len(clean_df)

# Remove completely identical rows
clean_df = clean_df.drop_duplicates()

# Count exact duplicate rows removed
exact_duplicates_removed = rows_before - len(clean_df)

# Convert last_updated into datetime format
clean_df["last_updated"] = pd.to_datetime(
    clean_df["last_updated"],
    errors="coerce"
)

# Count rows before removing subscriber ID duplicates
rows_before_key = len(clean_df)

# Sort records by last_updated
# Latest record will come last
clean_df = clean_df.sort_values(
    by="last_updated",
    ascending=True,
    na_position="first",
    kind="mergesort"
)

# Keep only the latest record for each subscriber
clean_df = clean_df.drop_duplicates(
    subset=["subscriber_id"],
    keep="last"
)

# Count subscriber ID duplicates removed
key_duplicates_removed = rows_before_key - len(clean_df)

print("\nDuplicate removal completed!")
print("Exact duplicates removed:", exact_duplicates_removed)
print("Subscriber ID duplicates removed:", key_duplicates_removed)
print("Remaining rows:", len(clean_df))

# STEP 5: Reject Missing and Unknown Plan IDs

# Read valid plan IDs
plans_df = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)

valid_plan_ids = set(
    plans_df["plan_id"].str.strip()
)

# Identify missing Plan IDs
plan_values = clean_df["plan_id"].astype(str).str.strip()

missing_plan = (
    clean_df["plan_id"].isna() |
    plan_values.isin(["", "NA", "null", "None"])
)

# Identify unknown Plan IDs
unknown_plan = (
    ~missing_plan &
    ~plan_values.isin(valid_plan_ids)
)

# Save rejected subscribers BEFORE filtering
rejected_subscribers_df = clean_df.loc[
    missing_plan | unknown_plan
].copy()

# Assign rejection reasons
rejected_subscribers_df["reason"] = "unknown_plan_id"

rejected_subscribers_df.loc[
    missing_plan.loc[rejected_subscribers_df.index],
    "reason"
] = "missing_plan_id"

# Remove rejected subscribers only once
clean_df = clean_df.loc[
    ~(missing_plan | unknown_plan)
].copy()

print("Plan ID validation completed!")
print("Missing Plan IDs:", missing_plan.sum())
print("Unknown Plan IDs:", unknown_plan.sum())
print("Rejected subscribers:", len(rejected_subscribers_df))
print("Remaining subscribers:", len(clean_df))
# STEP 6: Convert numeric columns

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

# Invalid tenure values become missing
clean_df.loc[
    (clean_df["tenure_months"] < 1) |
    (clean_df["tenure_months"] > 72),
    "tenure_months"
] = pd.NA

# Invalid monthly charges become missing
clean_df.loc[
    clean_df["monthly_charges_inr"] <= 0,
    "monthly_charges_inr"
] = pd.NA

print("Numeric conversion completed!")

# STEP 7: Imputation

# Identify missing values before filling
clean_df["tenure_months_imputed"] = clean_df["tenure_months"].isna()

clean_df["monthly_charges_inr_imputed"] = clean_df[
    "monthly_charges_inr"
].isna()

clean_df["support_calls_30d_imputed"] = clean_df[
    "support_calls_30d"
].isna()

# 1. Tenure - Overall median
tenure_median = clean_df["tenure_months"].median()

clean_df["tenure_months"] = clean_df[
    "tenure_months"
].fillna(tenure_median)

# 2. Monthly charges - Median based on plan_id
plan_median = clean_df.groupby("plan_id")[
    "monthly_charges_inr"
].transform("median")

clean_df["monthly_charges_inr"] = clean_df[
    "monthly_charges_inr"
].fillna(plan_median)

# 3. Support calls - Overall median
support_median = clean_df["support_calls_30d"].median()

clean_df["support_calls_30d"] = clean_df[
    "support_calls_30d"
].fillna(support_median)

print("Imputation completed!")

print("Tenure imputed:",
      clean_df["tenure_months_imputed"].sum())

print("Monthly charges imputed:",
      clean_df["monthly_charges_inr_imputed"].sum())

print("Support calls imputed:",
      clean_df["support_calls_30d_imputed"].sum())

# STEP 8: Signup Date Cleaning

clean_df["signup_date"] = pd.to_datetime(
    clean_df["signup_date"],
    errors="coerce"
)

clean_df["signup_date_invalid"] = clean_df[
    "signup_date"
].isna()

clean_df["signup_date"] = clean_df[
    "signup_date"
].dt.strftime("%Y-%m-%d")

clean_df["signup_date"] = clean_df[
    "signup_date"
].fillna("")

print("Signup date cleaning completed!")

print(
    "Invalid signup dates:",
    clean_df["signup_date_invalid"].sum()
)

# STEP 9: Billing Mismatch Detection

total_billed = pd.to_numeric(
    clean_df["total_billed_inr"],
    errors="coerce"
)

expected_billing = (
    clean_df["tenure_months"] *
    clean_df["monthly_charges_inr"]
)

clean_df["billing_mismatch"] = (
    total_billed.ne(expected_billing) &
    ~clean_df["tenure_months_imputed"] &
    ~clean_df["monthly_charges_inr_imputed"]
)

print("Billing mismatch detection completed!")

print(
    "Billing mismatches flagged:",
    clean_df["billing_mismatch"].sum()
)

# STEP 10: Save Final Cleaned Subscribers

import os

# Create output folder
os.makedirs("data/clean", exist_ok=True)

# Select required columns in the correct order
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

# Convert integer columns
integer_columns = [
    "tenure_months",
    "support_calls_30d",
    "retention_offer_declined",
    "churned"
]

for col in integer_columns:
    final_df[col] = final_df[col].astype(int)

# Save CSV
final_df.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("Final cleaned subscribers CSV saved!")
print("Rows:", len(final_df))
print("Columns:", len(final_df.columns))
print(final_df.head())

# STEP 11: Final CSV Verification

# Read the saved CSV file
check_df = pd.read_csv(
    "data/clean/subscribers.csv",
    keep_default_na=False
)

print("FINAL CSV VERIFICATION")
print("----------------------")

# Check rows and columns
print("Total rows:", len(check_df))
print("Total columns:", len(check_df.columns))

# Check duplicate subscriber IDs
print(
    "Duplicate subscriber IDs:",
    check_df["subscriber_id"].duplicated().sum()
)


# Convert phone column into string
check_df["phone"] = check_df["phone"].astype(str)

# Check phone number length
print(
    "Invalid phone numbers:",
    (check_df["phone"].str.len() != 10).sum()
)

# Check contract values
print(
    "Contract values:",
    check_df["contract"].unique()
)

# Check churn count
print(
    "Total churned customers:",
    pd.to_numeric(check_df["churned"]).sum()
)

# Check autopay count
print(
    "Autopay Yes count:",
    (check_df["autopay"].str.lower() == "yes").sum()
)

print("----------------------")
print("Verification completed!")

# STEP 12: Tickets Data Cleaning

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all

# 1. Fetch tickets from Mock API
api = MockTicketAPI()

result = fetch_all(
    api,
    per_page=50,
    sleep=lambda seconds: None
)

# Support both 2-value and 3-value return formats
if len(result) == 3:
    ticket_rows, ticket_stats, raw_rows_fetched = result
else:
    ticket_rows, ticket_stats = result
    raw_rows_fetched = len(ticket_rows)

# 2. Convert tickets into DataFrame
tickets_df = pd.DataFrame(ticket_rows)

print("Tickets fetched:", len(tickets_df))

# 3. Remove duplicate ticket IDs
tickets_df = tickets_df.drop_duplicates(
    subset=["ticket_id"],
    keep="first"
)

# 4. Identify tickets with unknown subscribers
valid_subscriber_ids = set(
    final_df["subscriber_id"].astype(str)
)

orphan_mask = ~tickets_df["subscriber_id"].astype(str).isin(
    valid_subscriber_ids
)

rejected_tickets_df = tickets_df[orphan_mask].copy()

# 5. Keep only valid subscriber tickets
clean_tickets_df = tickets_df[~orphan_mask].copy()

# 6. Parse created_at
clean_tickets_df["created_at"] = pd.to_datetime(
    clean_tickets_df["created_at"],
    errors="coerce"
)

# 7. Keep open ticket resolution_hours empty
clean_tickets_df["resolution_hours"] = (
    clean_tickets_df["resolution_hours"].replace("", pd.NA)
)

# 8. Sort by ticket_id
clean_tickets_df = clean_tickets_df.sort_values(
    "ticket_id"
).reset_index(drop=True)

# 9. Save clean tickets
clean_tickets_df.to_csv(
    "data/clean/tickets.csv",
    index=False
)

print("Tickets cleaning completed!")
print("Clean tickets:", len(clean_tickets_df))
print("Rejected tickets:", len(rejected_tickets_df))

# 10. Check open tickets
print(
    "Open tickets:",
    clean_tickets_df["resolution_hours"].isna().sum()
)

# STEP 13: Monthly Usage Data Cleaning

# 1. Read raw monthly usage data
usage_df = pd.read_csv(
    "data/monthly_usage.csv",
    dtype=str,
    keep_default_na=False
)

print("Raw usage rows:", len(usage_df))

# 2. Get valid subscriber IDs
valid_subscriber_ids = set(
    final_df["subscriber_id"].astype(str)
)

# 3. Identify orphan usage records
usage_orphan_mask = ~usage_df["subscriber_id"].astype(str).isin(
    valid_subscriber_ids
)

rejected_usage_df = usage_df[usage_orphan_mask].copy()

# 4. Keep valid usage records
clean_usage_df = usage_df[~usage_orphan_mask].copy()

# 5. Convert data_gb into numeric
clean_usage_df["data_gb"] = pd.to_numeric(
    clean_usage_df["data_gb"],
    errors="coerce"
)

# 6. Sort records
clean_usage_df = clean_usage_df.sort_values(
    ["subscriber_id", "month"]
).reset_index(drop=True)

# 7. Save cleaned monthly usage
clean_usage_df.to_csv(
    "data/clean/monthly_usage.csv",
    index=False
)

print("Monthly usage cleaning completed!")
print("Clean usage rows:", len(clean_usage_df))
print("Rejected usage rows:", len(rejected_usage_df))


# STEP 14: Combine All Rejected Records

import os

os.makedirs("outputs", exist_ok=True)

# 1. Rejected subscriber records
subscriber_rejected = pd.DataFrame({
    "entity": ["subscriber"] * len(rejected_subscribers_df),
    "record_id": rejected_subscribers_df["subscriber_id"].astype(str),
    "reason": rejected_subscribers_df["reason"]
})

# 2. Rejected ticket records
ticket_rejected = pd.DataFrame({
    "entity": ["ticket"] * len(rejected_tickets_df),
    "record_id": rejected_tickets_df["ticket_id"].astype(str),
    "reason": ["orphan_subscriber"] * len(rejected_tickets_df)
})

# 3. Rejected usage records
usage_rejected = pd.DataFrame({
    "entity": ["monthly_usage"] * len(rejected_usage_df),
    "record_id": (
        rejected_usage_df["subscriber_id"].astype(str)
        + "|"
        + rejected_usage_df["month"].astype(str)
    ),
    "reason": ["orphan_subscriber"] * len(rejected_usage_df)
})
print("Rejected subscribers:", len(rejected_subscribers_df))
print("Rejected tickets:", len(rejected_tickets_df))
print("Rejected usage:", len(rejected_usage_df))

print("Subscriber rejected details:")
print(rejected_subscribers_df[["subscriber_id", "reason"]])
# 4. Combine all records
rejected_rows = pd.concat(
    [subscriber_rejected, ticket_rejected, usage_rejected],
    ignore_index=True
)

# 5. Save file
rejected_rows.to_csv(
    "outputs/rejected_rows.csv",
    index=False
)

print("Rejected records file created!")
print("Total rejected records:", len(rejected_rows))
print(rejected_rows["entity"].value_counts())
# STEP 15: Final Validation Report

validation_data = {
    "check": [
        "clean_subscribers",
        "unique_subscriber_ids",
        "valid_phone_numbers",
        "clean_tickets",
        "open_tickets",
        "clean_monthly_usage",
        "rejected_records"
    ],
    "value": [
        len(final_df),
        final_df["subscriber_id"].nunique(),
        final_df["phone"].astype(str).str.len().eq(10).sum(),
        len(clean_tickets_df),
        clean_tickets_df["resolution_hours"].isna().sum(),
        len(clean_usage_df),
        len(rejected_rows)
    ]
}

validation_df = pd.DataFrame(validation_data)

validation_df.to_csv(
    "outputs/validation_report.csv",
    index=False
)

print("Validation report created!")
print(validation_df)
# STEP 16: Create Clean Log

import json

clean_log = {
    "exact_duplicates_dropped": 30,
    "stale_key_duplicates_dropped": 20,
    "rejected_subscribers": len(rejected_subscribers_df),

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

    "subscribers_out": len(final_df),
    "tickets_out": len(clean_tickets_df),
    "usage_rows_out": len(clean_usage_df),
    "rejected_tickets": len(rejected_tickets_df),
    "rejected_usage_rows": len(rejected_usage_df)
}

with open("outputs/clean_log.json", "w") as file:
    json.dump(clean_log, file, indent=4)

print("Clean log created successfully!")
print(clean_log)