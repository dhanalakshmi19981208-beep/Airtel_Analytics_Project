
import os
import pandas as pd


# --------------------------------------------------
# 1. SUBSCRIBER VALIDATION SCHEMA
# --------------------------------------------------

SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": [
            "P01", "P02", "P03", "P04",
            "P05", "P06", "P07", "P08"
        ]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": [
            "month-to-month",
            "one-year",
            "two-year"
        ]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


# --------------------------------------------------
# 2. MISSING VALUE CHECK
# --------------------------------------------------

def is_missing(value):

    if pd.isna(value):
        return True

    missing_values = ["", "na", "null", "none", "nan"]

    return str(value).strip().lower() in missing_values


# --------------------------------------------------
# 3. SAFE INTEGER CONVERSION
# --------------------------------------------------

def safe_int(value):

    try:
        number = float(value)

        if not number.is_integer():
            return None

        return int(number)

    except (ValueError, TypeError, OverflowError):
        return None


# --------------------------------------------------
# 4. SAFE FLOAT CONVERSION
# --------------------------------------------------

def safe_float(value):

    try:
        number = float(value)

        if not pd.notna(number):
            return None

        return number

    except (ValueError, TypeError, OverflowError):
        return None


# --------------------------------------------------
# 5. VALIDATE ONE RECORD
# --------------------------------------------------

def validate_record(record, schema):

    violations = []

    for field, rules in schema.items():

        value = record.get(field, "")

        # Required validation
        if rules.get("required", False):

            if is_missing(value):
                violations.append((field, "required"))
                continue

        # Type validation
        expected_type = rules.get("type")

        if expected_type == "int":

            converted_value = safe_int(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        elif expected_type == "float":

            converted_value = safe_float(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        else:

            converted_value = str(value).strip()

            if expected_type == "str" and not isinstance(
                converted_value, str
            ):
                violations.append((field, "type"))
                continue

        # Minimum validation
        if "min" in rules:

            if converted_value < rules["min"]:
                violations.append((field, "min"))

        # Maximum validation
        if "max" in rules:

            if converted_value > rules["max"]:
                violations.append((field, "max"))

        # Allowed values validation
        if "allowed" in rules:

            if converted_value not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations


# --------------------------------------------------
# 6. VALIDATE COMPLETE DATAFRAME
# --------------------------------------------------

def validate_dataframe(df, schema, stage):

    violation_counts = {}
    rows_with_violations = 0

    # Validate each record
    for _, row in df.iterrows():

        record = row.to_dict()

        record_violations = validate_record(
            record,
            schema
        )

        if record_violations:
            rows_with_violations += 1

        for field, rule in record_violations:

            key = (field, rule)

            violation_counts[key] = (
                violation_counts.get(key, 0) + 1
            )

    # Prepare report: include only rules with violations
    report_rows = []

    for (field, rule), count in violation_counts.items():

        if count > 0:

            report_rows.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": count
            })

    # Add overall summary
    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })

    return report_rows


# --------------------------------------------------
# 7. MAIN VALIDATION PROCESS
# --------------------------------------------------

def main():

    os.makedirs("outputs", exist_ok=True)

    # Read raw subscriber data
    raw_df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    # Read cleaned subscriber data
    clean_df = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    # Check required columns
    missing_raw_columns = [
        col for col in SCHEMA
        if col not in raw_df.columns
    ]

    missing_clean_columns = [
        col for col in SCHEMA
        if col not in clean_df.columns
    ]

    if missing_raw_columns:
        raise ValueError(
            f"Missing columns in raw data: {missing_raw_columns}"
        )

    if missing_clean_columns:
        raise ValueError(
            f"Missing columns in clean data: {missing_clean_columns}"
        )

    # Validate raw data
    raw_report = validate_dataframe(
        raw_df,
        SCHEMA,
        "raw"
    )

    # Validate clean data
    clean_report = validate_dataframe(
        clean_df,
        SCHEMA,
        "clean"
    )

    # Combine reports
    all_reports = raw_report + clean_report

    report_df = pd.DataFrame(
        all_reports,
        columns=[
            "stage",
            "field",
            "rule",
            "violations"
        ]
    )

    # Save report
    report_path = "outputs/validation_report.csv"

    report_df.to_csv(
        report_path,
        index=False
    )

    # Display results
    print("\nSCHEMA VALIDATION COMPLETED")
    print("---------------------------")

    print(report_df.to_string(index=False))

    print("\nReport saved:")
    print(report_path)


# --------------------------------------------------
# 8. PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
