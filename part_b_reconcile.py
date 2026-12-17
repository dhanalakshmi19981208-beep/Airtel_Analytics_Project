
from pathlib import Path
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


# SQL ROUND and pandas round can differ at exact half values.
# Therefore numeric reconciliation uses an absolute tolerance of 0.01.

BASE = Path(".")
DATA = BASE / "data"
CLEAN = DATA / "clean"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

subscribers = pd.read_csv(CLEAN / "subscribers.csv")
tickets = pd.read_csv(CLEAN / "tickets.csv")
usage = pd.read_csv(CLEAN / "monthly_usage.csv")
plans = pd.read_csv(DATA / "plans.csv")

db_path = DATA / "care.db"

print("Data loaded successfully!")


# --------------------------------------------------
# 2. PANDAS q02 - PLAN SUMMARY
# --------------------------------------------------

def pandas_q02():

    merged = subscribers.merge(
        plans[["plan_id"]],
        on="plan_id",
        how="inner"
    )

    result = (
        merged.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", "mean")
        )
        .reset_index()
    )

    result["avg_charges_inr"] = result["avg_charges_inr"].round(2)
    result["churn_rate_pct"] = (
        result["churn_rate_pct"] * 100
    ).round(2)

    return result[
        ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]
    ].sort_values("plan_id").reset_index(drop=True)


# --------------------------------------------------
# 3. PANDAS q03 - LEFT JOIN
# --------------------------------------------------

def pandas_q03():

    result = plans[["plan_id", "plan_name"]].merge(
        subscribers.groupby("plan_id")
        .size()
        .reset_index(name="subscribers"),
        on="plan_id",
        how="left"
    )

    result["subscribers"] = (
        result["subscribers"].fillna(0).astype(int)
    )

    return result[
        ["plan_id", "plan_name", "subscribers"]
    ].sort_values("plan_id").reset_index(drop=True)


# --------------------------------------------------
# 4. PANDAS q05 - SET OPERATIONS
# --------------------------------------------------

def pandas_q05():

    billing = set(
        tickets.loc[
            tickets["category"].str.lower() == "billing",
            "subscriber_id"
        ].dropna()
    )

    router = set(
        tickets.loc[
            tickets["category"].str.lower() == "router",
            "subscriber_id"
        ].dropna()
    )

    result = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])

    return result


# --------------------------------------------------
# 5. PANDAS q07 - WINDOW FUNCTIONS
# --------------------------------------------------

def pandas_q07():

    df = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    grouped = df.groupby("city", sort=False)

    df["row_num"] = grouped.cumcount() + 1

    df["rnk"] = grouped["monthly_charges_inr"].rank(
        method="min",
        ascending=False
    ).astype(int)

    df["dense_rnk"] = grouped["monthly_charges_inr"].rank(
        method="dense",
        ascending=False
    ).astype(int)

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    df = df[df["row_num"] <= 3]

    return df[
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr"
        ]
    ].reset_index(drop=True)


# --------------------------------------------------
# 6. PANDAS q08 - USAGE TREND
# --------------------------------------------------

def pandas_q08():

    df = usage.copy()

    df["month"] = df["month"].astype(str)

    df = df.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    grouped = df.groupby("subscriber_id")

    df["usage_sep_gb"] = grouped["data_gb"].shift(1)

    df["usage_3m_avg_gb"] = (
        grouped["data_gb"]
        .transform(
            lambda s: s.rolling(window=3, min_periods=3).mean()
        )
    )

    latest = (
        df.sort_values("month")
        .groupby("subscriber_id")
        .tail(1)
        .copy()
    )

    latest["usage_change_pct"] = (
        (latest["data_gb"] - latest["usage_sep_gb"])
        / latest["usage_sep_gb"] * 100
    )

    latest["usage_change_pct"] = (
        latest["usage_change_pct"].round(2)
    )

    latest["usage_3m_avg_gb"] = (
        latest["usage_3m_avg_gb"].round(2)
    )

    latest = latest.rename(
        columns={"data_gb": "usage_oct_gb"}
    )

    return latest[
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    ].sort_values("subscriber_id").reset_index(drop=True)


# --------------------------------------------------
# 7. DUCKDB - q07 AND q08
# --------------------------------------------------

duckdb.register("subscribers_df", subscribers)
duckdb.register("usage_df", usage)


def duckdb_q07():

    query = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,

            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id
            ) AS row_num,

            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,

            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,

            ROUND(
                AVG(monthly_charges_inr) OVER (
                    PARTITION BY city
                ), 2
            ) AS city_avg_charges_inr

        FROM subscribers_df
    )

    SELECT *
    FROM ranked
    WHERE row_num <= 3
    ORDER BY city, row_num
    """

    return duckdb.sql(query).df()


def duckdb_q08():

    query = """
    WITH monthly AS (
        SELECT
            subscriber_id,
            month,
            data_gb,

            LAG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
            ) AS usage_sep_gb,

            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS usage_3m_avg_gb,

            ROW_NUMBER() OVER (
                PARTITION BY subscriber_id
                ORDER BY month DESC
            ) AS rn

        FROM usage_df
    )

    SELECT
        subscriber_id,
        data_gb AS usage_oct_gb,
        usage_sep_gb,

        ROUND(
            (data_gb - usage_sep_gb) * 100.0
            / NULLIF(usage_sep_gb, 0), 2
        ) AS usage_change_pct,

        ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb

    FROM monthly
    WHERE rn = 1
    ORDER BY subscriber_id
    """

    return duckdb.sql(query).df()


# --------------------------------------------------
# 8. RECONCILIATION FUNCTION
# --------------------------------------------------

def compare_results(name, sql_df, other_df):

    sql_df = sql_df.copy()
    other_df = other_df.copy()

    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    if list(sql_df.columns) != list(other_df.columns):
        return False

    if sql_df.shape != other_df.shape:
        return False

    for column in sql_df.columns:

        left = sql_df[column]
        right = other_df[column]

        if pd.api.types.is_numeric_dtype(left) and (
            pd.api.types.is_numeric_dtype(right)
        ):

            left_values = pd.to_numeric(
                left, errors="coerce"
            ).to_numpy(dtype=float)

            right_values = pd.to_numeric(
                right, errors="coerce"
            ).to_numpy(dtype=float)

            if not np.allclose(
                left_values,
                right_values,
                atol=0.01 + 1e-9,
                rtol=0,
                equal_nan=True
            ):
                return False

        else:

            left_values = left.astype("string").fillna("<NULL>")
            right_values = right.astype("string").fillna("<NULL>")

            if not left_values.equals(right_values):
                return False

    return True


# --------------------------------------------------
# 9. RUN PANDAS RECONCILIATION
# --------------------------------------------------

pandas_functions = {
    "q02": pandas_q02,
    "q03": pandas_q03,
    "q05": pandas_q05,
    "q07": pandas_q07,
    "q08": pandas_q08
}

reconciliation_rows = []

for query_name, function in pandas_functions.items():

    sql_file = OUTPUT / f"sql_{query_name}_{'plan_summary' if query_name == 'q02' else 'plan_leftjoin' if query_name == 'q03' else 'set_operations' if query_name == 'q05' else 'top_per_city' if query_name == 'q07' else 'usage_trend'}.csv"

    sql_result = pd.read_csv(sql_file)

    pandas_result = function()

    match = compare_results(
        query_name,
        sql_result,
        pandas_result
    )

    reconciliation_rows.append({
        "check": f"{query_name}_pandas",
        "rows": len(pandas_result),
        "match": match
    })

    print(query_name, "Pandas match:", match)


# --------------------------------------------------
# 10. DUCKDB q07 RECONCILIATION
# --------------------------------------------------

sql_q07 = pd.read_csv(
    OUTPUT / "sql_q07_top_per_city.csv"
)

duck_q07 = duckdb_q07()

duck_match = compare_results(
    "q07",
    sql_q07,
    duck_q07
)

reconciliation_rows.append({
    "check": "q07_duckdb",
    "rows": len(duck_q07),
    "match": duck_match
})

print("q07 DuckDB match:", duck_match)


# --------------------------------------------------
# 11. q01 UNPAGED ROW COUNT
# --------------------------------------------------

q01_count = subscribers[
    subscribers["city"].isin(["Delhi", "Pune"])
    & subscribers["monthly_charges_inr"].between(600, 900)
    & subscribers["name"].fillna("").str.startswith("A")
].shape[0]

with open(
    OUTPUT / "q01_unpaged_rows.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(str(q01_count))

print("q01 unpaged rows:", q01_count)


# --------------------------------------------------
# 12. ENGINE COMPARISON - q07 AND q08
# --------------------------------------------------

engine_rows = []

connection = sqlite3.connect(db_path)


def measure_sql(query_name, sql_query):

    start = time.perf_counter()

    result = pd.read_sql_query(sql_query, connection)

    seconds = time.perf_counter() - start

    return result, seconds


def measure_engine(query_name, engine_name, function):

    start = time.perf_counter()

    result = function()

    seconds = time.perf_counter() - start

    engine_rows.append({
        "query": query_name,
        "engine": engine_name,
        "seconds": round(seconds, 6)
    })

    return result


# SQLite q07
sqlite_q07_query = """
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        ROUND(AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ), 2) AS city_avg_charges_inr

    FROM subscribers
)

SELECT *
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num
"""

_, seconds = measure_sql("q07", sqlite_q07_query)

engine_rows.append({
    "query": "q07",
    "engine": "SQLite",
    "seconds": round(seconds, 6)
})

measure_engine("q07", "Pandas", pandas_q07)
measure_engine("q07", "DuckDB", duckdb_q07)


# SQLite q08
sqlite_q08_query = """
WITH monthly AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS usage_sep_gb,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb,

        ROW_NUMBER() OVER (
            PARTITION BY subscriber_id
            ORDER BY month DESC
        ) AS rn

    FROM monthly_usage
)

SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    usage_sep_gb,

    ROUND(
        (data_gb - usage_sep_gb) * 100.0
        / NULLIF(usage_sep_gb, 0), 2
    ) AS usage_change_pct,

    ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb

FROM monthly
WHERE rn = 1
ORDER BY subscriber_id
"""

_, seconds = measure_sql("q08", sqlite_q08_query)

engine_rows.append({
    "query": "q08",
    "engine": "SQLite",
    "seconds": round(seconds, 6)
})

measure_engine("q08", "Pandas", pandas_q08)
measure_engine("q08", "DuckDB", duckdb_q08)

connection.close()


# --------------------------------------------------
# 13. SAVE OUTPUTS
# --------------------------------------------------

reconciliation_df = pd.DataFrame(reconciliation_rows)

reconciliation_df.to_csv(
    OUTPUT / "sql_pandas_reconciliation.csv",
    index=False
)

engine_df = pd.DataFrame(engine_rows)

engine_df.to_csv(
    OUTPUT / "engine_comparison.csv",
    index=False
)


# --------------------------------------------------
# 14. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 60)
print("RECONCILIATION REPORT")
print("=" * 60)

print(reconciliation_df.to_string(index=False))

print("\nEngine comparison:")
print(engine_df.to_string(index=False))

print("\nq01 unpaged rows:", q01_count)

if reconciliation_df["match"].all():
    print("\nALL RECONCILIATION CHECKS PASSED!")
else:
    print("\nWARNING: SOME RECONCILIATION CHECKS FAILED.")

print("\nPart B reconciliation process completed!")
