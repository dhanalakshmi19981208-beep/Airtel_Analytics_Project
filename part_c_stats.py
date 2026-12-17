
import os
import json
import numpy as np
import pandas as pd

from scipy import stats


# ==================================================
# PART C - STATISTICAL EVIDENCE
# ==================================================

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

tickets = pd.read_csv("data/clean/tickets.csv")
agents = pd.read_csv("data/agents.csv")

os.makedirs("outputs", exist_ok=True)

tickets["resolution_hours"] = pd.to_numeric(
    tickets["resolution_hours"],
    errors="coerce"
)

tickets["created_at"] = pd.to_datetime(
    tickets["created_at"],
    errors="coerce"
)

# Closed tickets only
closed = tickets.dropna(
    subset=["resolution_hours"]
).copy()

if closed["created_at"].isna().any():
    raise ValueError(
        "Missing created_at values found in closed tickets"
    )

values = closed["resolution_hours"].to_numpy(dtype=float)

population_mean = np.mean(values)
population_std = np.std(values, ddof=0)

print("TOTAL TICKETS:", len(tickets))
print("CLOSED TICKETS:", len(closed))

if len(closed) != 3492:
    raise ValueError(
        f"Expected 3492 closed tickets, found {len(closed)}"
    )


# --------------------------------------------------
# TASK 1: DESCRIPTIVE STATISTICS
# --------------------------------------------------

mean_value = np.mean(values)
median_value = np.median(values)

std_sample = np.std(values, ddof=1)
std_population = np.std(values, ddof=0)

q1 = np.percentile(values, 25)
q3 = np.percentile(values, 75)

descriptive_values = {
    "n": len(values),
    "mean": mean_value,
    "median": median_value,
    "std_sample": std_sample,
    "std_population": std_population,
    "skew": pd.Series(values).skew(),
    "q1": q1,
    "q3": q3
}

descriptive_df = pd.DataFrame(
    list(descriptive_values.items()),
    columns=["metric", "value"]
)

descriptive_df.to_csv(
    "outputs/descriptives.csv",
    index=False
)

print("\nDESCRIPTIVE STATISTICS")
print(descriptive_df)


# --------------------------------------------------
# TASK 1: OUTLIER DETECTION
# --------------------------------------------------

iqr = q3 - q1

outlier_results = []

for multiplier in [1.0, 1.5, 3.0]:

    upper_fence = q3 + multiplier * iqr

    count = np.sum(values > upper_fence)

    outlier_results.append({
        "method": "IQR",
        "parameter": multiplier,
        "count": int(count)
    })


# Z-score method using population standard deviation

z_scores = (
    values - population_mean
) / population_std

z_count = np.sum(
    np.abs(z_scores) > 3
)

outlier_results.append({
    "method": "z_score",
    "parameter": 3,
    "count": int(z_count)
})

outlier_df = pd.DataFrame(
    outlier_results,
    columns=["method", "parameter", "count"]
)

outlier_df.to_csv(
    "outputs/outliers.csv",
    index=False
)

print("\nOUTLIER RESULTS")
print(outlier_df)


# --------------------------------------------------
# TASK 2: SAMPLING METHODS
# --------------------------------------------------

population_city_share = closed[
    "city"
].value_counts(normalize=True)


def calculate_sampling_metrics(sample):

    sample_mean = sample[
        "resolution_hours"
    ].mean()

    mean_error = abs(
        sample_mean - population_mean
    )

    sample_city_share = sample[
        "city"
    ].value_counts(normalize=True)

    all_cities = population_city_share.index.union(
        sample_city_share.index
    )

    population_share = population_city_share.reindex(
        all_cities,
        fill_value=0
    )

    sample_share = sample_city_share.reindex(
        all_cities,
        fill_value=0
    )

    city_tvd = 0.5 * np.abs(
        sample_share - population_share
    ).sum()

    return {
        "n": len(sample),
        "mean_error": mean_error,
        "city_tvd": city_tvd
    }


# Simple Random Sampling

srs_sample = closed.sample(
    n=400,
    random_state=7
)


# Stratified Sampling

stratified_sample = (
    closed.groupby(
        "city",
        group_keys=False
    ).sample(
        frac=400 / len(closed),
        random_state=7
    )
)


# Convenience Sampling

convenience_sample = (
    closed.sort_values(
        ["city", "ticket_id"]
    ).head(400)
)


sampling_results = []

for method, sample in [
    ("srs", srs_sample),
    ("stratified", stratified_sample),
    ("convenience", convenience_sample)
]:

    metrics = calculate_sampling_metrics(sample)

    sampling_results.append({
        "method": method,
        **metrics
    })


sampling_df = pd.DataFrame(
    sampling_results,
    columns=["method", "n", "mean_error", "city_tvd"]
)

sampling_df.to_csv(
    "outputs/sampling.csv",
    index=False
)

print("\nSAMPLING RESULTS")
print(sampling_df)


# --------------------------------------------------
# TASK 2: CENTRAL LIMIT THEOREM
# --------------------------------------------------

rng = np.random.default_rng(42)

sample_means = []

for i in range(500):

    sample = rng.choice(
        values,
        size=50,
        replace=True
    )

    sample_means.append(
        np.mean(sample)
    )


sample_means = np.array(sample_means)

empirical_sd = np.std(
    sample_means,
    ddof=1
)

theoretical_se = (
    population_std / np.sqrt(50)
)

clt_results = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(
        pd.Series(sample_means).skew()
    ),
    "skew_of_population": float(
        pd.Series(values).skew()
    )
}

with open(
    "outputs/clt.json",
    "w"
) as file:

    json.dump(
        clt_results,
        file,
        indent=4
    )

print("\nCENTRAL LIMIT THEOREM RESULTS")
print(clt_results)


# --------------------------------------------------
# TASK 3: HYPOTHESIS TESTING
# --------------------------------------------------

hypothesis_results = []

alpha = 0.05


def add_test(
    test_id,
    description,
    statistic,
    df,
    p_value
):

    decision = (
        "reject_H0"
        if p_value < alpha
        else "fail_to_reject_H0"
    )

    hypothesis_results.append({
        "test_id": test_id,
        "description": description,
        "statistic": statistic,
        "df": df,
        "p_value": p_value,
        "decision": decision
    })


# --------------------------------------------------
# T1: ONE-SAMPLE T-TEST
# --------------------------------------------------

# H0: Population mean = 24
# H1: Population mean != 24

n = len(values)

t1_statistic = (
    (np.mean(values) - 24)
    / (std_sample / np.sqrt(n))
)

t1_df = n - 1

t1_p = 2 * stats.t.sf(
    abs(t1_statistic),
    df=t1_df
)

add_test(
    "T1",
    "One-sample test: mean resolution time equals 24 hours",
    t1_statistic,
    t1_df,
    t1_p
)


# --------------------------------------------------
# T2: WEEKDAY VS WEEKEND T-TEST
# --------------------------------------------------

# H0: Weekday and weekend means are equal
# H1: Weekday and weekend means are different

# Updated property: day_of_week
# Monday = 0, Sunday = 6

weekday_mask = (
    closed["created_at"].dt.day_of_week < 5
)

weekday = closed.loc[
    weekday_mask,
    "resolution_hours"
].to_numpy()

weekend = closed.loc[
    ~weekday_mask,
    "resolution_hours"
].to_numpy()

n1 = len(weekday)
n2 = len(weekend)

s1 = np.std(weekday, ddof=1)
s2 = np.std(weekend, ddof=1)

t2_statistic = (
    (np.mean(weekday) - np.mean(weekend))
    / np.sqrt(
        (s1 ** 2 / n1) +
        (s2 ** 2 / n2)
    )
)

t2_df = n1 + n2 - 2

t2_p = 2 * stats.t.sf(
    abs(t2_statistic),
    df=t2_df
)

add_test(
    "T2",
    "Weekday versus weekend mean resolution time",
    t2_statistic,
    t2_df,
    t2_p
)


# --------------------------------------------------
# T3: PAIRED T-TEST
# --------------------------------------------------

# H0: Mean difference = 0
# H1: Mean difference != 0

agents["hours_before"] = pd.to_numeric(
    agents["hours_before"],
    errors="coerce"
)

agents["hours_after"] = pd.to_numeric(
    agents["hours_after"],
    errors="coerce"
)

paired_data = agents[
    ["hours_before", "hours_after"]
].dropna()

if len(agents) != 30 or len(paired_data) != 30:
    raise ValueError(
        "T3 requires exactly 30 complete agent pairs"
    )

before = paired_data[
    "hours_before"
].to_numpy()

after = paired_data[
    "hours_after"
].to_numpy()

differences = before - after

t3_n = len(differences)

t3_statistic = (
    np.mean(differences)
    / (
        np.std(differences, ddof=1)
        / np.sqrt(t3_n)
    )
)

t3_df = t3_n - 1

t3_p = 2 * stats.t.sf(
    abs(t3_statistic),
    df=t3_df
)

add_test(
    "T3",
    "Paired test: agent hours before versus after",
    t3_statistic,
    t3_df,
    t3_p
)


# --------------------------------------------------
# T4: ONE-WAY ANOVA
# --------------------------------------------------

# H0: All four city means are equal
# H1: At least one city mean is different

metro_cities = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

metro_data = closed[
    closed["city"].isin(metro_cities)
]

city_groups = [
    metro_data.loc[
        metro_data["city"] == city,
        "resolution_hours"
    ].to_numpy()
    for city in metro_cities
]

if any(len(group) == 0 for group in city_groups):
    raise ValueError(
        "One or more metro city groups are empty"
    )

f_statistic, t4_p = stats.f_oneway(
    *city_groups
)

t4_df = 3

add_test(
    "T4",
    "ANOVA: mean resolution time across four metro cities",
    f_statistic,
    t4_df,
    t4_p
)


# --------------------------------------------------
# T5: CHI-SQUARE TEST
# --------------------------------------------------

# H0: Channel mix is independent of city
# H1: Channel mix depends on city

contingency_table = pd.crosstab(
    metro_data["city"],
    metro_data["channel"]
)

chi_statistic, t5_p, chi_df, expected = (
    stats.chi2_contingency(
        contingency_table
    )
)

add_test(
    "T5",
    "Chi-square: relationship between city and channel",
    chi_statistic,
    chi_df,
    t5_p
)


# Save hypothesis results

hypothesis_df = pd.DataFrame(
    hypothesis_results,
    columns=[
        "test_id",
        "description",
        "statistic",
        "df",
        "p_value",
        "decision"
    ]
)

hypothesis_df.to_csv(
    "outputs/hypothesis_tests.csv",
    index=False
)

print("\nHYPOTHESIS TEST RESULTS")
print(hypothesis_df.to_string(index=False))


# --------------------------------------------------
# TASK 4: CONFIDENCE INTERVALS
# --------------------------------------------------

confidence_results = []

for city in metro_cities:

    city_values = metro_data.loc[
        metro_data["city"] == city,
        "resolution_hours"
    ].to_numpy(dtype=float)

    n = len(city_values)

    city_mean = np.mean(city_values)

    city_std = np.std(
        city_values,
        ddof=1
    )

    critical_value = stats.t.ppf(
        0.975,
        df=n - 1
    )

    margin_error = (
        critical_value *
        city_std /
        np.sqrt(n)
    )

    confidence_results.append({
        "city": city,
        "n": n,
        "mean": city_mean,
        "ci_low": city_mean - margin_error,
        "ci_high": city_mean + margin_error
    })


confidence_df = pd.DataFrame(
    confidence_results,
    columns=[
        "city",
        "n",
        "mean",
        "ci_low",
        "ci_high"
    ]
)

confidence_df.to_csv(
    "outputs/confidence_intervals.csv",
    index=False
)

print("\nCONFIDENCE INTERVALS")
print(confidence_df.to_string(index=False))


# --------------------------------------------------
# TASK 4: ERROR RATE AND POWER SIMULATION
# --------------------------------------------------

error_results = []

scenarios = [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]

for true_mean, sample_size in scenarios:

    shifted_values = (
        values + (true_mean - population_mean)
    )

    rng = np.random.default_rng(11)

    critical_value = stats.t.ppf(
        0.975,
        df=sample_size - 1
    )

    rejected = 0

    for i in range(2000):

        sample = rng.choice(
            shifted_values,
            size=sample_size,
            replace=True
        )

        sample_mean = np.mean(sample)

        sample_std = np.std(
            sample,
            ddof=1
        )

        t_statistic = (
            (sample_mean - 24)
            / (
                sample_std /
                np.sqrt(sample_size)
            )
        )

        if abs(t_statistic) > critical_value:
            rejected += 1

    rejection_rate = rejected / 2000

    error_results.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })


error_df = pd.DataFrame(
    error_results,
    columns=[
        "true_mean",
        "sample_size",
        "rejection_rate"
    ]
)

error_df.to_csv(
    "outputs/error_rates.csv",
    index=False
)

print("\nERROR RATE AND POWER RESULTS")
print(error_df.to_string(index=False))


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("PART C STATISTICAL ANALYSIS COMPLETED")
print("=" * 55)

output_files = [
    "descriptives.csv",
    "outliers.csv",
    "sampling.csv",
    "clt.json",
    "hypothesis_tests.csv",
    "confidence_intervals.csv",
    "error_rates.csv"
]

print("\nGENERATED OUTPUT FILES:")

for filename in output_files:
    print("CREATED:", filename)

print("\nALL PART C TASKS 1 TO 4 COMPLETED!")
