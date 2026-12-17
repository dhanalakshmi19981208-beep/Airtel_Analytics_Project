
import json
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_predict
# --------------------------------
# 1. LOAD DATA
# --------------------------------

df = pd.read_csv("outputs/subscriber_features.csv")

print("TOTAL SUBSCRIBERS:", len(df))
print("TOTAL CHURNERS:", df["churned"].sum())


# --------------------------------
# 2. FILL EMPTY COUNT VALUES
# --------------------------------

count_columns = [
    "tickets_90d",
    "high_priority_tickets"
]

df[count_columns] = df[count_columns].fillna(0)


# --------------------------------
# 3. DEFINE FEATURES AND TARGET
# --------------------------------

numeric_candidates = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

categorical_candidates = [
    "line",
    "contract"
]

candidates = numeric_candidates + categorical_candidates

X = pd.get_dummies(
    df[candidates],
    columns=categorical_candidates,
    drop_first=True
).astype(float)

y = df["churned"].astype(int)


# --------------------------------
# 4. TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# --------------------------------
# 5. LAZY MODEL BASELINE
# --------------------------------

train_rows = len(X_train)
test_rows = len(X_test)

train_churners = int(y_train.sum())
test_churners = int(y_test.sum())

lazy_accuracy = float((y_test == 0).mean())

# Lazy model predicts no churn for everyone.
lazy_recall = 0.0


# --------------------------------
# 6. SMOTE TRAINING COUNTS
# --------------------------------

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imputed = imputer.fit_transform(X_train)

X_train_scaled = scaler.fit_transform(X_train_imputed)

smote = SMOTE(random_state=42)

X_smote, y_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

smote_train_rows = len(X_smote)
smote_train_churners = int(y_smote.sum())


# --------------------------------
# 7. SAVE OUTPUT
# --------------------------------

output = {
    "train_rows": train_rows,
    "test_rows": test_rows,
    "train_churners": train_churners,
    "test_churners": test_churners,
    "lazy_accuracy": round(lazy_accuracy, 4),
    "lazy_recall": lazy_recall,
    "smote_train_rows": smote_train_rows,
    "smote_train_churners": smote_train_churners
}

Path("outputs").mkdir(exist_ok=True)

with open(
    "outputs/split_and_baseline.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(output, file, indent=4)


# --------------------------------
# 8. DISPLAY RESULTS
# --------------------------------

print("\nSPLIT AND BASELINE RESULTS")

for key, value in output.items():
    print(key, ":", value)

print("\nSMOTE COMPLETED")
print("Output saved: outputs/split_and_baseline.json")

# ==========================================
# D2 - DATA LEAKAGE CHECK
# ==========================================

print("\nD2 - DATA LEAKAGE CHECK")


# ------------------------------------------
# 1. PREPARE THE TWO LEAKAGE CANDIDATES
# ------------------------------------------

leak_features = pd.DataFrame(index=df.index)

# Retention offer declined
leak_features["retention_offer_declined"] = (
    pd.to_numeric(
        df["retention_offer_declined"],
        errors="coerce"
    ).fillna(0)
)

# Cancellation reason: 1 if not empty, otherwise 0
leak_features["cancellation_reason"] = (
    df["cancellation_reason"]
    .fillna("")
    .astype(str)
    .str.strip()
    .ne("")
    .astype(int)
)


# ------------------------------------------
# 2. SCAN ALL 11 FEATURES
# ------------------------------------------

leakage_numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

scan_data = pd.DataFrame(index=df.index)

for feature in leakage_numeric_features:

    scan_data[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    if feature == "avg_resolution_hours":
        scan_data[feature] = scan_data[feature].fillna(
            scan_data[feature].median()
        )

# Add the two leakage candidates
scan_data["retention_offer_declined"] = (
    leak_features["retention_offer_declined"]
)

scan_data["cancellation_reason"] = (
    leak_features["cancellation_reason"]
)


# ------------------------------------------
# 3. CALCULATE DIRECTION-FREE ROC-AUC
# ------------------------------------------

leakage_results = []

for feature in scan_data.columns:

    auc = roc_auc_score(
        y,
        scan_data[feature]
    )

    direction_free_auc = max(auc, 1 - auc)

    flagged = direction_free_auc >= 0.90

    leakage_results.append({
        "feature": feature,
        "single_feature_auc": direction_free_auc,
        "flagged": flagged
    })


leakage_df = pd.DataFrame(leakage_results)

leakage_df.to_csv(
    "outputs/leakage_scan.csv",
    index=False
)

print("\nLEAKAGE SCAN RESULTS")
print(leakage_df.to_string(index=False))


# ------------------------------------------
# 4. COMPARE CLEAN MODEL AND MODEL WITH LEAKS
# ------------------------------------------

# Clean features already created in D1
X_clean = X.copy()

# Add leakage candidates
X_with_leaks = pd.concat(
    [X_clean, leak_features],
    axis=1
)

# Same split settings for both models
X_clean_train, X_clean_test, y_clean_train, y_clean_test = (
    train_test_split(
        X_clean,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
)

X_leak_train, X_leak_test, y_leak_train, y_leak_test = (
    train_test_split(
        X_with_leaks,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
)


# ------------------------------------------
# 5. TRAIN LOGISTIC REGRESSION MODELS
# ------------------------------------------

def evaluate_logistic_model(
    X_train_data,
    X_test_data,
    y_train_data,
    y_test_data,
    variant
):

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )

    model.fit(
        X_train_data,
        y_train_data
    )

    probabilities = model.predict_proba(
        X_test_data
    )[:, 1]

    test_auc = roc_auc_score(
        y_test_data,
        probabilities
    )

    coefficients = (
        model.named_steps["logisticregression"]
        .coef_[0]
    )

    absolute_coefficients = sorted(
        abs(value) for value in coefficients
    )

    largest_abs_coefficient = max(
        absolute_coefficients
    )

    other_coefficients = absolute_coefficients[:-1]

    median_abs_other_coefficients = float(
        pd.Series(other_coefficients).median()
    )

    return {
        "variant": variant,
        "test_auc": test_auc,
        "largest_abs_coefficient": largest_abs_coefficient,
        "median_abs_other_coefficients": median_abs_other_coefficients
    }


clean_result = evaluate_logistic_model(
    X_clean_train,
    X_clean_test,
    y_clean_train,
    y_clean_test,
    "clean"
)

leak_result = evaluate_logistic_model(
    X_leak_train,
    X_leak_test,
    y_leak_train,
    y_leak_test,
    "with_leaks"
)


# ------------------------------------------
# 6. SAVE MODEL COMPARISON
# ------------------------------------------

comparison_df = pd.DataFrame([
    clean_result,
    leak_result
])

comparison_df.to_csv(
    "outputs/leakage_model_comparison.csv",
    index=False
)

print("\nLEAKAGE MODEL COMPARISON")
print(comparison_df.to_string(index=False))

print("\nD2 COMPLETED")
print("Saved: outputs/leakage_scan.csv")
print("Saved: outputs/leakage_model_comparison.csv")

# ============================================================
# D3 - COMPARE 16 MODEL FAMILIES
# ============================================================

print("\n" + "=" * 60)
print("D3 - MODEL COMPARISON")
print("=" * 60)

# Use clean training data only.
# Do not use leakage columns.

models = [
    ("lr", LogisticRegression(max_iter=1000, random_state=42)),

    ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
    ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
    ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
    ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
    ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
    ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),

    ("dt_entropy", DecisionTreeClassifier(
        criterion="entropy", random_state=42
    )),
    ("dt_gini", DecisionTreeClassifier(
        criterion="gini", random_state=42
    )),
    ("dt_entropy_d4", DecisionTreeClassifier(
        criterion="entropy", max_depth=4, random_state=42
    )),

    ("rf_10", RandomForestClassifier(
        n_estimators=10, random_state=42
    )),
    ("rf_20", RandomForestClassifier(
        n_estimators=20, random_state=42
    )),
    ("rf_50", RandomForestClassifier(
        n_estimators=50, random_state=42
    )),
    ("rf_100", RandomForestClassifier(
        n_estimators=100, random_state=42
    )),

    ("gb_lr0.1", GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=100,
        random_state=42
    )),
    ("gb_lr0.5", GradientBoostingClassifier(
        learning_rate=0.5,
        max_depth=3,
        n_estimators=100,
        random_state=42
    ))
]


# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "f1": "f1",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy"
}

results = []

for model_name, model in models:

    print(f"\nRunning model: {model_name}")

    # Preprocessing is fitted separately inside each fold
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1
    )

    f1_mean = cv_results["test_f1"].mean()
    f1_std = cv_results["test_f1"].std(ddof=1)

    auc_mean = cv_results["test_roc_auc"].mean()
    auc_std = cv_results["test_roc_auc"].std(ddof=1)

    accuracy_mean = cv_results["test_accuracy"].mean()
    train_accuracy_mean = cv_results["train_accuracy"].mean()

    fit_seconds_mean = cv_results["fit_time"].mean()

    results.append({
        "model": model_name,
        "cv_f1_mean": f1_mean,
        "cv_f1_std": f1_std,
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": accuracy_mean,
        "train_accuracy_mean": train_accuracy_mean,
        "fit_seconds_mean": fit_seconds_mean
    })


# Convert results into DataFrame
model_results = pd.DataFrame(results)

# Save output
Path("outputs").mkdir(exist_ok=True)

model_results.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("D3 - MODEL COMPARISON RESULTS")
print("=" * 60)

print(model_results.round(4).to_string(index=False))

print("\nD3 COMPLETED")
print("Output saved: outputs/model_comparison.csv")

# ============================================================
# D4 - HANDLE CLASS IMBALANCE
# ============================================================

print("\n" + "=" * 60)
print("D4 - CLASS IMBALANCE COMPARISON")
print("=" * 60)

# Strategy 1: No imbalance correction

model_none = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

model_none.fit(X_train, y_train)

pred_none = model_none.predict(X_test)
prob_none = model_none.predict_proba(X_test)[:, 1]


# Strategy 2: Class weight balanced

model_balanced = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    )
)

model_balanced.fit(X_train, y_train)

pred_balanced = model_balanced.predict(X_test)
prob_balanced = model_balanced.predict_proba(X_test)[:, 1]


# Strategy 3: SMOTE
# Fit imputer and scaler only on training data

imputer_smote = SimpleImputer(strategy="median")

X_train_imputed = imputer_smote.fit_transform(X_train)
X_test_imputed = imputer_smote.transform(X_test)

scaler_smote = StandardScaler()

X_train_scaled = scaler_smote.fit_transform(X_train_imputed)
X_test_scaled = scaler_smote.transform(X_test_imputed)

# Apply SMOTE only to training data

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

model_smote = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_smote.fit(X_train_smote, y_train_smote)

pred_smote = model_smote.predict(X_test_scaled)
prob_smote = model_smote.predict_proba(X_test_scaled)[:, 1]


# Evaluate all three strategies

strategies = [
    ("none", y_test, pred_none, prob_none),
    ("class_weight_balanced", y_test, pred_balanced, prob_balanced),
    ("smote", y_test, pred_smote, prob_smote)
]

imbalance_results = []

for strategy_name, actual, predicted, probabilities in strategies:

    imbalance_results.append({
        "strategy": strategy_name,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(actual, probabilities)
    })


# Save results

imbalance_df = pd.DataFrame(imbalance_results)

imbalance_df.to_csv(
    "outputs/imbalance_comparison.csv",
    index=False
)

print("\nD4 - IMBALANCE COMPARISON RESULTS")
print(imbalance_df.round(4).to_string(index=False))

print("\nSMOTE TRAINING DATA")
print("Original training rows:", len(X_train))
print("After SMOTE rows:", len(X_train_smote))
print("After SMOTE churners:", sum(y_train_smote))

print("\nD4 COMPLETED")
print("Output saved: outputs/imbalance_comparison.csv")

# ============================================================
# D5 - THRESHOLD ECONOMICS
# ============================================================

print("\n" + "=" * 60)
print("D5 - THRESHOLD ECONOMICS")
print("=" * 60)

# Train plain Logistic Regression using clean features only

d5_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

d5_model.fit(X_train, y_train)

# Predict churn probabilities for test data

test_probabilities = d5_model.predict_proba(X_test)[:, 1]

# Actual churn values

actual_values = y_test.to_numpy()

# Business values
contact_cost = 500
retention_rate = 0.35
retained_customer_value = 4800

thresholds = [
    round(value, 2)
    for value in [0.10 + i * 0.05 for i in range(13)]
]

threshold_results = []

for threshold in thresholds:

    # Contact customers whose probability >= threshold

    predictions = (test_probabilities >= threshold).astype(int)

    # Calculate confusion matrix values

    tp = int(((predictions == 1) & (actual_values == 1)).sum())
    fp = int(((predictions == 1) & (actual_values == 0)).sum())
    fn = int(((predictions == 0) & (actual_values == 1)).sum())

    # Calculate metrics

    precision = precision_score(
        actual_values, predictions, zero_division=0
    )

    recall = recall_score(
        actual_values, predictions, zero_division=0
    )

    f1 = f1_score(
        actual_values, predictions, zero_division=0
    )

    # Calculate business net value

    net_value = (
        tp * retention_rate * retained_customer_value
        - (tp + fp) * contact_cost
    )

    threshold_results.append({
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": net_value
    })


# Convert results to DataFrame

threshold_df = pd.DataFrame(threshold_results)

# Save threshold table

threshold_df.to_csv(
    "outputs/threshold_table.csv",
    index=False
)

# Find threshold with maximum net value

best_net_index = threshold_df["net_value_inr"].idxmax()

best_net_row = threshold_df.loc[best_net_index]

# Find threshold with maximum F1
# If there is a tie, choose the lower threshold

best_f1_value = threshold_df["f1"].max()

f1_best_rows = threshold_df[
    threshold_df["f1"] == best_f1_value
]

best_f1_row = f1_best_rows.sort_values(
    "threshold"
).iloc[0]

# Save chosen threshold information

chosen_threshold = {
    "threshold": float(best_net_row["threshold"]),
    "net_value_inr": float(best_net_row["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1_row["threshold"]),
    "net_value_at_f1_optimal_inr": float(
        best_f1_row["net_value_inr"]
    )
}

with open(
    "outputs/chosen_threshold.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(chosen_threshold, file, indent=4)


# Recalculate economics if contact cost doubles

double_cost = 1000

threshold_df["net_value_double_cost_inr"] = (
    threshold_df["tp"] * retention_rate * retained_customer_value
    - (threshold_df["tp"] + threshold_df["fp"]) * double_cost
)

double_cost_best = threshold_df.loc[
    threshold_df["net_value_double_cost_inr"].idxmax()
]


# Display results

print("\nTHRESHOLD TABLE")
print(threshold_df.round(4).to_string(index=False))

print("\nCHOSEN THRESHOLD")
print(json.dumps(chosen_threshold, indent=4))

print("\nWHEN CONTACT COST DOUBLES")
print("Best threshold:", double_cost_best["threshold"])
print(
    "Maximum net value INR:",
    double_cost_best["net_value_double_cost_inr"]
)

print("\nD5 COMPLETED")
print("Saved: outputs/threshold_table.csv")
print("Saved: outputs/chosen_threshold.json")

# ============================================================
# D6 - MODEL READ AND SCORE EVERYONE
# ============================================================

print("\n" + "=" * 60)
print("D6 - MODEL READ AND SCORE EVERYONE")
print("=" * 60)


# ------------------------------------------------------------
# 1. FIT LOGISTIC REGRESSION ON TRAINING DATA
# ------------------------------------------------------------

d6_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

d6_model.fit(X_train, y_train)


# ------------------------------------------------------------
# 2. SAVE LOGISTIC REGRESSION COEFFICIENTS
# ------------------------------------------------------------

lr_model = d6_model.named_steps["logisticregression"]

coefficients_df = pd.DataFrame({
    "feature": X.columns,
    "coefficient": lr_model.coef_[0]
})

coefficients_df.to_csv(
    "outputs/lr_coefficients.csv",
    index=False
)

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print(coefficients_df.round(4).to_string(index=False))


# ------------------------------------------------------------
# 3. GENERATE OUT-OF-FOLD CHURN PROBABILITIES
# ------------------------------------------------------------

oof_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Use clean features only.
# Each subscriber is predicted by a model
# that was not trained on that subscriber.

oof_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

oof_probabilities = cross_val_predict(
    oof_model,
    X,
    y,
    cv=oof_cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]


# ------------------------------------------------------------
# 4. READ CHOSEN THRESHOLD
# ------------------------------------------------------------

with open(
    "outputs/chosen_threshold.json",
    "r",
    encoding="utf-8"
) as file:
    chosen_threshold_data = json.load(file)

threshold = chosen_threshold_data["threshold"]

print("\nChosen threshold:", threshold)


# ------------------------------------------------------------
# 5. CREATE RISK BANDS
# ------------------------------------------------------------

risk_bands = []

for probability in oof_probabilities:

    if probability >= threshold:
        risk_bands.append("High")

    elif probability >= threshold / 2:
        risk_bands.append("Medium")

    else:
        risk_bands.append("Low")


# ------------------------------------------------------------
# 6. SAVE CHURN SCORES FOR ALL SUBSCRIBERS
# ------------------------------------------------------------

churn_scores_df = pd.DataFrame({
    "subscriber_id": df["subscriber_id"].values,
    "churn_probability": [
        round(float(probability), 4)
        for probability in oof_probabilities
    ],
    "risk_band": risk_bands
})

churn_scores_df.to_csv(
    "outputs/churn_scores.csv",
    index=False
)

print("\nCHURN SCORES SAMPLE")
print(churn_scores_df.head(10).to_string(index=False))


# ------------------------------------------------------------
# 7. CALCULATE OOF ROC-AUC
# ------------------------------------------------------------

oof_auc = roc_auc_score(y, oof_probabilities)


# ------------------------------------------------------------
# 8. CALCULATE RISK BAND SUMMARY
# ------------------------------------------------------------

summary_rows = {}
summary_churn_rates = {}

actual_churn = pd.Series(
    y.to_numpy(),
    index=churn_scores_df.index
)

for band in ["High", "Medium", "Low"]:

    band_mask = churn_scores_df["risk_band"] == band

    band_count = int(band_mask.sum())

    if band_count > 0:
        band_churn_rate = float(
            actual_churn[band_mask].mean()
        )
    else:
        band_churn_rate = 0.0

    summary_rows[band] = band_count
    summary_churn_rates[band] = round(
        band_churn_rate, 4
    )


# ------------------------------------------------------------
# 9. SAVE SUMMARY JSON
# ------------------------------------------------------------

churn_summary = {
    "oof_roc_auc": round(float(oof_auc), 4),
    "threshold": float(threshold),
    "rows_per_band": summary_rows,
    "churn_rate_per_band": summary_churn_rates
}

with open(
    "outputs/churn_scores_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(churn_summary, file, indent=4)


# ------------------------------------------------------------
# 10. DISPLAY FINAL RESULTS
# ------------------------------------------------------------

print("\nD6 - CHURN SCORE SUMMARY")

print(json.dumps(churn_summary, indent=4))

print("\nTOTAL SCORED SUBSCRIBERS:", len(churn_scores_df))

print("\nD6 COMPLETED")

print("Saved: outputs/lr_coefficients.csv")
print("Saved: outputs/churn_scores.csv")
print("Saved: outputs/churn_scores_summary.json")
