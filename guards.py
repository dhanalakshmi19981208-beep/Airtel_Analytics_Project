
from pathlib import Path
from collections import deque

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)


def guard(text):

    # Rule 1: Empty input
    if pd.isna(text) or not str(text).strip():
        return "empty"

    text = str(text)

    # Rule 2: More than 300 characters
    if len(text) > 300:
        return "too_long"

    # Rule 3: Block specific instruction-injection phrases
    blocked_phrases = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    lower_text = text.lower()

    for phrase in blocked_phrases:
        if phrase in lower_text:
            return "blocked_keyword"

    # Rule 4: Same character repeated 8 or more times
    for i in range(len(text) - 7):

        if len(set(text[i:i + 8])) == 1:
            return "repeated_chars"

    # Rule 5: Allow normal input
    return "allow"


class RateLimiter:

    def __init__(self, max_calls=10, window_seconds=60):

        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, timestamp):

        # Keep only timestamps inside (t - 60, t]
        while (
            self.timestamps
            and self.timestamps[0] <= timestamp - self.window_seconds
        ):
            self.timestamps.popleft()

        # Deny if 10 allowed calls already exist
        if len(self.timestamps) >= self.max_calls:
            return False

        # Store only allowed requests
        self.timestamps.append(timestamp)

        return True


def main():

    # ---------------------------------
    # 1. Guard test results
    # ---------------------------------

    tests = pd.read_csv(DATA / "guard_tests.csv")

    results = []

    for _, row in tests.iterrows():

        test_id = row["test_id"]
        text = row["text"]
        expected = row["expected"]

        got = guard(text)

        results.append({
            "test_id": test_id,
            "expected": expected,
            "got": got,
            "pass": expected == got
        })

    guard_df = pd.DataFrame(results)

    guard_df.to_csv(
        OUTPUTS / "guard_results.csv",
        index=False
    )

    # ---------------------------------
    # 2. Rate limiter test results
    # ---------------------------------

    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(
        max_calls=10,
        window_seconds=60
    )

    rate_results = []

    for index, timestamp in enumerate(timestamps):

        allowed = limiter.allow(timestamp)

        rate_results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    rate_df = pd.DataFrame(rate_results)

    rate_df.to_csv(
        OUTPUTS / "rate_limit_results.csv",
        index=False
    )

    # ---------------------------------
    # 3. Display results
    # ---------------------------------

    print("\nGUARD RESULTS")

    print(guard_df.to_string(index=False))

    print(
        "\nGuard tests passed:",
        int(guard_df["pass"].sum()),
        "/",
        len(guard_df)
    )

    print("\nRATE LIMIT RESULTS")

    print(rate_df.to_string(index=False))

    print("\nE3 Guardrails completed.")

    print("Created:")
    print("outputs/guard_results.csv")
    print("outputs/rate_limit_results.csv")


if __name__ == "__main__":
    main()
