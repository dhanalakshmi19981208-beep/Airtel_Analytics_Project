
import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, clean_for_prompt, parse, check
from mock_llm import mock_extract


BASE_DIR = Path(__file__).resolve().parent

TICKETS_FILE = BASE_DIR / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def extract(ticket_id, text, max_attempts):

    feedback = ""
    last_failure = ""
    total_prompt_chars = 0

    for attempt in range(1, max_attempts + 1):

        prompt = build_prompt(text, feedback)

        total_prompt_chars += len(prompt)

        raw = mock_extract(
            prompt,
            ticket_id,
            attempt
        )

        try:
            result = parse(raw)

        except ValueError as exc:

            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                + str(exc)
            )

            continue

        problems = check(result)

        if problems:

            last_failure = "validation"

            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )

            continue

        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "result": result,
            "prompt_chars": total_prompt_chars
        }

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "result": None,
        "prompt_chars": total_prompt_chars
    }


def run_extraction(max_attempts, tickets):

    results = []

    total_calls = 0
    total_prompt_chars = 0

    for _, row in tickets.iterrows():

        output = extract(
            row["ticket_id"],
            clean_for_prompt(row["text"]),
            max_attempts
        )

        total_calls += output["attempts"]
        total_prompt_chars += output["prompt_chars"]

        results.append({
            "ticket_id": row["ticket_id"],
            "status": output["status"],
            "attempts": output["attempts"],
            "failure_reason": output["failure_reason"],
            "issue_type": output["issue_type"],
            "urgency": output["urgency"]
        })

    accepted = sum(
        item["status"] == "accepted"
        for item in results
    )

    rejected = len(results) - accepted

    return {
        "results": results,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_calls / len(tickets),
        "prompt_chars": total_prompt_chars
    }


def main():

    tickets = pd.read_csv(TICKETS_FILE)

    # First 300 tickets in ticket_id order
    tickets = tickets.sort_values(
        "ticket_id",
        kind="stable"
    ).head(300).copy()

    # Prompt cleaning measurement
    before = tickets["text"].astype(str).str.len().sum()

    cleaned = tickets["text"].astype(str).apply(
        clean_for_prompt
    )

    after = cleaned.str.len().sum()

    reduction = (
        (before - after) / before * 100
        if before else 0
    )

    cleaning_result = {
        "chars_before": int(before),
        "chars_after": int(after),
        "reduction_pct": round(reduction, 2)
    }

    with open(
        OUTPUT_DIR / "prompt_cleaning.json",
        "w"
    ) as file:
        json.dump(cleaning_result, file, indent=4)

    # Run extraction with 1, 2 and 3 attempts
    tradeoff_rows = []

    for max_attempts in [1, 2, 3]:

        result = run_extraction(
            max_attempts,
            tickets
        )

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": result["accepted"],
            "rejected": result["rejected"],
            "mean_attempts": result["mean_attempts"],
            "prompt_chars": result["prompt_chars"]
        })

        print(
            f"Attempts {max_attempts}: "
            f"Accepted={result['accepted']}, "
            f"Rejected={result['rejected']}, "
            f"Mean attempts={result['mean_attempts']:.4f}"
        )

        # Save detailed results for two attempts
        if max_attempts == 2:

            pd.DataFrame(
                result["results"]
            ).to_csv(
                OUTPUT_DIR / "extraction_results.csv",
                index=False
            )

    pd.DataFrame(
        tradeoff_rows
    ).to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        index=False
    )

    # Extraction quality
    two_attempt_result = run_extraction(2, tickets)

    accepted_rows = [
        item for item in two_attempt_result["results"]
        if item["status"] == "accepted"
    ]

    category_mapping = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    ticket_categories = tickets.set_index(
        "ticket_id"
    )["category"].to_dict()

    agreements = 0

    for item in accepted_rows:

        expected = category_mapping.get(
            ticket_categories[item["ticket_id"]],
            "other"
        )

        if item["issue_type"] == expected:
            agreements += 1

    quality = {
        "accepted": len(accepted_rows),
        "issue_type_agreement": (
            agreements / len(accepted_rows)
            if accepted_rows else 0
        )
    }

    with open(
        OUTPUT_DIR / "extraction_quality.json",
        "w"
    ) as file:
        json.dump(quality, file, indent=4)

    print("\nPrompt cleaning:", cleaning_result)
    print("Extraction quality:", quality)
    print("\nE1 extraction completed.")


if __name__ == "__main__":
    main()
