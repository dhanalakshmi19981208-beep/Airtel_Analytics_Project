
import os
import json
import time
import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):

    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    rows = []

    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    page = 1

    while True:

        failures = 0

        while True:

            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:

                stats["timeouts"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError("Maximum timeout retries exceeded")

                wait = 2 ** (failures - 1)

                sleep(wait)
                stats["simulated_wait_seconds"] += wait

                continue

            if response.status_code == 429:

                stats["rate_limited_429"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError("Maximum rate-limit retries exceeded")

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (failures - 1)

                sleep(wait)
                stats["simulated_wait_seconds"] += wait

                continue

            if response.status_code in (400, 401):
                raise RuntimeError(
                    f"API request failed with status {response.status_code}"
                )

            if not response.ok:
                raise RuntimeError(
                    f"Unexpected API status: {response.status_code}"
                )

            data = response.json()

            break

        if not data:
            break

        rows.extend(data)
        stats["pages_with_data"] += 1

        page += 1
    raw_rows_fetched = len(rows)
    seen = set()
    unique_rows = []

    for row in rows:

        ticket_id = row["ticket_id"]

        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)


    return unique_rows, stats, raw_rows_fetched


def main():

    api = MockTicketAPI()

    rows, stats, raw_rows_fetched = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    unique_tickets = len(rows)

    report = {
        "raw_rows_fetched": raw_rows_fetched,
        "unique_tickets": unique_tickets,
        "duplicates_removed": raw_rows_fetched - unique_tickets,
        **stats,
        "auth_failure_status": 401,
        "auth_failure_retried": False
    }

    # Test authentication failure
    auth_api = MockTicketAPI()

    auth_response = auth_api.get(
        page=1,
        per_page=50
    )

    report["auth_failure_status"] = auth_response.status_code
    report["auth_failure_retried"] = False

    if auth_response.status_code != 401:
        raise RuntimeError("Authentication test failed")

    # Save report
    os.makedirs("outputs", exist_ok=True)

    with open("outputs/ingest_report.json", "w") as file:
        json.dump(report, file, indent=4)

    # Display output
    print("INGESTION COMPLETED!")
    print("--------------------")
    print(report)


if __name__ == "__main__":
    main()
