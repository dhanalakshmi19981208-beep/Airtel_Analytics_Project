
import sqlite3
import pandas as pd
from pathlib import Path


# ==========================================
# PART B - DATABASE BUILD
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

DB_PATH = DATA_DIR / "care.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"

OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 1. DATABASE CONNECTION
# ==========================================

def get_connection():

    conn = sqlite3.connect(DB_PATH)

    # Enable foreign key checking
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# ==========================================
# 2. LOAD CSV FILES
# ==========================================

print("Reading CSV files...")

plans_df = pd.read_csv(DATA_DIR / "plans.csv")

subscribers_df = pd.read_csv(
    CLEAN_DIR / "subscribers.csv",
    dtype={"phone": "string"}
)

agents_df = pd.read_csv(DATA_DIR / "agents.csv")

tickets_df = pd.read_csv(CLEAN_DIR / "tickets.csv")

usage_df = pd.read_csv(CLEAN_DIR / "monthly_usage.csv")


# ==========================================
# 3. SELECT REQUIRED DATABASE COLUMNS
# Bookkeeping columns are excluded
# ==========================================

plans_df = plans_df[
    [
        "plan_id",
        "plan_name",
        "line",
        "monthly_price_inr",
        "data_cap_gb"
    ]
]

subscribers_df = subscribers_df[
    [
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
        "churned"
    ]
]

agents_df = agents_df[
    [
        "agent_id",
        "agent_name",
        "city",
        "hours_before",
        "hours_after"
    ]
]

tickets_df = tickets_df[
    [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text"
    ]
]

usage_df = usage_df[
    [
        "subscriber_id",
        "month",
        "data_gb"
    ]
]


# ==========================================
# 4. AUTOPAY CONVERSION
# Yes = 1, No = 0
# ==========================================

autopay_map = {
    "Yes": 1,
    "No": 0
}

subscribers_df["autopay"] = (
    subscribers_df["autopay"]
    .astype(str)
    .str.strip()
    .map(autopay_map)
)

if subscribers_df["autopay"].isna().any():
    raise ValueError("Invalid autopay values found!")


# ==========================================
# 5. DATABASE BUILD
# ==========================================

conn = get_connection()

try:

    cursor = conn.cursor()

    # Drop existing tables in foreign key order
    cursor.execute("DROP TABLE IF EXISTS monthly_usage")
    cursor.execute("DROP TABLE IF EXISTS tickets")
    cursor.execute("DROP TABLE IF EXISTS subscribers")
    cursor.execute("DROP TABLE IF EXISTS agents")
    cursor.execute("DROP TABLE IF EXISTS plans")

    # Read schema.sql
    with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
        schema_sql = file.read()

    cursor.executescript(schema_sql)

    print("\nDatabase schema created!")


    # ==========================================
    # 6. INSERT DATAFRAME INTO SQLITE
    # ==========================================

    def insert_dataframe(df, table_name):

        columns = list(df.columns)

        column_names = ", ".join(columns)

        placeholders = ", ".join(["?"] * len(columns))

        sql = f"""
            INSERT INTO {table_name}
            ({column_names})
            VALUES ({placeholders})
        """

        # Convert pandas NaN into SQLite NULL
        clean_df = df.astype(object).where(
            pd.notna(df),
            None
        )

        records = list(
            clean_df.itertuples(
                index=False,
                name=None
            )
        )

        cursor.executemany(sql, records)

        print(f"{table_name}: {len(records)} rows loaded")


    # ==========================================
    # 7. LOAD TABLES IN FOREIGN KEY ORDER
    # ==========================================

    insert_dataframe(plans_df, "plans")

    insert_dataframe(agents_df, "agents")

    insert_dataframe(subscribers_df, "subscribers")

    insert_dataframe(tickets_df, "tickets")

    insert_dataframe(usage_df, "monthly_usage")

    conn.commit()

    print("\nAll five tables loaded successfully!")


    # ==========================================
    # 8. CONSTRAINT TESTS
    # ==========================================

    constraint_results = []

    # Existing subscriber used as a template
    base_subscriber = subscribers_df.iloc[0].to_dict()

    subscriber_columns = [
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
        "country"
    ]

    base_subscriber["country"] = "India"


    # ==========================================
    # HELPER FUNCTION FOR SUBSCRIBER TESTS
    # ==========================================

    def test_subscriber_insert(
        test_name,
        changes,
        omit_columns=None
    ):

        test_row = base_subscriber.copy()

        test_row.update(changes)

        omit_columns = omit_columns or []

        columns = [
            col for col in subscriber_columns
            if col not in omit_columns
        ]

        values = [
            test_row.get(col)
            for col in columns
        ]

        placeholders = ", ".join(["?"] * len(columns))

        sql = f"""
            INSERT INTO subscribers
            ({", ".join(columns)})
            VALUES ({placeholders})
        """

        cursor.execute(f"SAVEPOINT {test_name}")

        try:

            cursor.execute(sql, values)

            # Roll back successful test insert too
            cursor.execute(f"ROLLBACK TO {test_name}")

            constraint_results.append({
                "test": test_name,
                "raised": False,
                "message": "No error raised"
            })

        except sqlite3.IntegrityError as error:

            message = str(error)

            cursor.execute(f"ROLLBACK TO {test_name}")

            constraint_results.append({
                "test": test_name,
                "raised": True,
                "message": message
            })

        finally:

            cursor.execute(f"RELEASE {test_name}")


    # ==========================================
    # TEST 1: UNKNOWN PLAN ID
    # Expected: FOREIGN KEY constraint failed
    # ==========================================

    test_subscriber_insert(
        "fk_unknown_plan",
        {
            "subscriber_id": "TEST_FK_PLAN",
            "plan_id": "P99",
            "phone": "9990000001"
        }
    )


    # ==========================================
    # TEST 2: DUPLICATE PRIMARY KEY
    # Expected: UNIQUE constraint failed:
    # subscribers.subscriber_id
    # ==========================================

    test_subscriber_insert(
        "pk_duplicate",
        {
            "subscriber_id": base_subscriber["subscriber_id"],
            "phone": "9990000005"
        }
    )


    # ==========================================
    # TEST 3: DUPLICATE PHONE
    # Expected: UNIQUE constraint failed:
    # subscribers.phone
    # ==========================================

    existing_phone = base_subscriber["phone"]

    test_subscriber_insert(
        "unique_phone",
        {
            "subscriber_id": "TEST_PHONE",
            "phone": existing_phone
        }
    )


    # ==========================================
    # TEST 4: NULL NAME
    # Expected: NOT NULL constraint failed
    # ==========================================

    test_subscriber_insert(
        "not_null_name",
        {
            "subscriber_id": "TEST_NULL_NAME",
            "phone": "9990000002",
            "name": None
        }
    )


    # ==========================================
    # TEST 5: UNKNOWN SUBSCRIBER IN TICKETS
    # Expected: FOREIGN KEY constraint failed
    # ==========================================

    base_ticket = tickets_df.iloc[0].to_dict()

    cursor.execute("SAVEPOINT fk_unknown_subscriber")

    try:

        cursor.execute(
            """
            INSERT INTO tickets (
                ticket_id,
                subscriber_id,
                created_at,
                category,
                channel,
                priority,
                city,
                agent_id,
                resolution_hours,
                text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "TEST_TICKET",
                "S9999",
                base_ticket["created_at"],
                base_ticket["category"],
                base_ticket["channel"],
                base_ticket["priority"],
                base_ticket["city"],
                base_ticket["agent_id"],
                base_ticket["resolution_hours"],
                base_ticket["text"]
            )
        )

        cursor.execute("ROLLBACK TO fk_unknown_subscriber")

        constraint_results.append({
            "test": "fk_unknown_subscriber",
            "raised": False,
            "message": "No error raised"
        })

    except sqlite3.IntegrityError as error:

        cursor.execute("ROLLBACK TO fk_unknown_subscriber")

        constraint_results.append({
            "test": "fk_unknown_subscriber",
            "raised": True,
            "message": str(error)
        })

    finally:

        cursor.execute("RELEASE fk_unknown_subscriber")


    # ==========================================
    # TEST 6: DEFAULT VALUES
    # country = India
    # support_calls_30d = 0
    # ==========================================

    cursor.execute("SAVEPOINT defaults")

    try:

        default_row = base_subscriber.copy()

        default_row["subscriber_id"] = "TEST_DEFAULTS"
        default_row["phone"] = "9990000004"

        # Do not provide these two columns.
        default_columns = [
            col for col in subscriber_columns
            if col not in [
                "country",
                "support_calls_30d"
            ]
        ]

        default_values = [
            default_row.get(col)
            for col in default_columns
        ]

        placeholders = ", ".join(
            ["?"] * len(default_columns)
        )

        cursor.execute(
            f"""
            INSERT INTO subscribers (
                {", ".join(default_columns)}
            )
            VALUES ({placeholders})
            """,
            default_values
        )

        # Read the default values from database
        cursor.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            ("TEST_DEFAULTS",)
        )

        country, support_calls = cursor.fetchone()

        constraint_results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={country};"
                f"support_calls_30d={support_calls}"
            )
        })

    finally:

        # Remove temporary default test row
        cursor.execute("ROLLBACK TO defaults")
        cursor.execute("RELEASE defaults")


    # ==========================================
    # 9. SAVE CONSTRAINT TEST REPORT
    # ==========================================

    constraint_df = pd.DataFrame(
        constraint_results,
        columns=["test", "raised", "message"]
    )

    constraint_df.to_csv(
        OUTPUT_DIR / "constraint_tests.csv",
        index=False
    )

    print("\nConstraint tests completed!")

    print("\nConstraint test report:")
    print(constraint_df.to_string(index=False))


    # ==========================================
    # 10. DATABASE ROW COUNTS
    # ==========================================

    table_names = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage"
    ]

    count_results = []

    for table in table_names:

        cursor.execute(
            f"SELECT COUNT(*) FROM {table}"
        )

        row_count = cursor.fetchone()[0]

        count_results.append({
            "table": table,
            "rows": row_count
        })

    counts_df = pd.DataFrame(
        count_results,
        columns=["table", "rows"]
    )

    counts_df.to_csv(
        OUTPUT_DIR / "db_counts.csv",
        index=False
    )

    print("\nDatabase counts:")
    print(counts_df.to_string(index=False))

    print("\nPart B database build completed!")


finally:

    conn.close()
