
import pandas as pd

# Part B input files
files = {
    "plans": "data/plans.csv",
    "subscribers": "data/clean/subscribers.csv",
    "agents": "data/agents.csv",
    "tickets": "data/clean/tickets.csv",
    "monthly_usage": "data/clean/monthly_usage.csv"
}

for table_name, file_path in files.items():

    print("\n" + "=" * 60)
    print("TABLE:", table_name)
    print("=" * 60)

    df = pd.read_csv(file_path)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nTotal Rows:", len(df))

    print("\nFirst 3 Rows:")
    print(df.head(3).to_string(index=False))

    print("\nMissing Values:")
    print(df.isna().sum())
