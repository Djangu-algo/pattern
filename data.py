import os
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# --- Configuration ---
DB_URL = "postgresql+psycopg://postgres:Nefertiti7@192.168.116.64/postgres?application_name=Python_App_Results_Summary"
TICKER_LIST_QUERY = "SELECT ticker, exchange FROM public.usa_stocks_sector_etfs WHERE ticker IS NOT NULL AND exchange IS NOT NULL"
PRICE_HISTORY_QUERY = """
SELECT
    datetime::DATE AS "Date",
    round(open::numeric, 2) AS "Open",
    round(high::numeric, 2) AS "High",
    round(low::numeric, 2) AS "Low",
    round(close::numeric, 2) AS "Close"
FROM
    public.pricehistory
WHERE
    symbol = :ticker AND exchange = :exchange
ORDER BY datetime ASC;
"""
OUTPUT_DIR = "ticker_data"

# --- Main Script ---

def fetch_tickers(engine):
    """Fetches the list of tickers and exchanges from the database."""
    print("Fetching ticker list...")
    try:
        with engine.connect() as conn:
            # Using text() to execute the raw SQL query
            result = conn.execute(text(TICKER_LIST_QUERY))
            tickers = result.fetchall()
            # Convert to list of dicts for easier handling
            ticker_list = [{"ticker": row[0], "exchange": row[1]} for row in tickers]
            print(f"Found {len(ticker_list)} tickers.")
            return ticker_list
    except SQLAlchemyError as e:
        print(f"Error fetching ticker list: {e}")
        return []

def fetch_and_save_price_history(engine, ticker, exchange):
    """Fetches price history for a single ticker and saves it to a CSV file."""
    print(f"Processing: {ticker} on {exchange}...")
    try:
        with engine.connect() as conn:
            # Use text() and pass parameters safely
            result = conn.execute(
                text(PRICE_HISTORY_QUERY),
                {"ticker": ticker, "exchange": exchange}
            )

            # Read data into a pandas DataFrame
            df = pd.DataFrame(result.fetchall(), columns=result.keys())

            if df.empty:
                print(f"  -> No data found for {ticker} on {exchange}.")
                return

            # Define the output file path
            # Clean ticker symbol to ensure valid filename (e.g., remove slashes)
            safe_ticker_name = ticker.replace("/", "_").replace("\\", "_")
            output_path = os.path.join(OUTPUT_DIR, f"{safe_ticker_name}.csv")

            # Save to CSV
            df.to_csv(output_path, index=False)
            print(f"  -> Successfully saved to {output_path}")

    except SQLAlchemyError as e:
        print(f"  -> Error processing {ticker} on {exchange}: {e}")
    except IOError as e:
        print(f"  -> Error saving file for {ticker}: {e}")

def main():
    """Main function to run the data export process."""

    # Create the output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

    try:
        # Database connection
        engine = create_engine(
            DB_URL,
            isolation_level="SERIALIZABLE",
            connect_args={'sslmode': "disable"}
        )

        # 1. Get the list of all tickers
        tickers_to_process = fetch_tickers(engine)

        if not tickers_to_process:
            print("No tickers to process. Exiting.")
            return

        # 2. Loop through each ticker and process it
        print("\nStarting price history export...")
        for item in tickers_to_process:
            fetch_and_save_price_history(engine, item["ticker"], item["exchange"])

        print("\nProcessing complete.")

    except SQLAlchemyError as e:
        print(f"Failed to connect to the database: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()

