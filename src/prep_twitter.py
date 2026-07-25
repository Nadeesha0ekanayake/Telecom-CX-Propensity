"""Extract telecom-brand support threads from the Customer Support on Twitter dataset.

Reconstructs customer-side thread text for tweets answered by telecom handles.
Output: data/processed/twitter_telecom_threads.parquet
"""

import pandas as pd

TELECOM_HANDLES = [
    "sprintcare",
    "TMobileHelp",
    "Ask_Spectrum",
    "VerizonSupport",
    "comcastcares",
]

RAW = "data/raw/twitter/twcs/twcs.csv"
OUT = "data/processed/twitter_telecom_threads.parquet"


def main():
    df = pd.read_csv(RAW)
    print(f"loaded {len(df):,} tweets")

    brand_tweets = df[df["author_id"].isin(TELECOM_HANDLES)]

    # customer tweets that a telecom handle replied to
    replied_ids = (
        brand_tweets["in_response_to_tweet_id"].dropna().astype("int64").unique()
    )
    cust = df[df["tweet_id"].isin(replied_ids) & df["inbound"]].copy()

    # which brand answered each customer tweet
    parent_to_brand = (
        brand_tweets.dropna(subset=["in_response_to_tweet_id"])
        .astype({"in_response_to_tweet_id": "int64"})
        .drop_duplicates("in_response_to_tweet_id")
        .set_index("in_response_to_tweet_id")["author_id"]
    )
    cust["brand"] = cust["tweet_id"].map(parent_to_brand)

    # group consecutive tweets by the same customer to the same brand into one thread
    cust["created_at"] = pd.to_datetime(
        cust["created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce"
    )
    threads = (
        cust.sort_values("created_at")
        .groupby(["author_id", "brand"], as_index=False)
        .agg(
            text=("text", " ".join),
            n_tweets=("tweet_id", "size"),
            first_at=("created_at", "min"),
            last_at=("created_at", "max"),
        )
    )
    # strip @mentions of the brands from text
    threads["text"] = threads["text"].str.replace(r"@\w+", "", regex=True).str.strip()
    threads = threads[threads["text"].str.len() >= 30]

    threads.to_parquet(OUT, index=False)
    print(f"saved {len(threads):,} customer threads -> {OUT}")
    print(threads["brand"].value_counts().to_string())


if __name__ == "__main__":
    main()
