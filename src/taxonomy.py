"""Pain-point taxonomy: classify telecom complaint text into the 5 signal domains.

Domains (from the reference deck, slide 4):
  network, billing, self_service, support, product

Method: keyword-lexicon multi-label scoring (primary = argmax hits).
Also flags churn intent. Applied to Comcast narratives + Twitter telecom threads.
"""

import re

import pandas as pd

# keywords are prefix-stems matched at a word boundary, so "charg" covers
# charge/charged/charges/overcharging is NOT covered (no leading boundary) —
# compound variants get their own stem entry where common (e.g. "overcharg")
LEXICON = {
    "network": [
        "outage", "slow", "speed", "dropped", "drop out", "dropping", "signal",
        "coverage", "connect", "disconnect", "buffer", "latency", "no service",
        "internet", "keeps going out", "intermittent", "lte", "5g", "wifi",
        "wi-fi", "reception", "packet loss", "unreliable", "down again",
        "spotty", "throttl",
    ],
    "billing": [
        "bill", "charg", "overcharg", "refund", "credit", "payment", "pay",
        "fee", "overage", "price", "pricing", "cost", "promo", "rate",
        "autopay", "invoice", "data cap", "expensive", "increase", "owe",
        "collections", "deposit",
    ],
    "self_service": [
        "app", "website", "web site", "portal", "login", "log in", "password",
        "online account", "sign in", "error message", "site", "chat bot",
        "chatbot", "online chat", "page won't", "crash", "won't load",
        "upload", "logged out",
    ],
    "support": [
        "agent", "representative", "rep ", "customer service", "on hold",
        "hold for", "wait", "transferred", "hung up", "call back", "callback",
        "no response", "escalat", "supervisor", "ticket", "technician",
        "tech ", "appointment", "no show", "promised", "rude", "unhelpful",
        "runaround", "no one", "nobody", "dm ", "dmed", "no reply",
    ],
    "product": [
        "equipment", "router", "modem", "cable box", "set top", "device",
        "channel", "dvr", "remote", "receiver", "install", "upgrade", "phone",
        "sim", "hotspot", "defective", "broken", "replacement", "firmware",
        "stream", "on demand", "guide",
    ],
}

CHURN_PATTERNS = re.compile(
    r"\b(cancel(l?ing|l?ed)?|switch(ing|ed)? to|leav(e|ing) (you|comcast|sprint"
    r"|verizon|t-?mobile|spectrum)|going to (att|at&t|verizon|t-?mobile|sprint"
    r"|spectrum|dish|directv)|take my business|done with)\b",
    re.IGNORECASE,
)

DOMAINS = list(LEXICON)

_compiled = {
    d: re.compile("|".join(rf"\b{re.escape(k)}" for k in kws), re.IGNORECASE)
    for d, kws in LEXICON.items()
}


def classify(texts: pd.Series) -> pd.DataFrame:
    """Score each text against every domain; primary = argmax hit count."""
    out = pd.DataFrame(index=texts.index)
    for d, rx in _compiled.items():
        out[f"hits_{d}"] = texts.str.count(rx)
    hit_cols = [f"hits_{d}" for d in DOMAINS]
    out["primary_domain"] = (
        out[hit_cols]
        .rename(columns=lambda c: c.removeprefix("hits_"))
        .idxmax(axis=1)
        .where(out[hit_cols].sum(axis=1) > 0, "unclassified")
    )
    out["n_domains"] = (out[hit_cols] > 0).sum(axis=1)
    out["churn_intent"] = texts.str.contains(CHURN_PATTERNS)
    return out


def main():
    # --- Comcast ConsumerAffairs narratives ---
    ca = pd.read_csv("data/raw/comcast/comcast_consumeraffairs_complaints.csv")
    ca = ca.dropna(subset=["text"]).drop_duplicates("text").reset_index(drop=True)
    ca = pd.concat([ca, classify(ca["text"])], axis=1)
    ca["source"] = "comcast_narratives"

    # --- Twitter telecom threads ---
    tw = pd.read_parquet("data/processed/twitter_telecom_threads.parquet")
    tw = pd.concat([tw, classify(tw["text"])], axis=1)
    tw["source"] = "twitter_threads"

    for name, df in [("COMCAST NARRATIVES", ca), ("TWITTER THREADS", tw)]:
        dist = df["primary_domain"].value_counts(normalize=True).round(3)
        print(f"\n=== {name} (n={len(df):,}) ===")
        print(dist.to_string())
        print(f"multi-domain (2+): {(df['n_domains'] >= 2).mean():.1%}")
        print(f"churn intent:      {df['churn_intent'].mean():.1%}")

    # churn intent by domain — which pains drive leaving?
    both = pd.concat(
        [ca[["primary_domain", "churn_intent", "source"]],
         tw[["primary_domain", "churn_intent", "source"]]]
    )
    print("\n=== churn-intent rate by primary domain (both sources) ===")
    print(
        both.groupby("primary_domain")["churn_intent"]
        .agg(["mean", "size"]).round(3)
        .sort_values("mean", ascending=False).to_string()
    )

    ca.to_parquet("data/processed/comcast_labelled.parquet", index=False)
    tw.to_parquet("data/processed/twitter_labelled.parquet", index=False)
    print("\nsaved -> data/processed/{comcast,twitter}_labelled.parquet")


if __name__ == "__main__":
    main()
