"""Item-item product recommendations from synthetic purchase history.

Builds a customer-product matrix from purchase history, computes cosine
similarity between products, and recommends products similar to those already
purchased by each customer.
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from pandas import DataFrame, Series
from typing import Any, Sequence

# Synthetic example purchase history (customer -> product).
DATA = [
    {"customer_id": 1, "product_id": 101},
    {"customer_id": 1, "product_id": 102},
    {"customer_id": 2, "product_id": 101},
    {"customer_id": 2, "product_id": 103},
    {"customer_id": 3, "product_id": 104},
    {"customer_id": 3, "product_id": 105},
]


def build_matrices(data: Sequence[dict[str, Any]]) -> tuple[DataFrame, DataFrame]:
    """Build customer-product counts and item-item cosine similarities."""
    if not data:
        raise ValueError("Purchase history must contain at least one row.")
    df = pd.DataFrame(data)
    required = {"customer_id", "product_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Purchase history is missing columns: {', '.join(sorted(missing))}")
    if df[list(required)].isna().any().any():
        raise ValueError("Purchase history cannot contain missing customer or product IDs.")
    customer_product = df.pivot_table(
        index="customer_id", columns="product_id", aggfunc=len, fill_value=0
    )
    if customer_product.empty:
        raise ValueError("Purchase history must contain at least one valid customer-product pair.")
    similarity = cosine_similarity(customer_product.T)
    similarity_df = pd.DataFrame(
        similarity,
        index=customer_product.columns,
        columns=customer_product.columns,
    )
    return customer_product, similarity_df


def suggest_products(
    customer_id: Any,
    customer_product: DataFrame,
    similarity_df: DataFrame,
    top_n: int = 5,
) -> Series:
    """Return up to ``top_n`` unpurchased products ranked by similarity."""
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if customer_id not in customer_product.index:
        raise ValueError(f"Unknown customer_id: {customer_id}")
    row = customer_product.loc[customer_id]
    purchased = row[row > 0].index

    # Sum each candidate product's similarity to everything the customer bought.
    scores = similarity_df.loc[purchased].sum(axis=0)

    # Exclude only products the customer already purchased.
    scores = scores[~scores.index.isin(purchased)]

    # A similarity of 0 means no customer bought both products: it is not a suggestion
    scores = scores[scores > 0]

    return scores.sort_values(ascending=False).head(top_n)


if __name__ == "__main__":
    customer_product, similarity_df = build_matrices(DATA)
    for customer in customer_product.index:
        print(f"Recommendations for customer {customer}:")
        suggestions = suggest_products(customer, customer_product, similarity_df)
        print(suggestions if not suggestions.empty else "Not enough shared purchases to recommend anything")
        print()
