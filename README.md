# Product recommender

A Python product recommendation system using **item-item collaborative filtering**. From purchase history it builds a customer-product matrix, computes the **cosine similarity** between products, and recommends products most similar to what the customer already bought.

## Problem

Given a purchase history, find products that customers who bought the same items also tend to buy. This small example demonstrates recommendations from item co-occurrence without requiring product descriptions or an external service.

## Features

- Builds a customer x product count matrix with pandas.
- Computes cosine similarity between product columns.
- Sums similarities against a customer's purchased products and excludes previous purchases.
- Limits results to a configurable positive `top_n` value.
- Validates empty or incomplete purchase histories and unknown customers.

## How it works

1. The purchase history is turned into a customer x product matrix (pivot table with pandas).
2. Cosine similarity is computed between the columns (products): two products are similar if the same customers buy them.
3. For a given customer, the similarities of every product with everything they already bought are summed, previous purchases are excluded, and the top 5 are returned by default.
   Products with no customers in common score 0 and are never suggested.

## Stack

- Python 3.9 or newer
- pandas for the customer-product matrix
- scikit-learn for cosine similarity
- pytest for automated tests

## Structure

```text
recomendaciones.py            Matrix building and recommendation functions
requirements.txt              Runtime dependencies
requirements-dev.txt           Test dependencies
tests/test_recomendaciones.py  Unit and invalid-input tests
```

## Setup

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Usage

Run the sample:

```sh
python recomendaciones.py
```

The script includes a sample history and prints the recommendations for each customer. To use your own data, provide `customer_id` and `product_id` records:

```python
from recomendaciones import build_matrices, suggest_products

my_data = [
    {"customer_id": 1, "product_id": 101},
    {"customer_id": 1, "product_id": 102},
    {"customer_id": 2, "product_id": 101},
    {"customer_id": 2, "product_id": 103},
]
customer_product, similarity_df = build_matrices(my_data)
print(suggest_products(1, customer_product, similarity_df, top_n=5))
```

## Tests

Run the test suite with:

```sh
python -m pytest -q
```

Tests cover matrix and similarity behavior, recommendation exclusions and limits, missing data, invalid limits, and unknown customers.

## Synthetic data and simulations

The built-in `DATA` history is synthetic demonstration data. Customer and product IDs do not refer to real people or products.

## Limitations

- The example uses implicit purchase counts and has no ratings, timestamps, product details, or personalization beyond item co-occurrence.
- A customer who shares no products with others gets no recommendation: the classic cold-start problem of
  collaborative filtering.
- The bundled data is a six-row toy example, so there is no offline evaluation (precision@k) yet.

## Next steps

- Add a data-loading interface for an external CSV while keeping the in-code example.
- Evaluate ranking quality on a documented synthetic or approved dataset.
- Consider popularity-based fallback recommendations for customers with little history.

## License

[MIT](LICENSE)
