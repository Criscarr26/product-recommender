import pytest

from recomendaciones import DATA, build_matrices, suggest_products


def test_builds_customer_product_counts_and_symmetric_similarity():
    matrix, similarity = build_matrices(DATA)
    assert matrix.loc[1, 101] == 1
    assert similarity.loc[101, 103] == pytest.approx(similarity.loc[103, 101])
    assert similarity.loc[101, 101] == pytest.approx(1.0)


def test_recommends_unpurchased_products_and_respects_limit():
    matrix, similarity = build_matrices(DATA)
    suggestions = suggest_products(1, matrix, similarity, top_n=2)
    assert list(suggestions.index) == [103]  # 104 shares no customers with 101 or 102
    history = [{"customer_id": c, "product_id": p} for c, p in [(1, 1), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2)]]
    limited = suggest_products(1, *build_matrices(history), top_n=1)
    assert list(limited.index) == [2]  # bought together twice, product 3 only once


def test_empty_history_is_rejected():
    with pytest.raises(ValueError, match="at least one row"):
        build_matrices([])


def test_missing_columns_are_rejected():
    with pytest.raises(ValueError, match="missing columns"):
        build_matrices([{"customer_id": 1}])


@pytest.mark.parametrize("bad_record", [{"customer_id": None, "product_id": 2}, {"customer_id": 1, "product_id": None}])
def test_missing_ids_are_rejected(bad_record):
    with pytest.raises(ValueError, match="missing customer or product IDs"):
        build_matrices([bad_record])


@pytest.mark.parametrize("top_n", [0, -1, 1.5, True])
def test_top_n_must_be_a_positive_integer(top_n):
    matrix, similarity = build_matrices(DATA)
    with pytest.raises(ValueError, match="positive integer"):
        suggest_products(1, matrix, similarity, top_n)


def test_unknown_customer_is_reported_clearly():
    matrix, similarity = build_matrices(DATA)
    with pytest.raises(ValueError, match="Unknown customer_id"):
        suggest_products(999, matrix, similarity)
