from recomendaciones import DATA, build_matrices, suggest_products


def test_recommends_what_similar_customers_bought():
    matrix, similarity = build_matrices(DATA)
    # Customers 1 and 2 share product 101, so customer 1 should be offered 103
    assert list(suggest_products(1, matrix, similarity).index) == [103]


def test_never_recommends_a_product_already_bought():
    matrix, similarity = build_matrices(DATA)
    for customer in matrix.index:
        bought = set(matrix.columns[matrix.loc[customer] > 0])
        assert not bought & set(suggest_products(customer, matrix, similarity).index)


def test_returns_nothing_without_shared_customers():
    matrix, similarity = build_matrices(DATA)
    assert suggest_products(3, matrix, similarity).empty


def test_respects_top_n():
    data = [{"customer_id": c, "product_id": p} for c, p in
            [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1)]]
    matrix, similarity = build_matrices(data)
    assert len(suggest_products(2, matrix, similarity, top_n=2)) == 2
