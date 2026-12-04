from omnitrain.domain.table_columns import MANY_VALUES, cardinality_issue, is_number_column


def test_a_column_is_numbers_when_at_least_half_its_filled_cells_are():
    assert is_number_column(0, 0)  # nothing filled
    assert is_number_column(10, 5)
    assert not is_number_column(10, 4)


def test_a_mostly_unique_column_is_an_identifier():
    assert cardinality_issue(distinct=95, filled=100) == "identifier"
    assert cardinality_issue(distinct=19, filled=19) is None  # too few rows to tell
    assert cardinality_issue(distinct=20, filled=20) == "identifier"


def test_many_categories_are_flagged_and_a_few_are_not():
    assert cardinality_issue(distinct=MANY_VALUES + 1, filled=10_000) == "many_values"
    assert cardinality_issue(distinct=MANY_VALUES, filled=10_000) is None
    assert cardinality_issue(distinct=12, filled=45_000) is None  # Bank Marketing's "job"
