import pandas as pd

from copilot.data import (
    APPLICATION_COLUMNS,
    LEAKAGE_COLUMNS,
    clean_desc,
    make_target,
    time_split,
    to_numeric_features,
)


def test_no_leakage_column_is_a_feature():
    assert not set(APPLICATION_COLUMNS) & set(LEAKAGE_COLUMNS)


def test_make_target_maps_and_drops():
    df = pd.DataFrame({"loan_status": ["Fully Paid", "Charged Off", "Current",
        "Does not meet the credit policy. Status:Charged Off", "Late (31-120 days)"]})
    out = make_target(df)
    assert out["default"].tolist() == [0, 1, 1]


def test_clean_desc_strips_prefix_and_html():
    raw = "  Borrower added on 12/01/11 > I want to pay off 3 cards.<br>Thanks &amp; regards  "
    assert clean_desc(raw) == "I want to pay off 3 cards. Thanks & regards"


def test_clean_desc_strips_numbered_stamps():
    raw = "569590 added on 11/06/09 > We married in June. 569590 added on 11/07/09 > She works part time."
    assert clean_desc(raw) == "We married in June. She works part time."
    assert clean_desc("No late payments to date 541235 added on 10/14/09") == "No late payments to date"


def test_clean_desc_empty_cases():
    for raw in [None, float("nan"), "   ", "Borrower added on 12/01/11 >  <br>"]:
        assert clean_desc(raw) == ""


def _row(**overrides):
    # one valid value for every APPLICATION_COLUMNS entry, then the messy ones on top
    base = {c: 1 for c in APPLICATION_COLUMNS} | {"grade": "B", "sub_grade": "B2",
            "home_ownership": "RENT", "verification_status": "Verified", "purpose": "credit_card",
            "earliest_cr_line": "Jan-2001"}
    return pd.DataFrame([base | overrides])


def test_numeric_parsing_messy_strings():
    out = to_numeric_features(_row(int_rate="13.56%", term=" 36 months", emp_length="10+ years", revol_util=None))
    assert out.loc[0, "int_rate"] == 13.56 and out.loc[0, "term"] == 36 and out.loc[0, "emp_length"] == 10
    assert pd.isna(out.loc[0, "revol_util"])


def test_emp_length_short_and_na():
    assert to_numeric_features(_row(emp_length="< 1 year")).loc[0, "emp_length"] == 0
    assert pd.isna(to_numeric_features(_row(emp_length="n/a")).loc[0, "emp_length"])


def test_time_split_has_no_overlap():
    df = pd.DataFrame({"issue_year": [2010, 2011, 2012, 2013, 2013]})
    tr, te = time_split(df, test_year=2013)
    assert tr["issue_year"].max() < 2013 and (te["issue_year"] == 2013).all()


def test_grade_and_sub_grade_are_ordered_numbers():
    out = to_numeric_features(_row(grade="C", sub_grade="C4"))
    assert out.loc[0, "grade"] == 3 and out.loc[0, "sub_grade"] == 14


def test_credit_history_years_at_issue_date():
    out = to_numeric_features(_row(earliest_cr_line="Jan-2001", issue_d="Jan-2011"))
    assert abs(out.loc[0, "credit_history_years"] - 10) < 0.01
    assert "earliest_cr_line" not in out.columns


def test_one_hot_columns_fixed_even_for_unseen_value():
    a = to_numeric_features(_row(purpose="credit_card"))
    b = to_numeric_features(_row(purpose="something_new"))
    assert list(a.columns) == list(b.columns)
    assert a.loc[0, "purpose=credit_card"] == 1 and b.filter(like="purpose=").sum(axis=1)[0] == 0
