"""
Author: Ruifan Ding
Part: Testing
Description: Test the main functions used in the Airbnb project.
"""

import pandas as pd
import data_cleaning
import data_combination
import Question_1
import Question_2
import Question_3


def test_data_cleaning():
    """
    Test data cleaning part functions, including date slicing,
    price conversion, and missing values.
    """
    calendar = pd.DataFrame({
        "date": ["2016-01-04", "2016-06-07", "2026-01-01"],
        "available": ["t", "f", "t"],
        "price": ["$1,200.00", None, "$100.00"]
    })
    cleaned = data_cleaning.clean_calendar(calendar)
    assert len(cleaned) == 2
    assert cleaned["month"].tolist() == ["01", "06"]
    assert cleaned["day_of_week"].tolist() == [1, 2]
    assert cleaned["is_available"].tolist() == [True, False]
    prices = data_cleaning.get_price_data(cleaned)
    assert prices["price"].tolist() == [1200.0]
    reviews = pd.DataFrame({"id": [1, 2],
                            "listing_id": [1, 1],
                            "date": ["2016-01-03", "2016-01-04"]})
    assert len(data_cleaning.clean_reviews(reviews)) == 1
    listings = pd.DataFrame({"bedrooms": [1, None]})
    assert len(data_cleaning.get_listings_model(listings)) == 1


def test_data_combination():
    """
    Test data combination part functions, including review counts,
    availability rates, and data combination.
    """
    reviews = pd.DataFrame({"listing_id": [1, 1]})
    calendar = pd.DataFrame({"listing_id": [1, 1, 2],
                             "is_available": [True, False, True]})
    counts = data_combination.get_review_counts(reviews)
    rates = data_combination.get_availability_rates(calendar)
    assert counts["review_count"].tolist() == [2]
    assert rates["availability_rate"].tolist() == [0.5, 1.0]
    listings = pd.DataFrame({"id": [1, 2],
                             "neighbourhood_cleansed": ["A", "B"],
                             "room_type": ["Private room", "Shared room"],
                             "bedrooms": [1, 2],
                             "accommodates": [2, 4]})
    q2 = data_combination.combine_q2(listings, counts, rates)
    assert q2["review_count"].tolist() == [2, 0]
    assert q2["availability_rate"].tolist() == [0.5, 1.0]
    prices = pd.DataFrame({"listing_id": [1, 2, 3],
                           "date": ["2016-01-04"] * 3,
                           "month": ["01"] * 3,
                           "day_of_week": [1] * 3,
                           "price": [100, 200, 300]})
    q3 = data_combination.combine_q3(prices, listings, counts)
    assert q3["listing_id"].tolist() == [1, 2]
    assert q3["review_count"].tolist() == [2, 0]
    assert q3["price"].tolist() == [100, 200]


def test_question_1():
    """
    Test question 1 part functions, including monthly mean,
    median, and count.
    """
    data = pd.DataFrame({
        "month": ["01", "01", "01", "02"],
        "price": [100, 200, 600, 150]
    })
    res = Question_1.get_monthly_prices(data)
    assert res["Mean Price"].tolist() == [300, 150]
    assert res["Median Price"].tolist() == [200, 150]
    assert res["Count"].tolist() == [3, 1]


def test_question_2():
    """
    Test question 2 part functions, including positive and
    negative correlations for different groups.
    """
    data = pd.DataFrame({
        "room_type": ["A", "A", "A", "B", "B", "B"],
        "review_count": [1, 2, 3, 1, 2, 3],
        "availability_rate": [0.2, 0.4, 0.6, 0.6, 0.4, 0.2]
    })
    res = Question_2.get_group_correlation(data, "room_type")
    assert res["Count"].tolist() == [3, 3]
    corr = res["Correlation"].tolist()
    assert abs(corr[0] - 1) < 0.000001
    assert abs(corr[1] + 1) < 0.000001


def test_question_3():
    """
    Test question 3 part functions, including feature preparation
    and model evaluation.
    """
    data = pd.DataFrame({"month": ["01", "02", "03", "10"],
                         "day_of_week": [1, 2, 3, 2],
                         "neighbourhood_cleansed": ["A", "B", "A", "B"],
                         "room_type": ["Private room"] * 4,
                         "bedrooms": [1, 2, 3, 4],
                         "accommodates": [2, 4, 6, 8],
                         "review_count": [10, 20, 30, 40],
                         "price": [100, 200, 300, 400]})
    x_train, x_test, y_train, y_test = \
        Question_3.prepare_features(data[:3], data[3:])
    assert x_train.columns.tolist() == x_test.columns.tolist()
    assert abs(x_train["bedrooms"].mean()) < 0.000001
    assert x_test["bedrooms"].tolist() == [2.0]
    assert x_test["neighbourhood_cleansed_B"].tolist() == [1]
    actual = pd.Series([100, 200, 300])
    predictions = pd.Series([200, 200, 200])
    r2, mse = Question_3.evaluate_model(actual, predictions)
    assert r2 == 0
    assert abs(mse - 20000 / 3) < 0.000001


def main():
    """
    Run all tests.
    """
    test_data_cleaning()
    test_data_combination()
    test_question_1()
    test_question_2()
    test_question_3()
    print("All tests passed!")


if __name__ == "__main__":
    main()
