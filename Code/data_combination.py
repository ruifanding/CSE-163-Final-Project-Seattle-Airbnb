"""
Author: Ruifan Ding
Part: Data Combination
Description: Combine the Seattle Airbnb datasets into the
needed form for later analysis.
"""

import data_cleaning


def get_review_counts(reviews):
    """
    Calculate the number of historical reviews for each listing.
    Return them as DataFrame with a reset index.
    """
    data = reviews.copy()
    data["review_count"] = 1
    counts = data.groupby("listing_id")["review_count"].sum()
    counts = counts.reset_index()
    return counts


def get_availability_rates(calendar):
    """
    Calculate the availability rate for each listing in 2016.
    Return them as DataFrame with a reset index.
    """
    data = calendar[["listing_id", "is_available"]].copy()
    data["availability_rate"] = data["is_available"]
    rates = data.groupby("listing_id")["availability_rate"].mean()
    rates = rates.reset_index()
    return rates


def combine_q2(listings, review_counts, availability_rates):
    """
    Combine listing information, historical review counts,
    and availability rates for Question 2.
    """
    data = listings.merge(availability_rates, left_on="id",
                          right_on="listing_id", how="left")
    data = data.merge(review_counts, on="listing_id", how="left")
    data["review_count"] = data["review_count"].fillna(0)
    columns = ["listing_id", "neighbourhood_cleansed", "room_type",
               "review_count", "availability_rate"]
    data = data[columns].copy()
    return data


def combine_q3(prices, model_listings, review_counts):
    """
    Combine daily rental prices, listing information, and
    historical review counts for Question 3.
    """
    data = prices.merge(model_listings, left_on="listing_id",
                        right_on="id", how="inner")
    data = data.merge(review_counts, on="listing_id", how="left")
    data["review_count"] = data["review_count"].fillna(0)
    columns = ["listing_id", "date", "month", "day_of_week",
               "neighbourhood_cleansed", "room_type", "bedrooms",
               "accommodates", "review_count", "price"]
    data = data[columns].copy()
    return data


def prepare_datasets():
    """
    Clean and combine the datasets for all three questions.
    """
    calendar, listings, reviews = data_cleaning.load_data()
    calendar = data_cleaning.clean_calendar(calendar)
    prices = data_cleaning.get_price_data(calendar)
    listings = data_cleaning.clean_listings(listings)
    model_listings = data_cleaning.get_listings_model(listings)
    reviews = data_cleaning.clean_reviews(reviews)
    review_counts = get_review_counts(reviews)
    availability_rates = get_availability_rates(calendar)
    q1_data = prices
    q2_data = combine_q2(listings, review_counts, availability_rates)
    q3_data = combine_q3(prices, model_listings, review_counts)
    return q1_data, q2_data, q3_data


def main():
    """
    Prepare the datasets and show their sizes.
    """
    q1_data, q2_data, q3_data = prepare_datasets()
    print("Question 1 Dataset:", q1_data.shape)
    print("Question 2 Dataset:", q2_data.shape)
    print("Question 3 Dataset:", q3_data.shape)


if __name__ == "__main__":
    main()
