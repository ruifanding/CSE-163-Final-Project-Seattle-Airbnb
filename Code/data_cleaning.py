"""
Author: Ruifan Ding
Part: Data Cleaning
Description: Clean the Seattle Airbnb datasets for later analysis.
"""

import pandas as pd


def load_data():
    """
    Load the three csv datasets for this project.
    """
    calendar = pd.read_csv("calendar.csv")
    listings = pd.read_csv("listings.csv")
    reviews = pd.read_csv("reviews.csv")
    return calendar, listings, reviews


def clean_price(price):
    """
    Convert price column from string to a number.
    """
    cleaned_form = price.replace("$", "").replace(",", "")
    return float(cleaned_form)


def get_month(date):
    """
    Get the month from a date string.
    """
    return date[5:7]


def get_day_of_week(date):
    """
    Get the day of the week for a date in 2016. After this function,
    we will get numbers 0 to 6, and 0 represnents Sunady and 6
    represents Saturday.
    """
    days_in_month = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    month = int(date[5:7])
    day = int(date[8:10])
    total_days = sum(days_in_month[:month - 1]) + day - 1
    return (total_days + 5) % 7


def clean_calendar(calendar):
    """
    Clean calendar.csv file. Keep calendar records in 2016
    and convert availability into Boolean values.
    """
    data = calendar[calendar["date"] >= "2016-01-01"]
    data = data[data["date"] < "2017-01-01"].copy()
    data["month"] = data["date"].apply(get_month)
    data["day_of_week"] = data["date"].apply(get_day_of_week)
    data["is_available"] = data["available"] == "t"
    return data


def get_price_data(calendar):
    """
    Remove missing price values and then convert the valid price
    values into numbers.
    """
    data = calendar.dropna(subset=["price"]).copy()
    data["price"] = data["price"].apply(clean_price)
    return data


def clean_listings(listings):
    """
    Select the needed variables for the research questions
    from listings.csv file.
    """
    selected_columns = ["id", "neighbourhood_cleansed", "room_type",
                        "bedrooms", "accommodates"]
    data = listings[selected_columns].copy()
    return data


def get_listings_model(listings):
    """
    Remove listings with missing bedrooms for price prediction.
    """
    data = listings.dropna(subset=["bedrooms"]).copy()
    return data


def clean_reviews(reviews):
    """
    Keep historical reviews before January 4, 2016.
    """
    data = reviews[reviews["date"] < "2016-01-04"].copy()
    columns = ["id", "listing_id", "date"]
    data = data[columns].copy()
    return data


def main():
    """
    Clean the datasets and show their sizes.
    """
    calendar, listings, reviews = load_data()
    calendar = clean_calendar(calendar)
    prices = get_price_data(calendar)
    listings = clean_listings(listings)
    model_listings = get_listings_model(listings)
    reviews = clean_reviews(reviews)

    print("Cleaned Calendar:", calendar.shape)
    print("Valid Price Data:", prices.shape)
    print("Cleaned Listings:", listings.shape)
    print("Model Listings:", model_listings.shape)
    print("Historical Reviews:", reviews.shape)


if __name__ == "__main__":
    main()
