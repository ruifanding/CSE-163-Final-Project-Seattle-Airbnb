"""
Author: Ruifan Ding
Part: Analysis code for Question 2
Description: Analyze the relationship between historical reviews
and Airbnb availability in Seattle.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import data_combination


def calculate_correlation(x, y):
    """
    Calculate the Pearson correlation between two numeric variables.
    """
    x_diff = x - x.mean()
    y_diff = y - y.mean()
    numerator = (x_diff * y_diff).sum()
    denominator = ((x_diff ** 2).sum() * (y_diff ** 2).sum()) ** 0.5
    return numerator / denominator


def get_group_correlation(data, column):
    """
    Calculate the correlation and number of listings for each group.
    Return the results as a DataFrame.
    """
    res = []
    grouped = data.groupby(column)
    for key, group in grouped:
        correlation = calculate_correlation(
            group["review_count"], group["availability_rate"]
        )
        res.append({column: key,
                    "Correlation": correlation,
                    "Count": len(group)})
    return pd.DataFrame(res)


def plot_reviews_availability(data):
    """
    Plot the relationship between historical reviews and
    availability rates.
    """
    sns.relplot(x="review_count", y="availability_rate", data=data)
    plt.title("Historical Reviews and Airbnb Availability")
    plt.xlabel("Number of Historical Reviews")
    plt.ylabel("Availability Rate")
    plt.tight_layout()
    plt.savefig("question_2_reviews_availability.png")


def plot_room_correlation(room_data):
    """
    Plot the Pearson correlations for different room types.
    """
    fig, ax = plt.subplots()
    room_data.plot(x="room_type", y="Correlation",
                   kind="bar", ax=ax)
    plt.title("Correlation by Room Type")
    plt.xlabel("Room Type")
    plt.ylabel("Correlation")
    plt.xticks(rotation=0)
    fig.savefig("question_2_room_correlation.png")


def main():
    """
    Analyze the relationship between historical reviews and
    availability rates for different listings.
    """
    q2_data = data_combination.prepare_datasets()[1]
    overall_correlation = calculate_correlation(
        q2_data["review_count"], q2_data["availability_rate"]
    )
    room_data = get_group_correlation(q2_data, "room_type")
    neighbor_data = get_group_correlation(
        q2_data, "neighbourhood_cleansed"
    )
    print("Overall Correlation:", overall_correlation)
    print("\nCorrelation by Room Type:")
    print(room_data)
    print("\nCorrelation by Neighborhood:")
    print(neighbor_data.to_string())
    plot_reviews_availability(q2_data)
    plot_room_correlation(room_data)


if __name__ == "__main__":
    main()
