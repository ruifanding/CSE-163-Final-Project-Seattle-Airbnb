"""
Author: Ruifan Ding
Part: Analysis code for Question 1
Description: Analyze monthly Airbnb rental prices in Seattle.
"""

import pandas as pd
import matplotlib.pyplot as plt
import data_combination


def get_monthly_prices(data):
    """
    Calculate the mean, median, and number of price records
    group by month. Return a pandas DataFrame to store them.
    """
    grouped_price = data.groupby("month")["price"]
    monthly_prices = pd.DataFrame({"Mean Price": grouped_price.mean(),
                                   "Median Price": grouped_price.median(),
                                   "Count": grouped_price.count()})
    return monthly_prices


def plot_monthly_prices(monthly_prices):
    """
    Plot the mean and median rental prices by month in 2016.
    """
    fig, ax = plt.subplots()
    monthly_prices[["Mean Price", "Median Price"]].plot(kind="line", ax=ax)
    plt.title("Monthly Airbnb Rental Prices in Seattle in 2016")
    plt.xlabel("Month")
    plt.ylabel("Rental Price ($)")
    plt.xticks(range(len(monthly_prices)), monthly_prices.index)
    fig.savefig("question_1_monthly_prices.png")
    plt.close(fig)


def main():
    """
    Analyze monthly rental prices and create a line plot.
    """
    q1_data = data_combination.prepare_datasets()[0]
    monthly_prices = get_monthly_prices(q1_data)
    print(monthly_prices)
    plot_monthly_prices(monthly_prices)


if __name__ == "__main__":
    main()
