"""
Author: Ruifan Ding
Part: Analysis code for Question 3
Description: Predict Airbnb rental prices using Linear Regression
and Lasso Regression.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_squared_error
import data_combination


def prepare_features(train_data, test_data):
    """
    Select features and labels, standardize numerical variables,
    and use dummy variables to represent categorical variables.
    """
    columns = ["month", "day_of_week", "neighbourhood_cleansed",
               "room_type", "bedrooms", "accommodates", "review_count"]
    x_train = train_data[columns].copy()
    x_test = test_data[columns].copy()
    y_train = train_data["price"]
    y_test = test_data["price"]
    x_train["month"] = x_train["month"].astype(int)
    x_test["month"] = x_test["month"].astype(int)
    numerical = ["month", "bedrooms", "accommodates", "review_count"]
    for column in numerical:
        mean = x_train[column].mean()
        std = x_train[column].std()
        x_train[column] = (x_train[column] - mean) / std
        x_test[column] = (x_test[column] - mean) / std
    categorical = ["day_of_week", "neighbourhood_cleansed", "room_type"]
    x_train = pd.get_dummies(x_train, columns=categorical, drop_first=True)
    x_test = pd.get_dummies(x_test, columns=categorical)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)
    return x_train, x_test, y_train, y_test


def train_linear(x_train, y_train):
    """
    Train a Linear Regression model.
    """
    model = LinearRegression()
    model.fit(x_train, y_train)
    return model


def train_lasso(x_train, y_train, alpha):
    """
    Train a Lasso Regression model with the given penalty.
    """
    model = Lasso(alpha=alpha, max_iter=1000)
    model.fit(x_train, y_train)
    return model


def cross_validate_lasso(train_data):
    """
    Choose the best alpha by using cross-validation.
    """
    alphas = [0.01, 0.1, 1, 10]
    scores = [0, 0, 0, 0]
    dates = [("2016-04-01", "2016-06-01"), ("2016-06-01", "2016-08-01"),
             ("2016-08-01", "2016-10-01")]
    for start, end in dates:
        training = train_data[train_data["date"] < start]
        validation = train_data[train_data["date"] >= start]
        validation = validation[validation["date"] < end]
        x_train, x_val, y_train, y_val = prepare_features(training, validation)
        for i in range(len(alphas)):
            model = train_lasso(x_train, y_train, alphas[i])
            predictions = model.predict(x_val)
            scores[i] += mean_squared_error(y_val, predictions)
    res = pd.DataFrame({"Alpha": alphas, "Validation MSE": scores})
    res["Validation MSE"] /= len(dates)
    best_alpha = alphas[scores.index(min(scores))]
    print(res)
    return best_alpha


def evaluate_model(y_test, predictions):
    """
    Calculate the R-squared and MSE of models to
    help compare which model is better.
    """
    mse = mean_squared_error(y_test, predictions)
    rss = ((y_test - predictions) ** 2).sum()
    tss = ((y_test - y_test.mean()) ** 2).sum()
    r2 = 1 - rss / tss
    return r2, mse


def compare_models(x_train, x_test, y_train, y_test, alpha):
    """
    Evaluate Linear Regression and Lasso Regression models.
    """
    linear = train_linear(x_train, y_train)
    linear_prediction = linear.predict(x_test)
    linear_r2, linear_mse = evaluate_model(y_test, linear_prediction)
    lasso = train_lasso(x_train, y_train, alpha)
    lasso_prediction = lasso.predict(x_test)
    lasso_r2, lasso_mse = evaluate_model(y_test, lasso_prediction)
    res = pd.DataFrame({"Model": ["Linear Regression", "Lasso Regression"],
                        "R-squared": [linear_r2, lasso_r2],
                        "MSE": [linear_mse, lasso_mse]})
    return res


def plot_model_results(results):
    """
    Plot the R-squared values of the two regression models.
    """
    fig, ax = plt.subplots()
    results.plot(x="Model", y="R-squared", kind="bar", ax=ax)
    plt.title("Model Performance Comparison")
    plt.xlabel("Model")
    plt.ylabel("R-squared")
    plt.xticks(rotation=0)
    fig.savefig("question_3_model_comparison.png")


def main():
    """
    Predict Airbnb rental prices and compare model performance.
    """
    q3_data = data_combination.prepare_datasets()[2]
    train_data = q3_data[q3_data["date"] < "2016-10-01"]
    test_data = q3_data[q3_data["date"] >= "2016-10-01"]
    best_alpha = cross_validate_lasso(train_data)
    x_train, x_test, y_train, y_test = prepare_features(
        train_data, test_data
    )
    results = compare_models(x_train, x_test, y_train, y_test, best_alpha)
    print("Best Alpha:", best_alpha)
    print(results)
    plot_model_results(results)


if __name__ == "__main__":
    main()
