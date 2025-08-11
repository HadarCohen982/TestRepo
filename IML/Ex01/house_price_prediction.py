import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from typing import NoReturn
from linear_regression import LinearRegression
from sklearn.model_selection import train_test_split


def pre_all(X: pd.DataFrame, y: pd.Series):
    y_null_index = y[y.isnull()].index
    y_neg_index = y[y < 0].index
    y = y.drop(y_null_index)
    X = X.drop(y_null_index)
    X = X.drop(y_neg_index)
    y = y.drop(y_neg_index)
    y = y.apply(lambda x: float(x))
    return X,y


def preprocess_train(X: pd.DataFrame, y: pd.Series):
    """
    preprocess training data.
    Parameters
    ----------
    X: pd.DataFrame
    the loaded data
    y: pd.Series

    Returns
    -------
    A clean, preprocessed version of the data
    """

    X = X.drop(["id", "date"], axis=1)

    for f in X.columns:
        X[f] = X[f].fillna(value=X[f].mean())

    X['age'] = 2024 - X['yr_built']
    X['renovated'] = X['yr_renovated'].apply(lambda x: 1 if x > 0 else 0)
    X['overall_size'] = X['sqft_living'] + X['sqft_lot']

    r = ['yr_built','yr_renovated']
    X = X.drop(r, axis=1)
    return X, y


def preprocess_test(X: pd.DataFrame):
    """
    preprocess test data. You are not allowed to remove rows from X, but only edit its columns.
    Parameters
    ----------
    X: pd.DataFrame

    the loaded data

    Returns
    -------
    A preprocessed version of the test data that matches the coefficients format.
    """

    X = X.drop(["id", "date"], axis=1)

    for f in X.columns:
        X[f] = X[f].fillna(value=X[f].mean())

    X['age'] = 2024 - X['yr_built']
    X['renovated'] = X['yr_renovated'].apply(lambda x: 1 if x > 0 else 0)
    X['overall_size'] = X['sqft_living'] + X['sqft_lot']

    remove = ['yr_built','yr_renovated']
    X = X.drop(remove, axis=1)
    return X


def feature_evaluation(X: pd.DataFrame, y: pd.Series, output_path: str = ".")-> NoReturn :
    """
    Create scatter plot between each feature and the response.
    - Plot title specifies feature name
    - Plot title specifies Pearson Correlation between feature and response
    - Plot saved under given folder with file name including feature name
    Parameters
    ----------
    X : DataFrame of shape (n_samples, n_features)
    Design matrix of regression problem

    y : array-like of shape (n_samples, )
    Response vector to evaluate against

    output_path: str (default ".")
    Path to folder in which plots are saved
    """
    y_std = np.std(y)
    for f in X.columns:
        x_std_f = np.std(X[f])
        p_cov = np.cov(X[f], y)[0, 1]
        pearson_correlation = p_cov / (x_std_f * y_std)


        plt.figure(figsize=(8, 6))
        plt.scatter(X[f], y, alpha=0.6 , s=10)
        plt.title(f"{f} (Pearson Correlation: {pearson_correlation})")
        plt.xlabel(f)
        plt.ylabel("Response")
        plt.grid(True)
        plt.savefig(os.path.join(output_path, f"{f}.png"))
        plt.close()


def fit_and_evaluate(X_train,Y_train,X_test,Y_test,percentages_range):
    mean_loss, std_loss = [], []
    for p in percentages_range:
        l = []
        for i in range(10):
            sample_size = int(p * len(X_train_proccessed)/100)
            X_sampled = X_train.sample(n=sample_size, random_state=i)
            y_sampled = Y_train.sample(n=sample_size, random_state=i)

            lin_model = LinearRegression(include_intercept=True)
            lin_model.fit(X_sampled,y_sampled)
            loss = lin_model.loss(X_test, Y_test)

            l.append(loss)

        mean_loss.append(np.mean(l))
        std_loss.append(np.std(l))

    return mean_loss,std_loss


if __name__ == '__main__':

    df = pd.read_csv("house_prices.csv")
    X, y = df.drop("price", axis=1), df.price
    X,y = pre_all(X,y) #deletes all the rows with null or negetive values in the price
    
    # Question 2 - split train test

    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=26, test_size=0.25)

    # Question 3 - preprocessing of housing prices train dataset

    X_train_proccessed , Y_train_proccessed = preprocess_train(X_train,y_train)

    # Question 4 - Feature evaluation of train dataset with respect to response

    # output_path = r"C:\Users\Amit Joseph\Desktop\Programming_Courses\IML\Exercise\Ex01\pics"
    feature_evaluation(X_train_proccessed,Y_train_proccessed)

    # Question 5 - preprocess the test data

    X_test_proccessed = preprocess_test(X_test)


    # Question 6 - Fit model over increasing percentages of the overall training data
    # For every percentage p in 10%, 11%, ..., 100%, repeat the following 10 times:
    # 1) Sample p% of the overall training data
    # 2) Fit linear model (including intercept) over sampled set
    # 3) Test fitted model over test set
    # 4) Store average and variance of loss over test set
    # Then plot average loss as function of training size with error ribbon of size (mean-2*std, mean+2*std)

    percentages_range = list(range(10, 101))
    mean_loss,std_loss = fit_and_evaluate(X_train_proccessed,Y_train_proccessed,
                                            X_test_proccessed,y_test,percentages_range)
    mean_loss = np.array(mean_loss)
    std_loss = np.array(std_loss)


    plt.figure(figsize=(10, 6))
    plt.plot(percentages_range, mean_loss, label="Mean Loss", color="blue")
    plt.fill_between(percentages_range, mean_loss - 2 * std_loss, mean_loss + 2 * std_loss, color="blue",
                    alpha=0.2, label="Loss +/- 2 STD")
    plt.xlabel("Percentage of Training Data")
    plt.ylabel("Mean Squared Error")
    plt.title("Mean Squared Error vs. Training Data Size")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join('.', f"{'p1_q6'}.png"))
    plt.show()
