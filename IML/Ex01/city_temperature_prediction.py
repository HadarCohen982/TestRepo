import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from polynomial_fitting import PolynomialFitting
import os
 


def load_data(filename: str) -> pd.DataFrame:
    """
    Load city daily temperature dataset and preprocess data.
    Parameters
    ----------
    filename: str
        Path to house prices dataset

    Returns
    -------
    Design matrix and response vector (Temp)
    """
    # Load the dataset with date parsing
    df = pd.read_csv(filename, parse_dates=['Date'])

   
    df = df[(df['Temp'] > -10) & (df['Temp'] < 60)]

    # Add 'DayOfYear' column
    df['DayOfYear'] = df['Date'].dt.dayofyear
    return df


def israel_q3(df_israel):
    #part 1
    plt.figure(figsize=(12, 6))
    sns.scatterplot(data=df_israel, x='DayOfYear', y='Temp', hue='Year', palette='tab10', legend='full')
    plt.title('Daily Temperature in Israel as a Function of DayOfYear')
    plt.xlabel('DayOfYear')
    plt.ylabel('Temperature (°C)')
    plt.legend(title='Year')
    plt.savefig(os.path.join('.', f"{'p2_q31'}.png"))
    plt.show()

    #part 2
    monthly_std = df_israel.groupby('Month')['Temp'].agg('std').reset_index()
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Month', y='Temp', hue='Month', data=monthly_std, palette='viridis', legend=False)
    plt.title('Monthly Standard Deviation of Daily Temperatures in Israel')
    plt.xlabel('Month')
    plt.ylabel('Temperature Standard Deviation (°C)')
    plt.savefig(os.path.join('.', f"{'p2_q32'}.png"))
    plt.show()


def all_countries_temperature_q4(df):
    # Group by 'Country' and 'Month' and calculate average and standard deviation
    grouped_data = df.groupby(['Country', 'Month'])['Temp'].agg(['mean', 'std']).reset_index()
    
    countries_colors = {
        "Israel": "#1f77b4",
        "South Africa": "green",
        "The Netherlands": "red",
        "Jordan": "orange"
    } # same colors as before i added the error bars (default colors)
    
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=grouped_data, x='Month', y='mean', hue='Country', palette=countries_colors, marker='o')

    for country, color in countries_colors.items():
        country_data = grouped_data[grouped_data['Country'] == country]
        plt.errorbar(country_data['Month'], country_data['mean'], yerr=country_data['std'], fmt='o', 
                     capsize=5, color=color)

    plt.title('Average Monthly Temperature by Country')
    plt.xlabel('Month')
    plt.ylabel('Average Temperature (°C)')

    plt.legend(title='Country')
    plt.savefig(os.path.join('.', f"{'p2_q4'}.png"))
    plt.show()


def fit_polynomial_models_q5(df_israel):

    X = df_israel.DayOfYear
    y = df_israel.Temp
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=26)

    # Dictionary to store test errors for each value of k
    test_errors = {}

    for k in range(1, 11):
        poly_model = PolynomialFitting(k)
        poly_model.fit(X_train, y_train)
        test_errors[k] = round(poly_model.loss(X_test,y_test),2)
 

    for k, error in test_errors.items():
        print(f"Test error for degree {k}: {error}")

    # Plot a bar plot showing the test error recorded for each value of k
    plt.figure(figsize=(10, 6))
    bars = plt.bar(test_errors.keys(), test_errors.values(), color='skyblue')
    plt.title('Test Error for Polynomial Models of Different Degrees')
    plt.xlabel('Degree of Polynomial')
    plt.ylabel('Test Error (Mean Squared Error)')
    plt.xticks(range(1, 11))

    # Add labels on top of each bar
    for bar, error in zip(bars, test_errors.values()):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{error}', ha='center', va='bottom')


    plt.savefig(os.path.join('.', f"{'p2_q5'}.png"))
    plt.show()

    return min(test_errors, key=test_errors.get)


def fit_model_and_plot_errors_q6(df,df_israel, best_k):
    X_israel = df_israel['DayOfYear'].values
    y_israel = df_israel['Temp'].values

    poly_model = PolynomialFitting(best_k)
    poly_model.fit(X_israel, y_israel)

    country_errors = {}
    other_countries =["South Africa","The Netherlands","Jordan"]
    for country in other_countries:  
        df_country = df[df['Country'] == country]
        X_country = df_country['DayOfYear'].values
        y_country = df_country['Temp'].values

        error = poly_model.loss(X_country, y_country)
        country_errors[country] = round(error, 2)

    # Plot a bar plot showing the model’s error for each country
    plt.figure(figsize=(10, 6))
    bars = plt.bar(country_errors.keys(), country_errors.values(), color=plt.cm.tab20.colors[:len(country_errors)])
    plt.title('Model Error for Each Country')
    plt.xlabel('Country')
    plt.ylabel('Model Error (Mean Squared Error)')

    # Annotate bars with the error values
    for bar, error in zip(bars, country_errors.values()):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, round(yval, 2), ha='center', va='bottom')

    plt.savefig(os.path.join('.', f"{'p2_q6'}.png"))
    plt.show()


if __name__ == '__main__':
    # Question 2 - Load and preprocessing of city temperature dataset
    df = load_data("city_temperature.csv")
    df_israel = df[df['Country'] == 'Israel']

    # # Question 3 - Exploring data for specific country
    israel_q3(df_israel)

    # Question 4 - Exploring differences between countries
    all_countries_temperature_q4(df)

    # Question 5 - Fitting model for different values of `k`
    best_k = fit_polynomial_models_q5(df_israel)

    # Question 6 - Evaluating fitted model on different countries
    fit_model_and_plot_errors_q6(df,df_israel,best_k)
    

    
