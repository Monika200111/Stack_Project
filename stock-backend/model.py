import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

def load_and_predict(stock_name="AMZN"):
    df = pd.read_csv("portfolio_data.csv")
    if stock_name not in df.columns:
        return {"error": "Invalid stock name"}

    data = df[stock_name].values.reshape(-1, 1)
    predictions = {}

    X = data[:-1]
    y = data[1:]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor(n_estimators=100),
        "SVM": SVR(),
        "KNN": KNeighborsRegressor(n_neighbors=5)
    }

    plt.figure(figsize=(12, 6))

    for name, model in models.items():
        model.fit(X, y)
        future = model.predict(data[-5:])
        predictions[name] = future.tolist()
        plt.plot(range(len(data)-5, len(data)), future, label=name)

    plt.title(f"{stock_name} Prediction with Different Models")
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"static/prediction_plot_{stock_name}.png")


    return predictions


