import pandas as pd
import numpy as np
import math as m
import time as t
import matplotlib.pyplot as plt
import statistics as s

def cost_function(W, X, y):
    m = y.shape[0]
    y_hat = X @ W
    return (1/(2*m)) * np.sum((y_hat - y)**2)

def gradient_descent(W, y, X, alpha=0.05, epsilon=1E-6, max_i=int(4E4)):
    m = y.shape[0]
    i = 0
    dW = np.inf

    while dW > epsilon and i < max_i:
        i+=1
        y_hat = X @ W
        gradient = (1/m) * X.T @ (y_hat-y)
        new_W = W - alpha*gradient
        dW = np.linalg.norm(W-new_W)
        W = new_W
    
    return W

def test(W, X):
    y_hat = X @ W

    return y_hat

math_df = pd.read_csv("student-mat.csv", sep=";")

binary_map = {
    "GP" : 0, "MS" : 1,
    "F" : 0, "M" : 1,
    "U" : 0, "R" : 1,
    "LE3" : 0, "GT3" : 1,
    "T" : 0, "A" : 1,
    "no" : 0, "yes" : 1
}
math_df.replace(binary_map, inplace=True)

math_df = pd.get_dummies(math_df, drop_first=True)

norm_columns = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2"]
math_df[norm_columns] = (math_df[norm_columns] - math_df[norm_columns].mean())/math_df[norm_columns].std() #normalisation de colonnes à valeurs numériques

math_df_train = math_df.iloc[:316, :]
math_df_test = math_df.iloc[316:, :]

X_train = math_df_train.drop(columns=["G3"])
y_train = math_df_train["G3"]

X_train = X_train.to_numpy()
X_train = np.c_[np.ones((X_train.shape[0], 1)), X_train]
y_train = y_train.to_numpy().reshape(-1, 1)

X_test = math_df_test.drop(columns=["G3"])
y_test = math_df_test["G3"]

X_test = X_test.to_numpy()
X_test = np.c_[np.ones((X_test.shape[0], 1)), X_test]
y_test = y_test.to_numpy().reshape(-1, 1)

n = X_train.shape[1]
W = np.zeros((n, 1))

W = gradient_descent(W, y_train, X_train)

predictions = test(W, X_test)
print(predictions)
print(np.mean(predictions))
print(y_test - predictions)
print(np.mean(abs(y_test - predictions)))