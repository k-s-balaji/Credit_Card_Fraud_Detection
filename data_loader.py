"""Step 1: load the data and look at it."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA_PATH
from utils import save_plot


def load_data():
    df = pd.read_csv(DATA_PATH)
    # count the rows before cleaning
    old = len(df)
    # remove repeated rows so a copy cannot be in both train and test
    df = df.drop_duplicates().reset_index(drop=True)
    print("Duplicate rows removed:", old - len(df))
    print("Rows:", df.shape[0], "| Columns:", df.shape[1])
    return df


def explore(df):
    """Check missing values and class balance, and plot them."""
    print("Missing values:", df.isnull().sum().sum())
    print("\nTransactions per class (0 = legitimate, 1 = fraud):")
    print(df["Class"].value_counts())
    print("\nPercentage:")
    print((df["Class"].value_counts(normalize=True) * 100).round(3))

    plt.figure(figsize=(5, 3))
    sns.countplot(data=df, x="Class")
    plt.title("Legitimate (0) vs fraud (1) transactions")
    save_plot("class_balance")

    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="Amount", bins=50)
    plt.yscale("log")  # amounts are very skewed, so use a log scale
    plt.title("Transaction amounts")
    save_plot("transaction_amounts")
