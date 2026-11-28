import pandas as pd

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
g1_data = pd.read_csv("data/G1_train_fixed.csv")
synthetic_data = pd.read_csv("data/G1_train.csv")
train_df["text"] = train_df["Title"] + " " + train_df["Description"]
test_df["text"] = test_df["Title"] + " " + test_df["Description"]
X_trainclean= train_df["text"].fillna("")
X_testclean= test_df["text"].fillna("")
g1_data["text"] = g1_data["Title"] + " " + g1_data["Description"]
x_g1train = g1_data["text"].fillna("")
y_g1train = g1_data["Class Index"] - 1
X_train =  X_trainclean
y_train = train_df["Class Index"]-1
X_test = X_testclean
y_test = test_df["Class Index"]-1
def preparedata(data):
    return (
        data["Title"].fillna("") + " " +
        data["Description"].fillna("")
    )