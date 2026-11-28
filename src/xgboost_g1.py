from xgboost import XGBClassifier
from tfidf import x_g1tfidf, x_testtfidf
from loaddata import y_g1train , y_test 
from evaluation import evaluate_model
import pandas as pd
model_g1 = XGBClassifier(
    objective="multi:softprob",
    num_class=4,
    eval_metric="mlogloss",
    random_state=42)
model_g1.fit(x_g1tfidf,y_g1train)
y_predg1=model_g1.predict(x_testtfidf)
accuracy_g1, report_g1, matrix_g1 = evaluate_model(y_test, y_predg1)
print("G1 Accuracy:", accuracy_g1 * 100)
print(report_g1)
print(matrix_g1)
results = pd.DataFrame({
    "Generation": ["G1"],
    "Synthetic_Percentage": [20],
    "Accuracy": [accuracy_g1]
})
results.to_csv("experiment_results.csv", mode="a", index=False, header=False)