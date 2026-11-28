import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from evaluation import evaluate_model
from loaddata import train_df, synthetic_data, y_test ,preparedata
from tfidf import vectorizer, x_testtfidf
synthetic_percentages = [0.4,0.6,0.8,1.0]
totalsamples=120000
num_classes = synthetic_data["Class Index"].nunique()
for x, i in enumerate(synthetic_percentages, start=2):   
    syntheticsam=int(totalsamples *i)
    realsam = totalsamples - syntheticsam
    synthetic_per_class = syntheticsam // num_classes
    real_per_class = realsam // num_classes
    realsample=train_df.groupby("Class Index").sample(n=real_per_class , random_state=42)
    syntheticsample=synthetic_data.groupby("Class Index").sample(n=synthetic_per_class , random_state=42)
    mergeddata=pd.concat([realsample,syntheticsample], axis=0)
    mergeddata=mergeddata.sample(frac=1,random_state=42).reset_index(drop=True)
    mergeddata["text"] = preparedata(mergeddata)
    X_gen = vectorizer.transform(mergeddata["text"])
    y_gen= mergeddata["Class Index"] - 1

    model= XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=42
            )
    model.fit(X_gen,y_gen)
    ypredgens= model.predict(x_testtfidf)
    accuracy_gens, report_gens, matrix_gens = evaluate_model(y_test, ypredgens)
   
    resultsgens = pd.DataFrame({
    "Generation": [f"G{x}"],
    "Synthetic_Percentage": [i*100],
    "Accuracy": [accuracy_gens]
    })
    resultsgens.to_csv("experiment_results.csv", mode="a", index=False, header=False)
