import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from xgboost import XGBClassifier

df = pd.read_csv("LegalisationOfAbortion.csv")

X = df[["Sentiment Score" , "Adjective number" , "Maximum Positive" , "Maximum Negative" , "Tree Length" , "Readability" , "MainWords"]]
Y=df["label"]

X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.3 , random_state=42)

xgb=XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    random_state=42,
    max_depth=6,
    eval_metric="mlogloss"
)

xgb.fit(X_train,Y_train)

y_pred = xgb.predict(X_test)

print("The Accuracy using random forest model is : " , accuracy_score(Y_test,y_pred))
print("The classification Report of Model is : " , classification_report(Y_test,y_pred))
print("The confusion matrix of model is : " , confusion_matrix(Y_test,y_pred))
