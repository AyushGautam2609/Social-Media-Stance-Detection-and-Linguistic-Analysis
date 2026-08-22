import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score , classification_report , confusion_matrix

from xgboost import XGBClassifier

df = pd.read_csv("Biden.csv")

label_map = {"AGAINST" : 0 , "FAVOR" : 1 ,"NONE" : 2}
df["label_num"]=df["label"].map(label_map)

X = df[["Sentimentscore" , "Adjective_count" , "Maximum Positive" , "Maximum Negative" , "Tree Length" , "Readability Score" , "Main Words"]]
Y=df["label_num"]

X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.3 , random_state=42)



xgb = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric="mlogloss"
)

xgb.fit(X_train,Y_train)

y_pred = xgb.predict(X_test)

print("Accuracy : " , accuracy_score(Y_test,y_pred))
print("Classification Report : " , classification_report(Y_test,y_pred))
print("Confusion Matrix : " , confusion_matrix(Y_test,y_pred))