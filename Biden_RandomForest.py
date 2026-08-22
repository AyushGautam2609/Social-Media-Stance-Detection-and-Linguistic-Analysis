import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score , classification_report , confusion_matrix

df = pd.read_csv("Biden.csv")

X = df[["Sentimentscore","Adjective_count","Maximum Positive","Maximum Negative","Tree Length","Readability Score","Main Words"]]
Y = df["label"]

X_train , X_test , Y_train , Y_test = train_test_split( X , Y , test_size=0.3 ,random_state=42)


rf = RandomForestClassifier(n_estimators=100 , random_state=42)
rf.fit(X_train,Y_train)

y_pred = rf.predict(X_test)

print("The Accuracy using random forest model is : " , accuracy_score(Y_test,y_pred))
print("The classification Report of Model is : " , classification_report(Y_test,y_pred))
print("The confusion matrix of model is : " , confusion_matrix(Y_test,y_pred))
