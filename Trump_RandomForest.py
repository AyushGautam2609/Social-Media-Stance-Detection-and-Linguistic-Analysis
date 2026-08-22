import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

df = pd.read_csv("Trump.csv")

X = df[["Sentiment Score" , "Adjective number" , "Maximum Positive" , "Maximum Negative" , "Tree Length" , "Readability" , "MainWords"]]
Y = df["label"]

X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.3 , random_state=42)

rf = RandomForestClassifier(n_estimators=100 , random_state=42 )

rf.fit(X_train,Y_train)

y_pred = rf.predict(X_test)

print("Accuracy : " , accuracy_score(Y_test,y_pred))
print("Classification report : " , classification_report(Y_test,y_pred))
print("Confusion Matrix : " , confusion_matrix(Y_test,y_pred))



