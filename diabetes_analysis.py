# Place this script next to diabetes.csv and run: python diabetes_analysis.py
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
df=pd.read_csv('diabetes.csv')
print(df.head()); print(df.tail()); print(df.shape); print(df.columns); df.info(); print(df.describe().T)
print('Missing:',df.isnull().sum().sum(),'Duplicates:',df.duplicated().sum()); print(df['Diabetes_binary'].value_counts())
X=df.drop(columns=['Diabetes_binary']); y=df['Diabetes_binary']; X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
model=DecisionTreeClassifier(max_depth=5,random_state=42,class_weight='balanced'); model.fit(X_train,y_train); pred=model.predict(X_test)
print('Accuracy',accuracy_score(y_test,pred)); print('Precision',precision_score(y_test,pred)); print('Recall',recall_score(y_test,pred)); print('F1',f1_score(y_test,pred)); print('Confusion matrix\\n',confusion_matrix(y_test,pred))
ConfusionMatrixDisplay.from_predictions(y_test,pred); plt.show(); plt.figure(figsize=(20,10)); plot_tree(model,feature_names=X.columns,class_names=['No diabetes','Diabetes'],filled=True,max_depth=3); plt.show()
