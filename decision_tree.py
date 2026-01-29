import pandas as pd
data= pd.read_csv("bank-additional.csv", sep=";")
 
print(data.head())

# convert target column to numbers
data['y'] = data['y'].map({'yes': 1, 'no': 0})

# separate features and target
X = data.drop('y', axis=1)
y = data['y']

# check
print(y.value_counts())

from sklearn.preprocessing import LabelEncoder

# copy data to avoid warnings
X_encoded = X.copy()

# label encoder object
le = LabelEncoder()

# encode all text columns
for col in X_encoded.columns:
    if X_encoded[col].dtype == 'object':
        X_encoded[col] = le.fit_transform(X_encoded[col])

# check result
print(X_encoded.head())

from sklearn.model_selection import train_test_split

# split the data
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

# check sizes
print(X_train.shape)
print(X_test.shape)


from sklearn.tree import DecisionTreeClassifier

# create model
model = DecisionTreeClassifier(random_state=42)

# train model
model.fit(X_train, y_train)

print("Model trained successfully ✅")


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# predictions
y_pred = model.predict(X_test)

# accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# detailed report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
