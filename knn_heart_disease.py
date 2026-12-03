import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("data/heart.csv", encoding="utf-8-sig")

print(df.head())
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("Input features:", list(df.columns[:-1]))
print("Target variable: target")
print(df.isnull().sum())

df = df.drop_duplicates()
df.loc[df["ca"] == 4, "ca"] = df["ca"].mode()[0]
df.loc[df["thal"] == 0, "thal"] = df["thal"].mode()[0]

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
print("Accuracy with K = 5:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

k_values = [3, 5, 7, 9]
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    accuracies.append(acc)
    print("K =", k, "Accuracy =", round(acc * 100, 2), "%")

best_k = k_values[accuracies.index(max(accuracies))]
print("Best K:", best_k)
print("Best accuracy:", round(max(accuracies) * 100, 2), "%")

plt.plot(k_values, accuracies, marker="o")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.title("Accuracy for different K values")
plt.xticks(k_values)
plt.savefig("images/accuracy_vs_k.png")
plt.show()
