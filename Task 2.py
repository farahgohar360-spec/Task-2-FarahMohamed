import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score, classification_report


print("--- Step 1: Loading Iris Dataset ---")
iris = load_iris()
X = iris.data
y = iris.target

print(f"Dataset shape: {X.shape} (150 samples, 4 dimensions)")
print(f"Target classes: {iris.target_names}\n")


print("--- Step 2: Applying Feature Scaling ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features successfully normalized to remove raw data biases.\n")


print("--- Step 3: Splitting Data into Train/Test Sets ---")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, shuffle=True
)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples\n")


print("--- Step 4: Training K-Nearest Neighbors Model ---")
knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train, y_train)
print("KNN model training complete.\n")


print("--- Step 5: Validating Model Performance ---")

y_pred = knn_model.predict(X_test)


f1 = f1_score(y_test, y_pred, average='macro')
print(f"Macro F1 Score: {f1:.4f}")


cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix Array:")
print(cm)


print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title('Project 2: Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()