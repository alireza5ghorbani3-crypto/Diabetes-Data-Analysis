import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# 1. Load the dataset
df = pd.read_csv("diabetes.csv")

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Last 5 rows ---")
print(df.tail())

print("\n--- Dataset shape ---")
print(df.shape)

print("\n--- Column names ---")
print(df.columns.tolist())

# 2. General information
print("\n--- Dataset information ---")
df.info()

print("\n--- Descriptive statistics ---")
print(df.describe())

print("\n--- Missing values per column ---")
print(df.isnull().sum())

print("\n--- Total duplicate rows ---")
print(df.duplicated().sum())

print("\n--- Diabetes class counts ---")
print(df["Diabetes_binary"].value_counts())

# Create a folder for charts
os.makedirs("charts", exist_ok=True)

# 3. Analyze at least five features
features_to_analyze = ["Age", "BMI", "HighBP", "HighChol", "PhysActivity"]

print("\n--- Selected feature summaries ---")
for feature in features_to_analyze:
    print(f"\n{feature}:")
    print(df[feature].describe())

# Bar chart: diabetes class counts
df["Diabetes_binary"].value_counts().sort_index().plot(
    kind="bar", title="Diabetes Class Counts", xlabel="Diabetes (0 = No, 1 = Yes)",
    ylabel="Number of people"
)
plt.tight_layout()
plt.savefig("charts/diabetes_class_counts.png")
plt.show()

# Histogram: BMI distribution
plt.figure()
plt.hist(df["BMI"], bins=30, edgecolor="black")
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("charts/bmi_histogram.png")
plt.show()

# Boxplot: BMI by diabetes status
plt.figure()
df.boxplot(column="BMI", by="Diabetes_binary")
plt.title("BMI by Diabetes Status")
plt.suptitle("")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("BMI")
plt.tight_layout()
plt.savefig("charts/bmi_boxplot.png")
plt.show()

# 4. Correlation analysis and heatmap
correlations = df.corr(numeric_only=True)
print("\n--- Correlation with Diabetes_binary ---")
print(correlations["Diabetes_binary"].sort_values(ascending=False))

plt.figure(figsize=(14, 11))
plt.imshow(correlations, aspect="auto")
plt.colorbar(label="Correlation")
plt.xticks(range(len(correlations.columns)), correlations.columns, rotation=90)
plt.yticks(range(len(correlations.columns)), correlations.columns)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("charts/correlation_heatmap.png")
plt.show()

# 5. Prepare data and split into training and testing sets
X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# 6. Train a Decision Tree model
model = DecisionTreeClassifier(
    max_depth=5, random_state=42, class_weight="balanced"
)
model.fit(X_train, y_train)

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n--- Model evaluation ---")
print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall * 100:.2f}%)")
print(f"F1-score:  {f1:.4f} ({f1 * 100:.2f}%)")

print("\n--- Classification report ---")
print(classification_report(y_test, y_pred, zero_division=0))

# 9. Confusion matrix and error analysis
cm = confusion_matrix(y_test, y_pred)
print("\n--- Confusion matrix ---")
print(cm)

tn, fp, fn, tp = cm.ravel()
errors = fp + fn
error_rate = errors / len(y_test)

print("\nTrue negatives (TN):", tn)
print("False positives (FP):", fp)
print("False negatives (FN):", fn)
print("True positives (TP):", tp)
print("Number of incorrect predictions:", errors)
print(f"Error rate: {error_rate:.4f} ({error_rate * 100:.2f}%)")

# 10. Feature importance and decision tree visualization
importance = pd.Series(
    model.feature_importances_, index=X.columns
).sort_values(ascending=False)

print("\n--- Feature importance ---")
print(importance)

plt.figure(figsize=(20, 10))
plot_tree(
    model, feature_names=X.columns, class_names=["No diabetes", "Diabetes"],
    filled=True, rounded=True, fontsize=7
)
plt.title("Decision Tree Model")
plt.tight_layout()
plt.savefig("charts/decision_tree.png")
plt.show()

print("\nProject analysis completed. Charts are saved in the 'charts' folder.")
