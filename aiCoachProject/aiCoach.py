import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score as accuracyScore,
    precision_score as precisionScore,
    recall_score as recallScore,
    f1_score as f1Score,
    confusion_matrix as confusionMatrix,
    ConfusionMatrixDisplay as confDisplay
)

# Load raw dataset
dataFrame = pd.read_csv("players_raw.csv")

# Select columns
cols = [
    "assists",
    "minutes",
    "creativity",
    "influence",
    "threat",
    "bonus",
    "ict_index",
    "yellow_cards",
    "red_cards",
    "total_points"
]

modelData = dataFrame[cols].copy()

# Convert text columns to numeric
for col in ["creativity", "influence", "threat", "ict_index"]:
    modelData[col] = pd.to_numeric(modelData[col], errors="coerce")

# Remove missing values
modelData = modelData.dropna().copy()

# Save cleaned dataset (UPDATED NAME)
modelData.to_csv("playersCleaned.csv", index=False)

# Create target
cutOff = modelData["total_points"].quantile(0.75)
modelData["highPerformance"] = (modelData["total_points"] >= cutOff).astype(int)

# Features and target
X = modelData[
    [
        "assists",
        "minutes",
        "creativity",
        "influence",
        "threat",
        "bonus",
        "ict_index",
        "yellow_cards",
        "red_cards"
    ]
]

y = modelData["highPerformance"]

# Split data
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Logistic Regression
logModel = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

logModel.fit(Xtrain, ytrain)
logPred = logModel.predict(Xtest)

logAcc = accuracyScore(ytest, logPred)
logPrec = precisionScore(ytest, logPred)
logRec = recallScore(ytest, logPred)
logF1 = f1Score(ytest, logPred)
logMatrix = confusionMatrix(ytest, logPred)

print("Logistic Regression Results")
print("Accuracy:", round(logAcc, 4))
print("Precision:", round(logPrec, 4))
print("Recall:", round(logRec, 4))
print("F1 Score:", round(logF1, 4))
print("Confusion Matrix:")
print(logMatrix)

# Decision Tree
treeModel = DecisionTreeClassifier(
    max_depth=4,
    class_weight="balanced",
    random_state=42
)

treeModel.fit(Xtrain, ytrain)
treePred = treeModel.predict(Xtest)

print("\nDecision Tree Accuracy:", accuracyScore(ytest, treePred))

# Graph 1
classCounts = modelData["highPerformance"].value_counts().sort_index()

plt.figure(figsize=(7, 5))
plt.bar(["Low", "High"], classCounts.values)
plt.title("Performance Distribution")
plt.savefig("graph1.png")

# Graph 2
coefData = pd.Series(
    logModel.named_steps["model"].coef_[0],
    index=X.columns
).sort_values()

plt.figure(figsize=(9, 5))
plt.barh(coefData.index, coefData.values)
plt.title("Feature Influence")
plt.savefig("graph2.png")

# Graph 3
disp = confDisplay(confusion_matrix=logMatrix, display_labels=["Low", "High"])
disp.plot()
plt.title("Confusion Matrix")
plt.savefig("graph3.png")

# Show all graphs at once
plt.show()
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score as accuracyScore,
    precision_score as precisionScore,
    recall_score as recallScore,
    f1_score as f1Score,
    confusion_matrix as confusionMatrix,
    ConfusionMatrixDisplay as confDisplay
)

# Load raw dataset
dataFrame = pd.read_csv("players_raw.csv")

# Select columns
cols = [
    "assists",
    "minutes",
    "creativity",
    "influence",
    "threat",
    "bonus",
    "ict_index",
    "yellow_cards",
    "red_cards",
    "total_points"
]

modelData = dataFrame[cols].copy()

# Convert text columns to numeric
for col in ["creativity", "influence", "threat", "ict_index"]:
    modelData[col] = pd.to_numeric(modelData[col], errors="coerce")

# Remove missing values
modelData = modelData.dropna().copy()

# Save cleaned dataset (UPDATED NAME)
modelData.to_csv("playersCleaned.csv", index=False)

# Create target
cutOff = modelData["total_points"].quantile(0.75)
modelData["highPerformance"] = (modelData["total_points"] >= cutOff).astype(int)

# Features and target
X = modelData[
    [
        "assists",
        "minutes",
        "creativity",
        "influence",
        "threat",
        "bonus",
        "ict_index",
        "yellow_cards",
        "red_cards"
    ]
]

y = modelData["highPerformance"]

# Split data
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Logistic Regression
logModel = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

logModel.fit(Xtrain, ytrain)
logPred = logModel.predict(Xtest)

logAcc = accuracyScore(ytest, logPred)
logPrec = precisionScore(ytest, logPred)
logRec = recallScore(ytest, logPred)
logF1 = f1Score(ytest, logPred)
logMatrix = confusionMatrix(ytest, logPred)

print("Logistic Regression Results")
print("Accuracy:", round(logAcc, 4))
print("Precision:", round(logPrec, 4))
print("Recall:", round(logRec, 4))
print("F1 Score:", round(logF1, 4))
print("Confusion Matrix:")
print(logMatrix)

# Decision Tree
treeModel = DecisionTreeClassifier(
    max_depth=4,
    class_weight="balanced",
    random_state=42
)

treeModel.fit(Xtrain, ytrain)
treePred = treeModel.predict(Xtest)

print("\nDecision Tree Accuracy:", accuracyScore(ytest, treePred))

# Graph 1
classCounts = modelData["highPerformance"].value_counts().sort_index()

plt.figure(figsize=(7, 5))
plt.bar(["Low", "High"], classCounts.values)
plt.title("Performance Distribution")
plt.savefig("graph1.png")

# Graph 2
coefData = pd.Series(
    logModel.named_steps["model"].coef_[0],
    index=X.columns
).sort_values()

plt.figure(figsize=(9, 5))
plt.barh(coefData.index, coefData.values)
plt.title("Feature Influence")
plt.savefig("graph2.png")

# Graph 3
disp = confDisplay(confusion_matrix=logMatrix, display_labels=["Low", "High"])
disp.plot()
plt.title("Confusion Matrix")
plt.savefig("graph3.png")

# Show all graphs at once
plt.show()