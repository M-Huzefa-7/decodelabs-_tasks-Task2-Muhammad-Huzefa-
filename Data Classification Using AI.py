from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load dataset
iris = load_iris()

# Features and target
X = iris.data
y = iris.target

print("Dataset Loaded Successfully")
print("Total Samples:", len(X))

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data:", len(X_train))
print("Testing data:", len(X_test))

# Model creation
model = DecisionTreeClassifier()

# Train model 
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

print("Predictions:")
print(predictions)