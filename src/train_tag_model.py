# train_tag_model.py
# Train a multi-label tag suggestion model for the Chat Manager

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Step 1: Load and combine both training files
print("Loading training data...")
df1 = pd.read_csv('../data/training_sessions.csv')
df2 = pd.read_csv('../data/student_sessions.csv')
df = pd.concat([df1, df2], ignore_index=True)
print(f"Combined {len(df)} sessions.")

# Step 2: Prepare labels (tags)
tag_lists = df['topics'].str.split('|')
mlb = MultiLabelBinarizer()
y = mlb.fit_transform(tag_lists)

print(f"Labels: {y.shape[1]} unique tags.")
print("Tags:", mlb.classes_)

# Step 3: Prepare features (session names -> TF-IDF numbers)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['session_name'])

print(f"Features: {X.shape[1]} unique words.")

# Step 4: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training: {X_train.shape[0]} sessions, Testing: {X_test.shape[0]} sessions")

# Step 5: Train a multi-label classifier
# max_iter=1000 avoids a convergence warning on our small dataset
model = OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight='balanced'))
model.fit(X_train, y_train)

print("Model trained.")

# Step 6: Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy (exact match): {accuracy:.2f}")

# Show a few example predictions
print("\nExample predictions:")
print("Predicted:", mlb.inverse_transform(y_pred[:5]))
print("Actual:   ", mlb.inverse_transform(y_test[:5]))

# Step 7: Save the model and its companions
joblib.dump(model, 'tag_model.joblib')
joblib.dump(vectorizer, 'vectorizer.joblib')
joblib.dump(mlb, 'mlb.joblib')
print("Model saved.")
