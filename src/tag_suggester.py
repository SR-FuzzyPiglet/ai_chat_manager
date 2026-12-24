# tag_suggester.py
# Load the trained model and suggest tags for new sessions

import joblib

def load_tag_model():
    try:
        model = joblib.load('tag_model.joblib')
        vectorizer = joblib.load('vectorizer.joblib')
        mlb = joblib.load('mlb.joblib')
        return model, vectorizer, mlb
    except FileNotFoundError:
        print("Tag model not found. Run train_tag_model.py first.")
        return None, None, None


def suggest_tags(session_name, model, vectorizer, mlb):
    X_new = vectorizer.transform([session_name])
    pred = model.predict(X_new)
    tags = mlb.inverse_transform(pred)
    return tags[0]


if __name__ == '__main__':
    model, vectorizer, mlb = load_tag_model()
    if model is not None:
        example = "Deploying a Flask App with Docker"
        print(f"Session: {example}")
        print(f"Suggested tags: {suggest_tags(example, model, vectorizer, mlb)}")