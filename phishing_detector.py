import pandas as pd
import re

data = pd.read_csv("emails.csv")

def extract_features(text):

    url_count = len(
        re.findall(r'http[s]?://\S+', text)
    )

    keywords = [
        "verify",
        "bank",
        "password",
        "login",
        "click",
        "urgent",
        "account"
    ]

    keyword_count = 0

    for word in keywords:
        if word in text.lower():
            keyword_count += 1

    return url_count, keyword_count


data["url_count"] = data["email"].apply(
    lambda x: extract_features(x)[0]
)

data["keyword_count"] = data["email"].apply(
    lambda x: extract_features(x)[1]
)

print(data)
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    stop_words='english'
)

X_text = vectorizer.fit_transform(
    data["email"]
)
from sklearn.model_selection import train_test_split

y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Trained Successfully!")
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Predictions:", y_pred)
print("Actual:", list(y_test))
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

print(cm)

sns.heatmap(
    cm,
    annot=True,
    fmt='d'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()
def predict_email(email_text):

    email_vector = vectorizer.transform([email_text])

    prediction = model.predict(email_vector)

    return prediction[0]


test_email = "Your account has been suspended. Click here to verify."

result = predict_email(test_email)

print("\nPrediction Result:", result)
