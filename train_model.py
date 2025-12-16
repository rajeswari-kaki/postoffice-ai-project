import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

# Load dataset
data = pd.read_csv("data/post_office.csv")

# Columns match according to your CSV
X = data['address']         # address column
y = data['post_office']     # post_office column

# Text Vectorization
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vec, y)

# Save model
joblib.dump(model, "model/postoffice_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model trained successfully")
