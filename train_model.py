import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import pickle

# Load the dataset
df = pd.read_csv('spam.csv')

# Create a binary label (0 for ham, 1 for spam)
df['label'] = (df['Category'] == 'spam').astype(int)

# Separate features and labels
X = df['Message']
y = df['label']

# Create and train vectorizer
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_vectorized = vectorizer.fit_transform(X)

# Train the model
model = MultinomialNB()
model.fit(X_vectorized, y)

# Save vectorizer and model
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

with open('spam.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model and vectorizer saved successfully!")
