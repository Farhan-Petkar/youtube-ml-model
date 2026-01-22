import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os
import re

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def train():
    dataset_path = 'src/data/dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Please run dataset_generator.py first.")
        return

    df = pd.read_csv(dataset_path)
    
    # Load user corrections if available
    corrections_path = 'src/data/user_corrections.csv'
    if os.path.exists(corrections_path):
        try:
            df_corrections = pd.read_csv(corrections_path)
            if not df_corrections.empty:
                print(f"Loaded {len(df_corrections)} user corrections.")
                # Concatenate
                df = pd.concat([df, df_corrections], ignore_index=True)
                # Deduplicate based on ID, keeping the LAST (correction)
                df.drop_duplicates(subset=['id'], keep='last', inplace=True)
        except Exception as e:
            print(f"Error loading user corrections: {e}")
    
    # Combine title and description for better context
    df['text'] = df['title'].fillna('') + " " + df['description'].fillna('') + " " + df['tags'].fillna('')
    df['text'] = df['text'].apply(clean_text)
    
    X = df['text']
    y = df['genre']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
        ('clf', SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-3, random_state=42, max_iter=5, tol=None)),
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    model_path = 'src/model/genre_model.pkl'
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train()
