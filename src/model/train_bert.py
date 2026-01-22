import pandas as pd
import joblib
import os
import re
from sentence_transformers import SentenceTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def train_bert():
    dataset_path = 'src/data/dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}.")
        return

    df = pd.read_csv(dataset_path)
    
    # Load user corrections if available
    corrections_path = 'src/data/user_corrections.csv'
    if os.path.exists(corrections_path):
        try:
            df_corrections = pd.read_csv(corrections_path)
            if not df_corrections.empty:
                print(f"Loaded {len(df_corrections)} user corrections.")
                df = pd.concat([df, df_corrections], ignore_index=True)
                df.drop_duplicates(subset=['id'], keep='last', inplace=True)
        except Exception as e:
            print(f"Error loading user corrections: {e}")
            
    print(f"Total samples: {len(df)}")
    
    
    # Text Preprocessing
    # We include channel (uploader) at the start for strong context
    df['text'] = df['channel'].fillna('') + " " + df['title'].fillna('') + " " + df['description'].fillna('') + " " + df['tags'].fillna('')
    df['text'] = df['text'].apply(clean_text)
    
    # Generate Embeddings
    print("Loading BERT model (all-MiniLM-L6-v2)...")
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Generating embeddings (this may take a while)...")
    embeddings = bert_model.encode(df['text'].tolist(), show_progress_bar=True)
    
    X = embeddings
    y = df['genre']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Classifier (MLP - Multi-layer Perceptron is good for dense embeddings)
    clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)
    
    print("Training classifier...")
    clf.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # Save Artifacts
    model_dir = 'src/model'
    os.makedirs(model_dir, exist_ok=True)
    
    # We save the classifier and the name of the BERT model used
    joblib.dump(clf, os.path.join(model_dir, 'bert_classifier.pkl'))
    joblib.dump('all-MiniLM-L6-v2', os.path.join(model_dir, 'bert_model_name.pkl'))
    
    print("BERT Classifier saved.")

if __name__ == "__main__":
    train_bert()
