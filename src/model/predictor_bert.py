import joblib
import os
import re
from sentence_transformers import SentenceTransformer

class BertPredictor:
    def __init__(self, model_dir='src/model'):
        self.model_dir = model_dir
        self.classifier = None
        self.bert_model = None
        
        # Keywords for explainability (Simplified from GENRES)
        self.KEYWORDS = {
            'Education': ['physics', 'math', 'history', 'chemistry', 'biology', 'geography', 'tutorial', 'lesson', 'explanation', 'documentary'],
            'Tech & Coding': ['python', 'code', 'programming', 'web development', 'hardware', 'system design', 'javascript', 'machine learning', 'linux', 'software'],
            'Self-Improvement': ['productivity', 'morning routine', 'meditation', 'public speaking', 'study', 'finance', 'advice', 'motivation', 'health'],
            'Gaming': ['gameplay', 'walkthrough', 'minecraft', 'league of legends', 'elden ring', 'fortnite', 'speedrun', 'game', 'review', 'playthrough', 'stream'],
            'Entertainment': ['comedy', 'prank', 'challenge', 'interview', 'magic', 'funny', 'humor', 'skit'],
            'Movies & TV': ['trailer', 'clip', 'movie', 'scene', 'recap', 'series', 'film', 'cinema', 'teaser'],
            'Music': ['music', 'song', 'concert', 'lofi', 'jazz', 'hip hop', 'lyrics', 'official video', 'performance'],
            'News & Politics': ['news', 'report', 'weather', 'stock', 'market', 'politics', 'analysis', 'economy', 'world', 'update'],
            'Sports': ['football', 'basketball', 'olympics', 'cricket', 'tennis', 'f1', 'race', 'match', 'highlights', 'goal', 'score']
        }
        
        self.load_model()

    def load_model(self):
        classifier_path = os.path.join(self.model_dir, 'bert_classifier.pkl')
        model_name_path = os.path.join(self.model_dir, 'bert_model_name.pkl')
        
        if os.path.exists(classifier_path) and os.path.exists(model_name_path):
            try:
                print("Loading BERT Classifier...")
                self.classifier = joblib.load(classifier_path)
                model_name = joblib.load(model_name_path)
                print(f"Loading Sentence Transformer: {model_name}...")
                self.bert_model = SentenceTransformer(model_name)
                print("BERT Model Loaded Successfully.")
            except Exception as e:
                print(f"Error loading BERT model: {e}")
        else:
            print(f"BERT Model files not found in {self.model_dir}")

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text

    def explain_prediction(self, text, predicted_genre):
        """
        Finds keywords in the text that match the predicted genre.
        """
        cleaned_text = self.clean_text(text)
        words = set(cleaned_text.split())
        
        if predicted_genre in self.KEYWORDS:
            target_keywords = self.KEYWORDS[predicted_genre]
            found_keywords = [k for k in target_keywords if k in words or k in cleaned_text] # check word match or substring
            
            if found_keywords:
                # Deduplicate and format
                found_keywords = list(set(found_keywords))[:3] # Limit to top 3
                return f"Reason: Found key terms like '{', '.join(found_keywords)}'"
        
        return "Reason: Visual semantic match (Context analysis)"

    def predict(self, title, description="", tags="", channel="", transcript=""):
        if not self.classifier or not self.bert_model:
            return "Unknown", 0.0, "Model not loaded"
        
        # Give transcript high priority if available
        full_text = f"{channel} {title} {description} {tags} {transcript[:1000]}" # Limit transcript to 1000 chars to avoid noise
        cleaned_text = self.clean_text(full_text)
        
        try:
            # Generate Embedding
            embedding = self.bert_model.encode([cleaned_text])
            
            # Predict
            probs = self.classifier.predict_proba(embedding)[0]
            max_prob = max(probs)
            
            classes = self.classifier.classes_
            predicted_genre = classes[probs.argmax()]
            
            # Explain
            explanation = self.explain_prediction(full_text, predicted_genre)
            
            return predicted_genre, max_prob, explanation
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return "Error", 0.0, str(e)

if __name__ == "__main__":
    # Test
    predictor = BertPredictor()
    if predictor.classifier:
        print(predictor.predict("Funny Cat fails 2024", "The best cat videos", "cats funny"))
