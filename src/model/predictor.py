import joblib
import os
import re

class GenrePredictor:
    def __init__(self, model_path='src/model/genre_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print(f"Model file not found at {self.model_path}")

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text

    def predict(self, title, description="", tags=""):
        if not self.model:
            return "Unknown (Model Not Loaded)", 0.0
        
        full_text = f"{title} {description} {tags}"
        cleaned_text = self.clean_text(full_text)
        
        try:
            # Get probabilities
            probs = self.model.predict_proba([cleaned_text])[0]
            max_prob = max(probs)
            
            # Get class name corresponding to max probability
            # Pipeline classes_ are accessible via the classifier step or the pipeline itself usually exposes classes_ if final step does
            classes = self.model.classes_
            predicted_genre = classes[probs.argmax()]
            
            return predicted_genre, max_prob
        except Exception as e:
            print(f"Prediction error: {e}")
            return "Error", 0.0

if __name__ == "__main__":
    # Test
    predictor = GenrePredictor()
    if predictor.model:
        print(predictor.predict("Funny Cat fails 2024", "The best cat videos", "cats funny"))
