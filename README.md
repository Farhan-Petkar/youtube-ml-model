# YouTube Genre Classification for Digital Wellbeing

An AI-powered desktop application that classifies YouTube videos into 9 distinct genres (Education, Gaming, Music, etc.) to help users manage their digital consumption.

## 🚀 Key Commands (Cheat Sheet)

### 1. Run the Application
Start the main user interface.
```bash
python run_app.py
```

### 2. Regenerate Dataset
**When to run:** If you added new genres, changed search queries, or added new channels in `dataset_generator.py`.
**What it does:** Fetches fresh metadata from YouTube using `yt-dlp`.
```bash
python src/data/dataset_generator.py
```

### 3. Retrain the Model
**When to run:** After regenerating the dataset or if you changed the model architecture.
**What it does:** Trains the BERT model on `dataset.csv` and saves it to `src/model/`.
```bash
python src/model/train_bert.py
```

### 4. Test Metadata Fetcher (Debug)
**When to run:** If you suspect YouTube is blocking requests (403 Errors).
**What it does:** Tries to fetch data for a single video to verify connectivity.
```bash
python src/data/fetcher.py
```

---

## 🛠️ Project Structure
- **`src/data/`**: Scripts to fetch data and build the dataset.
- **`src/model/`**: BERT model training and prediction logic.
- **`src/ui/`**: PyQt6 user interface code.
- **`run_app.py`**: Entry point.

## 🧠 Model Details
- **Architecture**: BERT (using `all-MiniLM-L6-v2` embeddings).
- **Classifier**: MLPClassifier (Neural Network).
- **Features**: Uses Video Title + Description + Tags + Channel Name.
- **Explainability**: Keyword matching to explain "Why" a genre was chosen.
