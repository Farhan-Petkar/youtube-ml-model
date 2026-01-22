import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QLineEdit, QPushButton, QCheckBox, QGroupBox, QTextEdit, QMessageBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
import qdarktheme

import csv
import os
# Assuming this is run from project root, so we add src to path if needed or run as module
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))
from src.data.fetcher import fetch_video_metadata, extract_video_id
from src.model.predictor import GenrePredictor
from src.model.predictor_bert import BertPredictor

class Worker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, url):
        super().__init__()
        self.url = url

    def run(self):
        video_id = extract_video_id(self.url)
        if not video_id:
            self.error.emit("Invalid YouTube URL")
            return
        
        metadata = fetch_video_metadata(self.url)
        if metadata:
            self.finished.emit(metadata)
        else:
            self.error.emit("Failed to fetch metadata")

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YouTube Genre Access Control")
        self.setGeometry(100, 100, 800, 600)
        
        # Initialize Predictor
        # self.predictor = GenrePredictor(model_path='src/model/genre_model.pkl') # TF-IDF (Old)
        self.predictor = BertPredictor(model_dir='src/model') # BERT (New)
        
        self.setup_ui()
        
    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        
        # --- Section 1: Allowed Genres ---
        genre_group = QGroupBox("Allowed Genres (Study Mode Settings)")
        genre_layout = QHBoxLayout()
        self.genre_checkboxes = {}
        genres = [
            'Education', 'Tech / Coding', 'Self-Improvement', 
            'Gaming', 'Entertainment', 'Travel / Food',
            'Movies / TV', 'Music', 'News / Politics', 'Sports'
        ]
        
        for genre in genres:
            cb = QCheckBox(genre)
            cb.setChecked(True) # Default all allowed
            self.genre_checkboxes[genre] = cb
            genre_layout.addWidget(cb)
            
        genre_group.setLayout(genre_layout)
        layout.addWidget(genre_group)
        
        # --- Section 2: Browser Extension Simulation ---
        sim_group = QGroupBox("Browser Extension Simulation")
        sim_layout = QVBoxLayout()
        
        url_layout = QHBoxLayout()
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("Paste YouTube Video URL here...")
        process_btn = QPushButton("Process Video")
        process_btn.clicked.connect(self.process_video)
        
        url_layout.addWidget(QLabel("Video URL:"))
        url_layout.addWidget(self.url_input)
        url_layout.addWidget(process_btn)
        
        sim_layout.addLayout(url_layout)
        
        # Results
        self.result_display = QTextEdit()
        self.result_display.setReadOnly(True)
        sim_layout.addWidget(self.result_display)
        
        sim_group.setLayout(sim_layout)
        layout.addWidget(sim_group)

        # --- Section 3: User Feedback (Active Learning) ---
        feedback_group = QGroupBox("Incorrect? Teach the Model")
        feedback_layout = QHBoxLayout()
        
        from PyQt6.QtWidgets import QComboBox
        self.correct_genre_combo = QComboBox()
        self.correct_genre_combo.addItems([
            'Education', 'Tech & Coding', 'Self-Improvement', 
            'Gaming', 'Entertainment', 'Travel & Food',
            'Movies & TV', 'Music', 'News & Politics', 'Sports'
        ])
        
        correct_btn = QPushButton("Submit Correction")
        correct_btn.clicked.connect(self.submit_correction)
        
        feedback_layout.addWidget(QLabel("Actually it is:"))
        feedback_layout.addWidget(self.correct_genre_combo)
        feedback_layout.addWidget(correct_btn)
        
        feedback_group.setLayout(feedback_layout)
        layout.addWidget(feedback_group)
        
        # Status / Access Decision
        self.status_label = QLabel("Ready")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("font-size: 18px; font-weight: bold; padding: 10px; border: 1px solid gray;")
        layout.addWidget(self.status_label)

    def process_video(self):
        url = self.url_input.text().strip()
        if not url:
            QMessageBox.warning(self, "Input Error", "Please enter a URL")
            return
            
        self.status_label.setText("Fetching Metadata...")
        self.status_label.setStyleSheet("background-color: #333; color: white;")
        
        self.worker = Worker(url)
        self.worker.finished.connect(self.handle_metadata)
        self.worker.error.connect(self.handle_error)
        self.worker.start()
        
    def handle_metadata(self, metadata):
        self.current_metadata = metadata
        title = metadata['title']
        desc = metadata['description']
        tags = " ".join(metadata['tags'])
        channel = metadata.get('channel', 'Unknown Channel')
        transcript = metadata.get('transcript', '')
        
        transcript_status = "Available" if transcript else "Not Available"
        self.result_display.setText(f"Channel: {channel}\nTitle: {title}\nTranscript: {transcript_status}\n\nDescription: {desc}\n\nTags: {tags}")
        
        
        # Predict Genre
        predicted_genre, confidence, explanation = self.predictor.predict(title, desc, tags, channel, transcript)
        
        # Check Access
        allowed = False
        if predicted_genre in self.genre_checkboxes:
            allowed = self.genre_checkboxes[predicted_genre].isChecked()
        else:
            # Fallback for unknown genres
            pass
            
        self.update_status(predicted_genre, confidence, allowed, explanation)

    def handle_error(self, message):
        self.status_label.setText(f"Error: {message}")
        self.status_label.setStyleSheet("background-color: #ffcccc; color: black;")

    def update_status(self, genre, confidence, allowed, explanation=""):
        color = "#ccffcc" if allowed else "#ffcccc"
        text_color = "black"
        status_text = "ACCESS GRANTED" if allowed else "ACCESS DENIED"
        
        # Mark as uncertain if confidence is low
        if confidence < 0.5:
             status_text += " (UNCERTAIN)"
             color = "#ffffcc" # Yellowish for uncertain
        
        self.status_label.setText(f"Genre: {genre} ({confidence:.2f})\nDecision: {status_text}\n{explanation}")
        self.status_label.setStyleSheet(f"background-color: {color}; color: {text_color}; font-size: 16px; font-weight: bold; padding: 10px;")

    def submit_correction(self):
        # Ensure we have metadata
        if not hasattr(self, 'current_metadata'):
             QMessageBox.warning(self, "Error", "No video processed yet.")
             return

        correct_genre = self.correct_genre_combo.currentText()
        
        # Save to user_corrections.csv
        file_path = 'src/data/user_corrections.csv'
        file_exists = os.path.isfile(file_path)
        
        try:
            with open(file_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['id', 'title', 'description', 'tags', 'genre'])
                if not file_exists:
                    writer.writeheader()
                
                row = {
                    'id': self.current_metadata['id'],
                    'title': self.current_metadata['title'],
                    'description': self.current_metadata['description'],
                    'tags': " ".join(self.current_metadata['tags']),
                    'genre': correct_genre
                }
                writer.writerow(row)
            
            QMessageBox.information(self, "Success", f"Correction saved! The model will learn that this is '{correct_genre}'.\n\n(Restart or Retrain logic would run here)")
            
            # Optional: Trigger quick retrain? For now just notify.
            # In a real app, we might spawn a thread to run src/model/train_model.py
            
        except Exception as e:
             QMessageBox.critical(self, "Error", f"Failed to save correction: {e}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(qdarktheme.load_stylesheet())
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
