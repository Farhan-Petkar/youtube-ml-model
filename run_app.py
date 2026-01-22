import sys
import os

# Suppress TF warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Add the current directory to sys.path so we can import src
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from src.ui.main_window import MainWindow
from PyQt6.QtWidgets import QApplication
import qdarktheme

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Apply dark theme
    app.setStyleSheet(qdarktheme.load_stylesheet())
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
