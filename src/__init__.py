"""
Assam Flood Prediction Package
"""
import sys
from pathlib import Path

# Add root directory to sys.path
ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
