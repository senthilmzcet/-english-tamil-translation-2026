from pathlib import Path
from model import train_model
ROOT=Path(__file__).resolve().parent
train_model(ROOT/"data"/"parallel_sentences.csv",ROOT/"model"/"translation_model.pt")
