import os
os.environ["TESSDATA_PREFIX"] = os.path.abspath("tessdata")
import pytesseract, psutil
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModel

langs = pytesseract.get_languages()
print("eng:", "eng" in langs, "| hin:", "hin" in langs)
print("RAM (GB):", round(psutil.virtual_memory().total / 1e9, 1))

SentenceTransformer("BAAI/bge-small-en-v1.5")
CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
AutoTokenizer.from_pretrained("distilbert-base-uncased")
AutoModel.from_pretrained("distilbert-base-uncased")
print("ALL OK")