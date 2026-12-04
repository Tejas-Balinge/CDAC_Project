"""Download all three models once, before the server starts."""
from app import ml_pipeline as ml
print("1/3 detector ->", ml.download_detector())
print("    classes:", ml.ShelfDetector().model.names)
print("2/3 SKU encoder ->", ml.download_encoder()); ml.SKURecognizer()
print("3/3 PaddleOCR (downloads its own weights)"); ml.PriceReader()
print("All three models downloaded and loaded.")
