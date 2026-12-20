"""Downloads the face models into ./models (runs automatically on first start too)."""
from app.vision import ensure_models

if __name__ == "__main__":
    ensure_models()
    print("Models ready.")
