from flask import Flask, request, jsonify
from flask_cors import CORS
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import torch
from torchvision import models, transforms
from PIL import Image
import io
import json

app = Flask(__name__)
CORS(app)

# ---------------------- DATABASE SETUP ----------------------
engine = create_engine("sqlite:///predictions.db")
Base = declarative_base()

class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    filename = Column(String)
    predicted_class = Column(String)
    confidence = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)
session = Session()

# ---------------------- MODEL SETUP ----------------------
model = models.resnet50(pretrained=True)
model.eval()

with open("imagenet_class_index.json", "r") as f:
    imagenet_classes = json.load(f)

idx_to_labels = {int(k): v for k, v in imagenet_classes.items()}

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------------- ROUTES ----------------------

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    image = Image.open(io.BytesIO(file.read())).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        top5 = torch.topk(probs, 5)

    predictions = []
    for idx, score in zip(top5.indices.tolist(), top5.values.tolist()):
        predictions.append({"class": idx_to_labels[idx], "confidence": float(score)})

    # Save top prediction to DB
    top_pred = predictions[0]
    record = Prediction(
        filename=file.filename,
        predicted_class=top_pred["class"],
        confidence=top_pred["confidence"]
    )
    session.add(record)
    session.commit()

    return jsonify({"predictions": predictions})

@app.route("/history", methods=["GET"])
def get_history():
    records = session.query(Prediction).order_by(Prediction.timestamp.desc()).limit(10).all()
    return jsonify([
        {
            "filename": r.filename,
            "class": r.predicted_class,
            "confidence": r.confidence,
            "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        }
        for r in records
    ])

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
