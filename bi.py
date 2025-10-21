from flask import Flask, request, jsonify
from google.cloud import aiplatform
import pandas as pd
import os

app = Flask(__name__)

# Initialize Gemini Model
PROJECT_ID = "bushhack"
LOCATION = "us-central1"  

aiplatform.init(project=PROJECT_ID, location=LOCATION)
model = aiplatform.gapic.PredictionServiceClient()

# Gemini Model 
MODEL_NAME = "projects/{project}/locations/{location}/publishers/google/models/gemini-2.5-lite".format(
    project=PROJECT_ID, location=LOCATION
)

@app.route("/")
def home():
    return jsonify({"message": "SmartHR is running!"})

@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Expected JSON payload:
    {
      "prompt": "Why is attrition increasing?",
      "data_summary": "Attrition rate 14%, highest in Sales dept."
    }
    """
    data = request.get_json()
    prompt = data.get("prompt", "")
    context = data.get("data_summary", "")

    full_prompt = f"""
    You are an HR analytics assistant. 
    Context data: {context}
    Question: {prompt}
    Provide a concise, data-driven narrative explanation for an HR report.
    """

    try:
        from vertexai.preview.generative_models import GenerativeModel
        gemini = GenerativeModel("gemini-2.5- lite")

        response = gemini.generate_content(full_prompt)
        insight = response.text

        return jsonify({"insight": insight})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
