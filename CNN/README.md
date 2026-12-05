# RetailMind – Phase 2: Vision Classification

Phase 2 introduces an image-based product classification system using deep learning models, with Grad-CAM visualizations for model explainability.

## Features
- Product image upload and prediction.
- Day 6 CNN model integration.
- Day 7 MobileNetV2 model integration.
- Prediction confidence and Top-5 results.
- Grad-CAM visualizations.
- Interactive Streamlit interface.

## Tech Stack
Python · TensorFlow · Keras · Streamlit · MobileNetV2 · Grad-CAM

## Project Structure
```text
CNN/
├── app.py
├── requirements.txt
├── Dockerfile
├── Day6/
│   └── src/models/
├── Day7/
│   └── src/
│       ├── models/
│       └── heatmap/
```

## Run Locally

Open Anaconda Prompt or terminal:

```bash
# Activate Anaconda base environment
conda activate base

# Navigate to Phase 2
cd CNN

# Install dependencies
pip install -r requirements.txt

# Start Streamlit
streamlit run app.py
```

Open: `http://localhost:8501`


---
**RetailMind Phase 2 – Deep Learning Based Product Classification & Explainable AI**