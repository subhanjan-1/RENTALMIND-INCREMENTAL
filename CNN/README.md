# Day 6 – CNN-Based Fashion Product Classification

**Project:** RetailMind AI  
**Tech Stack:** Python, TensorFlow, Keras, CNN, NumPy, Pandas, Matplotlib, Scikit-learn

## Overview
Built a Convolutional Neural Network (CNN) to classify fashion product images into 7 categories using the Fashion Product Images Small dataset.

## Categories
- Accessories
- Apparel
- Footwear
- Free_Items
- Home
- Personal_Care
- Sporting_Goods

## Implementation
- Fashion-MNIST CNN prototype.
- Real-world fashion image preprocessing.
- Image resizing and augmentation.
- CNN architecture using Conv2D, MaxPooling, Dropout and Dense layers.
- Model training for 10 epochs.
- Confusion matrix and classification evaluation.
- Individual product image prediction.
- Saved trained model in Keras format.

## Training Results

<badge color="success">97.13% Training Accuracy</badge> <badge color="success">97.15% Validation Accuracy</badge>

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 86.79% | 92.59% |
| 5 | 95.76% | 96.19% |
| 9 | 97.10% | 97.64% |
| 10 | 97.13% | 97.15% |

**Best validation accuracy:** 97.64% (Epoch 9)

## Balanced Confusion Matrix Observations

- Accessories: 4/5 correct
- Apparel: 5/5 correct
- Footwear: 5/5 correct
- Free_Items: 0/5 correct
- Home: 0/5 correct
- Personal_Care: 0/1 correct
- Sporting_Goods: No validation samples

The balanced evaluation highlights categories requiring further improvement, particularly Free_Items and Home.

## Model Artifacts
- `vision_master_category_classifier.keras` – Trained CNN model.
- `class_names.json` – Class label mapping.
- `balanced_confusion_matrix.csv` – Balanced evaluation results.

## Run Locally

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn pillow jupyter
jupyter notebook
```

Run `fashion_mnist.ipynb` and `src/vision.ipynb`.

Download the dataset from [Kaggle – Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) and place it inside `src/data/`.

## Future Improvements
- Improve underrepresented category predictions.
- Experiment with transfer learning.
- Build a Streamlit image classification interface.

**RetailMind AI | Day 6 – CNN Image Classification**