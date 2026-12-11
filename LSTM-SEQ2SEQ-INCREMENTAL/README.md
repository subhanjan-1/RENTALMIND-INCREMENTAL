# Sales Forecasting — LSTM & Seq2Seq

An incremental Deep Learning project exploring time-series sales forecasting using LSTM and Sequence-to-Sequence (Seq2Seq) architectures with Attention.

## Day 10 — LSTM Forecasting
- Implemented single-step LSTM forecasting.
- Recursive multi-step prediction.
- Time-series preprocessing and sequence generation.
- Evaluated using MAE, RMSE and MAPE.

## Day 11 — Seq2Seq with Attention
- Implemented Encoder-Decoder architecture.
- Integrated Attention mechanism.
- 14-step ahead sales forecasting.
- Evaluated forecasting performance.

## Model Performance

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Day 10 — LSTM (Recursive) | 13.2247 | 15.7229 | 35.5239 |
| Day 11 — Seq2Seq + Attention (14-step) | 15.7892 | 20.9444 | 44.0850 |

*Note: The models use different forecasting horizons and strategies.*

## Tech Stack
- Python
- TensorFlow / Keras
- Pandas & NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Key Learning Outcomes
- LSTM-based time-series forecasting.
- Recursive prediction strategies.
- Encoder-Decoder architecture.
- Attention mechanisms.
- Multi-step forecasting and model evaluation.

**Part of an Incremental Deep Learning Journey.**