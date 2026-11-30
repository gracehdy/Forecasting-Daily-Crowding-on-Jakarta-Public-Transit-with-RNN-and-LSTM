# Forecasting Daily Crowding on Jakarta Public Transit with RNN and LSTM

This project applies **Simple Recurrent Neural Networks (SimpleRNN)** and **Long Short-Term Memory (LSTM)** models to forecast the next day's average passenger load factor in Indonesian public transportation.

The project uses daily statistics derived from an enriched public transportation trip dataset. It compares the recurrent models with two simple forecasting baselines: a naive forecast and a weekday/weekend mean.

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. Case Description](#2-case-description)
- [3. Data Description](#3-data-description)
- [4. Performance Analysis](#4-performance-analysis)
- [5. Coding and Implementation](#5-coding-and-implementation)
- [6. Conclusion](#6-conclusion)
- [Project Structure](#project-structure)
- [Author](#author)

## 1. Introduction

Public transportation services such as KRL Commuter Line, TransJakarta, MRT, LRT, and Whoosh are important parts of daily mobility in Indonesia. During busy periods, high passenger density can reduce travel comfort and make commuting less predictable.

Passenger crowding data is sequential because observations are recorded over time. Time-series forecasting can therefore be used to learn patterns from previous days and estimate future passenger load levels.

This project explores two recurrent neural network architectures:

- **SimpleRNN:** processes sequential observations by passing a hidden state from one time step to the next. It is relatively simple but can have difficulty learning long-term dependencies because of the vanishing-gradient problem.
- **LSTM:** uses a cell state and forget, input, and output gates to control which information is retained, updated, or passed forward. This design helps the model learn longer-term dependencies.

Both models are trained and evaluated using the same dataset and chronological data split.

## 2. Case Description

### Problem

Passenger crowding on public transportation can vary from day to day. This project frames the problem as a one-day-ahead forecasting task.

### Research question

**How accurately can SimpleRNN and LSTM predict the next day's average passenger load factor using daily statistics from the previous seven days?**

### Prediction target

The target is `passenger_load_factor_pct`, aggregated into a daily average.

Passenger load factor represents passenger occupancy as a percentage of the designed capacity. A value above 100% indicates that passenger numbers exceed the planned capacity.

### Problem type

- Supervised learning
- Multivariate time-series regression
- One-step-ahead forecasting
- Input window: previous 7 days
- Output: predicted average passenger load factor for the following day

### Potential benefits

Crowding forecasts could provide supporting information for commuters and public transportation planners when understanding recurring crowding patterns. This project is an academic demonstration; it is **not** a real-time operational system or a travel recommendation service.

## 3. Data Description

### Dataset

**File:** `indonesia_transportasi_publik_whoosh_krl_enriched.csv`

The dataset contains Indonesian public transportation trip records for KRL Commuter Line, TransJakarta, MRT, LRT, and Whoosh.

| Dataset information | Value |
|---|---:|
| Number of trip records | 10,000 |
| Number of columns | 26 |
| Date range | January 5, 2026 – September 29, 2026 |
| Number of calendar days | 268 |
| Average number of trip records per day | Approximately 37 |

Each row represents **one trip**, not one passenger and not the total number of passengers across the entire transportation network.

> **Data source note:** The provided dataset documentation does not establish an independently verifiable publisher or provenance. It is therefore treated as a dataset supplied for this project and should not be described as official operator ridership data without independent verification.

### Features used

Trip records are grouped by `travel_date` and converted into daily averages.

| Feature | Description |
|---|---|
| `load` | Daily mean of `passenger_load_factor_pct`; also the prediction target |
| `delay` | Daily mean of `delay_minutes` |
| `crowd` | Daily mean of `crowding_discomfort_score` |
| `weekend_next` | Indicator of whether the day following the current date is a weekend |

The `weekend_next` feature uses calendar information that is already known. In the sliding-window input, the value on the final input day indicates whether the target day is a weekend.

Other columns, such as fares, origin and destination stations, payment methods, and trip descriptions, are not used by the models.

### Data preprocessing

1. Load the CSV file and parse `travel_date` as a date.
2. Aggregate trip-level records into daily statistics.
3. Split the time series chronologically:
   - 70% for training
   - 15% for validation
   - 15% for testing
4. Standardize the features using the training-set mean and standard deviation only.
5. Create sliding windows of seven days. Each input sample has a shape of `(7 days, 4 features)`, and its target is the load factor for the following day.

The resulting dataset contains 261 supervised samples, with 180 training samples, 40 validation samples, and 41 test samples.

## 4. Performance Analysis

### Evaluation metrics

The models are evaluated on the final chronological test period.

| Metric | Description | Preferred direction |
|---|---|---|
| MAE | Mean absolute difference between predictions and actual values | Lower |
| RMSE | Root mean squared error; gives greater weight to larger errors | Lower |
| R² | Measures how much of the target variation is explained by the model | Higher |

MAE and RMSE are reported in **load-factor percentage points**, after converting predictions back to the original scale.

### Baseline models

Two simple baselines are included to determine whether the neural networks provide an improvement:

1. **Naive (yesterday):** predicts that tomorrow's load factor will be the same as today's.
2. **Weekday/weekend mean:** predicts the training-set average for either weekdays or weekends, depending on the target day's calendar category.

### Test results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive (yesterday) | 8.53 | 11.36 | -0.61 |
| Weekday/weekend mean | 4.25 | **5.42** | **0.63** |
| SimpleRNN | 4.42 | 5.69 | 0.60 |
| LSTM | 4.49 | 5.70 | 0.60 |

Lower MAE and RMSE indicate smaller prediction errors, while a higher R² indicates a better fit.

### Training observations

- SimpleRNN completed 38 epochs and reached a best validation loss of 0.458.
- LSTM completed 52 epochs and reached a best validation loss of 0.390.
- SimpleRNN has 1,217 trainable parameters.
- LSTM has 4,769 trainable parameters.

Validation loss is calculated using standardized targets. It is not directly comparable with test MAE or RMSE, which are expressed in load-factor percentage points.

### Discussion and limitations

- **Best overall result:** The weekday/weekend mean baseline achieved the lowest test MAE (4.25) and RMSE (5.42), and the highest R² (0.63). It outperformed both recurrent models in this experiment.
- **SimpleRNN:** Achieved an MAE of 4.42, RMSE of 5.69, and R² of 0.60. It performed substantially better than the naive baseline but did not outperform the weekday/weekend baseline.
- **LSTM:** Achieved an MAE of 4.49, RMSE of 5.70, and R² of 0.60. It performed slightly worse than SimpleRNN and also did not outperform the weekday/weekend baseline.
- **Naive baseline:** Had the weakest performance, with an MAE of 8.53, RMSE of 11.36, and R² of -0.61. Simply copying the previous day's load factor was not reliable for this test period.
- **RNN versus LSTM:** The additional LSTM gates did not provide an advantage in this experiment. The seven-day input window and relatively small training set may not provide enough long-range temporal information for the LSTM to show a benefit.
- **Sample size:** The test set contains 41 daily samples. Each daily average is based on a varying number of sampled trips, approximately 37 per day on average, so sampling variation may affect the daily values.
- **Training variability:** Each neural network was trained once. Results may differ when another random seed is used.
- **Data limitation:** The dataset should not be interpreted as a complete measurement of actual passenger totals across all public transportation services.

For this dataset and experimental setup, the weekday-versus-weekend pattern was more predictive than either recurrent model. This does not mean that RNN or LSTM models are generally unsuitable; it means that these implementations did not add predictive value beyond the simpler baseline in this experiment.

## 5. Coding and Implementation

### Tools and libraries

- Python
- Google Colab
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

### Model architecture

**SimpleRNN**

```text
Input (7 days × 4 features)
        |
SimpleRNN (32 units)
        |
Dense (1)
        |
Next-day load-factor prediction
```

**LSTM**

```text
Input (7 days × 4 features)
        |
LSTM (32 units)
        |
Dense (1)
        |
Next-day load-factor prediction
```

### Training configuration

| Parameter | Setting |
|---|---|
| Input window | 7 days |
| Number of input features | 4 |
| Recurrent units | 32 |
| Optimizer | Adam |
| Loss function | Mean Squared Error (MSE) |
| Batch size | 16 |
| Maximum epochs | 100 |
| Early-stopping patience | 20 epochs |
| Random seed | 42 |

Early stopping monitors validation loss and restores the model weights from the best validation epoch to help reduce overfitting.

### Google Colab notebook

The complete implementation, including data preprocessing, model training, evaluation, and result visualization, is available in Google Colab:

**[Open the Google Colab Notebook](https://colab.research.google.com/drive/17u_t2AZS-Te7cass-8IsDyUtXvBMHD3v)**

To run the notebook:

1. Open the Google Colab link above.
2. Upload `indonesia_transportasi_publik_whoosh_krl_enriched.csv` to the Colab session.
3. Make sure the uploaded filename matches the `DATA_PATH` variable in the notebook.
4. Run all cells from top to bottom.
5. Review the data split, model summaries, learning curves, evaluation table, and prediction plot.

The notebook expects the dataset at:

```python
DATA_PATH = "/content/indonesia_transportasi_publik_whoosh_krl_enriched.csv"
```

### Run locally (optional)

Install the required libraries:

```bash
pip install numpy pandas matplotlib tensorflow scikit-learn
```

Place the Python script and CSV file in the appropriate location, then update `DATA_PATH` in the script. The available Python file is an exported script from Google Colab; the Colab notebook is the primary environment for the demonstration.

## 6. Conclusion

This project formulated public transportation crowding as a next-day forecasting problem and implemented SimpleRNN and LSTM models using a seven-day input window of daily statistics. Both recurrent models were evaluated against naive and weekday/weekend mean baselines using MAE, RMSE, and R².

The weekday/weekend mean baseline achieved the best test performance, with an MAE of 4.25, RMSE of 5.42, and R² of 0.63. SimpleRNN achieved an MAE of 4.42, RMSE of 5.69, and R² of 0.60, while LSTM achieved an MAE of 4.49, RMSE of 5.70, and R² of 0.60. Both recurrent models improved substantially over the naive baseline, but neither outperformed the weekday/weekend mean baseline. SimpleRNN performed slightly better than LSTM in this run.

The results suggest that the weekday-versus-weekend pattern captured much of the predictable signal in this dataset. Although the recurrent models learned useful temporal patterns, they did not provide an improvement over the simpler baseline under the current experimental setup.

Possible future improvements include using a longer historical dataset, obtaining verified official ridership data, building separate forecasting models for each transit mode, adding holiday and weather features, testing GRU or stacked LSTM architectures, and repeating experiments with multiple random seeds.

## Project Structure

A suggested GitHub repository structure is:

```text
jakarta-public-transport-crowding-forecasting/
├── README.md
├── GSLC_DL_SESSION9_2802478400_FINAL2.py
├── GSLC_DL_SESSION9_2802478400_FINAL2.ipynb
└── indonesia_transportasi_publik_whoosh_krl_enriched.csv
```

The `.ipynb` file can be added by downloading the notebook from Google Colab. Include the dataset only if you have permission to redistribute it.

## Author
Name : Grace Heidy C
NIM : 2802479400
