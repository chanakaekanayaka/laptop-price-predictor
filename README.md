# 💻 Laptop Price Predictor

A machine learning web app that predicts the price of a laptop (in Rs.) based on its specifications — brand, RAM, CPU, GPU, storage, display, and more. Built with **scikit-learn** and served through a **Streamlit** UI.

![App Screenshot](docs/screenshot.png)

## Features

- Predicts price from 12 laptop specs (brand, type, RAM, weight, touchscreen, IPS display, resolution/PPI, CPU, HDD, SSD, GPU, OS)
- Trained pipeline combining `OneHotEncoder` + regression models (Linear Regression, Decision Tree, Random Forest — see the EDA notebook for model comparison)
- Simple, interactive Streamlit interface — no coding required to get a prediction

## Project Structure

```
laptop-price-predictor/
├── app.py                     # Streamlit UI
├── src/
│   ├── predict.py             # Loads the trained pipeline and runs predictions
│   └── train.py               # Retrains the model and saves models/pipeline.pkl
├── models/
│   └── pipeline.pkl           # Trained scikit-learn pipeline
├── data/
│   └── laptop_data_cleaned.csv  # Cleaned dataset used for training
├── notebooks/
│   └── 01_eda.ipynb           # EDA, feature engineering, and model training
├── tests/
│   └── test_app.py            # Prediction and app smoke tests
├── docs/
│   └── screenshot.png
├── requirements.txt
└── requirements-dev.txt       # Test dependencies (pytest)
```

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/chanakaekanayaka/laptop-price-predictor.git
cd laptop-price-predictor
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

The app will open at [http://localhost:8501](http://localhost:8501).

## How It Works

1. User enters laptop specifications in the UI.
2. Screen resolution and size are converted into **PPI (pixels per inch)**.
3. The trained pipeline (`models/pipeline.pkl`) encodes the categorical features and predicts the **log price**.
4. The log price is exponentiated to produce the final predicted price in Rs.

## Model Training

The model was trained and evaluated in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), which covers:

- Data cleaning and exploratory data analysis
- Feature engineering (PPI calculation, CPU/GPU brand extraction, etc.)
- Comparison of Linear Regression, Decision Tree, and Random Forest models
- Final pipeline export to `models/pipeline.pkl`

The final model is a **Random Forest** (test R² ≈ 0.876 on log price, MAE ≈ Rs. 10,450).

To rebuild the model without Jupyter (for example after upgrading scikit-learn):

```bash
python src/train.py
```

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Tech Stack

- Python
- scikit-learn
- pandas / numpy
- Streamlit

## License

This project is open source and available under the [MIT License](LICENSE).
