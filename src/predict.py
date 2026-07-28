import pickle
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / 'models' / 'pipeline.pkl'

_model = None


def load_model():
    """Load the pipeline once and reuse it."""
    global _model
    if _model is None:
        with open(MODEL_PATH, 'rb') as f:
            _model = pickle.load(f)
    return _model


def predict_price(company, type_name, ram, weight, touchscreen,
                  ips, ppi, cpu_brand, hdd, ssd, gpu_brand, os_name):
    """Predict laptop price in rupees from raw feature values."""
    model = load_model()

    row = pd.DataFrame([{
        'Company': company,
        'TypeName': type_name,
        'Ram': ram,
        'Weight': weight,
        'TouchScreen': touchscreen,
        'Ips': ips,
        'Ppi': ppi,
        'Cpu_brand': cpu_brand,
        'HDD': hdd,
        'SSD': ssd,
        'Gpu_brand': gpu_brand,
        'Os': os_name
    }])

    log_price = model.predict(row)[0]
    return float(np.exp(log_price))


if __name__ == '__main__':
    result = predict_price(
        company='Dell',
        type_name='Ultrabook',
        ram=16,
        weight=1.4,
        touchscreen=0,
        ips=1,
        ppi=226.98,
        cpu_brand='Intel Core i7',
        hdd=0,
        ssd=512,
        gpu_brand='Intel',
        os_name='Windows'
    )
    print(f"Predicted price: Rs. {result:,.2f}")