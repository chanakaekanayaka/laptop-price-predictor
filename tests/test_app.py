import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT / 'src'))

from predict import predict_price  # noqa: E402


def test_predict_price_returns_reasonable_value():
    price = predict_price(
        company='Dell', type_name='Ultrabook', ram=16, weight=1.4,
        touchscreen=0, ips=1, ppi=226.98, cpu_brand='Intel Core i7',
        hdd=0, ssd=512, gpu_brand='Intel', os_name='Windows')
    assert 20_000 < price < 500_000


def test_better_specs_cost_more():
    base = dict(company='HP', type_name='Notebook', weight=2.0, touchscreen=0,
                ips=0, ppi=141.21, cpu_brand='Intel Core i5', hdd=0,
                gpu_brand='Intel', os_name='Windows')
    low = predict_price(ram=4, ssd=128, **base)
    high = predict_price(ram=16, ssd=512, **base)
    assert high > low


def test_app_predicts_on_button_click():
    at = AppTest.from_file(str(ROOT / 'app.py')).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert 'Predicted Price' in at.success[0].value
