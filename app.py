import streamlit as st
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / 'src'))
from predict import predict_price

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="centered")

st.title("💻 Laptop Price Predictor")
st.write("Enter the laptop specifications below to get a predicted price.")

col1, col2 = st.columns(2)

with col1:
    company = st.selectbox("Brand", [
        'Acer', 'Apple', 'Asus', 'Chuwi', 'Dell', 'Fujitsu', 'Google',
        'HP', 'Huawei', 'LG', 'Lenovo', 'MSI', 'Mediacom', 'Microsoft',
        'Razer', 'Samsung', 'Toshiba', 'Vero', 'Xiaomi'
    ])

    type_name = st.selectbox("Type", [
        '2 in 1 Convertible', 'Gaming', 'Netbook',
        'Notebook', 'Ultrabook', 'Workstation'
    ])

    ram = st.selectbox("RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)

    weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0,
                             value=2.0, step=0.1)

    cpu_brand = st.selectbox("CPU", [
        'AMD Processor', 'Intel Core i3', 'Intel Core i5',
        'Intel Core i7', 'Other Intel Processor'
    ])

    gpu_brand = st.selectbox("GPU", ['AMD', 'Intel', 'Nvidia'])

with col2:
    os_name = st.selectbox("Operating System", ['Mac', 'Others', 'Windows'], index=2)

    hdd = st.selectbox("HDD (GB)", [0, 128, 256, 500, 1000, 2000])

    ssd = st.selectbox("SSD (GB)", [0, 8, 16, 32, 128, 180, 240, 256, 512, 768, 1024], index=7)

    touchscreen = st.radio("Touchscreen", ["No", "Yes"], horizontal=True)
    ips = st.radio("IPS Display", ["No", "Yes"], horizontal=True)

    st.markdown("**Screen details**")
    screen_size = st.number_input("Screen size (inches)", min_value=10.0,
                                  max_value=18.0, value=15.6, step=0.1)
    resolution = st.selectbox("Resolution", [
        '1920x1080', '1366x768', '1600x900', '3840x2160', '3200x1800',
        '2880x1800', '2560x1600', '2560x1440', '2304x1440'
    ])

st.divider()

if st.button("Predict Price", type="primary", use_container_width=True):
    x_res, y_res = map(int, resolution.split('x'))
    ppi = ((x_res**2 + y_res**2) ** 0.5) / screen_size

    price = predict_price(
        company=company,
        type_name=type_name,
        ram=ram,
        weight=weight,
        touchscreen=1 if touchscreen == "Yes" else 0,
        ips=1 if ips == "Yes" else 0,
        ppi=ppi,
        cpu_brand=cpu_brand,
        hdd=hdd,
        ssd=ssd,
        gpu_brand=gpu_brand,
        os_name=os_name
    )

    st.success(f"### Predicted Price: Rs. {price:,.2f}")
    st.caption(f"Calculated PPI: {ppi:.2f}")