import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import tempfile
import os

# Load model
model = load_model("image_denoising_autoencoder.h5")

# PSNR calculation
def psnr(original, denoised):
    mse = np.mean((original - denoised) ** 2)
    if mse == 0:
        return 100
    return 10 * np.log10(1.0 / mse)

# Preprocessing function
def preprocess_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))
    img = img.astype('float32') / 255.0
    return img.reshape(128, 128, 1)

# Add noise
def add_noise(image, noise_factor=0.3):
    noisy = image + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=image.shape)
    return np.clip(noisy, 0., 1.)

# Main App
st.title("🧠 Image Denoising with U-Net Autoencoder")
st.write("Upload a grayscale image (e.g., JPG/PNG), and the model will denoise it.")

uploaded_file = st.file_uploader("Upload a grayscale image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    clean_image = preprocess_image(uploaded_file)
    noisy_image = add_noise(clean_image)

    # Predict denoised image
    denoised = model.predict(noisy_image.reshape(1, 128, 128, 1))[0]
    psnr_val = psnr(clean_image, denoised)

    # Display
    st.subheader("Results")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(clean_image.reshape(128, 128), caption="Original", use_column_width=True, clamp=True, channels='GRAY')
    with col2:
        st.image(noisy_image.reshape(128, 128), caption="Noisy", use_column_width=True, clamp=True, channels='GRAY')
    with col3:
        st.image(denoised.reshape(128, 128), caption=f"Denoised\nPSNR: {psnr_val:.2f} dB", use_column_width=True, clamp=True, channels='GRAY')
