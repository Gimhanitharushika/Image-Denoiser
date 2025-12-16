import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# Load and preprocess a single grayscale image
def load_image(image_path, size=(128, 128)):
    print(f"Loading image: {image_path}")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        img = cv2.resize(img, size)
        img = img.astype('float32') / 255.0
        return img.reshape((128, 128, 1))
    else:
        raise ValueError("Could not load the image.")

# Add Gaussian noise
def add_noise(images, noise_factor=0.3):
    noisy = images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    return np.clip(noisy, 0., 1.)

# Data augmentation for one image to create a dataset
def augment_image(image, num_samples=500):
    augmented_images = []
    for _ in range(num_samples):
        aug = image.copy()
        if np.random.rand() > 0.5:
            aug = np.fliplr(aug)
        if np.random.rand() > 0.5:
            aug = np.flipud(aug)
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((64, 64), angle, 1.0)
        aug = cv2.warpAffine(aug, M, (128, 128), borderMode=cv2.BORDER_REFLECT)
        aug = aug.reshape((128, 128, 1))
        augmented_images.append(aug)
    return np.array(augmented_images)

# Build deeper U-Net-like autoencoder
def build_unet_autoencoder(input_shape):
    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    # Bottleneck
    b1 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p2)
    b1 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(b1)

    # Decoder
    u1 = layers.UpSampling2D((2, 2))(b1)
    u1 = layers.concatenate([u1, c2])
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u1)
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c3)

    u2 = layers.UpSampling2D((2, 2))(c3)
    u2 = layers.concatenate([u2, c1])
    c4 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u2)
    c4 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c4)

    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c4)

    return models.Model(inputs, outputs)

# PSNR calculation
def psnr(original, denoised):
    mse = np.mean((original - denoised) ** 2)
    if mse == 0:
        return 100
    return 10 * np.log10(1.0 / mse)

# Visualization
def show_results(original, noisy, denoised, psnr_value):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 3, 1)
    plt.title('Original')
    plt.imshow(original.reshape(128, 128), cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title('Noisy')
    plt.imshow(noisy.reshape(128, 128), cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title(f'Denoised\nPSNR: {psnr_value:.2f} dB')
    plt.imshow(denoised.reshape(128, 128), cmap='gray')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# === MAIN ===
image_path = 'D:\\KDU\\3rd Year\\Semester 5\\Image Processing and Computer Vision\\Image Denoiser\\Original2.jpg'
clean_image = load_image(image_path)

# Augment image to make a dataset
clean_images = augment_image(clean_image, num_samples=300)
noisy_images = add_noise(clean_images)

# Build and compile the model
autoencoder = build_unet_autoencoder((128, 128, 1))
autoencoder.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
history = autoencoder.fit(noisy_images, clean_images,
                          epochs=50,
                          batch_size=16,
                          shuffle=True,
                          callbacks=[early_stop],
                          verbose=1)

# Denoise one image
noisy_test = add_noise(clean_image.reshape(1, 128, 128, 1))
denoised_image = autoencoder.predict(noisy_test)

# Calculate PSNR
psnr_val = psnr(clean_image, denoised_image[0])
print(f"PSNR after denoising: {psnr_val:.2f} dB")

# Show results
show_results(clean_image, noisy_test[0], denoised_image[0], psnr_val)

autoencoder.save("image_denoising_autoencoder.h5")
  # Save the model as a .h5 file

