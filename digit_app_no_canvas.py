import streamlit as st
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import numpy as np
from PIL import Image
import io

# --- Preprocessing Function ---
def preprocess_image(img):
    """Preprocesses an image to be suitable for MNIST model input."""
    img = img.resize((28, 28)).convert('L')  # Resize and convert to grayscale
    img_array = np.array(img)
    img_array = img_array.astype('float32') / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = np.expand_dims(img_array, axis=-1) # Add channel dimension
    return img_array

# --- Load Pre-trained Model ---
@st.cache_resource  # Use cache for efficient loading
def load_mnist_model():
    try:
        model = load_model('mnist_digit_recognition_model.h5')
        return model
    except OSError: # Model file not found, train and save a new one
        st.info("Pre-trained model not found. Training a new model... (This might take a few minutes)")
        return train_and_save_model()

def train_and_save_model():
    # 1. Load and Preprocess MNIST Dataset (same as before, but inside function)
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    img_rows, img_cols = 28, 28
    x_train = x_train.reshape(x_train.shape[0], img_rows, img_cols, 1)
    x_test = x_test.reshape(x_test.shape[0], img_rows, img_cols, 1)
    input_shape = (img_rows, img_cols, 1)
    num_classes = 10
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)

    # 2. Define Model Architecture (CNN - same as before)
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    # 3. Compile Model (same as before)
    model.compile(loss='categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])

    # 4. Train Model (reduced epochs for faster training in this example)
    batch_size = 128
    epochs = 5 # Reduced epochs for faster training, increase for better accuracy in real use
    model.fit(x_train, y_train,
              batch_size=batch_size,
              epochs=epochs,
              verbose=0, # Reduced verbosity in Streamlit context
              validation_data=(x_test, y_test))

    # 5. Evaluate Model (optional in this function, but good practice)
    score = model.evaluate(x_test, y_test, verbose=0)
    st.write(f"Model trained. Test loss: {score[0]:.4f}, Test accuracy: {score[1]:.4f}")

    # 6. Save Model
    model.save('mnist_digit_recognition_model.h5')
    st.success("Model saved as mnist_digit_recognition_model.h5")
    return model


# Load the model (either pre-trained or train new if not found)
model = load_mnist_model()


# --- Streamlit App ---
st.title("Handwritten Digit Recognition")
st.write("Upload a handwritten digit image, and I will try to recognize it!")

# --- Image Input Method ---
# Removed radio button and "Draw a Digit" option, directly to upload

# Image Upload
uploaded_file = st.file_uploader("Upload a handwritten digit image (PNG, JPG, JPEG)", type=['png', 'jpg', 'jpeg'])
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image.', use_column_width=True)
        processed_image = preprocess_image(image)

        if st.button("Predict Digit", key='predict_uploaded'): # Changed button text
            prediction = model.predict(processed_image)
            predicted_digit = np.argmax(prediction)
            probability = prediction[0][predicted_digit] * 100
            st.write(f"**Prediction:** It's likely a **{predicted_digit}** (Probability: {probability:.2f}%)")

    except Exception as e:
        st.error(f"Error processing uploaded image: {e}")


st.sidebar.header("About")
st.sidebar.info("This is a simple handwritten digit recognition app using a Convolutional Neural Network (CNN) trained on the MNIST dataset.  Upload an image of a handwritten digit, and the app will predict the digit.")