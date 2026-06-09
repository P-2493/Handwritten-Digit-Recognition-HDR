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
st.write("Draw a digit in the box below, or upload a digit image, and I will try to recognize it!")

# --- Image Input Method ---
input_method = st.radio("Choose Input Method:", ["Draw a Digit", "Upload an Image"])

if input_method == "Draw a Digit":
    # Canvas for drawing
    canvas_result = st.image([]) # Placeholder for canvas output

    drawing_mode = st.sidebar.selectbox(
        "Drawing tool:", ("freedraw", "line", "rect", "circle", "transform") # Added "transform"
    )
    stroke_width = st.sidebar.slider("Stroke width: ", 1, 25, 6)
    stroke_color = st.sidebar.color_picker("Stroke color hex: ")
    bg_color = st.sidebar.color_picker("Background color hex: ", "#ffffff")
    bg_image_file = st.sidebar.file_uploader("Background image:", type=["png", "jpg"]) # Renamed to bg_image_file

    realtime_update = st.sidebar.checkbox(
        "Update in realtime", True
    )

    with st.container():
        # Corrected background_image handling:
        background_image_arg = Image.open(bg_image_file) if bg_image_file else None

        canvas_result = st_canvas = st.canvas(
            fill="solid",
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_color=bg_color,
            background_image=background_image_arg, # Use the correctly handled argument
            height=200,
            width=200,
            drawing_mode=drawing_mode,
            key="canvas",
            realtime_update=realtime_update,
        )

    if st_canvas.image_data is not None:
        # Convert canvas data to PIL Image for processing
        try:
            canvas_image = Image.fromarray(st_canvas.image_data.astype('uint8'), 'RGBA')
            img_rgb = Image.new('RGB', canvas_image.size, (255, 255, 255))  # White background for transparency
            img_rgb.paste(canvas_image, mask=canvas_image.split()[3]) # Paste using alpha channel as mask
            processed_image = preprocess_image(img_rgb)

            if st.button("Predict Digit (Drawn)", key='predict_drawn'):
                prediction = model.predict(processed_image)
                predicted_digit = np.argmax(prediction)
                probability = prediction[0][predicted_digit] * 100
                st.write(f"**Prediction:**  It's likely a **{predicted_digit}** (Probability: {probability:.2f}%)")
        except Exception as e:
            st.error(f"Error processing drawn image: {e}")


elif input_method == "Upload an Image":
    uploaded_file = st.file_uploader("Upload a handwritten digit image (PNG, JPG, JPEG)", type=['png', 'jpg', 'jpeg'])
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image.', use_column_width=True)
            processed_image = preprocess_image(image)

            if st.button("Predict Digit (Uploaded)", key='predict_uploaded'):
                prediction = model.predict(processed_image)
                predicted_digit = np.argmax(prediction)
                probability = prediction[0][predicted_digit] * 100
                st.write(f"**Prediction:** It's likely a **{predicted_digit}** (Probability: {probability:.2f}%)")

        except Exception as e:
            st.error(f"Error processing uploaded image: {e}")


st.sidebar.header("About")
st.sidebar.info("This is a simple handwritten digit recognition app using a Convolutional Neural Network (CNN) trained on the MNIST dataset. You can draw a digit or upload an image, and the app will predict the digit.")