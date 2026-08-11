import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="AI Image Classifier",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# Load Trained Model
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model/cifar10_model.keras"
    )


model = load_model()


# ==========================================
# CIFAR-10 Classes
# ==========================================

class_names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


# ==========================================
# Header
# ==========================================

st.title("🤖 AI Image Classification System")

st.markdown(
    """
    ### CNN-based image classification using CIFAR-10

    Upload an image and the trained Artificial Intelligence
    model will predict which CIFAR-10 category it belongs to.
    """
)

st.divider()


# ==========================================
# Sidebar
# ==========================================

with st.sidebar:

    st.header("📌 About the Project")

    st.write(
        """
        This project uses a Convolutional Neural Network (CNN)
        trained on the CIFAR-10 dataset.
        """
    )

    st.subheader("🧠 Technology")

    st.write("• Python")
    st.write("• TensorFlow")
    st.write("• Keras")
    st.write("• NumPy")
    st.write("• Streamlit")

    st.subheader("📊 Model")

    st.write("Dataset: CIFAR-10")
    st.write("Classes: 10")
    st.write("Image Size: 32 × 32 pixels")
    st.write("CNN Model")


# ==========================================
# Upload Section
# ==========================================

st.subheader("📤 Upload an Image")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# Prediction
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    # --------------------------------------
    # Display Image
    # --------------------------------------

    with col1:

        st.subheader("🖼️ Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )


    # --------------------------------------
    # Process Image
    # --------------------------------------

    image_resized = image.resize((32, 32))

    image_array = np.array(image_resized)

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )


    # --------------------------------------
    # Make Prediction
    # --------------------------------------

    with st.spinner("🤖 AI is analyzing the image..."):

        predictions = model.predict(
            image_array,
            verbose=0
        )


    predicted_index = np.argmax(predictions[0])

    predicted_class = class_names[predicted_index]

    confidence = (
        predictions[0][predicted_index] * 100
    )


    # --------------------------------------
    # Prediction Result
    # --------------------------------------

    with col2:

        st.subheader("🎯 Prediction")

        st.success(
            f"Predicted Class: {predicted_class.upper()}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )


        if confidence >= 80:

            st.success(
                "High confidence prediction"
            )

        elif confidence >= 50:

            st.warning(
                "Moderate confidence prediction"
            )

        else:

            st.error(
                "Low confidence prediction"
            )


    st.divider()


    # ======================================
    # Top 3 Predictions
    # ======================================

    st.subheader("📊 Top 3 Predictions")

    top_3_indices = np.argsort(
        predictions[0]
    )[-3:][::-1]


    for index in top_3_indices:

        class_name = class_names[index]

        probability = (
            predictions[0][index] * 100
        )

        st.write(
            f"**{class_name.capitalize()}** — "
            f"{probability:.2f}%"
        )

        st.progress(
            float(predictions[0][index])
        )


else:

    st.info(
        "👆 Upload an image above to start prediction."
    )


# ==========================================
# Supported Classes
# ==========================================

st.divider()

st.subheader("📚 Supported CIFAR-10 Classes")

cols = st.columns(5)

for i, class_name in enumerate(class_names):

    with cols[i % 5]:

        st.info(
            class_name.capitalize()
        )


# ==========================================
# Footer
# ==========================================

st.divider()

st.caption(
    "AI Image Classification Project | "
    "Intern Infobyte Internship | "
    "CIFAR-10 + CNN + TensorFlow + Streamlit"
)