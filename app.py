import streamlit as st
import cv2
import numpy as np

from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Traffic Light Detection",
    page_icon="",
    layout="centered"
)

st.title("Traffic Light Detection")

st.write("Upload an image to detect traffic lights.")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image")

    st.image(image, use_column_width=True)

    if st.button("Detect Traffic Lights"):

        with st.spinner("Processing image..."):

            image_array = np.array(image)

            results = model.predict(
                source=image_array,
                conf=0.25,
                verbose=False
            )

            traffic_lights = []

            for box in results[0].boxes:

                class_id = int(box.cls[0])

                if class_id == 9:

                    traffic_lights.append({
                        "confidence": float(box.conf[0])
                    })

            output = results[0].plot()

            output = cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            )

        st.subheader("Detection Result")

        st.image(
            output,
            use_column_width=True
        )

        count = len(traffic_lights)

        st.metric(
            "Traffic Lights Detected",
            count
        )

        if count > 0:

            st.success(
                f"Successfully detected {count} traffic light(s)!"
            )

            st.subheader("Detection Details")

            for index, light in enumerate(traffic_lights):

                st.write(
                    f"Traffic Light {index + 1}: "
                    f"Confidence {light['confidence']:.2%}"
                )

        else:

            st.warning("No traffic lights detected.")