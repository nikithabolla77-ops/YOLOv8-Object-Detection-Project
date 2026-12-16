import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

st.set_page_config(page_title="Real-Time Object Detection", page_icon="🎯")

st.title("🎯 Real-Time Object Detection")
st.write("Object detection using YOLOv8 and Python")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

option = st.sidebar.selectbox(
    "Choose Detection Type",
    ["Image Detection", "Video Detection"]
)

if option == "Image Detection":
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image")

        if st.button("Detect Objects"):
            with st.spinner("Detecting objects..."):
                results = model.predict(image)
                output = results[0].plot()
                output = output[:, :, ::-1]
                st.image(output, caption="Detection Result")

                st.subheader("Detected Objects")
                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    st.write(
                        f"{model.names[class_id]} - "
                        f"{confidence * 100:.2f}%"
                    )

elif option == "Video Detection":
    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:
        if st.button("Detect Video Objects"):
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp4"
            ) as temp:
                temp.write(uploaded_video.read())
                video_path = temp.name

            with st.spinner("Processing video..."):
                results = model.predict(
                    source=video_path,
                    save=True,
                    conf=0.25
                )
                output_path = results[0].save_dir
                st.success("Video processing completed!")
                st.write(f"Output folder: {output_path}")

            os.remove(video_path)
