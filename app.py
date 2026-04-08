import streamlit as st
from ultralytics import YOLO
import os
import shutil

# Title and description of the app
st.title("YOLO Video Detection App")
st.write("Upload a video, process it using YOLO, and view the detection results.")

# Video upload
uploaded_video = st.file_uploader("train11/test image/3", type=["mp4", "avi", "mov"])

if uploaded_video:
    # Save uploaded file temporarily
    temp_video_path = os.path.join("temp", uploaded_video.name)
    os.makedirs("temp", exist_ok=True)
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_video.read())
    
    st.success("Video uploaded successfully!")
    
    # YOLO model loading
    st.write("Loading YOLO model...")
    model = YOLO("C:/Users/AMOGH HL/OneDrive/Desktop/train11/weights/best.pt")
    st.success("Model loaded!")
    
    # Show processing message and start video processing
    st.write("Processing video...")
    
    # Process the video in the background
    results = model(temp_video_path, save=True, stream=False)
    
    # Cleanup temporary files
    shutil.rmtree("temp")
    
    # Display final message after processing
    st.write("Video saved in: runs/detect/predictX")
    st.success("Processing complete!")
else:
    st.write("Please upload a video to get started.")