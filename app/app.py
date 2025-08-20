import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

# The input size for the new VGG16-based model is 224x224 pixels, with 3 color channels (RGB)
IMG_HEIGHT = 224
IMG_WIDTH = 224

# Initialize session state
if 'patient_data' not in st.session_state:
    st.session_state.patient_data = {}

# Custom CSS for styling
st.markdown("""
<style>
.sidebar .sidebar-content {
    background-color: #f0f2f6;
}
.progress-bar {
    height: 20px;
    background-color: #e0e0e0;
    border-radius: 10px;
    margin-bottom: 10px;
}
.progress-fill {
    height: 100%;
    border-radius: 10px;
    background-color: #4CAF50;
    width: 0%;
    transition: width 0.5s;
}
</style>
""", unsafe_allow_html=True)

def preprocess_upload(image, condition):
    """
    Preprocess image to match the input requirements of the VGG16-based model.
    The model expects a 224x224x3 (RGB) input.
    """
    # Convert the PIL Image to a NumPy array
    img_array = np.array(image)
    
    # --- FIX: Ensure the image has 3 channels (RGB) by converting it to BGR using OpenCV ---
    # This handles both grayscale (1 channel) and images with an alpha channel (4 channels)
    img_array_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Resize the image to the required dimensions for VGG16
    img_resized = cv2.resize(img_array_bgr, (IMG_WIDTH, IMG_HEIGHT))
    
    # Normalize pixel values to be between 0 and 1
    processed_img = img_resized / 255.0
    
    # Add a batch dimension and return
    return np.expand_dims(processed_img, axis=0)

def main():
    st.title("Cognitive Handwriting Analysis")
    
    # Sidebar for patient information
    with st.sidebar:
        patient_name = st.text_input("Patient Name")
        condition = st.selectbox(
            "Condition to Analyze",
            ("Parkinson's", "Dysgraphia")
        ).lower().replace("'", "")
        
        if patient_name:
            st.session_state.patient_data['name'] = patient_name
            st.session_state.patient_data['condition'] = condition
    
    if 'name' in st.session_state.patient_data:
        st.header(f"Analysis for {st.session_state.patient_data['name']}")
        
        uploaded_file = st.file_uploader(
            f"Upload {st.session_state.patient_data['condition']} handwriting sample",
            type=["jpg", "jpeg", "png"]
        )
        
        if uploaded_file:
            st.info("Processing your image...")
            
            # --- FIX: Changed the model filename to match the one saved by train.py ---
            model_path = os.path.join(
                '..', 'model',
                f"{st.session_state.patient_data['condition']}_best_model.h5"
            )
            # -------------------------------------------------------------------------
            
            try:
                model = load_model(model_path)
            except Exception as e:
                st.error(f"Error loading model from {model_path}. Please make sure you have run train.py and the model file exists.")
                st.exception(e)
                return
            
            # Process and predict
            image = Image.open(uploaded_file)
            processed_img = preprocess_upload(image, st.session_state.patient_data['condition'])
            
            # Predict the probability of the condition
            confidence = model.predict(processed_img)[0][0]
            
            # Display results
            st.image(image, caption="Uploaded Sample", use_column_width=True)
            
            # --- FIX: Swapped the confidence values to correct the reversed scores ---
            healthy_score = confidence * 100
            affected_score = (1 - confidence) * 100
            # -------------------------------------------------------------------------
            
            st.subheader("Analysis Results:")
            
            col1, col2 = st.columns([1, 3])
            with col1:
                st.metric("Healthy Probability", f"{healthy_score:.1f}%")
            with col2:
                st.progress(healthy_score/100)
                
            col1, col2 = st.columns([1, 3])
            with col1:
                st.metric(f"{st.session_state.patient_data['condition'].title()} Probability", 
                          f"{affected_score:.1f}%")
            with col2:
                st.progress(affected_score/100)
    else:
        st.info("Please enter patient details in the sidebar to begin.")

if __name__ == "__main__":
    main()
