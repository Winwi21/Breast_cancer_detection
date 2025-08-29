import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import pandas as pd

# Load model performance data if available
@st.cache_data
def load_model_performance():
    """Load model performance metrics"""
    try:
        # Try to load saved performance data
        if os.path.exists('notebooks/y_test.npy') and os.path.exists('notebooks/y_pred.npy'):
            y_true = np.load('notebooks/y_test.npy')
            y_pred = np.load('notebooks/y_pred.npy')
            
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
            
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            # Get detailed classification report
            class_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            
            return {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'classification_report': class_report,
                'y_true': y_true,
                'y_pred': y_pred,
                'available': True
            }
    except Exception as e:
        print(f"Error loading performance data: {e}")
    
    return {'available': False}

# Set page config
st.set_page_config(page_title="Breast Cancer Detection", layout="wide")

st.title("🩺 Advanced Breast Cancer Classification System")
st.markdown("Upload multiple mammogram images for comprehensive analysis with detailed sub-classification")

# Sidebar for navigation
st.sidebar.title("🔬 Navigation")
page = st.sidebar.selectbox("Choose Section", 
                           ["📸 Image Classification", "📊 Model Performance", "ℹ️ About System"])

# Load model performance data
performance_data = load_model_performance()

def get_risk_category(class_name):
    """Map detailed classes to main risk categories"""
    if 'NORM' in class_name.upper() or 'NORMAL' in class_name.upper():
        return "Normal", "🟢", "Low Risk - No abnormalities detected"
    elif 'BENIGN' in class_name.upper() or 'CIRC' in class_name.upper():
        return "Benign", "🟡", "Medium Risk - Benign findings, follow-up recommended"
    else:
        return "Malignant", "🔴", "High Risk - Suspicious findings, immediate consultation needed"

# Simplified class names for display
class_names = {
    0: "Normal",
    1: "Benign", 
    2: "Malignant",
    3: "Benign",  # Additional benign variations
    4: "Normal",  # Additional normal variations
    5: "Malignant"  # Additional malignant variations
}

# Navigation logic
if page == "📸 Image Classification":
    # Check if model exists
    model_file = 'notebooks/trained_model.keras'
    if not os.path.exists(model_file):
        st.error("❌ Trained model not found! Please run your training notebook first and save the model.")
        st.code("model.save('../notebooks/trained_model.keras')")
        st.stop()
    
    # Load the trained model
    @st.cache_resource
    def load_trained_model():
        return load_model(model_file)
    
    try:
        model = load_trained_model()
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()

    # Image upload section
    st.header("📸 Upload Multiple Images")
    uploaded_files = st.file_uploader(
        "Choose mammogram images...", 
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        help="Upload one or more mammogram images for classification"
    )

    if uploaded_files:
        st.write(f"📂 **{len(uploaded_files)} image(s) uploaded**")
        
        # Preprocessing function
        def preprocess_image(image, target_size=(128, 128)):
            try:
                # Convert PIL to numpy array
                img_array = np.array(image)
                
                # Convert to grayscale if needed
                if len(img_array.shape) == 3:
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                
                # Resize image
                img_resized = cv2.resize(img_array, target_size)
                
                # Normalize pixel values
                img_normalized = img_resized / 255.0
                
                # Add batch dimension and channel dimension
                img_final = np.expand_dims(img_normalized, axis=0)
                img_final = np.expand_dims(img_final, axis=-1)
                
                return img_final
            except Exception as e:
                st.error(f"Error preprocessing image: {e}")
                return None
        
        # Process all images
        results = []
        
        # Create columns for batch processing controls
        col1, col2 = st.columns([1, 1])
        with col1:
            show_details = st.checkbox("Show detailed probabilities", value=False)
        with col2:
            confidence_threshold = st.slider("Confidence threshold (%)", 50, 99, 70)
        
        st.header("🔍 Classification Results")
        
        # Process each uploaded image
        for idx, uploaded_file in enumerate(uploaded_files):
            with st.container():
                # Create columns for image and results
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    # Display image
                    image = Image.open(uploaded_file)
                    st.image(image, caption=f"📷 {uploaded_file.name}", use_column_width=True)
                
                with col2:
                    # Process and classify
                    processed_image = preprocess_image(image)
                    
                    if processed_image is not None:
                        try:
                            # Make prediction
                            predictions = model.predict(processed_image, verbose=0)
                            predicted_class = np.argmax(predictions[0])
                            confidence = np.max(predictions[0]) * 100
                            
                            # Get class name and risk assessment
                            class_name = class_names.get(predicted_class, f"Class {predicted_class}")
                            risk_category, emoji, description = get_risk_category(class_name)
                            
                            # Store results
                            results.append({
                                'Image': uploaded_file.name,
                                'Prediction': risk_category,
                                'Confidence': f"{confidence:.1f}%",
                                'Risk_Level': emoji,
                                'Status': 'High Confidence' if confidence >= confidence_threshold else 'Low Confidence'
                            })
                            
                            # Display main result
                            st.markdown(f"### {emoji} **{risk_category}**")
                            st.markdown(f"**Confidence:** {confidence:.1f}%")
                            
                            if confidence >= confidence_threshold:
                                st.success(f"✅ High confidence prediction")
                            else:
                                st.warning(f"⚠️ Low confidence - manual review recommended")
                            
                            st.info(description)
                            
                            # Show detailed probabilities if requested
                            if show_details:
                                st.markdown("**Detailed Probabilities:**")
                                prob_data = []
                                for i, prob in enumerate(predictions[0]):
                                    category = class_names.get(i, f"Class {i}")
                                    risk_cat, _, _ = get_risk_category(category)
                                    prob_data.append({
                                        'Category': risk_cat,
                                        'Probability': f"{prob*100:.1f}%"
                                    })
                                
                                prob_df = pd.DataFrame(prob_data)
                                st.dataframe(prob_df, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"❌ Error classifying {uploaded_file.name}: {e}")
                            results.append({
                                'Image': uploaded_file.name,
                                'Prediction': 'Error',
                                'Confidence': 'N/A',
                                'Risk_Level': '❌',
                                'Status': 'Processing Failed'
                            })
                    else:
                        st.error(f"❌ Failed to process {uploaded_file.name}")
                        results.append({
                            'Image': uploaded_file.name,
                            'Prediction': 'Error',
                            'Confidence': 'N/A',
                            'Risk_Level': '❌',
                            'Status': 'Preprocessing Failed'
                        })
                
                st.divider()
        
        # Summary section
        if results:
            st.header("📊 Batch Summary")
            
            # Create summary dataframe
            summary_df = pd.DataFrame(results)
            
            # Display summary statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_images = len(results)
                st.metric("Total Images", total_images)
            
            with col2:
                normal_count = len([r for r in results if r['Prediction'] == 'Normal'])
                st.metric("Normal", normal_count, delta=f"{normal_count/total_images*100:.0f}%")
            
            with col3:
                benign_count = len([r for r in results if r['Prediction'] == 'Benign'])
                st.metric("Benign", benign_count, delta=f"{benign_count/total_images*100:.0f}%")
            
            with col4:
                malignant_count = len([r for r in results if r['Prediction'] == 'Malignant'])
                st.metric("Malignant", malignant_count, delta=f"{malignant_count/total_images*100:.0f}%")
            
            # Display detailed results table
            st.subheader("📋 Detailed Results")
            st.dataframe(summary_df, use_container_width=True)
            
            # Create visualization
            if len(results) > 1:
                st.subheader("📈 Classification Distribution")
                
                # Count predictions
                prediction_counts = summary_df['Prediction'].value_counts()
                
                # Create pie chart
                fig, ax = plt.subplots(figsize=(8, 6))
                colors = {'Normal': '#90EE90', 'Benign': '#FFD700', 'Malignant': '#FF6B6B', 'Error': '#D3D3D3'}
                plot_colors = [colors.get(pred, '#D3D3D3') for pred in prediction_counts.index]
                
                wedges, texts, autotexts = ax.pie(prediction_counts.values, 
                                                labels=prediction_counts.index, 
                                                autopct='%1.1f%%',
                                                colors=plot_colors,
                                                startangle=90)
                
                ax.set_title('Distribution of Classifications', fontsize=14, fontweight='bold')
                
                # Beautify the chart
                for autotext in autotexts:
                    autotext.set_color('black')
                    autotext.set_fontweight('bold')
                
                st.pyplot(fig)
            
            # Export option
            st.subheader("💾 Export Results")
            
            # Convert to CSV
            csv = summary_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name=f"breast_cancer_classification_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
            
            # Risk assessment summary
            high_risk_count = len([r for r in results if r['Prediction'] == 'Malignant'])
            medium_risk_count = len([r for r in results if r['Prediction'] == 'Benign'])
            
            if high_risk_count > 0:
                st.error(f"🚨 **URGENT:** {high_risk_count} image(s) show high-risk findings requiring immediate medical attention!")
            elif medium_risk_count > 0:
                st.warning(f"⚠️ **FOLLOW-UP:** {medium_risk_count} image(s) show benign findings that may require monitoring.")
            else:
                st.success("✅ **GOOD NEWS:** All images appear normal!")

    # Instructions section
    else:
        st.info("👆 **Please upload one or more mammogram images to begin classification**")
        
        st.markdown("""
        ### 📋 How to Use:
        1. **Upload Images:** Click the upload button and select multiple mammogram images
        2. **View Results:** Each image will be classified as Normal, Benign, or Malignant
        3. **Check Confidence:** High confidence predictions are more reliable
        4. **Review Summary:** See overall statistics and download results
        
        ### 🎯 Classification Categories:
        - **🟢 Normal:** No abnormalities detected (Low risk)
        - **🟡 Benign:** Non-cancerous findings (Medium risk - follow-up recommended)
        - **🔴 Malignant:** Suspicious findings (High risk - immediate consultation needed)
        
        ### ⚠️ Important Disclaimer:
        This tool is for **educational purposes only**. Always consult with qualified medical professionals for proper diagnosis and treatment decisions.
        """)

elif page == "📊 Model Performance":
    st.header("📊 Model Performance")
    if performance_data.get('available'):
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{performance_data['accuracy']:.2%}")
        with col2:
            st.metric("Precision", f"{performance_data['precision']:.2%}")
        with col3:
            st.metric("Recall", f"{performance_data['recall']:.2%}")
        with col4:
            st.metric("F1 Score", f"{performance_data['f1_score']:.2%}")
        
        st.subheader("📋 Detailed Classification Report")
        # Convert classification report to DataFrame for better display
        report_df = pd.DataFrame(performance_data['classification_report']).transpose()
        st.dataframe(report_df, use_container_width=True)
        
        # Confusion Matrix
        if 'y_true' in performance_data and 'y_pred' in performance_data:
            st.subheader("🔍 Confusion Matrix")
            cm = confusion_matrix(performance_data['y_true'], performance_data['y_pred'])
            class_labels = ['ARCH', 'ASYM', 'CALC', 'CIRC', 'MISC', 'NORM', 'SPIC']
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_labels, yticklabels=class_labels, ax=ax)
            ax.set_title('Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig)
    else:
        st.warning("⚠️ Model performance data not available. Please run your training notebook to generate predictions.")
        st.code("# Run this in your notebook to generate performance data:\ny_pred = model.predict(X_test).argmax(axis=1)\nnp.save('../notebooks/y_test.npy', y_test)\nnp.save('../notebooks/y_pred.npy', y_pred)")

elif page == "ℹ️ About System":
    st.header("ℹ️ About This System")
    st.markdown("""
    ### 🔬 Technical Overview
    This advanced breast cancer classification system uses a **Convolutional Neural Network (CNN)** trained on the **MIAS (Mammographic Image Analysis Society)** dataset.
    
    ### 🎯 Key Features
    - **Multi-Image Batch Processing:** Upload and classify multiple mammogram images simultaneously
    - **Real-time Classification:** Instant results with confidence scores
    - **Risk Assessment:** Categorizes findings as Normal, Benign, or Malignant
    - **Performance Metrics:** View detailed model performance statistics
    - **Export Functionality:** Download results as CSV files
    
    ### 📊 Classification Categories
    - **🟢 Normal (NORM):** No abnormalities detected
    - **🟡 Benign Findings:**
      - CIRC: Circumscribed masses (well-defined)
      - MISC: Miscellaneous/ill-defined masses
      - ASYM: Asymmetry
    - **🔴 Malignant Findings:**
      - CALC: Calcifications
      - SPIC: Spiculated masses
      - ARCH: Architectural distortion
    
    ### 🧠 Model Architecture
    - **Input:** 128x128 grayscale mammogram images
    - **Architecture:** Sequential CNN with Conv2D, MaxPooling2D, and Dense layers
    - **Output:** 7-class classification with confidence scores
    
    ### ⚠️ Important Disclaimers
    - **Educational Purpose Only:** This tool is designed for educational and research purposes
    - **Not for Clinical Use:** Do not use for actual medical diagnosis
    - **Professional Consultation Required:** Always consult qualified medical professionals for proper diagnosis and treatment
    - **Accuracy Limitations:** Model performance may vary on different image types and qualities
    
    ### 🔧 Technical Requirements
    - **Image Formats:** PNG, JPG, JPEG
    - **Recommended Size:** Any size (automatically resized to 128x128)
    - **Color:** Grayscale or color (automatically converted)
    
    ### 📚 Dataset Information
    The model was trained on the MIAS dataset, which contains:
    - Digitized mammograms from the UK National Breast Screening Programme
    - Various abnormality types with expert annotations
    - High-quality medical imaging data for research purposes
    """)

# Footer
st.markdown("---")
st.markdown("*Developed for educational purposes - Always consult medical professionals for clinical decisions*")
