# 🩺 Breast Cancer Detection with Deep Learning

An end-to-end machine learning project for mammogram classification using the MIAS dataset, featuring CNN model training and a comprehensive Streamlit web application.

## 🎯 Project Overview

This project implements a complete breast cancer detection pipeline using deep learning techniques to analyze mammogram images and classify them into different categories of abnormalities.

### 🔬 Key Features
- **Multi-class Classification**: Normal, Benign, and Malignant with sub-classifications
- **Deep Learning Model**: CNN using TensorFlow/Keras
- **Interactive Web App**: Streamlit application for real-time classification
- **Medical Context**: BI-RADS compliant classifications and recommendations
- **Comprehensive Analysis**: Complete performance metrics and visualizations

## 📁 Project Structure

```
Breast_cancer_detection/
├── notebooks/
│   ├── 1_exploration.ipynb    # 📊 Data exploration and analysis
│   ├── 2_processing.ipynb     # 🔧 Data preprocessing for CNN
│   └── 3_models.ipynb         # 🧠 CNN model training and evaluation
├── Breast Cancer - Dataset/   # 🗂️ MIAS mammogram dataset
├── multi_classification_app.py # 🌐 Streamlit web application
├── requirements.txt           # 📦 Python dependencies
└── SETUP.md                   # 🚀 Setup instructions
```

## 🏥 Medical Classifications

### Main Categories
- **🟢 Normal (BI-RADS 1)**: No abnormalities detected
- **🟡 Benign (BI-RADS 2-3)**: Non-cancerous findings
- **🔴 Malignant (BI-RADS 4-5)**: Suspicious findings

### Sub-Classifications
**Benign Findings:**
- Circumscribed Mass (Well-defined masses)
- Miscellaneous Mass (Ill-defined masses)
- Asymmetry (Breast tissue asymmetry)

**Malignant Findings:**
- Spiculated Mass (Star-shaped masses)
- Architectural Distortion (Disrupted breast architecture)
- Calcification (Suspicious calcium deposits)

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Clone repository and navigate to directory
cd Breast_cancer_detection

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Analysis Pipeline
Execute notebooks in order:
1. **Data Exploration**: `notebooks/1_exploration.ipynb`
2. **Data Processing**: `notebooks/2_processing.ipynb` 
3. **Model Training**: `notebooks/3_models.ipynb`

### 3. Launch Web Application
```bash
streamlit run multi_classification_app.py
```

## 📊 Model Performance

The CNN model provides:
- **Multi-class classification** for 7 different mammogram types
- **Performance metrics**: Accuracy, Precision, Recall, F1-Score
- **Visualization tools**: Confusion matrix, training curves
- **Confidence scoring** for prediction reliability

## 🌐 Streamlit Application Features

### 📸 Image Classification
- **Multi-image upload** for batch processing
- **Real-time classification** with confidence scores
- **Sub-class detection** for abnormal findings
- **BI-RADS classification** and medical recommendations
- **Detailed probability analysis** for each class

### 📈 Model Performance Dashboard
- **Interactive metrics** display
- **Per-class performance** breakdown
- **Confusion matrix** visualization
- **Performance insights** and improvement recommendations

### ℹ️ Educational Resources
- **Medical classification guide**
- **Model architecture** information
- **Dataset details** and methodology
- **Important disclaimers** for educational use

## 🔧 Technical Stack

- **Deep Learning**: TensorFlow/Keras
- **Image Processing**: OpenCV, Pillow
- **Data Analysis**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Web Framework**: Streamlit
- **ML Utilities**: Scikit-learn

## 📚 Dataset Information

**MIAS (Mammographic Image Analysis Society) Dataset:**
- **Images**: 322 digital mammograms
- **Format**: PNG, 128x128 preprocessed
- **Classes**: 7 different mammogram types
- **Annotations**: Expert radiologist classifications

## ⚠️ Important Disclaimers

- **Educational Purpose Only**: This system is designed for learning and research
- **Not for Clinical Use**: Not intended for medical diagnosis or treatment decisions
- **Medical Consultation Required**: Always consult qualified healthcare professionals
- **AI Limitations**: Results should be interpreted by medical experts

## 🔬 Research Applications

This project demonstrates:
- **Computer-aided diagnosis** concepts
- **Deep learning** in medical imaging
- **Multi-class classification** techniques
- **Model evaluation** methodologies
- **Web deployment** of ML models

## 📖 References

- [MIAS Dataset](https://www.mammoimage.org/databases/mias/)
- [BI-RADS Classification](https://www.acr.org/Clinical-Resources/Reporting-and-Data-Systems/Bi-Rads)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 🤝 Contributing

Feel free to contribute by:
- Improving model architecture
- Adding new visualization features
- Enhancing the web application
- Adding more comprehensive documentation

## 📄 License

This project is for educational purposes. Please respect the MIAS dataset terms of use.

---

**Note**: This is an educational project demonstrating machine learning techniques in medical imaging. Always consult healthcare professionals for medical decisions.