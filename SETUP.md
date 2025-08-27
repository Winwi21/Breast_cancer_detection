# Breast Cancer Detection - Setup Instructions

## 🚀 Quick Start

### 1. Setup Environment
```bash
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

### 2. Run Notebooks (In Order)
1. **Data Exploration**: Open `notebooks/1_exploration.ipynb`
2. **Data Processing**: Open `notebooks/2_processing.ipynb` 
3. **Model Training**: Open `notebooks/3_models.ipynb`

### 3. Run Streamlit App
```bash
# Make sure you're in the project directory and virtual environment is activated
streamlit run multi_classification_app.py
```

## 📁 Project Structure

```
Breast_cancer_detection/
├── notebooks/
│   ├── 1_exploration.ipynb    # Data exploration and analysis
│   ├── 2_processing.ipynb     # Data preprocessing for CNN
│   └── 3_models.ipynb         # CNN model training and evaluation
├── Breast Cancer - Dataset/   # MIAS mammogram dataset
├── multi_classification_app.py # Streamlit web application
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
└── README.md                  # This file
```

## 🔬 Features

### Notebooks
- **Step-by-step workflow** from data exploration to model deployment
- **CNN implementation** using TensorFlow/Keras
- **Comprehensive evaluation** with confusion matrix, classification report
- **Modern Keras format** (.keras instead of .h5)

### Streamlit App
- **Multi-image upload** for batch classification
- **Sub-class detection** for abnormal findings:
  - Normal: No abnormalities
  - Benign: Circumscribed Mass, Miscellaneous Mass, Asymmetry  
  - Malignant: Spiculated Mass, Architectural Distortion, Calcification
- **Performance metrics** display (Accuracy, Precision, Recall, F1-Score)
- **BI-RADS classification** and medical recommendations
- **Export functionality** for results

## 🏥 Medical Classifications

- **🟢 Normal (BI-RADS 1)**: No abnormalities detected
- **🟡 Benign (BI-RADS 2-3)**: Non-cancerous findings requiring follow-up
- **🔴 Malignant (BI-RADS 4-5)**: Suspicious findings requiring immediate consultation

## ⚠️ Important Notes

- This system is for **educational purposes only**
- **Not intended for clinical diagnosis**
- Always consult qualified medical professionals
- Model files are regenerated when running notebooks

## 🔧 Troubleshooting

### Common Issues
1. **Import errors**: Make sure virtual environment is activated
2. **Model not found**: Run the notebooks first to generate model files
3. **OpenCV issues**: Use `pip install opencv-python` if needed

### Dependencies
- Python 3.8+
- TensorFlow 2.15+
- Streamlit 1.46+
- OpenCV 4.8+
- Scikit-learn 1.3+
