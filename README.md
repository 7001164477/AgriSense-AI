🌱 SmartAgri AI — Intelligent Plant Disease Detection System

An AI-powered agricultural intelligence platform for plant disease detection, image analysis, machine learning, and data-driven farming insights.

SmartAgri AI is an end-to-end agricultural technology solution that combines Computer Vision, Machine Learning, Image Processing, Data Analytics, and Full-Stack Web Development to identify plant diseases through leaf image analysis.

The system processes uploaded plant leaf images, extracts color, texture, and shape characteristics, and classifies foliage as healthy or diseased using machine learning models trained on the PlantVillage dataset.

Beyond disease detection, SmartAgri AI provides an integrated analytics dashboard, persistent prediction history, and downloadable PDF reports to support agricultural analysis and informed decision-making.

🚀 Key Features
1. AI-Based Plant Disease Detection
Interactive plant disease detection interface.
Dynamic loading of model-supported plant categories.
Collection of user information, plant growth stage, and field observations.
Drag-and-drop image uploading with JPG, JPEG, and PNG support.
Image preview, replacement, and removal functionality.
Image format and file-size validation.
Animated image analysis workflow.
Machine learning-based healthy and diseased leaf classification.
2. Advanced Computer Vision & Image Processing

Implemented in src/image_processing.py.

Image resizing to 256 × 256 pixels.
Gaussian noise reduction.
RGB-to-HSV color space conversion.
Leaf foreground extraction using:
Otsu thresholding.
Green-excess segmentation.
Morphological operations.
Green, yellow, and brown color segmentation.
Image preprocessing for consistent feature extraction.
3. Unified Feature Extraction

Implemented in src/feature_extraction.py.

A consistent 43-feature extraction pipeline is shared between model training and real-time prediction.

Extracted feature categories:

Feature Category	Extracted Characteristics
RGB Statistics	Red, green, and blue channel statistics
HSV Statistics	Hue, saturation, and value characteristics
Color Segmentation	Green, yellow, and brown pixel percentages
HSV Histograms	Color distribution patterns
GLCM Texture	Contrast, homogeneity, energy, correlation, and dissimilarity
Shape Geometry	Leaf shape and geometric characteristics
4. Machine Learning Model Development

Implemented in src/train_models.py.

PlantVillage dataset preprocessing.
SHA-256-based duplicate image removal.
Stratified 80:20 training and testing split.
5-fold Stratified Cross-Validation.
Hyperparameter tuning and model evaluation.
Comparison of four machine learning algorithms:
Random Forest
Support Vector Machine (SVM)
K-Nearest Neighbors (KNN)
Decision Tree
Automatic selection and saving of the best-performing model.
Export of the preprocessing pipeline for consistent inference.
5. Interactive Analytics Dashboard

Available through /dashboard.

The dashboard provides an interactive overview of plant disease detection activity.

6 live KPI cards.
10 interactive Plotly visualizations.
Date-based filtering.
Plant-category filtering.
Prediction statistics and analytical insights.
Data-driven visualization of detection history.
6. Detection History & Database Management

Available through /history.

SQLite-based prediction storage.
Persistent detection records.
Searchable detection history.
Filtering and retrieval of previous predictions.
Individual prediction result pages.
7. Automated PDF Report Generation

Available through /results/<id>.

Downloadable PDF reports.
ReportLab-based report generation.
Individual prediction details.
Image analysis and classification results.
Educational disease recommendations.
Structured reports suitable for academic documentation.
🛠️ Technology Stack
Category	Technologies
Programming Language	Python
Backend Framework	Flask
Computer Vision	OpenCV, Pillow
Machine Learning	Scikit-learn
Image Processing	NumPy, OpenCV
Texture Analysis	GLCM
Data Analytics	Pandas
Data Visualization	Plotly
Database	SQLite
PDF Generation	ReportLab
Frontend	HTML5, CSS3, JavaScript
UI Framework	Bootstrap 5
Testing	Pytest
Dataset	PlantVillage

🏗️ Project Architecture
text
```
SmartAgri-AI/
│
├── app.py
├── config.py
├── requirements.txt
│
├── src/
│   ├── image_processing.py
│   ├── feature_extraction.py
│   ├── train_models.py
│   ├── disease_knowledge.py
│   ├── database.py
│   ├── analytics_service.py
│   └── pdf_report.py
│
├── models/
│   ├── plant_disease_model.pkl
│   └── preprocessing_pipeline.pkl
│
├── dataset/
│   └── processed/
│
├── notebooks/
│   ├── 01..07 academic notebooks
│
├── templates/
│   ├── index.html
│   ├── detection.html
│   ├── dashboard.html
│   ├── history.html
│   ├── results.html
│   └── other application templates
│
├── static/
│   ├── css/
│   ├── js/
│   ├── uploads/
│   └── processed/
│
├── database/
│   └── app.db
│
├── reports/
│
├── tests/
│
├── .gitignore
└── README.md

```
⚙️ Installation & Setup
Prerequisites

Ensure that the following software is installed:

Python 3.9 or later (compatible with the project's dependencies).
pip package manager.
Git.
Visual Studio Code or another Python-compatible IDE.
Step 1: Clone the Repository
bash
git clone https://github.com/7001164477/AgriSense-AI.git

cd AgriSense-AI

Step 2: Create a Virtual Environment
bash
python3 -m venv venv


Activate the environment:

macOS / Linux

bash
source venv/bin/activate


Windows

bash
venv\Scripts\activate

Step 3: Install Dependencies
bash
python -m pip install --upgrade pip

pip install -r requirements.txt

Step 4: Train the Machine Learning Models

Train and evaluate the models using the PlantVillage dataset:

bash
python -m src.train_models --max-per-class 180 --workers 4


This process performs dataset preprocessing, duplicate removal, feature extraction, cross-validation, model evaluation, and model export.

Ensure that the required dataset is available in the expected location before starting training.

Step 5: Launch the Application
bash
python app.py


Open your browser and navigate to:

http://127.0.0.1:5000

🧪 Testing

Run the automated test suite using:

bash
pytest -v


The project includes Stage 1 and end-to-end verification tests to evaluate application functionality.

🔄 Application Workflow
text
        Plant Leaf Image
               |
               ▼
       Image Upload Interface
               |
               ▼
       Image Preprocessing
               |
               ▼
       Leaf Segmentation
               |
               ▼
       Feature Extraction
        (43 Features)
               |
               ▼
       Machine Learning Model
               |
               ▼
       Disease Classification
               |
          ┌────┴────┐
          ▼         ▼
       Healthy   Diseased
          |         |
          └────┬────┘
               |
               ▼
       SQLite Database
               |
       ┌───────┼────────┐
       ▼       ▼        ▼
   Analytics History  PDF Report
   Dashboard Records Generation

📊 Machine Learning Methodology

SmartAgri AI follows a structured machine learning workflow:

Data Preparation: Load and preprocess plant leaf images from the PlantVillage dataset.
Data Cleaning: Identify and remove duplicate images using SHA-256 hashing.
Feature Engineering: Extract 43 numerical features representing leaf color, texture, and geometry.
Data Splitting: Apply stratified training and testing partitions.
Model Training: Train Random Forest, SVM, KNN, and Decision Tree classifiers.
Cross-Validation: Apply 5-fold Stratified Cross-Validation for model evaluation and tuning.
Model Selection: Select the best-performing model based on the implemented evaluation process.
Model Persistence: Save the trained classifier and preprocessing pipeline for application-level predictions.
🎯 Project Objectives
Develop an intelligent system for plant disease identification through leaf image processing.
Apply machine learning techniques to agricultural image classification.
Explore color, texture, and geometric characteristics of plant leaves.
Build an integrated web application for image-based disease analysis.
Transform prediction records into meaningful analytical insights.
Generate downloadable reports for individual disease detection results.
Demonstrate the practical application of AI and computer vision in modern agriculture.
🔮 Future Enhancements

Potential future development directions include:

Deep learning-based disease classification using CNN architectures.
Real-time crop health monitoring.
Weather-based agricultural recommendations.
Soil nutrient analysis and crop suitability prediction.
Multilingual support for farmers.
Mobile-friendly agricultural assistance.
Integration with IoT-based agricultural monitoring systems.
👨‍💻 Project Information

Project Name: SmartAgri AI — Plant Disease Detection Using Leaf Image Processing

Domain: Artificial Intelligence | Machine Learning | Computer Vision | Smart Agriculture

Application Type: Full-Stack Web Application

Dataset: PlantVillage

Backend: Python & Flask

Database: SQLite

⭐ Acknowledgements
PlantVillage dataset for agricultural image classification research.
Open-source Python libraries and frameworks used throughout development.
The developer and research community working toward AI-powered agricultural innovation.

SmartAgri AI — Transforming Agriculture Through Artificial Intelligence. 🌱
