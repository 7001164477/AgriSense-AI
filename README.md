# SmartAgri AI — Plant Disease Detection Using Leaf Image Processing

An end-to-end **Data Analytics, Computer Vision, Machine Learning, and Full-Stack Web Application** that processes plant leaf images, extracts color, GLCM texture, and shape features, classifies healthy vs. diseased foliage using models trained on the PlantVillage dataset, persists predictions in SQLite, updates an interactive Plotly analytics dashboard, and generates downloadable PDF reports.

## Key Features
- **Plant Disease Detection Form (`/detection`):** User details, dynamically loaded model-supported plant categories, growth stage, field observations, drag-and-drop JPG/JPEG/PNG upload with preview, remove/replace, format/size validation, upload progress indicator, and animated analysis workflow.
- **OpenCV Image Processing (`src/image_processing.py`):** Resizing (`256x256`), Gaussian noise reduction, RGB-to-HSV conversion, leaf foreground masking (Otsu + green-excess + morphology), and green/yellow/brown color segmentation.
- **Unified Feature Extraction (`src/feature_extraction.py`):** Identical 43-feature extractor shared between offline training and Flask prediction (RGB/HSV stats, green/yellow/brown percentages, HSV histograms, GLCM contrast/homogeneity/energy/correlation/dissimilarity, and leaf shape geometry).
- **Machine Learning (`src/train_models.py`):** SHA-256 duplicate removal, stratified 80/20 split, 5-fold StratifiedKFold tuning across Random Forest, SVM, K-Nearest Neighbors, and Decision Tree, saving the best model and preprocessing pipeline.
- **Analytics Dashboard (`/dashboard`):** 6 live KPI cards + 10 interactive Plotly visualizations with date and plant filters.
- **Detection History & PDF Reports (`/history`, `/results/<id>`):** Searchable/filterable SQLite history and ReportLab PDF clinical/academic reports.

## Project Structure
```text
smart-agriculture/
├── app.py                     # Flask entry point, page routes, and REST API
├── config.py                  # Paths, image constraints, and thresholds
├── requirements.txt           # Python dependencies
├── src/
│   ├── image_processing.py    # OpenCV/Pillow preprocessing & HSV segmentation
│   ├── feature_extraction.py  # Color, GLCM texture, and shape feature extractor
│   ├── train_models.py        # Cleaning, EDA CSVs, CV tuning, model export
│   ├── disease_knowledge.py   # Label parser & verified educational recommendations
│   ├── database.py            # SQLite schema and query helpers
│   ├── analytics_service.py   # KPIs & 10 Plotly chart payloads
│   └── pdf_report.py          # ReportLab PDF generator
├── models/
│   ├── plant_disease_model.pkl
│   └── preprocessing_pipeline.pkl
├── dataset/
│   └── processed/             # Dataset summary, features, evaluation & history CSVs
├── notebooks/                 # 7 academic Jupyter notebooks (01..07)
├── templates/                 # Bootstrap 5 + SmartAgri AI HTML templates
├── static/                    # CSS, JS, uploads, and processed image artifacts
├── database/                  # SQLite database (app.db)
├── reports/                   # Generated PDF reports
└── tests/                     # Pytest Stage 1 & full E2E verification suite
```

## Setup & Run Instructions
```bash
cd /Users/ankanbag/.gemini/antigravity/scratch/smart-agriculture
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Train & evaluate ML models on PlantVillage
python -m src.train_models --max-per-class 180 --workers 4

# Start Flask web server
python app.py
# Open http://127.0.0.1:5000

# Run full test suite
pytest -v
```
