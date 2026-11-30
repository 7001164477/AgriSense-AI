"""Generate the 7 academic Data Analytics & ML Jupyter notebooks for SmartAgri AI."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def _make_nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def generate_all_notebooks(notebooks_dir: Path) -> None:
    notebooks_dir.mkdir(parents=True, exist_ok=True)

    specs: dict[str, list[tuple[str, str]]] = {
        "01_dataset_collection.ipynb": [
            ("md", "# 01. Dataset Collection & Directory Verification\n**Project:** SmartAgri AI – Plant Disease Detection Using Leaf Image Processing\n\nVerifies dependencies, directory structure, and discovers PlantVillage RGB class folders."),
            ("code", "import sys\nfrom pathlib import Path\nPROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\nsys.path.insert(0, str(PROJECT_ROOT))\nfrom config import Config\nfrom src.train_models import find_class_root\nConfig.ensure_directories()\nclass_root = find_class_root(Config.DATASET_DIR)\nprint('Dataset root:', class_root)\nclasses = sorted([d.name for d in class_root.iterdir() if d.is_dir()])\nprint(f'Discovered {len(classes)} PlantVillage classes')\nprint(classes[:10])"),
        ],
        "02_data_cleaning.ipynb": [
            ("md", "# 02. Data Cleaning & Duplicate Removal\nPerforms image validation (Pillow `verify()`) and SHA-256 hash deduplication to prevent data leakage across train and test splits."),
            ("code", "import sys\nfrom pathlib import Path\nimport pandas as pd\nPROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\nsys.path.insert(0, str(PROJECT_ROOT))\nfrom config import Config\nsummary_path = Config.ANALYTICS_DIR / 'dataset_summary.csv'\ndf = pd.read_csv(summary_path)\nprint('Total raw images:', df['raw_count'].sum())\nprint('Total deduplicated clean images:', df['clean_count'].sum())\nprint('Duplicates removed:', df['raw_count'].sum() - df['clean_count'].sum())\ndf.head(12)"),
        ],
        "03_exploratory_analysis.ipynb": [
            ("md", "# 03. Exploratory Data Analysis (EDA)\nAnalyzes crop distribution, healthy vs diseased class balance, and category proportions."),
            ("code", "import sys\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nPROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\nsys.path.insert(0, str(PROJECT_ROOT))\nfrom config import Config\ndist_df = pd.read_csv(Config.ANALYTICS_DIR / 'disease_distribution.csv')\nplt.figure(figsize=(10, 5))\nplant_counts = dist_df.groupby(['plant_name', 'is_healthy'])['image_count'].sum().unstack(fill_value=0)\nplant_counts.plot(kind='bar', stacked=True, color=['#dc2626', '#197a47'], figsize=(12, 5))\nplt.title('PlantVillage Image Distribution by Crop & Health Status')\nplt.ylabel('Image Count')\nplt.tight_layout()\nplt.show()"),
        ],
        "04_image_processing.ipynb": [
            ("md", "# 04. OpenCV Image Processing & HSV Color Segmentation\nDemonstrates image resizing, Gaussian noise reduction, HSV conversion, leaf foreground masking, and green/yellow/brown segmentation."),
            ("code", "import sys\nfrom pathlib import Path\nimport matplotlib.pyplot as plt\nPROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\nsys.path.insert(0, str(PROJECT_ROOT))\nfrom config import Config\nfrom src.image_processing import process_leaf_image\nfrom src.train_models import find_class_root\nroot = find_class_root(Config.DATASET_DIR)\nsample_img = next((root / 'Tomato___Early_blight').glob('*.JPG'))\nres = process_leaf_image(sample_img)\nfig, axes = plt.subplots(1, 3, figsize=(13, 4))\naxes[0].imshow(res.rgb_resized); axes[0].set_title('Original Resized')\naxes[1].imshow(res.leaf_mask, cmap='gray'); axes[1].set_title('Leaf Foreground Mask')\naxes[2].imshow(res.segmented_overlay); axes[2].set_title('HSV Color Segmentation')\nfor ax in axes: ax.axis('off')\nplt.tight_layout()\nplt.show()"),
        ],
        "05_feature_extraction.ipynb": [
            ("md", "# 05. Feature Extraction & Feature Analysis\nExplores the 43 extracted Color, HSV Histogram, GLCM Texture, and Shape features saved in `extracted_features.csv`."),
            ("code", "import sys\nfrom pathlib import Path\nimport pandas as pd\nimport seaborn as sns\nimport matplotlib.pyplot as plt\nPROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\nsys.path.insert(0, str(PROJECT_ROOT))\nfrom config import Config\nfeat_df = pd.read_csv(Config.ANALYTICS_DIR / 'extracted_features.csv')\nprint('Feature matrix shape:', feat_df.shape)\nplt.figure(figsize=(9, 4))\nsns.boxplot(data=feat_df, x='is_healthy', y='green_pct', palette=['#ef4444', '#197a47'])\nplt.xticks([0, 1], ['Diseased', 'Healthy'])\nplt.title('Green Foliage Percentage: Diseased vs Healthy Leaves')\nplt.show()\ncorr_df = pd.read_csv(Config.ANALYTICS_DIR / 'feature_correlation.csv', index_col=0)\nplt.figure(figsize=(10, 8))\nsns.heatmap(corr_df.iloc[:15, :15], cmap='RdBu_r', center=0)\nplt.title('Feature Correlation Heatmap')\nplt.tight_layout()\nplt.show()"),
        ],
        "06_model_training.ipynb": [
            ("md", "# 06. Machine Learning Training & Cross-Validation\nTrains and tunes Random Forest, Support Vector Machine (SVM), K-Nearest Neighbors (KNN), and Decision Tree with 5-fold StratifiedKFold."),
            ("code", "import sys\nfrom pathlib import Path\nimport pandas as pd\nPROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\nsys.path.insert(0, str(PROJECT_ROOT))\nfrom config import Config\n# Run training via: from src.train_models import prepare_and_train; prepare_and_train()\neval_df = pd.read_csv(Config.ANALYTICS_DIR / 'model_evaluation.csv')\neval_df"),
        ],
        "07_model_evaluation.ipynb": [
            ("md", "# 07. Model Evaluation & Result Interpretation\nCompares Accuracy, Precision, Recall, Weighted F1-score, and inspects the test-set Confusion Matrix."),
            ("code", "import sys\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nPROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\nsys.path.insert(0, str(PROJECT_ROOT))\nfrom config import Config\neval_df = pd.read_csv(Config.ANALYTICS_DIR / 'model_evaluation.csv')\nax = eval_df.set_index('model_name')[['accuracy', 'precision', 'recall', 'f1_score']].plot(kind='bar', figsize=(10, 5), ylim=(0, 1.05))\nplt.title('Classifier Performance Comparison on PlantVillage Test Split')\nplt.ylabel('Score')\nplt.xticks(rotation=15)\nplt.tight_layout()\nplt.show()\ncm_df = pd.read_csv(Config.ANALYTICS_DIR / 'confusion_matrix.csv', index_col=0)\nprint('Confusion Matrix Shape:', cm_df.shape)"),
        ],
    }

    for filename, cells in specs.items():
        nb = _make_nb(cells)
        nbf.write(nb, notebooks_dir / filename)


if __name__ == "__main__":
    from config import Config

    generate_all_notebooks(Config.NOTEBOOKS_DIR)
    print("Generated 7 Jupyter notebooks in", Config.NOTEBOOKS_DIR)
