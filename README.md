# Comprehensive Machine Learning Pipeline for Encrypted Traffic Classification with Bayesian Optimization and Explainability

[//]: # ([![IEEE Access]&#40;https://img.shields.io/badge/Published%20in-IEEE%20Access-blue.svg&#41;]&#40;https://ieeeaccess.ieee.org/&#41;)
[//]: # (Under Review)
[![Status](https://img.shields.io/badge/Status-Under%20Review-orange.svg)](https://www.ieeeaccess.ieee.org/)
[![Dataset](https://img.shields.io/badge/Dataset-BCCC--DarkNet--2025-green.svg)](https://www.yorku.ca/research/bccc/ucs-technical/cybersecurity-datasets-cds/encrypted-traffic-dataset-bccc-darknet-2025/)

## 📄 Abstract
Encrypted traffic classification is critical for modern cybersecurity, yet traditional approaches are ineffective and existing learning-based methods often struggle with noisy data, limited interpretability, and inefficient optimization. This repository contains the source code and experimental framework for the paper **"Comprehensive Machine Learning Pipeline for Encrypted Traffic Classification with Bayesian Optimization and Explainability"**, published in **IEEE Access (2026)**. 

The proposed framework integrates explicit outlier detection, heterogeneous classifier benchmarking, and Bayesian optimization using the Tree-structured Parzen Estimator (TPE). It is evaluated on the **BCCC-DarkNet-2025** dataset and enhanced with comprehensive SHAP-based explainability analysis to ensure model transparency and trustworthiness.

## 🌟 Key Contributions
- **Systematic Pipeline Optimization**: Large-scale optimization using sequential model-based Bayesian optimization (TPE) across a 51,840-configuration search space.
- **Statistical Validation**: Comprehensive statistical evaluation protocol integrating stratified K-fold cross-validation, independent repeated trials, and Friedman hypothesis testing with Holm-Bonferroni correction.
- **Shortcut Leakage Mitigation**: Targeted ablation studies to evaluate the risk of metadata shortcut leakage, ensuring genuine behavioral pattern recognition.
- **Comprehensive Explainability**: Multi-level SHAP-based explainability analysis providing both global and local interpretations for operational security environments.

## 📊 Key Results
The optimized pipeline achieves state-of-the-art performance with exceptionally high stability across 10 independent trials:
- **Accuracy**: 99.37%
- **F1-Score**: 98.63%
- **Macro-F1**: 98.15%
- **MCC**: 0.982
- **Inference Latency**: < 0.2 ms/sample

## 🗄️ Dataset
The framework is evaluated on the **BCCC-DarkNet-2025** dataset, a benchmark resource for encrypted traffic analysis encompassing:
- VPN
- Tor
- I2P
- Freenet
- ZeroNet

**Dataset Link**: [BCCC-DarkNet-2025](https://www.yorku.ca/research/bccc/ucs-technical/cybersecurity-datasets-cds/encrypted-traffic-dataset-bccc-darknet-2025/)

## 🛠️ Installation

### 1. Prerequisites
Ensure you have Python 3.8 or higher installed on your system.

### 2. Clone the Repository
```bash
# Clone the repository to the local machine.
git clone https://github.com/YourUsername/Encrypted-Traffic-Classification.git

# Navigate into the cloned project directory.
cd Encrypted-Traffic-Classification
```

### 3. Install Dependencies
Install the required standard Python packages using the provided `requirements.txt` file:
```bash
# Install the required standard Python packages.
pip install -r requirements.txt
```

### 4. Install the HMB Helpers Package
This project heavily relies on the custom **HMB Helpers Package** for machine learning utilities, Optuna tuning, and SHAP explainability. Install it directly from the official GitHub repository:
```bash
# Install the custom HMB Helpers Package directly from GitHub.
pip install git+https://github.com/HossamBalaha/HMB-Helpers-Package.git
```

## 🚀 Usage

The main execution script is divided into multiple sequential phases. You can control the execution flow by modifying the configuration variables at the top of the script.

### Configuration
Before running the script, ensure you update the following variables to match your local environment. The code adheres to strict naming conventions for clarity and maintainability:

```python
# Define the base directory containing the dataset files.
baseDirectory = r"C:\path\to\your\datasets"

# Define the target column name for classification.
targetColumn = "label"

# Set the execution phase to control the pipeline workflow.
currentPhase = "ALL"

# Define the number of top experiments to evaluate.
numberOfTopExperiments = 5

# Define the mapping for system names to descriptive display names.
systemMapping = {
    # Map the sanitized file name to the display name.
    "MultiTotalDSCleanedCsv": "MultiTotalDS",
}
```

### Execution Phases
Set the `currentPhase` variable to one of the following options to execute specific parts of the pipeline:
- `"TRAINING"`: Runs the Optuna hyperparameter tuning (250 trials using the TPE sampler).
- `"TESTING"`: Evaluates the top experiments on the held-out test set.
- `"TRIALS"`: Executes 10 independent trials to assess model stability and variance.
- `"STATISTICS"`: Performs rigorous statistical analysis, including hypothesis testing and metric extraction.
- `"REPORTING"`: Generates comprehensive merged CSV and LaTeX reports for all systems.
- `"EXPLAINABILITY"`: Computes and visualizes SHAP values (global, local, beeswarm, waterfall plots).
- `"ALL"`: Executes all the above phases sequentially from start to finish.

## 📂 Repository Structure
```text
.
├── main.py                 # Main execution script for the ML pipeline.
├── requirements.txt        # Python dependencies.
└── README.md               # Project documentation.
```

## 📝 Declarations
- **Funding**: No funding was received for conducting this study.
- **Conflict of Interest**: The authors declare no competing interests.
- **Data Availability**: The BCCC-DarkNet-2025 dataset is publicly accessible via the link provided above.
- **Code Availability**: Due to institutional proprietary restrictions, the full source code is not publicly available, but the exact configurations, random seeds, and parameters are comprehensively detailed in the manuscript.

## 📚 Citation
If you use this code, framework, or dataset in your research, please cite our paper published in IEEE Access:

```bibtex
@article{alzighaibi2026comprehensive,
  title={Comprehensive Machine Learning Pipeline for Encrypted Traffic Classification with Bayesian Optimization and Explainability},
  author={Alzighaibi, Ahmad Reda and Marks, Adam and Almudaifer, Abdullateef I. and Balaha, Hossam Magdy and Badawy, Mahmoud and Elhosseini, Mostafa A.},
  journal={IEEE Access},
  year={2026},
  publisher={IEEE},
  doi={10.1109/ACCESS.2026.XXXXXXX},
  note={DOI to be added upon final publication}
}
```

## 📜 License
This project is licensed under the terms specified by the authors. Please refer to the manuscript and institutional guidelines for detailed usage agreements.
