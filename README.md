# Comprehensive Machine Learning Pipeline for Encrypted Traffic Classification with Bayesian Optimization and Explainability

![Status](https://img.shields.io/badge/Status-Published-green.svg)
![Dataset](https://img.shields.io/badge/Dataset-BCCC--DarkNet--2025-green.svg)
![DOI](https://img.shields.io/badge/DOI-10.1109/ACCESS.2026.3716371-blue.svg)

## 📄 Abstract

Encrypted traffic classification is critical for modern cybersecurity, yet traditional approaches are ineffective and
existing learning-based methods often struggle with noisy data, limited interpretability, and inefficient optimization.
To address these challenges, this paper presents a comprehensive machine learning pipeline optimization framework
enhanced with sequential model-based Bayesian optimization for robust and explainable encrypted traffic classification.
The approach integrates explicit outlier detection, heterogeneous classifier benchmarking, and Bayesian optimization
using the Tree-structured Parzen Estimator (TPE). It is evaluated on the BCCC-DarkNet-2025 dataset, which includes VPN,
Tor, I2P, Freenet, and ZeroNet traffic, and is compared with state-of-the-art methods. Experimental results under
repeated stratified within-dataset evaluation on the BCCC-DarkNet-2025 dataset show that the optimized pipeline achieves
99.37% accuracy, 98.63% F1-score, 0.982 MCC, and 98.15% Macro-F1 across 10 independent trials, with very low variance (
std < 0.1%), indicating highly stable performance under this evaluation protocol. A comprehensive SHAP-based
explainability analysis highlights key discriminative features, improving explainability, while sub-millisecond
inference latency (std < 0.2 ms/sample) supports real-time deployment. Overall, the proposed framework demonstrates
strong, stable, and explainable performance under repeated stratified evaluation on the BCCC-DarkNet-2025 dataset.
Further validation using independent datasets and group-disjoint evaluation protocols remains an important direction for
future work.

**Published in:** [IEEE Access (Volume: 14)](https://ieeexplore.ieee.org/abstract/document/11622462)  
**Date of Publication:** 23 July 2026  
**DOI:** [10.1109/ACCESS.2026.3716371](https://doi.org/10.1109/ACCESS.2026.3716371)

## 🌟 Key Contributions

- **Systematic Pipeline Optimization:** Large-scale optimization using sequential model-based Bayesian optimization (
  TPE) across a 51,840-configuration search space.
- **Statistical Validation:** Comprehensive statistical evaluation protocol integrating stratified K-fold
  cross-validation, independent repeated trials, and Friedman hypothesis testing with Holm-Bonferroni correction.
- **Shortcut Leakage Mitigation:** Targeted ablation studies to evaluate the risk of metadata shortcut leakage, ensuring
  genuine behavioral pattern recognition.
- **Comprehensive Explainability:** Multi-level SHAP-based explainability analysis providing both global and local
  interpretations for operational security environments.

## 📊 Key Results

The optimized pipeline achieves state-of-the-art performance with exceptionally high stability across 10 independent
trials:

- **Accuracy:** 99.37%
- **F1-Score:** 98.63%
- **Macro-F1:** 98.15%
- **MCC:** 0.982
- **Inference Latency:** < 0.2 ms/sample

## 🗄️ Dataset

The framework is evaluated on the **BCCC-DarkNet-2025** dataset, a benchmark resource for encrypted traffic analysis
encompassing:

- VPN
- Tor
- I2P
- Freenet
- ZeroNet

**Dataset Link:
** [BCCC-DarkNet-2025](https://www.yorku.ca/research/bccc/ucs-technical/cybersecurity-datasets-cds/encrypted-traffic-dataset-bccc-darknet-2025/)

## 🛠️ Installation

### 1. Prerequisites

Ensure you have Python 3.8 or higher installed on your system.

### 2. Clone the Repository

```bash
# Clone the repository to the local machine.
git clone "https://github.com/HossamBalaha/ML-Pipeline-for-Encrypted-Traffic-Classification-with-Bayesian-Optimization-and-Explainability.git"
# Navigate into the cloned project directory.
cd "ML-Pipeline-for-Encrypted-Traffic-Classification-with-Bayesian-Optimization-and-Explainability"
```

### 3. Install Dependencies

Install the required standard Python packages using the provided `requirements.txt` file:

```bash
# Install the required standard Python packages.
pip install -r "requirements.txt"
```

### 4. Install the HMB Helpers Package

This project heavily relies on the custom HMB Helpers Package for machine learning utilities, Optuna tuning, and SHAP
explainability. Install it directly from the official GitHub repository:

```bash
# Install the custom HMB Helpers Package directly from GitHub.
pip install "git+https://github.com/HossamBalaha/HMB-Helpers-Package.git"
```

## 🚀 Usage

The main execution script is divided into multiple sequential phases. You can control the execution flow by modifying
the configuration variables at the top of the script.

### Configuration

Before running the script, ensure you update the following variables to match your local environment. The code adheres
to strict naming conventions for clarity and maintainability:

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
  "MultiTotalDSCleanedCsv": "MultiTotalDS"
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

- **Funding:** No funding was received for conducting this study.
- **Conflict of Interest:** The authors declare no competing interests.
- **Data Availability:** The BCCC-DarkNet-2025 dataset is publicly accessible via the link provided above.
- **Code Availability:** The complete source code is publicly available at
  the [GitHub Repository](https://github.com/HossamBalaha/ML-Pipeline-for-Encrypted-Traffic-Classification-with-Bayesian-Optimization-and-Explainability)
  to ensure full reproducibility and align with open-science expectations.

## 📚 Citation

If you use this code, framework, or dataset in your research, please cite our paper published in IEEE Access:

```bibtex
@article{alzighaibi2026comprehensive,
  title={Comprehensive Machine Learning Pipeline for Encrypted Traffic Classification With Bayesian Optimization and Explainability},
  author={Alzighaibi, Ahmad Reda and Marks, Adam and Almudaifer, Abdullateef I. and Balaha, Hossam Magdy and Badawy, Mahmoud and Elhosseini, Mostafa A.},
  journal={IEEE Access},
  volume={14},
  pages={114817-114836},
  year={2026},
  publisher={IEEE},
  doi={10.1109/ACCESS.2026.3716371}
}
```

## 📜 License

This work is licensed under a Creative Commons Attribution 4.0 License. For more information,
see [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/).
