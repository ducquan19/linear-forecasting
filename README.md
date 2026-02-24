<div align="center">

# 📈 FPT Stock Forecasting

### Enterprise-Grade ML System for Vietnam Stock Market Prediction

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow)](https://mlflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)](https://streamlit.io/)

[Features](#-key-features) •
[Architecture](#-overall-architecture) •
[Installation](#-installation) •
[Quick Start](#-running-the-project) •
[Documentation](#-folder-structure)

</div>

---

## 🎯 Overview

**FPT Stock Forecasting** is a sophisticated, production-ready machine learning system designed for forecasting FPT Corporation stock prices on the Vietnam Stock Exchange. Built with industry best practices, this system combines classical time series analysis, gradient boosting, and regime-aware pricing adjustments to generate accurate 100-day forecasts with calibrated uncertainty estimates.

### Why This Project?

- **🏢 Production-Ready**: Complete MLOps pipeline with experiment tracking, versioning, and monitoring
- **🎓 Educational**: Clean, well-documented codebase demonstrating advanced ML engineering patterns
- **📊 Sophisticated Modeling**: Hybrid approach combining mathematical rigor with machine learning flexibility
- **🌐 Interactive**: Beautiful Streamlit web interface for real-time forecasting and visualization

---

## ✨ Key Features

### 🤖 Advanced Machine Learning Pipeline

- **Hybrid Forecasting Engine**: Combines linear trend backbone with XGBoost residual modeling
- **Regime-Aware Pricing Layer**: Dynamically adjusts predictions based on market conditions (BULL/BEAR/SIDEWAYS)
- **STL Decomposition**: Seasonal-Trend decomposition for robust feature engineering
- **Technical Indicators**: 50+ engineered features including moving averages, volatility, momentum, and oscillators
- **Uncertainty Quantification**: Probabilistic forecasts with 90% confidence intervals

### 📐 Robust Engineering

- **Time Series Cross-Validation**: Walk-forward validation with multiple cutoff points
- **Hyperparameter Optimization**: Random search across pricing parameters with 120+ trials
- **MLflow Integration**: Complete experiment tracking, model versioning, and artifact management
- **Configurable Architecture**: YAML-based configuration system for all parameters
- **Type-Safe Code**: Extensive use of dataclasses and type hints for maintainability

### 🎨 Interactive Web Interface

- **Real-time Forecasting**: Generate predictions on-demand through Streamlit app
- **Interactive Visualizations**: Plotly-powered charts with zoom, pan, and hover details
- **Model Comparison**: Compare multiple model versions side-by-side
- **Performance Metrics**: Real-time evaluation metrics and confidence bounds
- **Downloadable Results**: Export forecasts to CSV for further analysis

### 🔬 Professional Data Science

- **Reproducible Results**: Fixed random seeds and deterministic training
- **Comprehensive Logging**: Structured logging throughout the pipeline
- **Data Validation**: Automatic outlier detection and preprocessing reports
- **Modular Design**: Separation of concerns across data, features, models, and evaluation
- **Testing Framework**: Unit tests for critical pipeline components

---

## 🏗 Overall Architecture

The system follows a modular, layered architecture designed for scalability and maintainability:

```mermaid
graph TB
    subgraph "Data Layer"
        A[Raw CSV Data] --> B[Data Loader]
        B --> C[Preprocessing]
        C --> D[Clean Dataset]
    end

    subgraph "Feature Engineering"
        D --> E[STL Decomposition]
        D --> F[Technical Indicators]
        E --> G[Feature Builder]
        F --> G
        G --> H[Modeling DataFrame]
    end

    subgraph "Model Training"
        H --> I[Train/Val Split]
        I --> J[XGBoost Residual Model]
        J --> K[Model Artifacts]
    end

    subgraph "Optimization Layer"
        H --> L[Time Series CV]
        L --> M[Pricing Optimizer]
        M --> N[Optimal Parameters]
    end

    subgraph "Forecasting Engine"
        K --> O[Hybrid Forecaster]
        N --> P[Pricing Layer]
        D --> O
        O --> Q[Base Forecast]
        Q --> P
        P --> R[Regime Detector]
        R --> S[Adjusted Forecast]
    end

    subgraph "Uncertainty"
        S --> T[Uncertainty Estimator]
        T --> U[90% Confidence Bounds]
    end

    subgraph "Deployment"
        U --> V[MLflow Registry]
        V --> W[Streamlit Web App]
        W --> X[Interactive Dashboard]
    end

    style A fill:#e1f5ff
    style X fill:#ffe1f5
    style J fill:#fff3e1
    style P fill:#e1ffe5
```

### Component Overview

#### 1. **Data Pipeline** (`src/data/`)
- **Loader**: Reads CSV files with proper date parsing and validation
- **Preprocessing**: Outlier clipping, missing value handling, log-return calculations
- **Validation**: Automatic data quality checks and reporting

#### 2. **Feature Engineering** (`src/features/`)
- **STL Decomposition**: Separates trend, seasonal, and residual components
- **Technical Builder**: 50+ indicators including:
  - Moving averages (SMA, EMA, WMA)
  - Volatility measures (ATR, Bollinger Bands)
  - Momentum oscillators (RSI, MACD, Stochastic)
  - Volume analysis (OBV, VWAP)

#### 3. **Model Layer** (`src/models/`)
- **XGBoost Residual Model**: Predicts deviations from mathematical trend
- **Pricing Layer**: Applies regime-aware adjustments:
  - Return clipping based on historical quantiles
  - Exponential dampening with configurable half-life
  - Mean reversion around fair value (MA60)
  - Trend-based gating mechanisms
- **Regime Detector**: Classifies market state using price position and volatility

#### 4. **Forecasting Engine** (`src/forecasting/`)
- **Hybrid Approach**:
  ```
  Final Return = Mathematical Trend + XGBoost Residual
  Adjusted Forecast = Pricing Layer(Final Return)
  ```
- **Recursive Generation**: Extends dataframe step-by-step, recalculating features
- **Uncertainty Estimation**: Bootstrap-based confidence intervals

#### 5. **Evaluation** (`src/evaluation/`)
- **Time Series CV**: Walk-forward cross-validation with:
  - Multiple cutoff points (Q1, Q2, Q3, Q4)
  - Expanding window approach
  - 50-day and 100-day horizon metrics
- **Pricing Optimizer**: Random search for optimal pricing parameters

#### 6. **Deployment** (`app.py`)
- **Streamlit Interface**: Interactive web dashboard
- **Model Versioning**: Load and compare different model versions
- **Real-time Forecasting**: Generate predictions on-demand

---

## 📦 Installation

### Prerequisites

- **Python**: 3.9 or higher
- **uv** (recommended) or **pip**: Package manager
- **Git**: For cloning the repository

### Option 1: Using uv (Recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver:

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone https://github.com/ducquan19/fpt-stock-forecasting.git
cd fpt-stock-forecasting

# Create virtual environment and install dependencies
uv venv
uv pip install -e .

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### Option 2: Using pip

```bash
# Clone the repository
git clone https://github.com/ducquan19/fpt-stock-forecasting.git
cd fpt-stock-forecasting

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -e .
```

### Development Installation

For development with testing and linting tools:

```bash
uv pip install -e ".[dev]"
# or
pip install -e ".[dev]"
```

### Verify Installation

```bash
python -c "import xgboost, streamlit, mlflow; print('✓ All dependencies installed successfully!')"
```

---

## 🚀 Running the Project

### 1. Train the Model

Train the complete forecasting model with cross-validation:

```bash
# Using the training script
python scripts/train.py

# With custom configuration
python scripts/train.py --config configs/config.yaml

# With custom experiment name
python scripts/train.py --experiment-name "my_experiment"

# With specific CV trials
python scripts/train.py --cv-trials 150
```

**Expected Output:**
```
======================================================================
FPT FORECASTING - TRAINING PIPELINE
======================================================================
Experiment: fpt_training_20260225_143022
Output dir: models

[1/5] Loading and preprocessing data...
✓ Loaded 1,234 rows from data/raw/FPT_train.csv
✓ Preprocessed: 1,234 rows
  - Clipped extreme returns: 12 values
  - Date range: 2019-01-02 to 2024-10-06

[2/5] Building features...
✓ STL decomposition complete (period=20)
✓ Technical indicators: 58 features generated

[3/5] Training XGBoost residual model...
✓ Train set: 988 samples
✓ Val set: 123 samples
✓ Test set: 123 samples
✓ Training complete - Val R²: 0.734

[4/5] Cross-validation for pricing parameters...
✓ CV Cutoffs: 2020-Q1, 2020-Q2, ..., 2024-Q4 (20 folds)
✓ Random search: 120 trials
✓ Best CV Score: 0.0023 (MSE)
✓ Optimal parameters saved

[5/5] Saving model artifacts...
✓ Model version: 20260225_143022
✓ Artifacts saved to: models/20260225_143022/
✓ Symlink created: models/latest -> 20260225_143022

Training complete! 🎉
```

**Artifacts Created:**
- `models/{timestamp}/model.pkl` - Trained XGBoost model
- `models/{timestamp}/metadata.json` - Model configuration and metrics
- `models/{timestamp}/scaler.pkl` - Feature scaler
- `models/{timestamp}/pricing_params.json` - Optimized pricing parameters
- `models/latest/` - Symlink to most recent model

### 2. Generate Predictions

Generate forecasts using trained model:

```bash
# Using latest model
python scripts/predict.py

# Using specific model version
python scripts/predict.py --model-version 20260225_143022

# Custom forecast horizon
python scripts/predict.py --forecast-days 50

# Save to custom location
python scripts/predict.py --output forecasts/my_forecast.csv
```

**Expected Output:**
```
======================================================================
FPT FORECASTING - PREDICTION PIPELINE
======================================================================
Model version: latest

Loading model artifacts...
✓ Model loaded from: models/latest/
✓ Metadata: Trained on 2024-10-06, R²=0.734

Generating 100-day forecast...
✓ Base forecast (hybrid): 100 steps
✓ Pricing adjustments applied
✓ Regime detected: BULL
✓ Uncertainty bounds (90% CI) calculated

Forecast Summary:
┌─────────────┬────────────────┐
│ Date        │ Close (VND)    │
├─────────────┼────────────────┤
│ 2024-10-07  │ 87,250 ± 2,100 │
│ 2024-10-08  │ 87,500 ± 2,300 │
│ ...         │ ...            │
│ 2025-01-15  │ 92,100 ± 5,800 │
└─────────────┴────────────────┘

✓ Forecast saved to: forecasts/forecast_20260225_143022.csv

Prediction complete! 🎉
```

### 3. Launch Web Interface

Start the interactive Streamlit dashboard:

```bash
# Using uv (recommended)
uv run streamlit run app.py

# Using standard Python
streamlit run app.py

# Custom port
streamlit run app.py --server.port 8080
```

**Expected Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.1.100:8501
```

### 4. Web Interface Features

Once launched, the Streamlit app provides:

#### **📊 Main Dashboard**
![Dashboard Preview](docs/images/dashboard-preview.png)

**Controls:**
- **Model Version Selector**: Choose from available trained models
- **Forecast Days Slider**: Adjust prediction horizon (1-120 days)
- **Refresh Button**: Generate new forecasts on-demand

**Visualizations:**
- **Interactive Price Chart**:
  - Historical prices (gray line)
  - Base forecast path (blue dotted line)
  - Adjusted forecast with pricing (solid blue line)
  - Linear trend (red dotted line)
  - 90% confidence band (light blue shading)
  - Hover tooltips with exact values
  - Zoom, pan, and screenshot tools

#### **📈 Metrics Panel**

```
Model Performance
├─ Validation R²: 0.734
├─ CV Score (MSE): 0.0023
└─ Training Date: 2024-10-06

Current Forecast
├─ Horizon: 100 days
├─ End Date: 2025-01-15
├─ Final Price: 92,100 VND
├─ Expected Change: +5.6%
└─ Regime: BULL
```

#### **📥 Export Options**

- **Download CSV**: Full forecast data with confidence bounds
- **Download Chart**: Static PNG of visualization
- **Download Metadata**: Model configuration and parameters

---

## ⚙️ Environment Configuration

### Configuration File Structure

The system uses YAML-based configuration (`configs/config.yaml`):

```yaml
# Random seed for reproducibility
seed: 98

# Data configuration
data:
  train_path: "data/raw/FPT_train.csv"
  output_dir: "outputs"
  force_train_end_date: null  # or "2024-10-06"
  clip_logret: 0.20  # Clip extreme returns
  do_clip: true

# Feature engineering
features:
  stl_period: 20  # ~1 month trading days

# Model configuration
model:
  horizon: 1  # Forecast horizon for training

  # XGBoost parameters
  xgb:
    n_estimators: 450
    max_depth: 4
    learning_rate: 0.03
    subsample: 0.9
    colsample_bytree: 0.9
    reg_lambda: 2.0
    min_child_weight: 3
    objective: "reg:squarederror"

  # Train/val/test split ratios
  train_ratio: 0.8
  val_ratio: 0.1

# Forecasting configuration
forecasting:
  total_predict_days: 100
  uncertainty_z: 1.28155  # ~90% confidence interval

  # Ensemble weights
  ensemble_weights:
    base: 0.70      # Hybrid + pricing
    trend: 0.25     # Linear trend
    uncert: 0.05    # Uncertainty center

# Cross-validation configuration
cv:
  start_year: 2020
  end_year: 2024
  cutoff_months: [3, 6, 9, 12]  # Quarters
  horizon: 100
  n_random_trials: 120

# Pricing layer (ranges for optimization)
pricing:
  default:
    ret_clip_quantile: 0.99
    half_life_days: 60
    mean_revert_alpha: 0.06
    mean_revert_start: 40
    fair_up_mult: 1.4
    fair_down_mult: 0.75
    trend_lookback: 30
    trend_ret_thresh: 0.18

  search_ranges:
    ret_clip_quantile: [0.95, 0.995]
    half_life_days: [40, 120]
    mean_revert_alpha: [0.02, 0.10]
    mean_revert_start: [25, 65]
    fair_up_mult: [1.25, 1.60]
    fair_down_mult: [0.65, 0.90]
    trend_lookback: [25, 60]
    trend_ret_thresh: [0.08, 0.25]

# Regime detection
regime:
  ma_long_period: 120
  vol_short_period: 20
  price_pos_bull: 0.05      # > 5% above MA120
  price_pos_bear: -0.05     # < 5% below MA120
  vol_ratio_bull: 0.8       # Low volatility
  vol_ratio_bear: 1.2       # High volatility
```

### Using Custom Configuration

```python
from src.utils.config import load_config

# Load custom config
config = load_config("configs/my_config.yaml")

# Access nested values
n_estimators = config.get("model.xgb.n_estimators", 500)
```

---

## 📁 Folder Structure

```
fpt-stock-forecasting/
│
├── 📄 README.md                 # This file
├── 📄 pyproject.toml            # Project dependencies and metadata
├── 📄 .env.example              # Environment variables template
├── 📄 .gitignore                # Git ignore rules
├── 📄 LICENSE                   # MIT License
│
├── 📱 app.py                    # Streamlit web application
├── 📱 main.py                   # Complete pipeline orchestrator
│
├── 📂 configs/                  # Configuration files
│   └── config.yaml              # Main configuration
│
├── 📂 data/                     # Data directory
│   ├── raw/                     # Raw CSV files
│   │   └── FPT_train.csv        # Training data
│   └── processed/               # Processed datasets (generated)
│
├── 📂 models/                   # Trained model artifacts
│   ├── latest/                  # Symlink to most recent model
│   └── {timestamp}/             # Versioned model directories
│       ├── model.pkl            # XGBoost model
│       ├── scaler.pkl           # Feature scaler
│       ├── metadata.json        # Model configuration
│       └── pricing_params.json  # Optimized parameters
│
├── 📂 mlruns/                   # MLflow experiment tracking
│   └── {experiment_id}/         # Experiment runs
│       └── {run_id}/            # Individual run artifacts
│
├── 📂 notebooks/                # Jupyter notebooks
│   └── experiment.ipynb         # Exploratory analysis
│
├── 📂 scripts/                  # Command-line scripts
│   ├── __init__.py
│   ├── train.py                 # Model training script
│   ├── predict.py               # Prediction script
│   └── eval.py                  # Evaluation script
│
├── 📂 src/                      # Source code
│   │
│   ├── 📂 data/                 # Data processing
│   │   ├── __init__.py
│   │   ├── loader.py            # Data loading utilities
│   │   └── preprocessing.py     # Cleaning and validation
│   │
│   ├── 📂 features/             # Feature engineering
│   │   ├── __init__.py
│   │   ├── builder.py           # Feature builder main class
│   │   └── technical.py         # Technical indicators
│   │
│   ├── 📂 models/               # Model implementations
│   │   ├── __init__.py
│   │   ├── structures.py        # Data structures (dataclasses)
│   │   ├── residual.py          # XGBoost residual model
│   │   └── pricing.py           # Pricing layer & regime detector
│   │
│   ├── 📂 forecasting/          # Forecasting engine
│   │   ├── __init__.py
│   │   ├── engine.py            # Hybrid forecaster
│   │   └── uncertainty.py       # Uncertainty estimation
│   │
│   ├── 📂 evaluation/           # Model evaluation
│   │   ├── __init__.py
│   │   ├── cv.py                # Time series cross-validation
│   │   └── metrics.py           # Evaluation metrics & optimizer
│   │
│   └── 📂 utils/                # Utilities
│       ├── __init__.py
│       ├── config.py            # Configuration loader
│       ├── constants.py         # Global constants
│       └── helpers.py           # Helper functions & logger
│
├── 📂 tests/                    # Unit tests
│   ├── __init__.py
│   └── test_pipeline.py         # Pipeline integration tests
│
├── 📂 outputs/                  # Output directory (generated)
│   ├── forecasts/               # Forecast CSVs
│   ├── plots/                   # Visualization exports
│   └── reports/                 # Evaluation reports
│
└── 📂 logs/                     # Application logs (generated)
    └── application.log          # Main log file
```

### Key Directories

| Directory | Purpose |
|-----------|---------|
| `configs/` | YAML configuration files for all parameters |
| `data/raw/` | Raw CSV data files |
| `models/` | Trained model artifacts with versioning |
| `src/` | Core source code organized by functionality |
| `scripts/` | CLI tools for training, prediction, and evaluation |
| `notebooks/` | Jupyter notebooks for exploration |
| `tests/` | Unit and integration tests |

---

## 🤝 Contribution Guidelines

We welcome contributions! Here's how to get started:

### Development Workflow

1. **Fork the Repository**
   ```bash
   git clone https://github.com/ducquan19/fpt-stock-forecasting.git
   cd fpt-stock-forecasting
   ```

2. **Create a Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Set Up Development Environment**
   ```bash
   uv pip install -e ".[dev]"
   ```

4. **Make Changes**
   - Write clean, documented code
   - Follow existing code style
   - Add type hints
   - Update docstrings

5. **Run Tests**
   ```bash
   pytest tests/ -v
   ```

6. **Format Code**
   ```bash
   black src/ scripts/ tests/
   flake8 src/ scripts/ tests/
   ```

7. **Commit Changes**
   ```bash
   git add .
   git commit -m "feat: add new feature description"
   ```

8. **Push and Create PR**
   ```bash
   git push origin feature/your-feature-name
   ```

### Coding Standards

#### Style Guide

- **Formatting**: Use [Black](https://github.com/psf/black) with default settings
- **Linting**: Follow [Flake8](https://flake8.pycqa.org/) recommendations
- **Type Hints**: Use Python 3.9+ type annotations
- **Docstrings**: Follow Google-style docstrings

Example:

```python
def calculate_rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """Calculate Relative Strength Index.

    Args:
        prices: Array of closing prices
        period: RSI period (default: 14)

    Returns:
        Array of RSI values (0-100)

    Raises:
        ValueError: If period < 2 or prices array is too short

    Example:
        >>> prices = np.array([100, 102, 101, 103, 105])
        >>> rsi = calculate_rsi(prices, period=3)
    """
    # Implementation here
    pass
```

#### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add new pricing parameter
fix: correct STL decomposition edge case
docs: update installation instructions
test: add unit tests for regime detector
refactor: simplify feature builder logic
perf: optimize forecast generation speed
```

### Testing

- **Unit Tests**: Test individual functions and classes
- **Integration Tests**: Test complete pipeline workflows
- **Coverage**: Aim for >80% code coverage

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_pipeline.py -v
```

### Areas for Contribution

We especially welcome contributions in these areas:

- 🐛 **Bug Fixes**: Report and fix issues
- 📚 **Documentation**: Improve guides and docstrings
- ✨ **New Features**:
  - Additional technical indicators
  - Alternative ML models (LSTM, Prophet)
  - Real-time data integration
  - Portfolio optimization
- 🧪 **Testing**: Expand test coverage
- 🎨 **UI/UX**: Enhance Streamlit interface
- ⚡ **Performance**: Optimize computation speed
- 🌐 **Internationalization**: Add language support

### Code Review Process

1. All PRs require review from maintainers
2. Automated CI checks must pass (formatting, linting, tests)
3. Update documentation for new features
4. Add tests for bug fixes
5. Keep PRs focused and reasonably sized

### Questions?

- 💬 **Discussions**: Use GitHub Discussions for questions
- 🐛 **Issues**: Report bugs through GitHub Issues
- 📧 **Email**: Contact maintainers at your.email@example.com

---

## 📄 License

This project is licensed under the **MIT License**

---

## 🗺 Roadmap

### Version 2.0 (Q2 2026)

- [ ] **Real-time Data Integration**
  - WebSocket connection to Vietnam Stock Exchange
  - Automatic model retraining on new data
  - Live forecast updates

- [ ] **Advanced Models**
  - LSTM/GRU neural networks
  - Prophet integration
  - Ensemble with multiple model types
  - Attention mechanisms for feature importance

- [ ] **Portfolio Management**
  - Multi-stock forecasting
  - Risk-adjusted position sizing
  - Portfolio optimization
  - Backtesting framework

### Version 2.1 (Q3 2026)

- [ ] **Enhanced Analytics**
  - Feature importance dashboard
  - Model explainability (SHAP values)
  - Error analysis tools
  - Regime detection visualization

- [ ] **Production Deployment**
  - Docker containerization
  - Kubernetes orchestration
  - CI/CD pipeline
  - Automated monitoring and alerting

- [ ] **API Development**
  - RESTful API for predictions
  - WebSocket API for streaming
  - API documentation (Swagger)
  - Rate limiting and authentication

### Version 3.0 (Q4 2026)

- [ ] **Cloud Native**
  - AWS/GCP deployment templates
  - Serverless inference
  - Distributed training
  - Auto-scaling

- [ ] **Advanced Features**
  - Sentiment analysis from news
  - Alternative data sources (social media, economic indicators)
  - Transfer learning from other markets
  - Multi-timeframe forecasting

- [ ] **Enterprise Features**
  - User management and authentication
  - Team collaboration tools
  - Audit logging
  - Compliance reporting

### Long-term Vision

- Multi-asset forecasting platform
- Real-time trading signal generation
- Mobile applications (iOS/Android)
- Integration with brokerages
- Community model marketplace

---

## 🙏 Acknowledgments

This project builds upon the excellent work of the open-source community:

- **XGBoost Team**: For the powerful gradient boosting framework
- **Streamlit**: For making data apps incredibly simple
- **MLflow**: For comprehensive MLOps capabilities
- **scikit-learn**: For establishing ML best practices
- **Vietnam Stock Exchange**: For providing market data

Special thanks to all contributors who help improve this project!

---

## 📞 Contact & Support

### Get Help

- 📖 **Documentation**: See this README and inline code documentation
- 💬 **Discussions**: [GitHub Discussions](https://github.com/ducquan19/fpt-stock-forecasting/discussions)
- 🐛 **Bug Reports**: [GitHub Issues](https://github.com/ducquan19/fpt-stock-forecasting/issues)
- ⭐ **Feature Requests**: [GitHub Issues](https://github.com/ducquan19/fpt-stock-forecasting/issues/new)

### Stay Updated

- 🌟 Star this repository to follow updates
- 👁 Watch releases for new versions
- 🔔 Subscribe to discussions for announcements

---

<div align="center">

### ⭐ If you find this project useful, please consider giving it a star!

**Built with ❤️ by Chcopie**

[⬆ Back to Top](#-fpt-stock-forecasting)

</div>
