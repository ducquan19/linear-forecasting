# -*- coding: utf-8 -*-
"""
Streamlit App - FPT Stock Forecasting
======================================

Interactive web application for FPT stock price forecasting.

Usage:
    streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scripts.predict import PredictionPipeline
from src.utils.constants import TOTAL_PREDICT_DAYS

# Page config
st.set_page_config(
    page_title="FPT Stock Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_available_models():
    """Get list of available model versions."""
    model_dir = Path("models")
    if not model_dir.exists():
        return []

    versions = [
        d.name
        for d in model_dir.iterdir()
        if d.is_dir() and (d / "metadata.json").exists()
    ]
    return sorted(versions, reverse=True)


@st.cache_resource
def load_model_metadata(model_version):
    """Load model metadata."""
    metadata_path = Path("models") / model_version / "metadata.json"
    if not metadata_path.exists():
        return None

    with open(metadata_path, "r") as f:
        return json.load(f)


@st.cache_data
def generate_forecast(model_version, forecast_days):
    """Generate forecast using selected model."""
    try:
        pipeline = PredictionPipeline(model_version=model_version)
        forecast_dict = pipeline.generate_forecast(
            pipeline.load_training_data(), forecast_days
        )
        return forecast_dict, None
    except Exception as e:
        return None, str(e)


def create_forecast_plot(forecast_dict, df_train):
    """Create interactive forecast plot with Plotly."""
    fig = go.Figure()

    # Historical data
    fig.add_trace(
        go.Scatter(
            x=df_train["time"],
            y=df_train["close"],
            mode="lines",
            name="Historical",
            line=dict(color="gray", width=1),
            opacity=0.5,
        )
    )

    # Forecast
    dates = forecast_dict["dates"]

    # Uncertainty band
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_dict["uncert_upper"],
            mode="lines",
            name="Upper CI (90%)",
            line=dict(width=0),
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_dict["uncert_lower"],
            fill="tonexty",
            mode="lines",
            name="90% Confidence",
            line=dict(width=0),
            fillcolor="rgba(31, 119, 180, 0.2)",
        )
    )

    # Base path
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_dict["base_path"],
            mode="lines",
            name="BASE (Hybrid)",
            line=dict(color="blue", width=1, dash="dot"),
        )
    )

    # Trend
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_dict["trend_price"],
            mode="lines",
            name="TREND (Linear)",
            line=dict(color="orange", width=1, dash="dash"),
        )
    )

    # Central forecast
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_dict["central_det"],
            mode="lines",
            name="FORECAST (Ensemble)",
            line=dict(color="red", width=3),
        )
    )

    # Bull/Bear
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_dict["bull"],
            mode="lines",
            name="Bullish Scenario",
            line=dict(color="green", width=1, dash="dashdot"),
            visible="legendonly",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=forecast_dict["bear"],
            mode="lines",
            name="Bearish Scenario",
            line=dict(color="darkred", width=1, dash="dashdot"),
            visible="legendonly",
        )
    )

    # Layout
    fig.update_layout(
        title="FPT Stock Price Forecast",
        xaxis_title="Date",
        yaxis_title="Price (VND)",
        hovermode="x unified",
        template="plotly_white",
        height=600,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )

    return fig


def main():
    """Main Streamlit app."""
    # Header
    st.markdown(
        '<div class="main-header">📈 FPT Stock Forecasting</div>',
        unsafe_allow_html=True,
    )

    # Sidebar
    st.sidebar.title("⚙️ Configuration")

    # Model selection
    available_models = get_available_models()

    if not available_models:
        st.error("❌ No trained models found! Please run `python train.py` first.")
        return

    model_version = st.sidebar.selectbox(
        "Select Model Version", available_models, index=0
    )

    # Load metadata
    metadata = load_model_metadata(model_version)

    if metadata:
        st.sidebar.markdown("### 📊 Model Info")
        st.sidebar.text(f"Version: {metadata['version']}")
        st.sidebar.text(f"Train End: {metadata['train_end_date'][:10]}")
        st.sidebar.text(f"Features: {len(metadata['feature_cols'])}")
        st.sidebar.text(f"Residual σ: {metadata['resid_std']:.6f}")

    # Forecast parameters
    st.sidebar.markdown("### 🔮 Forecast Settings")
    forecast_days = st.sidebar.slider(
        "Forecast Days", min_value=10, max_value=200, value=TOTAL_PREDICT_DAYS, step=10
    )

    # Generate button
    if st.sidebar.button("🚀 Generate Forecast", type="primary"):
        with st.spinner("Generating forecast..."):
            forecast_dict, error = generate_forecast(model_version, forecast_days)

            if error:
                st.error(f"❌ Error: {error}")
                return

            if forecast_dict is None:
                st.error("❌ Failed to generate forecast")
                return

            # Store in session state
            st.session_state["forecast"] = forecast_dict
            st.session_state["model_version"] = model_version

    # Display forecast if available
    if "forecast" in st.session_state:
        forecast_dict = st.session_state["forecast"]

        # Metrics
        st.markdown("### 📊 Forecast Summary")
        col1, col2, col3, col4 = st.columns(4)

        central = forecast_dict["central_det"]

        with col1:
            st.metric(
                "Starting Price",
                f"{central[0]:,.0f} VND",
            )

        with col2:
            st.metric(
                "Ending Price",
                f"{central[-1]:,.0f} VND",
                delta=f"{central[-1] - central[0]:,.0f}",
            )

        with col3:
            pct_change = ((central[-1] - central[0]) / central[0]) * 100
            st.metric("Total Change", f"{pct_change:+.2f}%")

        with col4:
            st.metric(
                "Average Price",
                f"{central.mean():,.0f} VND",
            )

        # Plot
        st.markdown("### 📈 Forecast Visualization")

        # Load training data for plot
        from scripts.predict import PredictionPipeline

        try:
            pipeline = PredictionPipeline(model_version=model_version)
            df_train = pipeline.load_training_data()

            fig = create_forecast_plot(forecast_dict, df_train)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating plot: {e}")

        # Forecast table
        st.markdown("### 📋 Forecast Data")

        forecast_df = pd.DataFrame(
            {
                "Date": forecast_dict["dates"],
                "Forecast": forecast_dict["central_det"],
                "Base": forecast_dict["base_path"],
                "Trend": forecast_dict["trend_price"],
                "Bull": forecast_dict["bull"],
                "Bear": forecast_dict["bear"],
                "Lower CI": forecast_dict["uncert_lower"],
                "Upper CI": forecast_dict["uncert_upper"],
            }
        )

        # Format numbers
        for col in [
            "Forecast",
            "Base",
            "Trend",
            "Bull",
            "Bear",
            "Lower CI",
            "Upper CI",
        ]:
            forecast_df[col] = forecast_df[col].apply(lambda x: f"{x:,.2f}")

        st.dataframe(forecast_df, use_container_width=True, height=400)

        # Download button
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Forecast CSV",
            data=csv,
            file_name="fpt_forecast.csv",
            mime="text/csv",
        )

        # Statistics
        st.markdown("### 📊 Statistical Analysis")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Price Statistics**")
            stats_df = pd.DataFrame(
                {
                    "Metric": [
                        "Min",
                        "Max",
                        "Mean",
                        "Median",
                        "Std Dev",
                    ],
                    "Value": [
                        f"{central.min():,.2f}",
                        f"{central.max():,.2f}",
                        f"{central.mean():,.2f}",
                        f"{np.median(central):,.2f}",
                        f"{central.std():,.2f}",
                    ],
                }
            )
            st.dataframe(stats_df, hide_index=True)

        with col2:
            st.markdown("**Price Changes**")
            daily_returns = np.diff(central) / central[:-1] * 100
            changes_df = pd.DataFrame(
                {
                    "Metric": [
                        "Avg Daily Change",
                        "Max Daily Gain",
                        "Max Daily Loss",
                        "Volatility (σ)",
                    ],
                    "Value": [
                        f"{daily_returns.mean():+.2f}%",
                        f"{daily_returns.max():+.2f}%",
                        f"{daily_returns.min():+.2f}%",
                        f"{daily_returns.std():.2f}%",
                    ],
                }
            )
            st.dataframe(changes_df, hide_index=True)

    else:
        # Welcome message
        st.info(
            "👈 Select a model version and click **Generate Forecast** to get started!"
        )

        # Instructions
        st.markdown("### 📖 How to Use")
        st.markdown(
            """
        1. **Select Model Version**: Choose from available trained models
        2. **Set Forecast Days**: Adjust the number of days to forecast (10-200)
        3. **Generate Forecast**: Click the button to create predictions
        4. **Explore Results**: View charts, tables, and download data

        **Forecast Components:**
        - **BASE**: Hybrid model (Math + XGBoost)
        - **TREND**: Linear trend extrapolation
        - **FORECAST**: Ensemble of BASE, TREND, and uncertainty center
        - **90% CI**: Confidence interval based on residual volatility
        """
        )

        # Model training info
        st.markdown("### 🎓 Training Models")
        st.markdown(
            """
        To train a new model, run:
        ```bash
        python train.py --experiment-name my_experiment --cv-trials 120
        ```

        To evaluate a model:
        ```bash
        python eval.py --model-version latest
        ```
        """
        )

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📚 Resources")
    st.sidebar.markdown("[📖 Documentation](README.md)")
    st.sidebar.markdown("[🔧 Train Model](train.py)")
    st.sidebar.markdown("[📊 Evaluate Model](eval.py)")


if __name__ == "__main__":
    main()
