"""Streamlit demo application for DataForge."""

import io
import logging

import pandas as pd
import streamlit as st

from dataforge import DataCleaner
from dataforge.profiler import DataProfiler

logging.basicConfig(level=logging.INFO)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataForge — Data Cleaner",
    page_icon="🔧",
    layout="wide",
)

# ── Premium Custom Styling ───────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Elegant Title Banner with Gradients */
    .title-banner {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3), 0 8px 10px -6px rgba(0, 0, 0, 0.3);
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .title-banner h1 {
        font-family: 'Outfit', sans-serif;
        font-weight: 800 !important;
        margin: 0;
        font-size: 3rem;
        letter-spacing: -0.05em;
        background: linear-gradient(to right, #ffffff, #f3f4f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .title-banner p {
        margin-top: 0.75rem;
        font-size: 1.25rem;
        opacity: 0.9;
        font-weight: 300;
    }
    
    /* Metrics panel card styling */
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 20px -3px rgba(124, 58, 237, 0.2);
        border-color: rgba(124, 58, 237, 0.5);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Button custom hover effects */
    div.stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 10px -1px rgba(79, 70, 229, 0.3) !important;
        width: 100%;
    }
    
    div.stButton > button:hover {
        transform: scale(1.01) !important;
        box-shadow: 0 12px 20px -3px rgba(124, 58, 237, 0.4) !important;
        background: linear-gradient(135deg, #4338ca 0%, #6d28d9 100%) !important;
    }
    
    div.stButton > button:active {
        transform: scale(0.99) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔧 DataForge")
    st.markdown("**Data Cleaning & EDA**")
    st.divider()

    st.subheader("🧹 Cleaning Options")

    missing_strategy = st.selectbox(
        "Missing Value Strategy",
        options=["mean", "median", "mode", "knn"],
        index=0,
        help="How to fill missing numeric values.",
    )

    outlier_method = st.selectbox(
        "Outlier Detection Method",
        options=["iqr", "zscore"],
        index=0,
        help="IQR: Tukey fences  |  zscore: mean ± 3σ",
    )

    outlier_action = st.selectbox(
        "Outlier Action",
        options=["cap", "remove", "flag"],
        index=0,
        help="cap: clip to bounds  |  remove: drop rows  |  flag: add boolean column",
    )

    dedup_threshold = st.slider(
        "Near-Duplicate Threshold",
        min_value=0.70,
        max_value=1.00,
        value=0.90,
        step=0.01,
        help="Fuzzy similarity threshold (0.9 = 90%). Rows above this are treated as near-duplicates.",
    )

    st.markdown("### 📝 Auto Categorical Encoding")
    encode = st.checkbox(
        "Enable Auto-Encoding",
        value=False,
        help="Automatically encode categorical columns based on cardinality.",
    )
    cardinality_threshold = st.number_input(
        "Cardinality Threshold",
        min_value=2,
        max_value=100,
        value=10,
        help="Columns with <= unique categories use one-hot; > unique categories use label encoding.",
    ) if encode else 10

    st.markdown("### ⚖️ Auto Numeric Scaling")
    normalize = st.checkbox(
        "Enable Auto-Scaling",
        value=False,
        help="Automatically scale numeric columns using an appropriate scaler.",
    )
    if normalize:
        skew_threshold = st.slider(
            "Skewness Threshold",
            min_value=0.1,
            max_value=5.0,
            value=1.0,
            step=0.1,
            help="Absolute skewness above this triggers RobustScaler.",
        )
        outlier_threshold_norm = st.slider(
            "Outlier Rate Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.05,
            step=0.01,
            help="Proportion of outliers (IQR rule) above this triggers RobustScaler.",
        )
        default_scaler = st.selectbox(
            "Fallback Scaler",
            options=["standard", "minmax"],
            index=0,
            help="Scaler to use when column is not skewed and lacks heavy outliers.",
        )
    else:
        skew_threshold = 1.0
        outlier_threshold_norm = 0.05
        default_scaler = "standard"

    st.divider()
    st.subheader("📋 Column Types")
    currency_cols_input = st.text_input(
        "Currency Columns (comma-separated)",
        placeholder="e.g. price, salary",
        help="Columns containing currency strings like $1,200 or 1200 USD.",
    )
    date_cols_input = st.text_input(
        "Date Columns (comma-separated)",
        placeholder="e.g. created_at, join_date",
        help="Columns containing date strings in mixed formats.",
    )
    dedup_cols_input = st.text_input(
        "Near-Dup Text Columns (comma-separated)",
        placeholder="e.g. name, description",
        help="Text columns to compare for fuzzy near-duplicate detection.",
    )

    st.divider()
    st.caption("Built with ❤️ using DataForge")


def parse_cols(raw: str) -> list[str]:
    """Parse a comma-separated string into a list of stripped column names."""
    if not raw or not raw.strip():
        return []
    return [c.strip() for c in raw.split(",") if c.strip()]


# ── Main content ──────────────────────────────────────────────────────────────
# ── Main content ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="title-banner">
        <h1>🔧 DataForge</h1>
        <p>Intelligent, Automated Data Cleaning & EDA Dashboard</p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"],
    help="Upload a CSV file with messy data to clean.",
)

if uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Could not read CSV: {e}")
        st.stop()

    st.subheader("📊 Raw Data Preview")
    st.dataframe(df_raw.head(50), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", len(df_raw))
    with col2:
        st.metric("Columns", len(df_raw.columns))
    with col3:
        total_missing = int(df_raw.isna().sum().sum())
        missing_pct = round(total_missing / max(df_raw.size, 1) * 100, 1)
        st.metric("Missing Values", f"{total_missing} ({missing_pct}%)")

    st.divider()

    # ── Clean Data button ─────────────────────────────────────────────────────
    if st.button("✨ Clean Data", type="primary", use_container_width=True):
        currency_columns = parse_cols(currency_cols_input)
        date_columns = parse_cols(date_cols_input)
        dedup_columns = parse_cols(dedup_cols_input) or None

        with st.spinner("Running DataForge pipeline…"):
            try:
                cleaner = DataCleaner(
                    missing_strategy=missing_strategy,
                    outlier_method=outlier_method,
                    outlier_action=outlier_action,
                    dedup_threshold=dedup_threshold,
                    dedup_subset_columns=dedup_columns,
                    encode=encode,
                    cardinality_threshold=cardinality_threshold,
                    normalize=normalize,
                    skew_threshold=skew_threshold,
                    outlier_threshold_norm=outlier_threshold_norm,
                    default_scaler=default_scaler,
                    currency_columns=currency_columns if currency_columns else None,
                    date_columns=date_columns if date_columns else None,
                    verbose=False,
                )
                df_clean = cleaner.fit_transform(df_raw)
                report = cleaner.report()
            except Exception as e:
                st.error(f"❌ Cleaning failed: {e}")
                st.stop()

        st.success("✅ Cleaning complete!")
        st.subheader("📈 Before / After Metrics")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Rows",
            value=report["rows_after"],
            delta=report["rows_after"] - report["rows_before"],
        )
        m2.metric(
            "Missing Values",
            value=report["missing_after"],
            delta=report["missing_after"] - report["missing_before"],
        )
        m3.metric(
            "Duplicates Removed",
            value=report["duplicates_removed"],
        )
        m4.metric(
            "Outliers Handled",
            value=report["outliers_handled"],
        )

        st.subheader("🧹 Cleaned Data Preview")
        st.dataframe(df_clean, use_container_width=True)

        # ── Pipeline Plans & Profiler ─────────────────────────────────────────
        st.subheader("📋 Pipeline Analysis & EDA Summary")
        tab1, tab2, tab3 = st.tabs(["📊 Encoding/Scaling Plans", "📋 Column Summary", "📖 Replicate in Python"])
        
        with tab1:
            if encode and report.get("encoding_plan"):
                st.markdown("#### 📝 Categorical Encoding Plan")
                enc_plan = report["encoding_plan"]
                enc_data = []
                for col, info in enc_plan.items():
                    enc_data.append({
                        "Column": col,
                        "Selected Method": info["method"].upper(),
                        "Unique Count (Cardinality)": info["n_unique"],
                    })
                if enc_data:
                    st.dataframe(pd.DataFrame(enc_data), use_container_width=True)
                else:
                    st.info("No categorical columns were encoded.")
            elif not encode:
                st.info("Encoding step was not enabled.")

            if normalize and report.get("scaling_plan"):
                st.markdown("#### ⚖️ Numeric Scaling Plan")
                scal_plan = report["scaling_plan"]
                scal_data = []
                for col, info in scal_plan.items():
                    scal_data.append({
                        "Column": col,
                        "Selected Scaler": info["method"].capitalize() + " Scaler",
                        "Skewness": info["skew"],
                        "Outlier %": f"{info['outlier_pct'] * 100:.1f}%",
                    })
                if scal_data:
                    st.dataframe(pd.DataFrame(scal_data), use_container_width=True)
                else:
                    st.info("No numeric columns were scaled.")
            elif not normalize:
                st.info("Scaling step was not enabled.")

        with tab2:
            profiler = DataProfiler()
            summary = profiler.summary(df_clean)
            st.dataframe(summary, use_container_width=True)
            
        with tab3:
            # Let's show how to replicate this in Python
            st.markdown("Run this cleaning pipeline programmatically:")
            code_snippet = f"""from dataforge import DataCleaner
import pandas as pd

df = pd.read_csv("messy_data.csv")

cleaner = DataCleaner(
    missing_strategy="{missing_strategy}",
    outlier_method="{outlier_method}",
    outlier_action="{outlier_action}",
    dedup_threshold={dedup_threshold},
    encode={encode},
    cardinality_threshold={cardinality_threshold},
    normalize={normalize},
    skew_threshold={skew_threshold},
    outlier_threshold_norm={outlier_threshold_norm},
    default_scaler="{default_scaler}",
"""
            if currency_columns:
                code_snippet += f"    currency_columns={currency_columns},\n"
            if date_columns:
                code_snippet += f"    date_columns={date_columns},\n"
            if dedup_columns:
                code_snippet += f"    dedup_subset_columns={dedup_columns},\n"
            code_snippet += """)

df_clean = cleaner.fit_transform(df)
print(cleaner.report())"""
            st.code(code_snippet, language="python")

        # ── Download ──────────────────────────────────────────────────────────
        st.divider()
        csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Cleaned CSV",
            data=csv_bytes,
            file_name="cleaned_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

else:
    st.info("👆 Upload a CSV file to get started.")

    # Show a quick example
    with st.expander("📖 Quick Start Example"):
        st.code(
            """
from dataforge import DataCleaner
import pandas as pd

df = pd.read_csv("messy_data.csv")

cleaner = DataCleaner(
    missing_strategy="median",
    outlier_method="iqr",
    outlier_action="cap",
    dedup_threshold=0.9,
    currency_columns=["price"],
    date_columns=["created_at"],
)

df_clean = cleaner.fit_transform(df)
print(cleaner.report())
""",
            language="python",
        )
