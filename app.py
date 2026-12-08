
from pathlib import Path
from io import StringIO
import math

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 1. PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="CircuitGuard AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROFESSIONAL DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
    color: #172B4D;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: #F4F7FB !important;
}

[data-testid="stSidebar"] hr {
    border-color: #34516B;
}

h1, h2, h3 {
    color: #142D4E;
}

.hero {
    background: linear-gradient(120deg, #10243A, #174B61);
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 25px;
    color: white;
    box-shadow: 0 5px 18px rgba(16, 36, 58, 0.12);
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 8px;
}

.hero p {
    color: #D5E6EF;
    font-size: 16px;
    margin-bottom: 0;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E1E8F0;
    border-radius: 12px;
    padding: 18px;
    box-shadow: 0 3px 10px rgba(20, 45, 78, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B;
}

[data-testid="stMetricValue"] {
    color: #142D4E;
    font-weight: 700;
}

.section-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #E1E8F0;
    margin-bottom: 18px;
}

.status-normal {
    background-color: #DDF5E8;
    color: #167344;
    padding: 7px 12px;
    border-radius: 20px;
    font-weight: 700;
    display: inline-block;
}

.status-warning {
    background-color: #FFF0CC;
    color: #8A5A00;
    padding: 7px 12px;
    border-radius: 20px;
    font-weight: 700;
    display: inline-block;
}

.status-anomaly {
    background-color: #FDE2E2;
    color: #A12626;
    padding: 7px 12px;
    border-radius: 20px;
    font-weight: 700;
    display: inline-block;
}

.stButton > button {
    background-color: #087F8C;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
}

.stButton > button:hover {
    background-color: #066875;
    color: white;
}

.stDownloadButton > button {
    background-color: #174B61;
    color: white;
    border-radius: 9px;
    border: none;
}

.stTabs [data-baseweb="tab"] {
    color: #52677F;
    font-weight: 600;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E1E8F0;
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #718096;
    font-size: 13px;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. PROJECT SETTINGS
# ============================================================

DATA_FILE = Path(__file__).parent / "vibration_data.csv"

REQUIRED_COLUMNS = [
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "category"
]

FEATURE_COLUMNS = [
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis"
]

EXPECTED_CATEGORIES = {
    "Normal": 30,
    "Warning": 30,
    "Anomaly": 30
}


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("# ⚡ CircuitGuard AI")
    st.markdown("### Predictive Maintenance")

    st.markdown("---")

    st.markdown("**Dashboard Sections**")
    st.markdown("📊 Equipment Overview")
    st.markdown("📈 Vibration Analysis")
    st.markdown("🚨 Flagged Measurements")
    st.markdown("📁 Dataset Information")

    st.markdown("---")

    st.markdown("**About CircuitGuard AI**")

    st.write(
        "CircuitGuard AI analyzes electric motor vibration "
        "measurements and identifies unusual patterns that "
        "may need professional inspection."
    )

    st.markdown("---")

    st.caption("PROJECT VERSION")
    st.write("CircuitGuard AI v0.2")

    st.caption("MACHINE LEARNING MODEL")
    st.write("Isolation Forest")

    st.caption("DATASET")
    st.write("90 fictional practice records")


# ============================================================
# 5. HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <h1>⚡ CircuitGuard AI</h1>
    <p>
        Intelligent vibration monitoring and anomaly screening
        for electric motor maintenance.
    </p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Analyze vibration measurements, identify unusual patterns, "
    "and review results through one dashboard."
)


# ============================================================
# 6. DATA VALIDATION
# ============================================================

def validate_data(data):

    data = data.copy()

    # Detect an exported results file
    if "prediction" in data.columns or "status" in data.columns:

        return (
            False,
            "exported_file",
            "You uploaded a CircuitGuard AI results file instead "
            "of the original vibration_data.csv file."
        )

    # Check required columns
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:

        return (
            False,
            "missing_columns",
            "Missing columns: " + ", ".join(missing_columns)
        )

    # Keep only the original dataset columns
    data = data[REQUIRED_COLUMNS].copy()

    # Check missing values
    if data.isnull().any().any():

        return (
            False,
            "missing_values",
            "The dataset contains missing values."
        )

    # Clean category text
    data["category"] = (
        data["category"]
        .astype(str)
        .str.strip()
    )

    if (data["category"] == "").any():

        return (
            False,
            "blank_category",
            "The dataset contains blank category values."
        )

    # Check category names
    if not set(data["category"].unique()).issubset(
        set(EXPECTED_CATEGORIES.keys())
    ):

        return (
            False,
            "unknown_category",
            "The dataset contains an unknown category."
        )

    # Convert measurements to numeric values
    for column in FEATURE_COLUMNS:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    if data[FEATURE_COLUMNS].isnull().any().any():

        return (
            False,
            "invalid_numbers",
            "Some vibration measurements are not valid numbers."
        )

    # Check infinite and invalid values
    for column in FEATURE_COLUMNS:

        if not data[column].map(
            lambda value: math.isfinite(float(value))
        ).all():

            return (
                False,
                "infinite_values",
                "The dataset contains infinite or invalid measurements."
            )

    # Check nonnegative measurements
    if (data[FEATURE_COLUMNS] < 0).any().any():

        return (
            False,
            "negative_values",
            "Vibration measurements must be nonnegative."
        )

    # Check record count
    if len(data) != 90:

        return (
            False,
            "wrong_record_count",
            f"Expected 90 original records, but found {len(data)}."
        )

    # Check category distribution
    category_counts = data["category"].value_counts().to_dict()

    for category, expected_count in EXPECTED_CATEGORIES.items():

        actual_count = category_counts.get(category, 0)

        if actual_count != expected_count:

            return (
                False,
                "wrong_category_count",
                f"Expected {expected_count} {category} records, "
                f"but found {actual_count}."
            )

    return True, "valid", data


# ============================================================
# 7. MODEL TRAINING AND EVALUATION
# ============================================================

@st.cache_resource(show_spinner="Training the anomaly detection model...")
def train_and_evaluate(csv_contents):

    data = pd.read_csv(StringIO(csv_contents))

    X = data[FEATURE_COLUMNS]
    y = data["category"]

    # Split the original data into training and testing groups
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Same Isolation Forest model and settings
    model = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42
    )

    # Train using measurements only
    model.fit(X_train)

    # Evaluate on the test measurements
    test_predictions = model.predict(X_test)

    # Group Warning and Anomaly together as unusual
    actual_unusual = (y_test != "Normal").astype(int)

    predicted_unusual = (
        test_predictions == -1
    ).astype(int)

    metrics = {
        "accuracy": accuracy_score(
            actual_unusual,
            predicted_unusual
        ),

        "precision": precision_score(
            actual_unusual,
            predicted_unusual,
            zero_division=0
        ),

        "recall": recall_score(
            actual_unusual,
            predicted_unusual,
            zero_division=0
        ),

        "f1": f1_score(
            actual_unusual,
            predicted_unusual,
            zero_division=0
        ),

        "training_examples": len(X_train),
        "test_examples": len(X_test)
    }

    # Apply the trained model to all 90 measurements
    all_predictions = model.predict(X)

    return model, metrics, all_predictions


# ============================================================
# 8. LOAD THE ORIGINAL DATASET
# ============================================================

st.markdown("## 📁 Data Management")

st.write(
    "Upload your original 90-record vibration dataset. "
    "Do not upload a previously exported flagged-measurements report."
)

uploaded_file = st.file_uploader(
    "Upload vibration_data.csv",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        csv_contents = uploaded_file.getvalue().decode("utf-8-sig")

    except UnicodeDecodeError:

        st.error(
            "The uploaded file could not be read as a CSV. "
            "Please save it as a standard UTF-8 CSV file."
        )

        st.stop()

elif DATA_FILE.exists():

    csv_contents = DATA_FILE.read_text(encoding="utf-8-sig")

    st.success(
        "Original vibration_data.csv loaded from the app folder."
    )

else:

    st.warning(
        "No original dataset was found. Upload vibration_data.csv "
        "or place it in the same folder as app.py."
    )

    st.stop()


# ============================================================
# 9. READ AND VALIDATE DATA
# ============================================================

try:

    data = pd.read_csv(StringIO(csv_contents))

except Exception as error:

    st.error(f"Unable to read the CSV file: {error}")
    st.stop()


valid, validation_type, validation_result = validate_data(data)

if not valid:

    if validation_type == "exported_file":

        st.error("You uploaded an exported results file.")

        st.info(
            "This file contains measurements that CircuitGuard AI "
            "already flagged. It is not the original training dataset."
        )

        st.markdown("**To fix this:**")

        st.write("1. Find your original `vibration_data.csv` file.")

        st.write(
            "2. Upload that original file instead of "
            "`circuitguard_flagged_measurements.csv`."
        )

        st.write(
            "3. Make sure the original file contains all 90 records."
        )

    else:

        st.error(f"Dataset validation failed: {validation_result}")

        st.info(
            "The original dataset must contain exactly 90 records: "
            "30 Normal, 30 Warning, and 30 Anomaly."
        )

    st.stop()


data = validation_result


# ============================================================
# 10. TRAIN THE MODEL
# ============================================================

try:

    model, metrics, predictions = train_and_evaluate(
        csv_contents
    )

except Exception as error:

    st.error(f"Unable to train the model: {error}")
    st.stop()


# ============================================================
# 11. CREATE RESULTS
# ============================================================

results = data.copy()

results["prediction"] = [
    "Anomaly" if prediction == -1 else "Normal"
    for prediction in predictions
]

results["status"] = [
    "Flagged for Review" if prediction == -1
    else "Not Flagged"
    for prediction in predictions
]

flagged_data = results[
    results["prediction"] == "Anomaly"
].copy()

normal_results = results[
    results["prediction"] == "Normal"
].copy()

normal_count = len(normal_results)
flagged_count = len(flagged_data)


# ============================================================
# 12. EQUIPMENT OVERVIEW
# ============================================================

st.markdown("---")
st.markdown("## 📊 Equipment Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Measurements",
        len(data)
    )

with col2:

    st.metric(
        "Not Flagged",
        normal_count
    )

with col3:

    st.metric(
        "Flagged for Review",
        flagged_count
    )

with col4:

    st.metric(
        "Test Accuracy",
        f"{metrics['accuracy'] * 100:.1f}%"
    )


# ============================================================
# 13. ORIGINAL DATASET DISTRIBUTION
# ============================================================

st.markdown("### Original Dataset Categories")

category_counts = (
    data["category"]
    .value_counts()
    .reindex(["Normal", "Warning", "Anomaly"])
)

count_col1, count_col2, count_col3 = st.columns(3)

with count_col1:

    st.markdown(
        '<div class="section-card">'
        '<span class="status-normal">NORMAL</span>'
        f'<h2>{category_counts["Normal"]}</h2>'
        '<p>Original practice records</p>'
        '</div>',
        unsafe_allow_html=True
    )

with count_col2:

    st.markdown(
        '<div class="section-card">'
        '<span class="status-warning">WARNING</span>'
        f'<h2>{category_counts["Warning"]}</h2>'
        '<p>Original practice records</p>'
        '</div>',
        unsafe_allow_html=True
    )

with count_col3:

    st.markdown(
        '<div class="section-card">'
        '<span class="status-anomaly">ANOMALY</span>'
        f'<h2>{category_counts["Anomaly"]}</h2>'
        '<p>Original practice records</p>'
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 14. DASHBOARD TABS
# ============================================================

overview_tab, analysis_tab, alerts_tab, data_tab = st.tabs([
    "📊 Overview",
    "📈 Vibration Analysis",
    "🚨 Flagged Measurements",
    "📁 Dataset"
])


# ============================================================
# 15. OVERVIEW TAB
# ============================================================

with overview_tab:

    st.markdown("### Model Performance")

    st.write(
        "The model was tested using measurements that were not "
        "included in its training data. Warning and Anomaly are "
        "grouped together as unusual for evaluation."
    )

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    with metric_col1:

        st.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.1f}%"
        )

    with metric_col2:

        st.metric(
            "Precision",
            f"{metrics['precision'] * 100:.1f}%"
        )

    with metric_col3:

        st.metric(
            "Recall",
            f"{metrics['recall'] * 100:.1f}%"
        )

    with metric_col4:

        st.metric(
            "F1 Score",
            f"{metrics['f1'] * 100:.1f}%"
        )

    st.caption(
        f"Training records: {metrics['training_examples']} | "
        f"Test records: {metrics['test_examples']}"
    )

    st.info(
        "These metrics measure performance on fictional practice "
        "data. They do not represent the probability that an "
        "individual motor has a fault."
    )

    st.markdown("### What the Model Flagged")

    flagged_category_counts = (
        flagged_data["category"]
        .value_counts()
        .reindex(
            ["Normal", "Warning", "Anomaly"],
            fill_value=0
        )
    )

    flag_col1, flag_col2, flag_col3 = st.columns(3)

    with flag_col1:

        st.metric(
            "Originally Normal",
            int(flagged_category_counts["Normal"])
        )

    with flag_col2:

        st.metric(
            "Originally Warning",
            int(flagged_category_counts["Warning"])
        )

    with flag_col3:

        st.metric(
            "Originally Anomaly",
            int(flagged_category_counts["Anomaly"])
        )

    st.write(
        "These numbers compare the model's flags with the original "
        "practice labels. A flagged Normal record is a model "
        "false positive relative to this fictional dataset."
    )


# ============================================================
# 16. VIBRATION ANALYSIS TAB
# ============================================================

with analysis_tab:

    st.markdown("### Vibration Measurement Analysis")

    st.write(
        "This chart compares RMS vibration and standard deviation "
        "across the original practice categories."
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    category_colors = {
        "Normal": "#16A36A",
        "Warning": "#E5A000",
        "Anomaly": "#D64545"
    }

    for category, color in category_colors.items():

        subset = data[data["category"] == category]

        ax.scatter(
            subset["rms"],
            subset["standard_deviation"],
            label=category,
            color=color,
            s=65,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5
        )

    ax.set_title(
        "Vibration Measurements by Original Category",
        fontsize=14,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("RMS")
    ax.set_ylabel("Standard Deviation")

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25
    )

    ax.legend(
        frameon=False,
        title="Original Category"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("### Four Measurement Features")

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:

        st.markdown(
            '<div class="section-card">'
            '<h3>RMS</h3>'
            '<p>Measures the overall level of the vibration signal.</p>'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-card">'
            '<h3>Peak-to-Peak</h3>'
            '<p>Measures the difference between the highest '
            'and lowest signal values.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with feature_col2:

        st.markdown(
            '<div class="section-card">'
            '<h3>Standard Deviation</h3>'
            '<p>Measures how much the readings vary around '
            'their average.</p>'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-card">'
            '<h3>Kurtosis</h3>'
            '<p>Describes aspects of the shape and tails '
            'of a measurement distribution.</p>'
            '</div>',
            unsafe_allow_html=True
        )


# ============================================================
# 17. FLAGGED MEASUREMENTS TAB
# ============================================================

with alerts_tab:

    st.markdown("### 🚨 Flagged Measurements")

    st.write(
        "The following records were identified by Isolation Forest "
        "as unusual compared with the patterns learned during training."
    )

    if flagged_count > 0:

        st.warning(
            f"{flagged_count} out of {len(data)} measurements "
            "were flagged for review."
        )

        st.info(
            "A flagged measurement is not proof of equipment damage. "
            "It is a result that may deserve further inspection."
        )

        st.dataframe(
            flagged_data,
            use_container_width=True,
            hide_index=True
        )

        flagged_report = flagged_data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇ Download Flagged Measurements",
            data=flagged_report,
            file_name="circuitguard_flagged_measurements.csv",
            mime="text/csv"
        )

    else:

        st.success(
            "The model did not flag any measurements as unusual."
        )

        st.write(
            "This does not guarantee that equipment is free of problems."
        )


# ============================================================
# 18. COMPLETE DATASET TAB
# ============================================================

with data_tab:

    st.markdown("### Complete Dataset and Model Results")

    st.write(
        "The original category shows the fictional label in the "
        "practice dataset. The prediction shows the model's result."
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    complete_report = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download Complete Analysis",
        data=complete_report,
        file_name="circuitguard_complete_analysis.csv",
        mime="text/csv"
    )

    st.markdown("### Dataset Information")

    st.write(f"**Total records:** {len(data)}")

    st.write(f"**Normal records:** {category_counts['Normal']}")

    st.write(f"**Warning records:** {category_counts['Warning']}")

    st.write(f"**Anomaly records:** {category_counts['Anomaly']}")

    st.write(
        "**Features:** RMS, Standard Deviation, "
        "Peak-to-Peak, Kurtosis"
    )


# ============================================================
# 19. HOW THE MODEL WORKS
# ============================================================

st.markdown("---")
st.markdown("## 🧠 How CircuitGuard AI Works")

step1, step2, step3 = st.columns(3)

with step1:

    st.markdown(
        '<div class="section-card">'
        '<h3>01. Upload Data</h3>'
        '<p>Import a CSV containing electric motor '
        'vibration measurements.</p>'
        '</div>',
        unsafe_allow_html=True
    )

with step2:

    st.markdown(
        '<div class="section-card">'
        '<h3>02. Analyze Patterns</h3>'
        '<p>Isolation Forest screens the measurements '
        'for unusual patterns.</p>'
        '</div>',
        unsafe_allow_html=True
    )

with step3:

    st.markdown(
        '<div class="section-card">'
        '<h3>03. Review Results</h3>'
        '<p>Review flagged measurements and export '
        'the analysis for further inspection.</p>'
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 20. DISCLAIMER
# ============================================================

st.markdown("---")

st.markdown("## ⚠️ Important Information")

st.warning(
    "CircuitGuard AI is a classroom prototype trained and "
    "evaluated using fictional practice data. Anomaly flags are "
    "not confirmed equipment faults or safety warnings. All "
    "unusual readings require review by a qualified maintenance "
    "professional."
)

st.markdown(
    '<div class="footer">'
    'CircuitGuard AI v0.2 | Predictive Maintenance Prototype'
    '<br>Designed for educational and demonstration purposes'
    '</div>',
    unsafe_allow_html=True
)
