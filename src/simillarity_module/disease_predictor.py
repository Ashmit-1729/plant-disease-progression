
import re
import numpy as np
import pandas as pd


# ==================================================
# 1. LOAD DATASET
# ==================================================

EXCEL_PATH = "./Percentage_Plant_Data.xlsx"

df = pd.read_excel(EXCEL_PATH)

REQUIRED_COLUMNS = [
    "plant",
    "disease",
    "temp_min",
    "temp_max",
    "relative_humidity",
    "rainfall",
    "sunshine",
    "wind_speed",
    "percentage"
]

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in Excel file: {missing_columns}"
    )


# ==================================================
# 2. CONVERT RANGE VALUES TO NUMERIC MIDPOINTS
# ==================================================

def parse_value(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip()
    value = value.replace(",", "")
    value = value.replace("–", "-").replace("—", "-")

    # Support ranges such as:
    # 10-15, 10 - 15, 10 to 15
    match = re.fullmatch(
        r"(-?\d+(?:\.\d+)?)\s*(?:-|to)\s*(-?\d+(?:\.\d+)?)",
        value,
        flags=re.IGNORECASE
    )

    if match:
        low = float(match.group(1))
        high = float(match.group(2))

        return (low + high) / 2

    # Support individual numeric values.
    try:
        return float(value)
    except ValueError:
        return np.nan


# ==================================================
# 3. FEATURE CONFIGURATION
# ==================================================

FEATURE_COLUMNS = [
    "temp_min",
    "temp_max",
    "relative_humidity",
    "rainfall",
    "sunshine",
    "wind_speed"
]


# ==================================================
# 4. PREPROCESS DATASET
# ==================================================

# Normalize plant and disease names.
df["plant"] = df["plant"].astype("string").str.strip().str.casefold()
df["disease"] = df["disease"].astype("string").str.strip().str.casefold()

# Convert weather columns and percentage to numeric values.
for col in FEATURE_COLUMNS + ["percentage"]:
    df[col] = df[col].apply(parse_value)


# ==================================================
# 5. MAIN DISEASE PREDICTION FUNCTION
# ==================================================

def predict_disease(
    plant,
    disease,
    weather_data,
    return_details=False
):

    plant = plant.strip().casefold()
    disease = disease.strip().casefold()

    # --------------------------------------------------
    # Filter dataset by plant and disease
    # --------------------------------------------------

    filtered_df = df[
        (df["plant"] == plant) &
        (df["disease"] == disease)
    ].copy()

    if filtered_df.empty:
        raise ValueError(
            f"No matching records found for "
            f"{plant} - {disease}."
        )

    # --------------------------------------------------
    # Remove records containing missing feature values
    # or missing percentage values.
    # --------------------------------------------------

    filtered_df = filtered_df.dropna(
        subset=FEATURE_COLUMNS + ["percentage"]
    )

    if filtered_df.empty:
        raise ValueError(
            "No complete weather records are available "
            "for this plant and disease."
        )

    # --------------------------------------------------
    # Build dataset feature vectors
    # --------------------------------------------------

    dataset_vectors = filtered_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    percentages = filtered_df[
        "percentage"
    ].to_numpy(dtype=float)

    # --------------------------------------------------
    # Convert input weather into feature vector
    # --------------------------------------------------

    missing_weather = [
        col for col in FEATURE_COLUMNS
        if col not in weather_data
    ]

    if missing_weather:
        raise ValueError(
            f"Missing weather inputs: {missing_weather}"
        )

    input_vector = np.array(
        [weather_data[col] for col in FEATURE_COLUMNS],
        dtype=float
    )

    if not np.all(np.isfinite(input_vector)):
        raise ValueError(
            "Weather input contains missing or invalid values."
        )

    # --------------------------------------------------
    # Normalize using DATASET min and max only
    # --------------------------------------------------

    min_vals = np.min(dataset_vectors, axis=0)
    max_vals = np.max(dataset_vectors, axis=0)

    feature_ranges = max_vals - min_vals

    # Avoid division by zero for constant features.
    feature_ranges[feature_ranges == 0] = 1.0

    dataset_scaled = (
        dataset_vectors - min_vals
    ) / feature_ranges

    input_scaled = (
        input_vector - min_vals
    ) / feature_ranges

    # --------------------------------------------------
    # Calculate Euclidean distances
    # --------------------------------------------------

    distances = np.linalg.norm(
        dataset_scaled - input_scaled,
        axis=1
    )

    # --------------------------------------------------
    # Find nearest weather record
    # --------------------------------------------------

    best_match_index = np.argmin(distances)

    predicted_percentage = percentages[
        best_match_index
    ]

    matched_record = filtered_df.iloc[
        best_match_index
    ]

    if return_details:

        return {
            "plant": plant,
            "disease": disease,
            "predicted_percentage": predicted_percentage,
            "distance": float(distances[best_match_index]),
            "matched_weather": matched_record[
                FEATURE_COLUMNS
            ].to_dict()
        }

    return predicted_percentage


# ==================================================
# 6. EXAMPLE USAGE
# ==================================================

weather_data = {
    "temp_min": 22,
    "temp_max": 32,
    "relative_humidity": 80,
    "rainfall": 12,
    "sunshine": 6,
    "wind_speed": 8
}

result = predict_disease(
    plant="potato",
    disease="early blight",
    weather_data=weather_data,
    return_details=True
)

print("\nDISEASE PREDICTION")
print("------------------")
print("Plant:", result["plant"])
print("Disease:", result["disease"])
print("Predicted percentage:", result["predicted_percentage"])
print("Nearest-record distance:", result["distance"])
print("Matched weather:", result["matched_weather"])
