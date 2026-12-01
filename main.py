from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "cleaned_dataset.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

FEATURE_COLUMNS = ["T1", "RH_1"]
REQUIRED_COLUMNS = ["date", *FEATURE_COLUMNS]

TRAINING_FRACTION = 0.80
PLOT_SAMPLE_SIZE = 200


def prepare_sensor_data(dataset_path: Path) -> pd.DataFrame:


    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    original_data = pd.read_csv(dataset_path)

    missing_columns = sorted(
        set(REQUIRED_COLUMNS) - set(original_data.columns)
    )

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    sensor_data = original_data.loc[:, REQUIRED_COLUMNS].copy()

    sensor_data["date"] = pd.to_datetime(
        sensor_data["date"], errors="coerce"
    )

    for column in FEATURE_COLUMNS:
        sensor_data[column] = pd.to_numeric(
            sensor_data[column], errors="coerce"
        )

    print("Original dataset shape:", sensor_data.shape)
    print("Missing values:", sensor_data.isna().sum().to_dict())
    print("Duplicate records:", int(sensor_data.duplicated().sum()))

    sensor_data = (
        sensor_data.dropna(subset=REQUIRED_COLUMNS)
        .drop_duplicates()
        .sort_values("date")
        .reset_index(drop=True)
    )

    if len(sensor_data) < 3:
        raise ValueError("At least three valid observations are required.")

    sensor_data.to_csv(
        OUTPUT_DIR / "cleaned_dataset.csv", index=False
    )

    print("Cleaned dataset shape:", sensor_data.shape)
    print(sensor_data.head().to_string(index=False))

    return sensor_data


def save_line_chart(
    daily_data: pd.DataFrame,
    column: str,
    chart_title: str,
    y_axis_label: str,
    filename: str,
    color: str,
) -> None:

    figure, axes = plt.subplots(figsize=(10, 4.5))

    axes.plot(
        daily_data.index,
        daily_data[column],
        color=color,
        linewidth=1.5
    )

    axes.set(
        title=chart_title,
        xlabel="Date",
        ylabel=y_axis_label
    )

    axes.grid(alpha=0.2)
    figure.autofmt_xdate()
    figure.tight_layout()

    figure.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(figure)


def run_exploratory_analysis(sensor_data: pd.DataFrame) -> None:

    statistics = sensor_data[FEATURE_COLUMNS].agg(
        ["mean", "min", "max", "std"]
    )

    statistics.round(4).to_csv(
        OUTPUT_DIR / "eda_statistics.csv"
    )

    print("\nEDA Statistics:\n", statistics.round(4))

    print(
        "Correlation:",
        round(sensor_data["T1"].corr(sensor_data["RH_1"]), 4)
    )

    daily_data = (
        sensor_data.set_index("date")[FEATURE_COLUMNS]
        .resample("D")
        .mean()
    )

    save_line_chart(
        daily_data,
        "T1",
        "Temperature Over Time",
        "Temperature (°C)",
        "temperature_over_time.png",
        "#1c6fb5",
    )

    save_line_chart(
        daily_data,
        "RH_1",
        "Humidity Over Time",
        "Relative Humidity (%)",
        "humidity_over_time.png",
        "#119b8f",
    )

    figure, axes = plt.subplots(figsize=(8, 5))

    axes.scatter(
        sensor_data["T1"],
        sensor_data["RH_1"],
        alpha=0.18,
        s=5,
        color="#297db4"
    )

    axes.set(
        title="Temperature vs. Humidity",
        xlabel="Temperature (°C)",
        ylabel="Relative Humidity (%)"
    )

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "temperature_vs_humidity.png",
        dpi=200
    )

    plt.close(figure)

    print("EDA charts saved successfully.")


def build_next_reading_dataset(
    sensor_data: pd.DataFrame
) -> pd.DataFrame:

    model_data = sensor_data.copy()

    model_data["Next_T1"] = model_data["T1"].shift(-1)

    model_data["Target_Date"] = model_data["date"].shift(-1)

    return model_data.dropna(
        subset=["Next_T1", "Target_Date"]
    ).reset_index(drop=True)


def save_prediction_chart(
    actual: pd.Series,
    predicted: pd.Series
) -> None:

    figure, axes = plt.subplots(figsize=(11, 4.5))

    axes.plot(
        actual.to_numpy()[:PLOT_SAMPLE_SIZE],
        label="Actual Temperature",
        color="#1676c2"
    )

    axes.plot(
        predicted.to_numpy()[:PLOT_SAMPLE_SIZE],
        label="Predicted Temperature",
        color="#ee8930"
    )

    axes.set(
        title="Actual vs Predicted Temperature",
        xlabel="Test Reading",
        ylabel="Temperature (°C)"
    )

    axes.legend()
    axes.grid(alpha=0.2)

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / "prediction_plot.png",
        dpi=300
    )

    plt.close(figure)


def train_and_evaluate(sensor_data: pd.DataFrame) -> None:

    model_data = build_next_reading_dataset(sensor_data)

    split_index = int(
        len(model_data) * TRAINING_FRACTION
    )

    if not 0 < split_index < len(model_data):
        raise ValueError(
            "Not enough observations to create train and test partitions."
        )

    training_data = model_data.iloc[:split_index]
    testing_data = model_data.iloc[split_index:]

    model = LinearRegression()

    model.fit(
        training_data[FEATURE_COLUMNS],
        training_data["Next_T1"]
    )

    predicted_values = model.predict(
        testing_data[FEATURE_COLUMNS]
    )

    actual_values = testing_data["Next_T1"]

    predictions = pd.DataFrame({
        "date": testing_data["Target_Date"].to_numpy(),
        "Actual Temperature": actual_values.to_numpy(),
        "Predicted Temperature": predicted_values,
    })

    predictions.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False
    )

    mae = mean_absolute_error(
        actual_values, predicted_values
    )

    mse = mean_squared_error(
        actual_values, predicted_values
    )

    r2 = r2_score(
        actual_values, predicted_values
    )

    metric_values = pd.DataFrame({
        "Metric": ["MAE", "MSE", "R2"],
        "Value": [mae, mse, r2],
    })

    metric_values.to_csv(
        OUTPUT_DIR / "model_metrics.csv",
        index=False
    )

    save_prediction_chart(
        actual_values,
        pd.Series(predicted_values)
    )

    print("\nMachine Learning Records:", len(model_data))
    print("Training Data:", training_data[FEATURE_COLUMNS].shape)
    print("Testing Data:", testing_data[FEATURE_COLUMNS].shape)

    print("\nLinear Regression trained successfully!")

    print("Coefficients:", model.coef_)
    print("Intercept:", model.intercept_)

    print("\nModel Evaluation Results:")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    print(
        "\nFirst 10 Predictions:\n",
        predictions.head(10).to_string(index=False)
    )


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== STEP 1: DATA PREPROCESSING ===")

    sensor_data = prepare_sensor_data(DATASET_PATH)

    print("\n=== STEP 2: EXPLORATORY DATA ANALYSIS ===")

    run_exploratory_analysis(sensor_data)

    print("\n=== STEP 3: MACHINE LEARNING & EVALUATION ===")

    train_and_evaluate(sensor_data)

    print("\nAll steps completed!")

    print("Results saved in:", OUTPUT_DIR)

    print(
        "Next: run python -m streamlit run app.py "
        "in the PyCharm terminal."
    )


if __name__ == "__main__":
    main()
