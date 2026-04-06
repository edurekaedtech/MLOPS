import json
import logging
from pathlib import Path

import click
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _normalize_target(series: pd.Series) -> pd.Series:
	"""Map common churn labels to 0/1 and validate resulting values."""
	if series.dtype == bool:
		return series.astype(int)

	if pd.api.types.is_numeric_dtype(series):
		values = series.astype(int)
		unique_values = set(values.dropna().unique())
		if unique_values.issubset({0, 1}):
			return values
		raise ValueError("Target column contains numeric values outside 0 and 1.")

	normalized = series.astype(str).str.strip().str.lower()
	mapping = {
		"yes": 1,
		"y": 1,
		"true": 1,
		"1": 1,
		"churn": 1,
		"no": 0,
		"n": 0,
		"false": 0,
		"0": 0,
		"not churn": 0,
		"no churn": 0,
	}
	mapped = normalized.map(mapping)
	if mapped.isna().any():
		bad_values = sorted(normalized[mapped.isna()].unique())
		raise ValueError(f"Unable to map target values to binary labels: {bad_values}")
	return mapped.astype(int)


def _build_pipeline(feature_frame: pd.DataFrame) -> Pipeline:
	numeric_cols = feature_frame.select_dtypes(include=["number"]).columns.tolist()
	categorical_cols = [col for col in feature_frame.columns if col not in numeric_cols]

	numeric_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]
	)
	categorical_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("encoder", OneHotEncoder(handle_unknown="ignore")),
		]
	)

	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_transformer, numeric_cols),
			("cat", categorical_transformer, categorical_cols),
		]
	)

	classifier = RandomForestClassifier(
		n_estimators=300,
		max_depth=12,
		min_samples_split=4,
		min_samples_leaf=2,
		random_state=42,
		n_jobs=-1,
	)

	return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


@click.command()
@click.argument("input_filepath", type=click.Path(exists=True, path_type=Path))
@click.argument("model_output_path", type=click.Path(path_type=Path))
@click.option("--target-column", default="Churn", show_default=True, help="Target column name.")
@click.option(
	"--metrics-output-path",
	default="models/metrics.json",
	show_default=True,
	type=click.Path(path_type=Path),
	help="Where to save model evaluation metrics.",
)
def main(input_filepath: Path, model_output_path: Path, target_column: str, metrics_output_path: Path) -> None:
	"""Train a churn prediction model and persist the trained pipeline."""
	logger = logging.getLogger(__name__)
	logger.info("Loading training data from %s", input_filepath)

	df = pd.read_csv(input_filepath)
	if target_column not in df.columns:
		raise ValueError(
			f"Target column '{target_column}' not found. Available columns: {list(df.columns)}"
		)

	X = df.drop(columns=[target_column])
	y = _normalize_target(df[target_column])

	X_train, X_test, y_train, y_test = train_test_split(
		X,
		y,
		test_size=0.2,
		random_state=42,
		stratify=y,
	)

	model = _build_pipeline(X)
	logger.info("Training model")
	model.fit(X_train, y_train)

	y_pred = model.predict(X_test)
	y_proba = model.predict_proba(X_test)[:, 1]

	metrics = {
		"accuracy": float(accuracy_score(y_test, y_pred)),
		"precision": float(precision_score(y_test, y_pred, zero_division=0)),
		"recall": float(recall_score(y_test, y_pred, zero_division=0)),
		"f1": float(f1_score(y_test, y_pred, zero_division=0)),
		"roc_auc": float(roc_auc_score(y_test, y_proba)),
		"target_column": target_column,
		"train_rows": int(len(X_train)),
		"test_rows": int(len(X_test)),
	}

	model_output_path.parent.mkdir(parents=True, exist_ok=True)
	metrics_output_path.parent.mkdir(parents=True, exist_ok=True)

	joblib.dump(model, model_output_path)
	with metrics_output_path.open("w", encoding="utf-8") as f:
		json.dump(metrics, f, indent=2)

	logger.info("Saved trained model to %s", model_output_path)
	logger.info("Saved metrics to %s", metrics_output_path)
	logger.info("Metrics: %s", metrics)


if __name__ == "__main__":
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
	)
	main()
