import logging
from pathlib import Path
from typing import Optional

import click
import joblib
import pandas as pd


@click.command()
@click.argument("input_filepath", type=click.Path(exists=True, path_type=Path))
@click.argument("model_input_path", type=click.Path(exists=True, path_type=Path))
@click.argument("predictions_output_path", type=click.Path(path_type=Path))
@click.option(
	"--id-column",
	default=None,
	help="Optional identifier column to keep in the predictions output.",
)
def main(
	input_filepath: Path,
	model_input_path: Path,
	predictions_output_path: Path,
	id_column: Optional[str],
) -> None:
	"""Generate churn predictions using a saved training pipeline."""
	logger = logging.getLogger(__name__)
	logger.info("Loading input data from %s", input_filepath)
	df = pd.read_csv(input_filepath)

	logger.info("Loading model from %s", model_input_path)
	model = joblib.load(model_input_path)

	pred_labels = model.predict(df)
	pred_probabilities = model.predict_proba(df)[:, 1]

	output_df = pd.DataFrame(
		{
			"prediction": pred_labels,
			"churn_probability": pred_probabilities,
		}
	)

	if id_column:
		if id_column not in df.columns:
			raise ValueError(
				f"id-column '{id_column}' not found. Available columns: {list(df.columns)}"
			)
		output_df.insert(0, id_column, df[id_column])

	predictions_output_path.parent.mkdir(parents=True, exist_ok=True)
	output_df.to_csv(predictions_output_path, index=False)
	logger.info("Saved predictions to %s", predictions_output_path)


if __name__ == "__main__":
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
	)
	main()
