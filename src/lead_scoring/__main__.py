import argparse
import logging

from lead_scoring import eda, load_data, predict, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="lead_scoring")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("load-data", help="load data/leads.csv into PostgreSQL")
    sub.add_parser("eda", help="data quality summary + EDA charts")
    sub.add_parser("train", help="validate, select, evaluate and train the model")
    p = sub.add_parser("predict", help="score leads and write them to lead_scores")
    p.add_argument("--since", help="only score leads created on/after this date (YYYY-MM-DD)")
    p.add_argument("--model-version", help="use a specific model instead of models/latest.joblib")
    sub.add_parser("all", help="load-data -> eda -> train -> predict")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    if args.command in ("load-data", "all"):
        load_data.load_csv_to_postgres()
    if args.command in ("eda", "all"):
        eda.run_eda()
    if args.command in ("train", "all"):
        train.run_training()
    if args.command == "predict":
        predict.run_prediction(since=args.since, model_version=args.model_version)
    elif args.command == "all":
        predict.run_prediction()


if __name__ == "__main__":
    main()
