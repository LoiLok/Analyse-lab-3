"""Чтение исходных файлов UCI Adult и CSV."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num",
           "marital_status", "occupation", "relationship", "race", "sex",
           "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
NUMERIC = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]


def load_data(path=None):
    if path:
        df = pd.read_csv(path, skipinitialspace=True)
    else:
        frames = [pd.read_csv(BASE / f, names=COLUMNS, skipinitialspace=True,
                              comment="|", skip_blank_lines=True)
                  for f in ("adult.data", "adult.test")]
        df = pd.concat(frames, ignore_index=True)
    labels = df.pop("income").astype(str).str.strip().str.rstrip(".")
    if not labels.isin(["<=50K", ">50K"]).all():
        raise ValueError("Unknown income label")
    for col in df.columns:
        if col in NUMERIC:
            df[col] = pd.to_numeric(df[col], errors="raise")
        else:
            df[col] = df[col].fillna("?").astype(str).str.strip()
    if df.isna().any().any():
        raise ValueError("Missing numeric values")
    return df, (labels == ">50K").astype(int).to_numpy()


if __name__ == "__main__":
    X, y = load_data()
    X["income"] = [">50K" if v else "<=50K" for v in y]
    X.to_csv(BASE / "census_income.csv", index=False, encoding="utf-8")
    print(len(X))
