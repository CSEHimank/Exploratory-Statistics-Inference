# Exploratory-Statistics-Inference
Plot sactter trends,boxplots identifying skewness, and run ANOVA verification studies.
1. Main Script (eda_inference.py)

2. import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def validate_dataframe(df: pd.DataFrame, required_cols: list) -> None:
    """Validates DataFrame existence, required columns, and non-empty state."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input must be a non-empty pandas DataFrame.")
    
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def plot_scatter_trend(df: pd.DataFrame, x_col: str, y_col: str, save_path: str = "scatter_trend.png") -> None:
    """Plots a scatter trend with a linear regression fit."""
    validate_dataframe(df, [x_col, y_col])
    if not (pd.api.types.is_numeric_dtype(df[x_col]) and pd.api.types.is_numeric_dtype(df[y_col])):
        raise TypeError(f"Both '{x_col}' and '{y_col}' must be numeric.")

    plt.figure(figsize=(8, 5))
    sns.regplot(data=df, x=x_col, y=y_col, scatter_kws={"alpha": 0.6}, line_kws={"color": "red"})
    plt.title(f"Scatter Trend: {x_col} vs {y_col}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_skewness_boxplot(df: pd.DataFrame, num_col: str, save_path: str = "skewness_boxplot.png") -> float:
    """Plots a boxplot to visualize skewness and returns the skewness score."""
    validate_dataframe(df, [num_col])
    if not pd.api.types.is_numeric_dtype(df[num_col]):
        raise TypeError(f"Column '{num_col}' must be numeric.")

    skew_val = float(df[num_col].skew())
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=df[num_col], color="skyblue")
    plt.title(f"Boxplot of {num_col} (Skewness: {skew_val:.2f})")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return skew_val

def run_anova_study(df: pd.DataFrame, cat_col: str, num_col: str) -> dict:
    """Runs a one-way ANOVA test across categories of a continuous variable."""
    validate_dataframe(df, [cat_col, num_col])
    if not pd.api.types.is_numeric_dtype(df[num_col]):
        raise TypeError(f"Target column '{num_col}' must be numeric.")

    clean_df = df[[cat_col, num_col]].dropna()
    groups = [group[num_col].values for _, group in clean_df.groupby(cat_col)]
    
    if len(groups) < 2:
        raise ValueError(f"ANOVA requires at least 2 distinct groups in '{cat_col}'.")

    f_stat, p_val = stats.f_oneway(*groups)
    return {
        "f_statistic": float(f_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.05)
    }

if __name__ == "__main__":
    # Sample synthetic dataset
    np.random.seed(42)
    sample_df = pd.DataFrame({
        "category": np.random.choice(["A", "B", "C"], size=150),
        "feature_x": np.random.normal(50, 10, size=150),
        "target_y": np.random.exponential(scale=20, size=150)
    })
    sample_df.loc[sample_df["category"] == "C", "target_y"] += 15

    plot_scatter_trend(sample_df, "feature_x", "target_y")
    skew = plot_skewness_boxplot(sample_df, "target_y")
    anova_res = run_anova_study(sample_df, "category", "target_y")
    print(f"Skewness: {skew:.2f} | ANOVA Results: {anova_res}")


Automated Tests (test_eda_inference.py)

import pytest
import pandas as pd
from eda_inference import validate_dataframe, plot_skewness_boxplot, run_anova_study

def test_validate_dataframe_empty():
    with pytest.raises(ValueError, match="non-empty"):
        validate_dataframe(pd.DataFrame(), ["col_a"])

def test_validate_dataframe_missing_col():
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataframe(df, ["a", "b"])

def test_skewness_boxplot_output(tmp_path):
    df = pd.DataFrame({"val": [1, 2, 2, 3, 100]})
    out_file = tmp_path / "box.png"
    skew = plot_skewness_boxplot(df, "val", save_path=str(out_file))
    assert skew > 0
    assert out_file.exists()

def test_anova_study_significant():
    df = pd.DataFrame({
        "group": ["G1"]*10 + ["G2"]*10,
        "score": [10]*10 + [50]*10
    })
    res = run_anova_study(df, "group", "score")
    assert res["significant"] is True
    assert res["p_value"] < 0.05
