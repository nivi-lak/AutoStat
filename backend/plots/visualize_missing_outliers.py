import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import missingno as msno
import os

PLOTS_DIR = os.path.join(os.path.dirname(__file__))

def visualize_missing_values(df, stage="before"):
    plt.figure(figsize=(10, 6))
    msno.matrix(df)
    plt.title(f"Missing Values Matrix ({stage})")
    plt.savefig(os.path.join(PLOTS_DIR, f"missing_matrix_{stage}.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    msno.heatmap(df)
    plt.title(f"Missing Values Heatmap ({stage})")
    plt.savefig(os.path.join(PLOTS_DIR, f"missing_heatmap_{stage}.png"))
    plt.close()

def visualize_outliers(df, stage="before"):
    numeric_cols = df.select_dtypes(include=['number']).columns
    for col in numeric_cols:
        col_data = df[col].dropna()
        # Skip columns with all-NaN or less than 2 unique values
        if col_data.empty or col_data.nunique() < 2:
            print(f"[INFO] Skipping boxplot for column '{col}' (not enough data or only one unique value)")
            continue
        plt.figure(figsize=(8, 4))
        sns.boxplot(x=col_data)
        plt.title(f"Boxplot of {col} ({stage})")
        plt.savefig(os.path.join(PLOTS_DIR, f"boxplot_{col}_{stage}.png"))
        plt.close()
    # Pairplot for all numeric columns, excluding all-NA columns
    if len(numeric_cols) > 1:
        # Exclude columns that are all-NA
        valid_numeric_cols = [col for col in numeric_cols if not df[col].isna().all()]
        if len(valid_numeric_cols) > 1:
            pairplot_data = df[valid_numeric_cols].dropna()
            print("[DEBUG] Pairplot data shape:", pairplot_data.shape)
            print("[DEBUG] Numeric columns:", list(valid_numeric_cols))
            print("[DEBUG] Unique values per column:", {col: df[col].nunique() for col in valid_numeric_cols})
            if pairplot_data.empty:
                print("[DEBUG] Pairplot data is empty after dropna(). No plot will be generated.")
            else:
                sns.pairplot(pairplot_data)
                plt.suptitle(f"Pairplot ({stage})", y=1.02)
                plt.savefig(os.path.join(PLOTS_DIR, f"pairplot_{stage}.png"))
                plt.close()
        else:
            print("[DEBUG] Not enough valid numeric columns for pairplot after excluding all-NA columns.")

def main(csv_path_before, csv_path_after=None):
    df_before = pd.read_csv(csv_path_before)
    visualize_missing_values(df_before, stage="before")
    visualize_outliers(df_before, stage="before")
    if csv_path_after:
        df_after = pd.read_csv(csv_path_after)
        visualize_missing_values(df_after, stage="after")
        visualize_outliers(df_after, stage="after")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Visualize missing values and outliers before and after cleaning.")
    parser.add_argument("--before", required=True, help="Path to CSV before cleaning")
    parser.add_argument("--after", required=False, help="Path to CSV after cleaning")
    args = parser.parse_args()
    main(args.before, args.after) 