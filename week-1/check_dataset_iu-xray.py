import os
import pandas as pd

base = r"C:/Users/DELL/Desktop/AI-Based-Medical-Image-Analysis-and-Clinical-Report-Generation-System\dataset/iu_xray/images"

proj = pd.read_csv(f"{base}/indiana_projections.csv")
rep = pd.read_csv(f"{base}/indiana_reports.csv")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

for name, df in [("projections", proj), ("reports", rep)]:
    print("\n==", name, df.shape)
    print(df.columns.tolist())
    print(df.head(3).to_string())
    print(df.isna().sum())

imgs = os.listdir(f"{base}/")
print("\nimages:", len(imgs), imgs[:3])