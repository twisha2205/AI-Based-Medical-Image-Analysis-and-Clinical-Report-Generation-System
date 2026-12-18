from pathlib import Path
import pandas as pd

R = Path(r"C:\Users\DELL\Desktop\AI-Based-Medical-Image-Analysis-and-Clinical-Report-Generation-System\dataset\roco")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 60)

for f in ["train_captions.csv", "train_concepts.csv", "cui_mapping.csv", "license_information.csv"]:
    path = R / f
    if not path.exists():
        print("\nMISSING:", f)
        continue
    df = pd.read_csv(path)
    print("\n==", f, df.shape)
    print(df.columns.tolist())
    print(df.head(3).to_string())
    print(df.isna().sum())