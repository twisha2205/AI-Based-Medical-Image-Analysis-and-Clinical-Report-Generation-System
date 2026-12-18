import pandas as pd
from pathlib import Path

base = Path(r"C:\Users\DELL\Desktop\AI-Based-Medical-Image-Analysis-and-Clinical-Report-Generation-System")
iu = pd.read_csv(base / "output-iu_xray" / "manifest_iu_xray.csv")
ro = pd.read_csv(base / "output-roco" / "manifest_rocov2.csv")

cols = ["dataset", "patient_id", "study_id", "image_id", "image_path",
        "modality", "findings_labels", "report_path", "report_available"]
combined = pd.concat([iu[cols], ro[cols]], ignore_index=True)
combined.to_csv(base / "manifest_combined.csv", index=False)
print(combined["dataset"].value_counts())