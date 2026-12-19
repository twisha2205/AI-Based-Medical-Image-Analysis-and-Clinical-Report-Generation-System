from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\DELL\Desktop\AI-Based-Medical-Image-Analysis-and-Clinical-Report-Generation-System\dataset\iu_xray")
CSV_DIR = ROOT                      
IMG_DIR = ROOT / "images" / "images_normalized"
OUT = Path(__file__).resolve().parent / "output"
(OUT / "reports").mkdir(parents=True, exist_ok=True)

proj = pd.read_csv(CSV_DIR / "indiana_projections.csv")
rep = pd.read_csv(CSV_DIR / "indiana_reports.csv")

# 1. write one report text file per uid
def build_text(r):
    parts = [f"{c.upper()}: {r[c]}" for c in
             ["indication", "comparison", "findings", "impression"] if pd.notna(r[c])]
    return "\n".join(parts)

rep["report_text"] = rep.apply(build_text, axis=1)
rep["report_path"] = rep["uid"].apply(lambda u: str(OUT / "reports" / f"{u}.txt"))
for _, r in rep.iterrows():
    Path(r["report_path"]).write_text(r["report_text"], encoding="utf-8")

# 2. join images to reports (outer join shows unmatched on both sides)
m = proj.merge(
    rep[["uid", "MeSH", "Problems", "findings", "impression", "report_text", "report_path"]],
    on="uid", how="outer", indicator=True)

# 3. build the manifest
manifest = pd.DataFrame({
    "dataset": "iu_xray",
    "patient_id": m["uid"],         # IU gives no separate patient ID; uid is the closest
    "study_id": m["uid"],
    "image_id": m["filename"],
    "image_path": m["filename"].apply(lambda f: str(IMG_DIR / f) if pd.notna(f) else None),
    "modality": "Chest X-ray",
    "view": m["projection"],
    "findings_labels": m["Problems"],
    "mesh_terms": m["MeSH"],
    "findings_text": m["findings"],
    "impression_text": m["impression"],
    "report_path": m["report_path"],
    "report_available": (m["_merge"] != "left_only") & m["report_text"].fillna("").str.len().gt(0),
    "image_listed": m["_merge"] != "right_only",
})
manifest["image_exists"] = manifest["image_path"].apply(
    lambda p: Path(p).exists() if isinstance(p, str) else False)
manifest.to_csv(OUT / "manifest_iu_xray.csv", index=False)

# 4. unmatched records
um = manifest[(~manifest["report_available"]) | (~manifest["image_listed"])].copy()
um["reason"] = um.apply(
    lambda r: "report with no image listed" if not r["image_listed"]
    else "image with no report", axis=1)
um.to_csv(OUT / "unmatched_records_iu_xray.csv", index=False)

# 5. audit summary
print("Manifest rows:", len(manifest))
print("Unique uids in reports:", rep["uid"].nunique())
print("Unique uids in projections:", proj["uid"].nunique())
print("Images listed:", proj["filename"].nunique(), "| duplicate filenames:", proj["filename"].duplicated().sum())
print("Duplicate report uids:", rep["uid"].duplicated().sum())
print("Images with no report:", (m["_merge"] == "left_only").sum())
print("Reports with no image:", (m["_merge"] == "right_only").sum())
print("Empty findings:", rep["findings"].isna().sum(), "| empty impression:", rep["impression"].isna().sum())
print("Image files found on disk:", manifest["image_exists"].sum())
print("\nTop problem labels:")
print(rep["Problems"].str.split(";").explode().str.strip().value_counts().head(15))
print("\nView counts:\n", proj["projection"].value_counts())
