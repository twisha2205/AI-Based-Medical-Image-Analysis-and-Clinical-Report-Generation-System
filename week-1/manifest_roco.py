from pathlib import Path
import re
import pandas as pd

R = Path(r"C:\Users\DELL\Desktop\AI-Based-Medical-Image-Analysis-and-Clinical-Report-Generation-System\dataset\roco")
OUT = Path(__file__).resolve().parent.parent / "output-roco"  
OUT.mkdir(parents=True, exist_ok=True)

cui_map = pd.read_csv(R / "cui_mapping.csv").set_index("CUI")["Canonical name"].to_dict()
lic = pd.read_csv(R / "license_information.csv")

def parse_cuis(x):
    return re.findall(r"C\d{7}", str(x)) if pd.notna(x) else []

def modality(names, caption):
    t = " ".join(names).lower()
    c = str(caption).lower()
    rules = [("CT", ["computed tomography", "ct scan"]),
             ("MRI", ["magnetic resonance", "mri"]),
             ("Ultrasound", ["ultraso", "sonograph"]),
             ("Angiography", ["angiogra"]),
             ("X-ray", ["x-ray", "radiograph"]),
             ("Nuclear/PET", ["positron", "scintigra", "pet"])]
    for label, keys in rules:
        if any(k in t for k in keys):
            return label, "concepts"
    for label, keys in rules:
        if any(re.search(rf"\b{re.escape(k)}\b", c) for k in keys):
            return label, "caption"
    return "Unknown", "none"

def lic_type(a):
    m = re.match(r"(CC BY(?:-[A-Z]{2})*|CC0|Public Domain)", str(a))
    return m.group(1) if m else "Other/unknown"

frames = []
for s in ["train", "valid", "test"]:
    cap = pd.read_csv(R / f"{s}_captions.csv")
    con = pd.read_csv(R / f"{s}_concepts.csv")
    m = cap.merge(con, on="ID", how="outer", indicator="cc")
    m["split"] = s
    frames.append(m)
m = pd.concat(frames, ignore_index=True)
m = m.merge(lic, on="ID", how="outer", indicator="lic")
m["split"] = m["split"].fillna(m["ID"].str.extract(r"_(train|valid|test)_")[0])

m["cui_list"] = m["CUIs"].apply(parse_cuis)
m["concept_names"] = m["cui_list"].apply(lambda l: [cui_map.get(c, c) for c in l])
mod = m.apply(lambda r: modality(r["concept_names"], r["Caption"]), axis=1)
m["modality"] = [x[0] for x in mod]
m["modality_source"] = [x[1] for x in mod]

m["report_path"] = m["split"].apply(lambda s: str(R / f"{s}_captions.csv"))

def img_path(r):
    s = r["split"]
    return str(R / f"{s}_images" / f"{s}_images" / f"{r['ID']}.jpg")


manifest = pd.DataFrame({
    "dataset": "rocov2",
    "patient_id": "NA",
    "study_id": "NA",
    "source_article_id": m["PMCID"],
    "image_id": m["ID"],
    "split": m["split"],
    "image_path": m.apply(img_path, axis=1),
    "modality": m["modality"],
    "modality_source": m["modality_source"],
    "findings_labels": m["concept_names"].apply(lambda l: ";".join(l)),
    "cuis": m["CUIs"],
    "caption_text": m["Caption"],
    "report_path": m["report_path"],
    "report_available": m["Caption"].fillna("").str.strip().str.len().gt(0),
    "licence_type": m["Attribution"].apply(lic_type),
    "licence_text": m["Attribution"],
    "in_captions": m["cc"] != "right_only",
    "in_concepts": m["cc"] != "left_only",
    "in_licence_file": m["lic"] != "left_only",
})
manifest["image_exists"] = manifest["image_path"].apply(lambda p: Path(p).exists())
manifest.to_csv(OUT / "manifest_rocov2.csv", index=False)

bad = manifest[~(manifest.in_captions & manifest.in_concepts & manifest.in_licence_file & manifest.report_available)].copy()
def reason(r):
    out = []
    if not r.in_captions: out.append("no caption row")
    if not r.in_concepts: out.append("no concepts row")
    if not r.in_licence_file: out.append("no licence row")
    if r.in_captions and not r.report_available: out.append("empty caption")
    return "; ".join(out)
bad["reason"] = bad.apply(reason, axis=1)
bad.to_csv(OUT / "unmatched_records_rocov2.csv", index=False)

print("Manifest rows:", len(manifest))
print("Rows per split:\n", manifest["split"].value_counts())
print("Unmatched/problem rows:", len(bad))
print("Duplicate IDs:", manifest["image_id"].duplicated().sum())
print("Empty captions:", (~manifest["report_available"]).sum())
print("Rows with no concept labels:", (manifest["findings_labels"] == "").sum())
print("Unique source articles:", manifest["source_article_id"].nunique())
print("Image files found on disk:", manifest["image_exists"].sum())
print("\nModality counts:\n", manifest["modality"].value_counts())
print("\nModality source:\n", manifest["modality_source"].value_counts())
print("\nLicence types:\n", manifest["licence_type"].value_counts())
print("\nTop concepts:\n", m["concept_names"].explode().value_counts().head(15))