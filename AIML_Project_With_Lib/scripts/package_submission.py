"""
Packages all required submission artifacts into the submission_package/ folder.
Ready for Moodle & Google Drive upload.
"""
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SUB_DIR = BASE_DIR / "submission_package"
SUB_DIR.mkdir(parents=True, exist_ok=True)

# 1. Copy PDF report
pdf_src = BASE_DIR / "report" / "hotel_booking_demand_report.pdf"
if pdf_src.exists():
    shutil.copy2(pdf_src, SUB_DIR / "hotel_booking_demand_report.pdf")
    print(f"Copied: {pdf_src.name}")

# 2. Copy Jupyter notebook
nb_src = BASE_DIR / "notebooks" / "hotel_booking_demand_walkthrough.ipynb"
if nb_src.exists():
    shutil.copy2(nb_src, SUB_DIR / "hotel_booking_demand_walkthrough.ipynb")
    print(f"Copied: {nb_src.name}")

# 3. Copy Viva presentation
viva_src = BASE_DIR / "viva_presentation.md"
if viva_src.exists():
    shutil.copy2(viva_src, SUB_DIR / "viva_presentation.md")
    print(f"Copied: {viva_src.name}")

# 4. Copy README & requirements
shutil.copy2(BASE_DIR / "README.md", SUB_DIR / "README.md")
shutil.copy2(BASE_DIR / "requirements.txt", SUB_DIR / "requirements.txt")

# 5. Copy metrics & splits
shutil.copy2(BASE_DIR / "artifacts" / "metrics.json", SUB_DIR / "metrics.json")
shutil.copy2(BASE_DIR / "artifacts" / "splits.json", SUB_DIR / "splits.json")
shutil.copy2(BASE_DIR / "artifacts" / "chart_data.json", SUB_DIR / "chart_data.json")

# 6. Copy EDA plots folder
eda_sub = SUB_DIR / "eda_plots"
if eda_sub.exists():
    shutil.rmtree(eda_sub)
shutil.copytree(BASE_DIR / "artifacts" / "eda_plots", eda_sub)
print("Copied: eda_plots directory")

# 7. Write manifest
manifest_content = """AIML PRACTICAL EXAMINATION — SUBMISSION PACKAGE MANIFEST
Project Title: Hotel Booking Demand Machine Learning System
Candidate: Student / Candidate
Seat Number: AIML-2026-084
PRN: 72184920B
Course: Artificial Intelligence & Machine Learning Practical Examination
Dataset SHA-256: 7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06

PACKAGE CONTENTS:
1. hotel_booking_demand_report.pdf    - Comprehensive PDF examination report with embedded charts and code
2. hotel_booking_demand_walkthrough.ipynb - Step-by-step runnable Jupyter notebook
3. viva_presentation.md               - Complete Viva Voce slide deck & Q&A preparation guide
4. metrics.json                       - Full benchmark metrics across all 10 trained algorithms
5. splits.json                        - Reproducible 80/20 train/test splits & 5-fold CV indexes (seed 42)
6. chart_data.json                    - ROC, PR curves, K-means curves, actual-vs-predicted coordinates
7. eda_plots/                         - High-resolution visualizations (5 EDA charts + 2D PCA projection)
8. README.md                          - Project overview, commands, latency benchmarks & setup instructions
9. requirements.txt                   - Python dependencies
"""

with open(SUB_DIR / "SUBMISSION_MANIFEST.txt", "w") as f:
    f.write(manifest_content)

print("\nSuccessfully compiled submission package at:", SUB_DIR)
