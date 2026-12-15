"""Download the three public syllabus PDFs used in this lab into docs/."""
import os
import urllib.request

DOCS = {
    "dbatu_cse_syllabus_2023.pdf": "https://dbatu.ac.in/wp-content/uploads/2023/08/Syllabus-for-Computer-Science-Design-2023-24.pdf",
    "gbu_btech_cse_syllabus_2023.pdf": "https://www.gbu.ac.in/Content/gbudata/schools/USICT/BTech_CSE_SF_Syll_June2023.pdf",
    "pondicherry_btech_cse_syllabus_2023.pdf": "https://www.pondiuni.edu.in/wp-content/uploads/2023/11/Syllabus_Affiliated_Eng_B.Tech_Computer-Science-Engineering-2023-24Revisedon01102024.pdf",
}
os.makedirs("docs", exist_ok=True)
for name, url in DOCS.items():
    path = os.path.join("docs", name)
    if not os.path.exists(path):
        print("downloading", name)
        urllib.request.urlretrieve(url, path)
print("docs ready")
