"""Quick end-to-end test: simulates exactly what app.py does when Analyze is clicked."""
import tempfile, os
from pathlib import Path
from engine import run_pipeline, render_to_png

src = "test/help_me_ai_project_report.pdf"
with open(src, "rb") as f:
    data = f.read()

# Write to temp file (same as Streamlit does with uploaded files)
with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
    tmp.write(data)
    tmp_path = tmp.name

print(f"[1] Temp PDF: {tmp_path}")

# Run the pipeline
result = run_pipeline(
    file_path=tmp_path,
    query="Extract all decision logic and generate a Mermaid flowchart."
)
print(f"[2] Diagram type : {result['diagram_type']}")
print(f"[2] Diagram valid: {result['is_valid']}")
print(f"[2] Code (first 120): {result['diagram_code'][:120]}")

# Render PNG – same code path as app.py
png_path = tmp_path + "_flowchart.png"
rendered = render_to_png(result["diagram_code"], png_path)
print(f"[3] render_to_png returned: {rendered}")

if rendered and Path(rendered).exists():
    size = len(Path(rendered).read_bytes())
    print(f"[4] ✅ PNG EXISTS: {size:,} bytes — SUCCESS")
else:
    print("[4] ❌ PNG NOT CREATED — FAILURE")

# Cleanup
os.unlink(tmp_path)
if rendered and Path(rendered).exists():
    os.unlink(rendered)
