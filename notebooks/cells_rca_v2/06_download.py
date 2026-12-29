# ==============================================================================
# CELL 5: Pack every generated report, the settings and the scores, and download them.
# ==============================================================================
import glob
import zipfile

target = f"/content/rca_v2_results_{MODEL}.zip"
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob(os.path.join(RUNS, f"*_{MODEL}_*.json")) + glob.glob(os.path.join(os.path.dirname(RUNS), f"summary_{MODEL}.*"))):
        z.write(f, os.path.relpath(f, os.path.dirname(RUNS)))
    print("\n".join(z.namelist()))
try:
    from google.colab import files
    files.download(target)
except ImportError:
    print("saved", target)
