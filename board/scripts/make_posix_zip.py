import zipfile
from pathlib import Path

root = Path(r"C:\hls\cnn\board\cpu_baseline_ready")
out = Path(r"C:\hls\cnn\board\cpu_baseline_ready.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(root).as_posix())
print("wrote", out, "bytes", out.stat().st_size)
with zipfile.ZipFile(out) as z:
    for n in z.namelist():
        if "samples" in n or n.endswith("test_ref"):
            print(n)
