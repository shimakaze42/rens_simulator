"""Bundle static/ into one self-contained index.html (CSS + JS inlined).

Private Hugging Face Static Spaces serve the page itself but may refuse the
separate .css/.js requests it makes, which leaves an unstyled page with no
behaviour. A single file avoids that. Models and transformers.js still load
from their public hosts at run time.

    python tools/build_single.py OUT_DIR
"""
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "static"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
out.mkdir(parents=True, exist_ok=True)

html = (root / "index.html").read_text(encoding="utf-8")
css = (root / "style.css").read_text(encoding="utf-8")
app = (root / "app.js").read_text(encoding="utf-8")
local = (root / "local.js").read_text(encoding="utf-8")
logjs = (root / "log.js").read_text(encoding="utf-8")
local = re.sub(r"^export\s+", "", local, flags=re.M)

def safe(js: str) -> str:
    return js.replace("</script", "<\\/script")

html = html.replace('<script src="log.js"></script>', f"<script>\n{logjs}\n</script>")
html = html.replace('<link rel="stylesheet" href="style.css" />', f"<style>\n{css}\n</style>")
html = html.replace('<script type="module" src="local.js"></script>',
                    f'<script type="module">\n{safe(local)}\n</script>')
html = html.replace('<script src="app.js"></script>', f"<script>\n{safe(app)}\n</script>")
assert 'href="style.css"' not in html and 'src="log.js"' not in html and 'src="app.js"' not in html and 'src="local.js"' not in html
(out / "index.html").write_text(html, encoding="utf-8")
import shutil
for f in (root / "pwa").iterdir():
    shutil.copy(f, out / f.name)
(out / ".nojekyll").write_text("")
print(out / "index.html", len(html) // 1024, "KB")
