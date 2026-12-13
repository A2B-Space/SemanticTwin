from pathlib import Path
import re

root=Path(__file__).resolve().parents[1]
html=(root/"training.html").read_text(encoding="utf-8")
js=(root/"mlp2-dashboard.js").read_text(encoding="utf-8")
ids=set(re.findall(r'\bid="([^"]+)"',html))
refs=set(re.findall(r"\$\('#([^']+)'\)",js))
missing=sorted(refs-ids)
duplicates=sorted(k for k in ids if len(re.findall(rf'\bid="{re.escape(k)}"',html))>1)
print({"missing_mlp2_dom_ids":missing,"duplicate_dom_ids":duplicates,"html_model_tabs":all(f'id="tab-{m}"' in html for m in ("mlp1","mlp2"))})
raise SystemExit(bool(missing or duplicates))
