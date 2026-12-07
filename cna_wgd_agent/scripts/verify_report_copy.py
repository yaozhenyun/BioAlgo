"""Check links and decode images in the separately regenerated legacy report."""
import html
import json
from pathlib import Path
import re
from PIL import Image

root = Path(__file__).resolve().parents[1]
out = root / 'runs/wsl_migration_20260921'
report = out / 'legacy_report/report.html'
links = [html.unescape(value) for value in re.findall(r'(?:href|src)=[\"\x27]([^\"\x27]+)', report.read_text())]
local = [value for value in links if not value.startswith(('https://', 'http://', '#'))]
assert all((report.parent / value).resolve().is_file() for value in local)
images = list((report.parent / 'figures').glob('*.png'))
assert len(images) == 4
for path in images:
    with Image.open(path) as image:
        image.verify()
result = {'report': str(report), 'local_links_checked': len(local), 'pngs_decoded': len(images)}
(out / 'legacy_report_verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
