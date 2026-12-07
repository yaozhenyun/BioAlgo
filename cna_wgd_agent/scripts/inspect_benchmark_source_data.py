"""Inventory verified publisher Source Data without executing or extracting files."""
import csv
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
import xml.etree.ElementTree as ET

from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/paper_assets'
ARCHIVE = BASE / '41467_2026_77500_MOESM4_ESM.zip'


def main():
    receipt = json.loads(ARCHIVE.with_suffix('.zip.source.json').read_text())
    digest = sha256(ARCHIVE)
    if receipt['status'] != 'verified' or receipt['sha256'] != digest:
        raise ValueError('Verified publisher Source Data required')
    records = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = PurePosixPath(member.filename)
            record = {'name': member.filename, 'bytes': member.file_size}
            if name.suffix.lower() in {'.csv', '.tsv', '.txt'} and member.file_size <= 64 * 1024**2:
                with archive.open(member) as stream:
                    text = io.TextIOWrapper(stream, encoding='utf-8-sig', errors='replace')
                    if name.suffix.lower() == '.txt':
                        record['text_prefix'] = text.read(12000)
                    else:
                        rows = csv.reader(text, delimiter='\t' if name.suffix.lower() == '.tsv' else ',')
                        preview, n_rows, widths = [], 0, set()
                        for row in rows:
                            n_rows += 1
                            widths.add(len(row))
                            if n_rows <= 4:
                                preview.append([cell[:300] for cell in row[:40]])
                        record.update(rows_including_header=n_rows, column_counts=sorted(widths), preview=preview)
            elif name.suffix.lower() == '.xlsx' and member.file_size <= 64 * 1024**2:
                # Read only workbook metadata; do not evaluate formulas or macros.
                with zipfile.ZipFile(io.BytesIO(archive.read(member))) as workbook:
                    info = workbook.getinfo('xl/workbook.xml')
                    if info.file_size > 1024**2:
                        raise ValueError('Unexpectedly large workbook metadata')
                    tree = ET.fromstring(workbook.read(info))
                    record['sheets'] = [node.attrib for node in tree.iter()
                                        if node.tag.rsplit('}', 1)[-1] == 'sheet']
            records.append(record)
    out = BASE / 'source_data_inspection.json'
    if out.exists():
        raise ValueError('Prior inspection exists; preserve it')
    result = {'status': 'inspected', 'source_sha256': digest, 'source_url': receipt['source_url'],
              'scope': 'Archive inventory and bounded table previews only; no data is promoted to truth',
              'files': records}
    write_json(out, result)
    print(json.dumps({'status': result['status'], 'source_sha256': digest,
                      'files': [{'name': r['name'], 'bytes': r['bytes'],
                                 'sheets': [s.get('name') for s in r.get('sheets', [])]}
                                for r in records]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
