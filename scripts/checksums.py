"""Hash every published L40S metadata artifact relative to the repository root."""
import hashlib
from pathlib import Path

root = Path('reports/offline-l40s')
files = sorted(p for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
(root / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in files))
print(f'Hashed {len(files)} published files')
