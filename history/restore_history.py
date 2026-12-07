from pathlib import Path
import hashlib

root=Path(__file__).resolve().parent
parts=[root/'parts'/f'full-history.bundle.part{i:03d}' for i in range(12)]
data=b''.join(p.read_bytes() for p in parts)
digest=hashlib.sha256(data).hexdigest()
if digest!='7bcaacc7588d23e680f19edd3c99d59437a8dc7201579edde3014e970c002cc8':
    raise RuntimeError('History checksum mismatch; do not use incomplete archive')
target=root/'full-history.bundle'
if target.exists() and target.read_bytes()!=data:
    raise RuntimeError('Refusing to overwrite an unrelated existing bundle')
target.write_bytes(data)
print(f'Verified complete original history: {target}')
