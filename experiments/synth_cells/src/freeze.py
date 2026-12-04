from pathlib import Path
import hashlib,json,datetime
R=Path(__file__).resolve().parents[1]
assert not (R/'freeze.json').exists()
paths=[R/'SPEC.md',R/'configs/config.json']+sorted((R/'src').glob('*.py'))
f=dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
(R/'freeze.json').write_text(json.dumps(f,indent=2));print('FROZEN',f['frozen_utc'],len(paths))
