"""Small synthetic fixture tests extraction logic, not DFT/model accuracy."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class ExtractionChecks(unittest.TestCase):
    def test_formula_supercells_and_identity_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'experimental/.original').mkdir()
            data = root/'data/mptrj'
            data.mkdir(parents=True)
            script = root/'experimental/data/extract_mptrj_materials.py'
            shutil.copyfile(Path(__file__).with_name(script.name), script)
            raw = {}
            for index, symbols in enumerate([
                    ['Sr','Mn','O','O','O'], ['La','Mn','O','O','O']*2,
                    ['Cs','Pb','I','I','I'], ['Sr','Mn','O','O']]):
                raw[f'mp-{index}'] = {f'mp-{100+index}-0-1': dict(
                    structure=dict(sites=[dict(species=[dict(element=e,occu=1)]) for e in symbols]),
                    energy_per_atom=-1., magmom=None)}
            (data/'MPtrj_2022.9_full.json').write_text(json.dumps(raw))
            subprocess.run([sys.executable, str(script)], check=True, capture_output=True)
            rows = [json.loads(line) for line in (data/'three_materials.jsonl').read_text().splitlines()]
            self.assertEqual({r['formula'] for r in rows}, {'SrMnO3','LaMnO3','CsPbI3'})
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]['task_id'], 'mp-101')
            self.assertEqual(rows[1]['raw'], raw['mp-1']['mp-101-0-1'])
            manifest = json.loads((data/'selection_manifest.json').read_text())
            self.assertEqual(manifest['materials']['LaMnO3']['frames'], 1)


if __name__ == '__main__':
    unittest.main()
