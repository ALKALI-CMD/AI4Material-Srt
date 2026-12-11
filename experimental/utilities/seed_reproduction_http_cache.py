"""Seed project-owned pip cache with compatible, exact-version cached wheels.

Only reads old package-download cache; never uses installed site-packages in
the new interpreter. Pip still validates the requested wheel hashes. Existing
destination entries are preserved, including the active download's cache.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from email.parser import BytesParser
from packaging.tags import sys_tags,parse_tag
from packaging.utils import canonicalize_name
import hashlib,json,os,shutil,zipfile
ROOT=Path('/GenSIvePFS/users/yzhding/srt')
OUT=ROOT/'.reproduction/clean_20261118'
lock=json.loads((OUT/'protocol.json').read_text())['installed_versions']
tags=set(sys_tags());source=Path('/root/.cache/pip/http-v2');dest=OUT/'cache/http-v2'
records=[]
for body in source.rglob('*.body'):
 with body.open('rb') as stream:
  if stream.read(4)!=b'PK\x03\x04':continue
 try:
  with zipfile.ZipFile(body) as z:
   names=z.namelist();metas=[n for n in names if n.endswith('.dist-info/METADATA')]
   wheels=[n for n in names if n.endswith('.dist-info/WHEEL')]
   if len(metas)!=1 or len(wheels)!=1:continue
   meta=BytesParser().parsebytes(z.read(metas[0]));wheel=BytesParser().parsebytes(z.read(wheels[0]))
   name=canonicalize_name(meta['Name']);version=meta['Version']
   if lock.get(name)!=version or name in ['torch','chgnet','ase','certifi','charset-normalizer']:continue
   compatible=any(tags&parse_tag(t) for t in wheel.get_all('Tag',[]))
   if not compatible:continue
 except (zipfile.BadZipFile,KeyError):continue
 metadata=body.with_suffix('')
 if not metadata.exists():continue
 targets=[dest/p.relative_to(source) for p in [body,metadata]]
 if any(p.exists() for p in targets):continue
 proofs={}
 for old,new in zip([body,metadata],targets):
  new.parent.mkdir(parents=True,exist_ok=True)
  temp=new.with_name(new.name+'.seed-copy');shutil.copy2(old,temp)
  digest=hashlib.sha256(temp.read_bytes()).hexdigest()
  # Do not replace an entry created by the active pip worker meanwhile.
  try:os.link(temp,new)
  except FileExistsError:pass
  finally:temp.unlink()
  proofs[str(new.relative_to(OUT))]=digest
 records.append(dict(name=name,version=version,bytes=body.stat().st_size,cache_sha256=proofs))
proof=dict(source='Existing HTTP package-download cache, filtered by exact locked version and Python/platform wheel tags.',
           source_packages=len(records),body_bytes=sum(r['bytes'] for r in records),records=records,
           limits='Cache reuse is not a fresh network download. Independent installation, isolated import paths and prediction replay remain required.')
with (OUT/'cache_seed_receipt.json').open('x') as stream:json.dump(proof,stream,indent=2)
print(json.dumps({k:v for k,v in proof.items() if k!='records'}))
