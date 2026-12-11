"""Download pinned public SSSP archives, verify checksums, extract data only."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import time
import requests

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/external/sssp_1_3_0'
ELEMENTS=dict(PBE=['Sr','Mn','O','La','Cs','Pb','I'],PBEsol=['Sr','Mn','O'])


def checksum(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def download_ranges(entry,temporary):
    """Append only validated complete byte ranges; retain a failed partial file."""
    size=entry['size'];offset=temporary.stat().st_size if temporary.exists() else 0
    if offset>size:raise ValueError('Partial file is larger than source')
    while offset<size:
        end=min(offset+4*1024*1024-1,size-1)
        for attempt in range(4):
            try:
                reply=requests.get(entry['links']['content'],headers={'Range':f'bytes={offset}-{end}'},timeout=(20,60))
                reply.raise_for_status()
                expected=f'bytes {offset}-{end}/{size}'
                if not (reply.status_code==206 and reply.headers.get('Content-Range')==expected) and not (reply.status_code==200 and offset==0 and end==size-1):
                    raise ValueError('Server did not return the requested byte range')
                if len(reply.content)!=end-offset+1:raise ValueError('Short byte range')
                with temporary.open('ab') as stream:stream.write(reply.content)
                offset=end+1
                print(json.dumps(dict(file=entry['key'],bytes_verified_by_range=offset,total=size)),flush=True)
                break
            except Exception:
                if attempt==3:raise
                time.sleep(2*(attempt+1))


def main():
    record=json.loads((OUT/'record.json').read_text())
    entries=record['files']['entries']
    if not isinstance(entries,dict):entries={f['key']:f for f in entries}
    sources={};selected={}
    for functional,elements in ELEMENTS.items():
        prefix=f'SSSP_1.3.0_{functional}_efficiency'
        for suffix in ['.json','.tar.gz']:
            name=prefix+suffix;entry=entries[name];path=OUT/name
            if not path.exists():
                temporary=OUT/(name+'.partial')
                download_ranges(entry,temporary)
                if temporary.stat().st_size!=entry['size'] or checksum(temporary,'md5')!=entry['checksum'].split(':',1)[1]:
                    raise ValueError('Download checksum/size mismatch: '+name)
                temporary.rename(path)
            if path.stat().st_size!=entry['size'] or checksum(path,'md5')!=entry['checksum'].split(':',1)[1]:
                raise ValueError('Existing file checksum/size mismatch: '+name)
            sources[name]=dict(url=entry['links']['content'],md5=checksum(path,'md5'),sha256=checksum(path),bytes=path.stat().st_size)
            print(json.dumps(dict(downloaded=name,bytes=path.stat().st_size)),flush=True)
        metadata=json.loads((OUT/(prefix+'.json')).read_text())
        selected[functional]={}
        directory=OUT/functional;directory.mkdir(exist_ok=True)
        with tarfile.open(OUT/(prefix+'.tar.gz'),'r:gz') as archive:
            members={}
            for member in archive.getmembers():
                p=PurePosixPath(member.name)
                if p.is_absolute() or '..' in p.parts or member.issym() or member.islnk():
                    raise ValueError('Unsafe archive entry')
                if member.isfile():members[p.name]=member
            for element in elements:
                info=metadata[element];name=info['filename']
                if PurePosixPath(name).name!=name:raise ValueError('Unexpected pseudopotential path')
                data=archive.extractfile(members[name]).read()
                actual=hashlib.md5(data).hexdigest()
                if actual!=info['md5']:raise ValueError('Element pseudopotential checksum mismatch')
                target=directory/name
                if target.exists() and target.read_bytes()!=data:raise ValueError('Existing selected pseudo changed')
                if not target.exists():target.write_bytes(data)
                selected[functional][element]=dict(metadata=info,path=str(target.relative_to(ROOT)),sha256=hashlib.sha256(data).hexdigest())
        (OUT/(functional+'_manifest.json')).write_text(json.dumps(dict(functional=functional,selected=selected[functional],
            sources={k:v for k,v in sources.items() if k.startswith(prefix)},script_sha256=checksum(Path(__file__))),indent=2)+'\n')
    result=dict(source='https://archive.materialscloud.org/records/rcyfm-68h65',
                version='1.3.0',protocol='efficiency',sources=sources,selected=selected,
                script_sha256=checksum(Path(__file__)),no_archive_code_executed=True)
    (OUT/'prepared_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,selected=selected)),flush=True)


if __name__=='__main__':main()
