"""Validate, deduplicate, split and hash explicitly labeled datasets."""
import argparse,json,hashlib,random
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('output'); p.add_argument('--method',choices=['sft','dpo'],default='sft'); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
fields=('prompt','completion') if a.method=='sft' else ('prompt','chosen','rejected'); groups={}
for line in Path(a.source).read_text().splitlines():
    d=json.loads(line)
    if d.get('classification') not in ('public','synthetic'): raise ValueError('Data classification required')
    row={k:d[k].strip() for k in fields}
    if not all(row.values()) or (a.method=='dpo' and row['chosen']==row['rejected']): raise ValueError('Invalid label')
    groups.setdefault(row['prompt'],{})[json.dumps(row,sort_keys=True)]=row
keys=sorted(groups); random.Random(42).shuffle(keys)
if len(keys)<2: raise ValueError('At least two distinct prompts required')
cut=max(1,min(len(keys)-1,int(.8*len(keys)))); manifest={}
for name,subset in [('train',keys[:cut]),('eval',keys[cut:])]:
    body=''.join(json.dumps(r)+'\n' for k in subset for r in groups[k].values()); (out/f'{name}.jsonl').write_text(body); manifest[name]={'sha256':hashlib.sha256(body.encode()).hexdigest(),'prompts':len(subset)}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
