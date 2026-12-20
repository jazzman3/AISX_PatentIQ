import argparse,os,json
from .core import Store,Provider,parse_file

def main():
    a=argparse.ArgumentParser(); a.add_argument('command',choices=['ingest','evaluate']); a.add_argument('file',nargs='?',default='data/patents.json'); a.add_argument('--classification',choices=['public','synthetic']); args=a.parse_args(); db=Store(os.getenv('PATENTIQ_DB','state/patents.db')); p={'tenant':'demo','sub':'local-operator','role':'editor'}; provider=Provider()
    if args.command=='ingest':
        for d in parse_file(args.file,args.classification): print(d['id'],db.ingest(p,d,provider))
    else:
        cases=[('thermal sensor','SYN-001'),('battery charge','SYN-002')]; ranks=[]
        for q,expected in cases:
            hits=db.search(p,q,provider); ranks.append(next((i+1 for i,h in enumerate(hits) if h['patent_id']==expected),0))
        result={'cases':len(cases),'recall_at_5':sum(bool(r) for r in ranks)/len(ranks),'mrr':sum(1/r if r else 0 for r in ranks)/len(ranks)}; print(json.dumps(result)); raise SystemExit(0 if result['recall_at_5']==1 else 1)
if __name__=='__main__': main()
