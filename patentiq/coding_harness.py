"""Review-only harness for an explicitly authorized local repository. Run in disposable sandbox without secrets/network."""
import argparse,subprocess,sys,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('repo'); p.add_argument('--execute-tests',action='store_true'); a=p.parse_args(); root=Path(a.repo).resolve()
def run(args):
    r=subprocess.run(args,cwd=root,timeout=120,capture_output=True,text=True); return {'exit':r.returncode,'stdout':r.stdout[-20000:],'stderr':r.stderr[-20000:]}
report={'status':run(['git','status','--short']),'diff':run(['git','diff','--no-ext-diff','HEAD']),'diff_check':run(['git','diff','--check','HEAD'])}
if a.execute_tests: report['tests']=run([sys.executable,'-m','pytest','-q'])
print(json.dumps(report,indent=2)); sys.exit(1 if any(v['exit'] for v in report.values()) else 0)
