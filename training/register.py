"""Register a candidate artifact in MLflow; promotion is deliberately manual."""
import argparse,json,os
import mlflow
p=argparse.ArgumentParser(); p.add_argument('artifact'); p.add_argument('--name',default='patentiq'); a=p.parse_args(); mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI']); mlflow.set_experiment(a.name)
from pathlib import Path
meta=json.loads(Path(a.artifact,'run.json').read_text())
with mlflow.start_run() as run:
    mlflow.log_params({'base_model':meta['model'],'method':meta['method'],**meta['dataset_sha256']}); mlflow.log_metrics({k:v for k,v in meta['metrics'].items() if isinstance(v,(int,float))}); mlflow.log_artifacts(a.artifact,'candidate'); mlflow.set_tag('release_status','candidate'); print(run.info.run_id)
# Raw adapter artifact, not a deployable MLflow flavor. Review evaluation before serving.
