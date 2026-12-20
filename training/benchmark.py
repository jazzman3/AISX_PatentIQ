import argparse,time,json,statistics
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
p=argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('--bits',type=int,choices=[4,8,16],default=16); a=p.parse_args(); kw={'device_map':'auto','torch_dtype':torch.float16,'trust_remote_code':False}
if a.bits!=16: kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=a.bits==4,load_in_8bit=a.bits==8)
m=AutoModelForCausalLM.from_pretrained(a.model,**kw).eval(); t=AutoTokenizer.from_pretrained(a.model); x=t('Explain a patent claim in one sentence.',return_tensors='pt').to(m.device)
def run():
    torch.cuda.synchronize(); start=time.perf_counter()
    with torch.inference_mode(): y=m.generate(**x,max_new_tokens=64,do_sample=False,pad_token_id=t.eos_token_id)
    torch.cuda.synchronize(); return time.perf_counter()-start,int(y.shape[1]-x['input_ids'].shape[1])
run(); torch.cuda.reset_peak_memory_stats(); runs=[run() for _ in range(10)]; print(json.dumps({'bits':a.bits,'median_seconds':statistics.median(r[0] for r in runs),'p95_seconds':sorted(r[0] for r in runs)[-1],'tokens_per_second':sum(r[1] for r in runs)/sum(r[0] for r in runs),'peak_allocated_bytes':torch.cuda.max_memory_allocated()}))
