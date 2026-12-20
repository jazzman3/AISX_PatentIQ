"""GPU training entrypoint; use reviewed public/synthetic JSONL datasets only."""
import argparse,os,json,hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=['sft','dpo'],required=True); p.add_argument('--model',required=True); p.add_argument('--train',required=True); p.add_argument('--eval',required=True); p.add_argument('--output',required=True); p.add_argument('--qlora',action='store_true'); p.add_argument('--fsdp',action='store_true'); a=p.parse_args()
    if a.qlora and a.fsdp: p.error('Use LoRA FSDP or single-device/replicated QLoRA; sharded QLoRA needs a separate validated config')
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from peft import LoraConfig
    from trl import SFTConfig,SFTTrainer,DPOConfig,DPOTrainer
    import torch
    from accelerate import PartialState
    state=PartialState(); tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=False); tok.pad_token=tok.pad_token or tok.eos_token
    kwargs={'trust_remote_code':False,'torch_dtype':torch.bfloat16}
    if a.qlora: kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True),device_map={'':state.local_process_index})
    model=AutoModelForCausalLM.from_pretrained(a.model,**kwargs); model.config.use_cache=False
    if a.qlora:
        from peft import prepare_model_for_kbit_training
        model=prepare_model_for_kbit_training(model)
    ds=load_dataset('json',data_files={'train':a.train,'validation':a.eval}); peft=LoraConfig(r=16,lora_alpha=32,target_modules='all-linear',task_type='CAUSAL_LM')
    common=dict(output_dir=a.output,num_train_epochs=1,per_device_train_batch_size=1,gradient_accumulation_steps=8,bf16=True,gradient_checkpointing=True,learning_rate=2e-5,eval_strategy='epoch',save_strategy='epoch',report_to='none',seed=42)
    if a.fsdp: common.update(fsdp='full_shard auto_wrap',fsdp_config={'use_orig_params':True})
    config=SFTConfig(**common,max_length=1024) if a.method=='sft' else DPOConfig(**common,max_length=1024)
    cls=SFTTrainer if a.method=='sft' else DPOTrainer
    trainer=cls(model=model,args=config,train_dataset=ds['train'],eval_dataset=ds['validation'],processing_class=tok,peft_config=peft); trainer.train(); metrics=trainer.evaluate(); trainer.save_model(a.output)
    if trainer.is_world_process_zero():
        tok.save_pretrained(a.output); Path(a.output,'run.json').write_text(json.dumps({'model':a.model,'method':a.method,'dataset_sha256':{k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in [('train',a.train),('eval',a.eval)]},'metrics':metrics,'status':'candidate'},indent=2))
if __name__=='__main__': main()
