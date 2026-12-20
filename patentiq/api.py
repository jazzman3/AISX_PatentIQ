import os,json,hmac
from pathlib import Path
from fastapi import FastAPI,Depends,HTTPException,Header
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field
from .core import Store,Provider

def create_app(store=None,provider=None,tokens=None):
    app=FastAPI(title='AISX PatentIQ',version='0.1.0'); db=store or Store(os.getenv('PATENTIQ_DB','state/patents.db')); model=provider or Provider(); keys=tokens if tokens is not None else json.loads(os.getenv('PATENTIQ_TOKENS','{}'))
    def identity(authorization:str=Header(default='')):
        token=authorization.removeprefix('Bearer ')
        if not authorization.startswith('Bearer ') or not token: raise HTTPException(401,'Authentication required')
        for key,p in keys.items():
            if hmac.compare_digest(token,key): return p
        raise HTTPException(401,'Invalid credentials')
    class Doc(BaseModel):
        id:str; title:str; body:str=Field(max_length=200000); classification:str; inventors:list[str]=[]; technologies:list[str]=[]; citations:list[str]=[]
    class Query(BaseModel): q:str=Field(min_length=1,max_length=1000); k:int=Field(default=5,ge=1,le=20)
    class Review(BaseModel): approve:bool
    @app.get('/health')
    def health(): return {'status':'ok','provider':model.mode}
    @app.get('/',response_class=HTMLResponse)
    def dashboard(): return Path(__file__).with_name('dashboard.html').read_text()
    @app.post('/v1/patents')
    def ingest(d:Doc,p=Depends(identity)):
        try: return {'chunks':db.ingest(p,d.model_dump(),model)}
        except PermissionError as e: raise HTTPException(403,str(e))
        except ValueError as e: raise HTTPException(422,str(e))
    @app.post('/v1/search')
    def search(d:Query,p=Depends(identity)): return db.search(p,d.q,model,d.k)
    @app.post('/v1/answer')
    def answer(d:Query,p=Depends(identity)): return db.answer(p,d.q,model,os.getenv('PATENTIQ_LANGGRAPH')=='1')
    @app.get('/v1/graph')
    def graph(p=Depends(identity)): return db.graph(p)
    @app.get('/v1/reviews')
    def reviews(p=Depends(identity)): return db.list_reviews(p)
    @app.post('/v1/reviews/{rid}')
    def review(rid:str,d:Review,p=Depends(identity)):
        try: db.review(p,rid,d.approve); return {'status':'approved' if d.approve else 'rejected'}
        except PermissionError as e: raise HTTPException(403,str(e))
        except ValueError as e: raise HTTPException(409,str(e))
    return app
