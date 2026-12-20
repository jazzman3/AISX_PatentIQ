import json,io
import pytest
from fastapi.testclient import TestClient
from patentiq.core import Store,Provider,parse_file
from patentiq.api import create_app
from pathlib import Path
P={'tenant':'demo','sub':'alice','role':'editor'}
R={'tenant':'demo','sub':'bob','role':'reviewer'}
O={'tenant':'other','sub':'eve','role':'reader'}
@pytest.fixture
def setup(tmp_path):
    db=Store(tmp_path/'db.sqlite'); provider=Provider('local')
    for d in parse_file(Path(__file__).parents[1]/'data/patents.json'): db.ingest(P,d,provider)
    return db,provider,TestClient(create_app(db,provider,{'alice':P,'bob':R,'eve':O}))
def auth(t): return {'Authorization':'Bearer '+t}
def test_search(setup):
    db,m,c=setup; assert db.search(P,'thermal sensor',m)[0]['patent_id']=='SYN-001'
def test_isolation(setup):
    db,m,c=setup; assert c.post('/v1/search',headers=auth('eve'),json={'q':'thermal sensor'}).json()==[]; assert db.graph(O)==[]
def test_auth(setup):
    assert setup[2].post('/v1/search',json={'q':'thermal'}).status_code==401
def test_graph(setup):
    assert any(e['relation']=='CITES' for e in setup[0].graph(P))
def test_review(setup):
    c=setup[2]; result=c.post('/v1/answer',headers=auth('alice'),json={'q':'thermal sensor'}).json(); assert result['status']=='pending'; assert '[SYN-001-0]' in result['draft']; url='/v1/reviews/'+result['review_id']; assert c.post(url,headers=auth('alice'),json={'approve':True}).status_code==403; assert c.post(url,headers=auth('bob'),json={'approve':True}).status_code==200; assert c.post(url,headers=auth('bob'),json={'approve':True}).status_code==409
def test_abstain(setup):
    db,m,c=setup; assert db.answer(P,'zzzzzzzzzzz',m)['draft']=='Insufficient authorized evidence.'
def test_invalid_citation(setup):
    db,m,c=setup; m.generate=lambda q,h:'Invented [FAKE-0]'; assert db.answer(P,'thermal sensor',m)['draft']=='Insufficient authorized evidence.'
def test_classification(setup):
    db,m,c=setup; d={'id':'X','title':'X','body':'X','classification':'restricted'}; assert c.post('/v1/patents',headers=auth('alice'),json=d).status_code==422; assert c.post('/v1/patents',headers=auth('eve'),json=d).status_code==403
def test_ingest_replace(setup):
    db,m,c=setup; d={'id':'SYN-001','title':'Wind turbine','body':'Wind turbine blades rotate.','classification':'synthetic'}; assert c.post('/v1/patents',headers=auth('alice'),json=d).status_code==200; assert db.search(P,'wind turbine',m)[0]['patent_id']=='SYN-001'
def test_xml_csv(tmp_path):
    f=tmp_path/'x.xml'; f.write_text('<doc><title>Example</title><body>Testing</body></doc>'); assert parse_file(f,'synthetic')[0]['title']=='Example'; f=tmp_path/'x.csv'; f.write_text('id,title,body,classification\nA,T,B,synthetic\n'); assert parse_file(f)[0]['id']=='A'
def test_xml_entity_block(tmp_path):
    f=tmp_path/'x.xml'; f.write_text('<!DOCTYPE a [<!ENTITY x "secret">]><a>&x;</a>'); from defusedxml.common import DefusedXmlException
    with pytest.raises(DefusedXmlException): parse_file(f,'synthetic')
def test_bedrock_adapter(monkeypatch):
    class Client:
        def invoke_model(self,**kw): assert json.loads(kw['body'])['dimensions']==512; return {'body':io.BytesIO(json.dumps({'embedding':[1.0]*512}).encode())}
        def converse(self,**kw): assert kw['modelId']=='approved-model'; return {'output':{'message':{'content':[{'text':'Evidence [SYN-001-0]'}]}}}
    monkeypatch.setenv('BEDROCK_MODEL_ID','approved-model'); m=Provider('bedrock',Client()); assert len(m.embed('test'))==512; assert 'Evidence' in m.generate('test',[])
