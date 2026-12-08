import argparse, hashlib, html, json, os, shutil, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib

CACHE=Path(os.environ.get('DS_DATA_CACHE','.cache'))
OUT=Path('outputs')
MODEL=Path('.model.joblib')
PROVENANCE={}
def download(url,name):
    CACHE.mkdir(parents=True,exist_ok=True)
    p=CACHE/name
    if not p.exists():
        request=urllib.request.Request(url,headers={'User-Agent':'Portfolio Data Science research, manual reproducibility build'})
        tmp=p.with_suffix(p.suffix+'.part')
        try:
            with urllib.request.urlopen(request,timeout=120) as response,tmp.open('wb') as dst:
                shutil.copyfileobj(response,dst)
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
    with p.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    PROVENANCE[name]={'url':url,'sha256':sha,'bytes':p.stat().st_size}
    return p
def save(model): joblib.dump(model,MODEL,compress=3)
def load(): return joblib.load(MODEL)
def run(p):
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','predict','serve'])
    parser.add_argument('input',nargs='?')
    parser.add_argument('--port',type=int,default=8000)
    a=parser.parse_args()
    if a.mode=='train':
        OUT.mkdir(exist_ok=True)
        report=p.train()
        report['sources']=PROVENANCE
        text=json.dumps(report,indent=2,allow_nan=False)
        (OUT/'metrics.json').write_text(text+'\n')
        (OUT/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Portfolio evaluation</title><style>body{font:16px system-ui;max-width:74rem;margin:2rem auto;padding:1rem}pre{white-space:pre-wrap;background:#eef3f7;padding:1rem}</style><h1>Project evaluation</h1><p>See the repository README for metrics, source limitations and operational context.</p><pre>'+html.escape(text)+'</pre></html>')
        print(text)
    elif a.mode=='predict':
        print(json.dumps(p.predict(a.input or p.SAMPLE),indent=2,allow_nan=False))
    else:
        class Handler(BaseHTTPRequestHandler):
            def send_json(self,result,status=200):
                payload=json.dumps(result,allow_nan=False).encode()
                self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
            def do_GET(self):
                if self.path=='/health':
                    self.send_json({'model_exists':MODEL.exists()},200 if MODEL.exists() else 503)
                else: self.send_json({'error':'not found'},404)
            def do_POST(self):
                if self.path!='/predict':
                    return self.send_json({'error':'not found'},404)
                try:
                    n=int(self.headers.get('Content-Length','0'))
                    if not 0<n<=2_000_000:
                        return self.send_json({'error':'invalid payload size'},413)
                    inp=json.loads(self.rfile.read(n))['input']
                    if not isinstance(inp,str):
                        return self.send_json({'error':'input must be a string'},400)
                    if getattr(p,"IMAGE",False) and not inp.startswith("base64:"):
                        return self.send_json({"error":"image must be base64-encoded"},400)
                    self.send_json(p.predict(inp))
                except (ValueError,KeyError,TypeError,FileNotFoundError):
                    self.send_json({'error':'invalid input or untrained model'},400)
        ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
