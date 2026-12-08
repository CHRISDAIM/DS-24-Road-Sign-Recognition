"""Integration smoke test using locally trained model artifacts."""
import base64
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import project

assert json.loads(Path('outputs/metrics.json').read_text())['sources']
sample=project.SAMPLE
if getattr(project,'IMAGE',False):
    sample='base64:'+base64.b64encode(Path(sample).read_bytes()).decode()
with socket.socket() as listener:
    listener.bind(('127.0.0.1',0))
    port=listener.getsockname()[1]
child=subprocess.Popen([sys.executable,'run.py','serve','--port',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
base=f'http://127.0.0.1:{port}'
try:
    for i in range(100):
        try:
            assert json.load(urllib.request.urlopen(base+'/health',timeout=1))['model_exists']
            break
        except OSError:
            if i==99 or child.poll() is not None: raise
            time.sleep(.1)
    req=urllib.request.Request(base+'/predict',json.dumps({'input':sample}).encode(),{'Content-Type':'application/json'})
    result=json.load(urllib.request.urlopen(req,timeout=12))
    assert result == project.predict(sample), (result, project.predict(sample))
    bad=urllib.request.Request(base+'/predict',b'{"input":123}',{'Content-Type':'application/json'})
    try:
        urllib.request.urlopen(bad,timeout=3)
    except urllib.error.HTTPError as e:
        assert e.code==400
    else:
        raise AssertionError('Expected HTTP 400')
finally:
    child.terminate()
    child.wait(timeout=5)
print('model, CLI inference path, HTTP health, prediction and bad input passed')
