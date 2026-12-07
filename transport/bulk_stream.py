import sys,random,base64,json,hashlib,time
payload=json.dumps({'transport_probe':True,'images':[base64.b64encode(random.Random(11611+i).randbytes(390000)).decode() for i in range(6)]},separators=(',',':')).encode()
data=(payload+b'\n')*3
print(json.dumps({'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'frames':3,'single_bytes':len(payload)}),file=sys.stderr,flush=True)
sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
