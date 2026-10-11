#!/usr/bin/env python3
import fcntl,json,sys
from pathlib import Path
from scheduler import write,ROOT
job=json.loads(Path(sys.argv[1]).read_text())
for k in ('id','batch','command','cwd','completion_file'):assert k in job,k
assert isinstance(job['command'],list) and job['command']
assert '/' not in job['id'] and '..' not in job['id']
with (ROOT/'registry.lock').open('a+') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 p=ROOT/'jobs'/f'{job["id"]}.json'
 if p.exists():
  if json.loads(p.read_text())!=job:raise ValueError('immutable job ID already exists')
 else:write(p,job)
print(p)
