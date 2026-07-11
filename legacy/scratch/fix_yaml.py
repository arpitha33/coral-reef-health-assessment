import os, yaml
from collections import Counter

dp = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations/class.v1i.folder")
ids = Counter()
for r,_,fs in os.walk(dp):
    for f in fs:
        if not f.endswith('.txt') or 'README' in f: continue
        with open(os.path.join(r,f)) as lf:
            for l in lf:
                p=l.strip().split()
                if p: ids[int(p[0])]+=1
print("IDs found:", dict(ids))
print("Expected: {0:Healthy, 1:Bleached, 2:Dead}")
# Only run if IDs match 0,1,2
with open(os.path.join(dp,'data.yaml'),'w') as f:
    yaml.dump({'nc':3,'names':['Healthy','Bleached','Dead']},f)
print("✓ data.yaml created")
