import os, yaml

TARGET = {'Healthy':0,'Bleached':1,'Dead':2}
ann    = os.path.expanduser("~/coral_project/dataset/v1/ANNOTATIONS/annotations")
for ds in sorted(os.listdir(ann)):
    yp = os.path.join(ann,ds,'data.yaml')
    if not os.path.exists(yp): print(f"⚠  {ds[:40]}: no yaml"); continue
    with open(yp) as f: d=yaml.safe_load(f)
    actual={n:i for i,n in enumerate(d.get('names',[]))}
    ok = actual==TARGET
    print(f"{'✅' if ok else '❌'} {ds[:42]}")
    if not ok: print(f"   Has: {actual}")
