import os, yaml

ANN = os.path.expanduser(
    "~/coral_project/dataset/v1/ANNOTATIONS/annotations")

for ds in os.listdir(ANN):
    yp = os.path.join(ANN, ds, 'data.yaml')
    if not os.path.exists(yp): continue
    with open(yp) as f: data = yaml.safe_load(f)
    data['nc'] = 3
    data['names'] = ['Healthy', 'Bleached', 'Dead']
    with open(yp, 'w') as f: yaml.dump(data, f)
    print(f"✅ Updated {ds[:45]}")
