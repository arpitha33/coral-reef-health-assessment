import os

ann = os.path.expanduser("~/coral_project/dataset/v1/ANNOTATIONS/annotations")

for ds in sorted(os.listdir(ann)):
    dp = os.path.join(ann, ds)
    if not os.path.isdir(dp):
        continue

    bad, total = [], 0

    for r, _, fs in os.walk(dp):
        for f in fs:
            if not f.endswith('.txt') or 'README' in f:
                continue

            total += 1

            with open(os.path.join(r, f)) as lf:
                for l in lf:
                    p = l.strip().split()
                    if p and len(p) != 5:
                        bad.append(f)
                        break

    st = "✅" if not bad else "❌"
    print(f"{st} {ds[:42]}: {total} labels, {len(bad)} bad")
