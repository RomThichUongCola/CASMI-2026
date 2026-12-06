import json

p = "kaggle/fork-c2pool18m-487/notebook.ipynb"
nb = json.load(open(p))
m = json.load(open("kaggle/fork-c2pool18m-487/kernel-metadata.json"))
joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
q = chr(39)
print("cells", len(nb["cells"]))
checks = [
    "# [p18c]",
    "rishavae",
    "max(0, len(_old) - 1 - len(_add))",
    "COMMIT_MODE = " + q + "fast" + q,
    "COMMIT_MODE = " + q + "smoke" + q,
]
for k in checks:
    print(repr(k), joined.count(k))
print(
    "datasets",
    len(m["dataset_sources"]),
    "| alexchilton:",
    any("alexchilton" in d for d in m["dataset_sources"]),
)
print("has rishavae:", any("rishavae" in d for d in m["dataset_sources"]))
print("id", m["id"], "| gpu", m["enable_gpu"], "| internet", m["enable_internet"])
