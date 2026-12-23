import json

with open('data/raw/indiawris_swagger.json') as f:
    d = json.load(f)

for p in ['/Dataset/River Water Level', '/Dataset/River Water Discharge']:
    print(f"=== {p} ===")
    params = d['paths'][p]['post'].get('parameters', [])
    for param in params:
        name = param.get('name')
        req = param.get('required')
        typ = param.get('schema', {}).get('type')
        ex = param.get('example')
        print(f"  {name}: required={req}, type={typ}, example={ex}")
