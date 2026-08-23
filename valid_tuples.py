import json

with open('../UFPR-VeSV/annotations.json', 'r') as f:
    annotations_list = json.load(f)

with open('./vocab.json', 'r') as f:
    vocab = json.load(f)

with open('./valid_tuples.txt', 'w') as f:
    valids = {}
    
    for item in annotations_list:
        valids[f"{vocab['type']["class_to_idx"][item["type"]]} {vocab['make']["class_to_idx"][item["make"]]} {vocab['model']["class_to_idx"][item["model"]]}\n"] = True
    
    f.write(''.join(valids.keys()))