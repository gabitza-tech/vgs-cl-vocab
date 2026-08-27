import json

uploaded_file = "/home/gpirlogeanu/git_repos/multilingual_aligner/dataset_multiling/before_processing/places_hindi_10k_final_dev-stanza-translation+old_text-redownloaded.json"
with open(uploaded_file, 'r') as f:
    lines = f.readlines()

count_bad = 0
out_list = []
for line in lines:
    data = json.loads(line)
    
    out_data = {}
    out_data['audio_filepath'] = data['audio_filepath']
    out_data['image_filepath'] = data['image_filepath']
    out_data['text'] = data['text']
    out_data['old_text'] = data['old_text']
    
    
    old_asr = data['old_text']
    new_asr = data['text']
    
    
    diff = len(old_asr.split()) - len(new_asr.split())
    if diff > 5:# and len(new_asr.split()) < 3:
        count_bad += 1
        out_list.append(out_data)
        

print(count_bad)
with open('corrupt_asr.json','a') as f:
    for data in out_list:
        json.dump(data,f)
        f.write('\n')
    