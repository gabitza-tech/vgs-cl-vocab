import json
import sys

def common_words(str1, str2):
    set1 = set(str1.split())
    set2 = set(str2.split())
    return list(set1 & set2)

def merge_tags(main_file, tags_file, output_file):
    # Load the main JSON data
    with open(main_file, 'r') as file:
        main_data = json.load(file)
    
    # Load the tags JSON data
    with open(tags_file, 'r') as file:
        tags_data = [json.loads(line.strip()) for line in file]

    # Create a dictionary for quick lookup of tags by image
    tags_dict = {entry["image"]: entry["tags"] for entry in tags_data}
    captions_dict = {entry["image"]: entry["caption"] for entry in tags_data}

    # Add tags to each entry in the main data
    for entry in main_data["data"]:
        image_path = entry["image"]
        entry["tags"] = tags_dict.get(image_path, "")
        entry["tag2text_caption"] = captions_dict.get(image_path, "")

    # Write the merged data to an output file
    with open(output_file, 'w') as file:
        json.dump(main_data, file, ensure_ascii=False, indent=4)

def merge_tags_force_aligned(main_file, tags_file, output_file):
    # Load the main JSON data
    with open(main_file, 'r') as file:
        all_data = file.readlines()
    
    # Load the tags JSON data
    with open(tags_file, 'r') as file:
        tags_data = json.load(file)['data']#[json.loads(line) for line in file]

    # Create a dictionary for quick lookup of tags by image
    tags_dict = {entry["image"]: entry["tags"] for entry in tags_data}
    captions_dict = {entry["image"]: entry["blip2-opt-2.7b_topk_caption"] for entry in tags_data}

    out_data = []
    # Add tags to each entry in the main data
    for data in all_data:
        entry = json.loads(data.strip())
        filepath_searched = '/'.join(entry['image_filepath'].split('/')[-3:])

        #entry["tags"] = tags_dict.get(filepath_searched, "")
        entry["blip2-opt-2.7b_topk_caption"] = captions_dict.get(filepath_searched, "")
        out_data.append(entry)

    # Write the merged data to an output file
    with open(output_file, 'a') as file:
        for entry in out_data:
            json.dump(entry, file, ensure_ascii=False)
            file.write("\n")

def merge_captions(main_file, output_file):
    # Load the main JSON data
    with open(main_file, 'r') as file:
        lines = file.readlines()
    
    out_data = []
    for line in lines:
        data = json.loads(line.strip())
        data['tag2text+blip2'] = common_words(data['tag2text_caption'],data['blip2-opt-2.7b_topk_caption'])
        data['tag2text+coco'] = common_words(data['tag2text_caption'],data['git-large-coco_topk_caption'])
        data['coco+blip2'] = common_words(data['blip2-opt-2.7b_topk_caption'],data['git-large-coco_topk_caption'])
        
        out_data.append(data)
        
    # Write the merged data to an output file
    with open(output_file, 'a') as file:
        for entry in out_data:
            json.dump(entry, file, ensure_ascii=False)
            file.write("\n")

# Example usage
# This one argv[1] contains the file in the Places205 dataset format
#merge_tags(sys.argv[1], sys.argv[2], sys.argv[3])

# Input argv[1] = the json lines file with forced alignments, argv[2] = the file that contains only the tags, argv[3] = output file
#merge_tags_force_aligned(sys.argv[1], sys.argv[2], sys.argv[3])

merge_captions(sys.argv[1], sys.argv[2])
