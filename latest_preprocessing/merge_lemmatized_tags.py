import json
import sys
import tqdm

input_asr = sys.argv[1]
input_tag2text = sys.argv[2]
input_blip2 = sys.argv[3]
input_git = sys.argv[4]

output_json = sys.argv[5]

if __name__ == "__main__":
    with open(input_asr, 'r') as f:
        data_asr = json.load(f)

    with open(input_tag2text, 'r') as f:
        data_tag2text = json.load(f)

    with open(input_blip2, 'r') as f:
        data_blip2 = json.load(f)

    with open(input_git, 'r') as f:
        data_git = json.load(f)

    # Build lookup tables by 'wav'
    tag2text_dict = {d["wav"]: d for d in data_tag2text["data"]}
    blip2_dict = {d["wav"]: d for d in data_blip2["data"]}
    git_dict = {d["wav"]: d for d in data_git["data"]}

    out_data = {}
    out_data["image_base_path"] = data_asr["image_base_path"]
    out_data["audio_base_path"] = data_asr["audio_base_path"]
    out_data["data"] = []

    for entry in tqdm.tqdm(data_asr["data"]):
        wav = entry.get("wav")
        if wav is None:
            continue

        try:
            tag2text_entry = tag2text_dict[wav]
            blip2_entry = blip2_dict[wav]
            git_entry = git_dict[wav]

            # Extract captions
            tag2text_caption = tag2text_entry["tag2text_caption"]
            tag2text_caption_lemma = tag2text_entry["tag2text_caption_lemma"]
            blip2_caption = blip2_entry["blip2-opt-2.7b_topk_caption"]
            blip2_caption_lemma = blip2_entry["blip2-opt-2.7b_topk_caption_lemma"]
            git_coco_caption = git_entry["git-large-coco_topk_caption"]
            git_coco_caption_lemma = git_entry["git-large-coco_topk_caption_lemma"]

            # Add to entry
            entry["tag2text_caption"] = tag2text_caption
            entry["tag2text_caption_lemma"] = tag2text_caption_lemma
            entry["blip2-opt-2.7b_topk_caption"] = blip2_caption
            entry["blip2-opt-2.7b_topk_caption_lemma"] = blip2_caption_lemma
            entry["git-large-coco_topk_caption"] = git_coco_caption
            entry["git-large-coco_topk_caption_lemma"] = git_coco_caption_lemma

            # Compute overlaps
            entry["tag2text+blip2"] = list(set(tag2text_caption_lemma) & set(blip2_caption_lemma))
            entry["tag2text+coco"] = list(set(tag2text_caption_lemma) & set(git_coco_caption_lemma))
            entry["blip2+coco"] = list(set(blip2_caption_lemma) & set(git_coco_caption_lemma))
            entry["tag2text+blip2+coco"] = list(set(tag2text_caption_lemma) & set(blip2_caption_lemma) & set(git_coco_caption_lemma))

            out_data["data"].append(entry)
        except KeyError:
            # Skip if wav missing in any file
            continue

    print(len(out_data["data"]))

    with open(output_json, "w") as f:
        json.dump(out_data, f, indent=4)
