import json
import sys
import csv

def get_top10_by_lemma_intersection(jsonl_path):
    results = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)

            #text_lemma = set(item.get("translation_lemma",[]))#
            #text_lemma = set(item.get("translation",[]).split())#
            text_lemma = set(item.get("text_lemma", []))
            tag_fusion = set(item.get("tag2text+blip2+coco", []))

            intersection = text_lemma.intersection(tag_fusion)
            score = len(intersection)

            results.append({
                "image_filepath": item.get("image_filepath"),
                "text": item.get("text"),
                "text_lemma": list(text_lemma),
                "translation": item.get("translation"),
                "tag_fusion": list(tag_fusion),
                "overlap": list(intersection),
                "score": score
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results#[:1000]


if __name__ == "__main__":
    input_file = sys.argv[1]

    top10 = get_top10_by_lemma_intersection(input_file)

    #writer = csv.writer(sys.stdout,delimiter='|')#sys.stdout
    with open('compatibility.csv', 'w', newline='') as f:
        writer = csv.writer(f, delimiter='|')

        # ✅ CSV HEADER
        writer.writerow([
            "image_filepath",
            "text",
            "translation",
            #"text_lemma",
            "tag2text+blip2+coco",
            "overlap",
            "score"
        ])

        # ✅ CSV ROWS (PRINTED TO TERMINAL)
        for item in top10:
            writer.writerow([
                item["image_filepath"],
                item["text"],
                item["translation"],
                #" ".join(sorted(item["text_lemma"])),
                " ".join(sorted(item["tag_fusion"])),
                " ".join(sorted(item["overlap"])),
                item["score"]
            ])
