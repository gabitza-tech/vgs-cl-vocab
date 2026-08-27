import os
import sys

method = sys.argv[1]
cuda_device = sys.argv[2]

lang_list = ["hindi"]
split_list = ["test"]
neg_mining_list = ["no","all","semantic"]#["all","semantic","no"]
mode_list = ["english_text_lemma"]#"tag2text+blip2+coco","tag2text_caption_lemma","asr","blip2-opt-2.7b_topk_caption_lemma","git-large-coco_topk_caption_lemma","tag2text+blip2","tag2text+coco","blip2+coco"]

# ALIGN AUDIOS
for lang in lang_list:
    for split in split_list:
        for neg_mining in neg_mining_list:
            for mode in mode_list:
                
                if neg_mining == "no":
                    continue
                
                input_vocab = f"dataset_multiling/final/{split}_vocab-max7s.txt"
                
                if lang == "en":
                    input_json = f"dataset_multiling/final/PlacesEnglish400k_train2020-hindi-final-max7s_{split}.json"
                else:
                    input_json = f"dataset_multiling/final/PlacesHindi100k_train-processed-max7s_{split}+english.json"
                
                if method == "cfa":
                    input_embs = f"/home/gpirlogeanu/git_repos/multilingual_aligner/embeddings_interspeech/hubert_en_feats-{lang}_{split}-max7s.pkl"
                else:
                    input_embs = f"/home/gpirlogeanu/git_repos/multilingual_aligner/embeddings_interspeech/hubert_en_codes-{lang}_{split}-max7s.pkl"
                
                
                try:
                    os.system(f"CUDA_VISIBLE_DEVICES={cuda_device} python3 latest_scripts/{method}_align-negative_mining-semantic.py \
                        {input_json} \
                        {input_embs} \
                        {input_vocab} \
                        {mode} \
                        {lang} \
                        {neg_mining}")
                except:
                    continue


# AGGREAGATE, RANK & EVALUATE THEM!
for lang in lang_list:
    for split in split_list:
        #if split == "test":
        #    continue
        
        for neg_mining in neg_mining_list:
            for mode in mode_list:          
                
                input_vocab = f"dataset_multiling/final/{split}_vocab-max7s.txt"
                
                if lang == "en":
                    input_json = f"dataset_multiling/final/PlacesEnglish400k_train2020-hindi-final-max7s_{split}+hindi.json"
                else:
                    input_json = f"dataset_multiling/final/PlacesHindi100k_train-processed-max7s_dev+english.json"
                
                if method == "cfa":
                    input_embs = f"/home/gpirlogeanu/git_repos/multilingual_aligner/embeddings_interspeech/hubert_en_feats-{lang}_{split}-max7s.pkl"
                else:
                    input_embs = f"/home/gpirlogeanu/git_repos/multilingual_aligner/embeddings_interspeech/hubert_en_codes-{lang}_{split}-max7s.pkl"
                
                
                if neg_mining == "all" or neg_mining == "no":
                    input_dir = os.path.join(f"results_{method}_{lang}_{split}-neg_mining",
                                             f"{mode}_{os.path.splitext(os.path.basename(input_embs))[0]}")
                else:
                    input_dir = os.path.join(f"results_{method}_{lang}_{split}-neg_mining-semantic",
                                             f"{mode}_{os.path.splitext(os.path.basename(input_embs))[0]}")
                
                if neg_mining == "no":
                    out_dir = input_dir + "-pred"#"-tune"
                    neg_mode = False
                elif neg_mining == "all":
                    out_dir = input_dir + "-pred-nm"#"-tune_neg"
                    neg_mode = True
                else:
                    out_dir = input_dir + "-pred-nms"#"-tune_neg_semantic"
                    neg_mode = True
                
                try:
                    os.system(f"python3 latest_scripts/evaluate_{method}-mp-negative_mining.py \
                                {input_json} \
                                {input_dir} \
                                {input_vocab} \
                                {lang} \
                                {neg_mode} \
                                {out_dir}")
                except:
                    continue