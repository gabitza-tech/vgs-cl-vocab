from typing import List

from scipy.io.wavfile import write
import matplotlib.pyplot as plt
from torchaudio.pipelines import MMS_FA as bundle
import uroman as ur
import random
import pdb
from itertools import groupby
import numpy as np

def calculate_iou(gt_start, gt_end, fa_start, fa_end):
    # Calculate intersection
    intersection = max(0, min(gt_end, fa_end) - max(gt_start, fa_start))
    
    # Calculate union
    union = max(gt_end, fa_end) - min(gt_start, fa_start)
    
    # IoU calculation
    iou = intersection / union if union > 0 else 0
    
    return iou
    
def calculate_delta(gt_start, gt_end, fa_start, fa_end):
    delta_start = abs(gt_start-fa_start)
    delta_end = abs(gt_end-fa_end)
    delta = delta_start + delta_end
    
    return delta_start, delta_end, delta

def evaluate(true, pred, n=10, thresh=0.75):
    def get_iou(seg1, seg2):
        s1, e1 = seg1
        s2, e2 = seg2
        s = max(s1, s2)
        e = min(e1, e2)
        inter = max(0, e - s)
        union = (e1 - s1) + (e2 - s2) - inter
        iou = inter / union if union != 0 else 0
        return iou

    def check_one_match(has_match,true,p_seg):
        ERROR_MESSAGE = f"Each predicted segment should match at most one true segment: {true}, {p_seg}"
        is_valid = has_match.sum() <= 1
        assert is_valid, ERROR_MESSAGE

    def get_is_correct(true, pred, name):
        "Checks whether each predicted segment matches a true segment."

        for p in pred:              
            ious = [get_iou(t["segment"], p["segment"]) for t in true]
            ious = np.array(ious)
            has_match = ious > thresh
            #check_one_match(has_match,true,p["segment"])
            is_correct = has_match.any()

            yield {"score": p["score"], "segment": p['segment'], "is-correct": is_correct, "name": name}

    # Find the best match for each predicted segment
    by_name = lambda x: x["name"]
    true = sorted(true, key=by_name)
    pred = sorted(pred, key=by_name)

    name_to_true = {key: list(group) for key, group in groupby(true, by_name)}
    name_to_pred = {key: list(group) for key, group in groupby(pred, by_name)}
    
    results = [
        datum
        for name in name_to_pred.keys()
        for datum in get_is_correct(name_to_true.get(name, []), name_to_pred[name], name)
    ]

    # Compute precision at n
    results = sorted(results, key=lambda x: x["score"], reverse=True)
    results = results[:n]
    num_pos = sum(1 for x in results if x["is-correct"])

    accuracy = num_pos / n
    
    return accuracy, results

def evaluate_kws(utterance_words, preds, word, n, translated, lang):
    num_pos = 0 
    
    word_list = translated[word]
    
    if lang == "en":
        for pred in preds:
            searched_file = pred['name']
            if word in utterance_words[searched_file]:
                num_pos += 1
    else:
        for pred in preds:
            searched_file = pred['name']
            if set(utterance_words[searched_file]) & set(word_list):
                num_pos += 1
            
    acc = num_pos / n
    
    return acc