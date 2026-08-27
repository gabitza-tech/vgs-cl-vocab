import random
import pdb
from itertools import groupby
import numpy as np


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

    def get_is_correct(true, pred):
        "Checks whether each predicted segment matches a true segment."
        for p in pred:
            print(f"Pred is:{p}")
            for t in true:
                print(f"True is:{t}")
            ious = [get_iou(t["segment"], p["segment"]) for t in true]
            ious = np.array(ious)
            has_match = ious > thresh
            check_one_match(has_match,true,p["segment"])
            is_correct = has_match.any()
            yield {"score": p["score"], "is-correct": is_correct}

    # Find the best match for each predicted segment
    by_name = lambda x: x["name"]
    true = sorted(true, key=by_name)
    pred = sorted(pred, key=by_name)
    name_to_true = {key: list(group) for key, group in groupby(true, by_name)}
    name_to_pred = {key: list(group) for key, group in groupby(pred, by_name)}
    results = [
        datum
        for name in name_to_pred.keys()
        for datum in get_is_correct(name_to_true[name], name_to_pred[name])
    ]

    # Compute precision at n
    results = sorted(results, key=lambda x: x["score"], reverse=True)
    results = results[:n]
    print(results)
    num_pos = sum(1 for x in results if x["is-correct"])
    print(num_pos)
    print(n)
    return num_pos / n

def generate_data(n_utterances, max_n_segments_per_utt=5, add_scores=False):
    def generate_non_overlapping_segments(n_segments):
        start = random.random()
        segments = []
        for _ in range(n_segments):
            start = start + random.random()
            end = start + random.random()
            segments.append((start, end))
            start = end
        return segments

    for i in range(n_utterances):
        n_segments = random.randint(1, max_n_segments_per_utt)
        segments = generate_non_overlapping_segments(n_segments)
        for segment in segments:
            if add_scores:
                extra = {
                    "score": random.random(),
                }
            else:
                extra = {}
            yield {
                "name": f"utt{i}",
                "segment": segment,
                **extra,
            }

true = list(generate_data(5))
pred = list(generate_data(5, add_scores=True))

true = [{"name":"audio1.wav","segment":(2,4)},{"name":"audio1.wav","segment":(7,9)},{"name":"audio2.wav","segment":(4,9)},{"name":"audio2.wav","segment":(10,15)},{"name":"audio2.wav","segment":(20,23)},{"name":"audio3.wav","segment":(4,8)},{"name":"audio3.wav","segment":(10,12)}]
pred = [{"name":"audio1.wav","segment":(8,9),"score":100},{"name":"audio2.wav","segment":(10,14),"score":90},{"name":"audio3.wav","segment":(4,7.5),"score":75}]

print(evaluate(true, pred, n=3, thresh=0.75))