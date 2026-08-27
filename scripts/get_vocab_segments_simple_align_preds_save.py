import torch, torchaudio
import sys
import json
import os
from scipy.io.wavfile import write
import wave
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib.patches import Rectangle
# local imports
from utils.utils import extract_segments_with_mapping, remap_boundary_dusted, filter_vad, write_pairs_disk, write_seg_disk
from utils.utils import compute_histogram, get_filtered_segments_simple_align, get_top_audios_simple_align
from scipy.io.wavfile import write
from utils.metrics import evaluate
import pickle
from tqdm import tqdm
import nemo.collections.asr as nemo_asr

asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt_ctc-110m")
threshold_factor_histograms = [0.3]
top_ns = [20]
thresholds_simple_align = [0.7]

input_json_forced_align = sys.argv[1]
input_dir = sys.argv[2]
out_dir = sys.argv[3]
words = sorted(list(set(['people', 'man', 'building', 'room', 'stand', 'table', 'sit', 
                            'white', 'field', 'woman', 'water', 'tree', 'black', 'chair', 
                            'mountain', 'large', 'kitchen', 'bridge', 'train', 'red', 'park', 
                            'snow', 'group', 'bed', 'walk', 'road', 'street', 'garden', 'house', 
                            'car', 'track', 'wooden', 'blue', 'boat', 'city', 'church', 'desk', 
                            'wall', 'baseball', 'flower', 'tower', 'store', 'pool', 'golf', 'river', 
                            'station', 'horse', 'sign', 'play', 'beach', 'food', 'green', 'plant', 
                            'sky', 'window', 'rock', 'body', 'ride', 'tall', 'fountain', 'desert', 
                            'truck', 'person', 'young', 'restaurant', 'boy', 'bus', 'yellow', 'hold', 
                            'castle', 'door', 'fish', 'ice', 'ring', 'book', 'small', 'brick', 'child', 
                            'forest', 'bathroom', 'ocean', 'hallway', 'tent', 'girl', 'statue', 'wind', 
                            'clock', 'cockpit', 'windmill', 'construction', 'hill', 'shoe', 'alley', 
                            'cabinet', 'dining', 'fence', 'sink', 'closet', 'coral', 'dog'])))

hubert, encode = torch.hub.load("bshall/dusted:main", "hubert", language="english", trust_repo=True)
hubert = hubert.cuda()

if not os.path.exists(out_dir):
    os.mkdir(out_dir)

with open(input_json_forced_align,'r') as f:
    falign_list = f.readlines()
    falign_dict = {}
    for line in falign_list:
        data = json.loads(line.strip())
        falign_dict[data['audio_filepath']]=[data['tag2text+blip2+coco'],data['text_lemma']]
        
       
for word in words:
    print(word)
    input_json_dusted = f'{input_dir}/simple_align_pairs_train_10k_english_full_{word}_VAD.pkl'#'dusted_pairs_train_10k_english_950people_VADbefore_th4.json'
    print(input_json_dusted)
    with open(input_json_dusted,'rb') as f_read:
        simplealign_dict = pickle.load(f_read)
    
        for th_simple_align in thresholds_simple_align:
            for threshold_factor_histogram in threshold_factor_histograms:
                acc = []
                for top_n in top_ns:
                    # Get output segments from dusted filtered by threshold_factor and sorted by average score
                    pred_segments = get_filtered_segments_simple_align(simplealign_dict, th_simple_align, threshold_factor_histogram)

                    top_pred_segments = get_top_audios_simple_align(pred_segments,top_n, segs_per_audio=2)

                    pred_segments_final = []
                    for pred in tqdm(top_pred_segments):
                        pred_out = pred.copy()
                        
                        xwav_orig, _ = torchaudio.load(pred['name'])
                        xwav_orig = xwav_orig.unsqueeze(0).cuda()
                        
                        # Take only segments bigger than 100ms
                        if pred['segment'][1] - pred['segment'][0] >= 0.1:
                            pass
                        else:
                            continue
                        # Convert [start, end] seconds to sample indices
                        start_sample = int(pred['segment'][0] * 16000)
                        end_sample = int(pred['segment'][1] * 16000)
                        
                        # Crop waveform
                        segment = xwav_orig[:, :, start_sample:end_sample]  # keep channel dim
                        
                        # Add batch dimension and send to GPU
                        segment = segment.cuda()  # shape: [1, channels, time]
                        
                        # Extract features
                        pred_out['feats'] = encode(hubert, segment).squeeze().cpu().numpy()
                        
                        pred_out['asr'] = asr_model.transcribe(segment.squeeze().squeeze(), return_hypotheses=False)[0][0]
                        pred_out['labels'] = falign_dict[pred['name']][0]
                        pred_out['text_lemma'] = falign_dict[pred['name']][1]
                        
                        pred_segments_final.append(pred_out)
                    
                    out_file = os.path.join(out_dir, f'{word}_top_n_segments.pkl')
                    
                    torch.save({f'{word}':pred_segments_final},out_file)