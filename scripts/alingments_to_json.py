import os
import sys
import torch
import torchaudio
from scipy.io.wavfile import write
import json
import argparse
import os

# Add the parent directory of /scripts (i.e., /aligner/) to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.utils import process_intervals_from_file,force_align

if __name__ == "__main__":
    print(os.getcwd())
    
    #word_intervals = process_intervals_from_file('dataset/yfacc_alignments')
    #with open('test_ref_alignments.json','w') as f:
    #    json.dump(word_intervals,f,ensure_ascii=False,indent=4)
        
    forced_alignments = force_align('dataset/romanized_transcripts/train_yoruba.txt','/mnt/private-share/speechDatabases/YFACC/processed/wav_16k/flickr_audio_yoruba_train')
    with open('dataset/train_forced_alignments.json','w') as f:
        json.dump(forced_alignments,f,ensure_ascii=False,indent=4)
    
    #with open('test_ref_alignments.json','r') as f:
    #    dict_ref = json.loads(f.read())
    
    #with open('test_forced_alignments.json','r') as f:
    #    dict_forced = json.loads(f.read())
    