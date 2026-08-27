import os
import sys
import torch
import torchaudio
from scipy.io.wavfile import write
import json
import argparse

# Add the parent directory of /scripts (i.e., /aligner/) to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.utils import process_intervals_from_file,force_align,normalize_uroman


wav_dir = '/mnt/private-share/speechDatabases/YFACC/processed/wav_16k/flickr_audio_yoruba_train'
images_dir = '/mnt/private-share/speechDatabases/flickr8k/image/Flicker8k_Dataset'
romanized_transcripts = '/mnt/private-share/speechDatabases/YFACC/processed/romanized_transcripts/train_yoruba.txt'
transcripts = '/mnt/private-share/speechDatabases/YFACC/Flickr8k_text/Flickr8k.token.train_yoruba.txt'
ref_alignments = 'dataset/train_ref_alignments.json'
forced_alignments = 'dataset/train_forced_alignments.json'

if __name__ == "__main__":
    with open(romanized_transcripts,'r') as f:
        romanized_rows = f.readlines()
    
    with open(transcripts, 'r') as f:
        normal_text_rows = f.readlines()
    
    images = []
    wavs = []
    normal_texts = []
    romanized_texts = []
    filenames = []
    for row in romanized_rows:
        filename = row.strip().split('.')[0]
        image = os.path.join(images_dir,row.strip().split('#')[0])
        text = ' '.join(row.strip().split()[1:])
        wav_filename = 'S001_' + row.strip().split('.')[0]+'_0.wav'
        
        filenames.append(filename)
        images.append(image)
        romanized_texts.append(text)    

        if wav_filename in os.listdir(wav_dir):
            wavs.append(os.path.join(wav_dir,wav_filename))
        else:
            wavs.append("")
        
    for row in normal_text_rows:
        text = ' '.join(row.strip().split()[1:])
        normal_texts.append(text)
    
    if os.path.exists(ref_alignments):
        with open(ref_alignments,'r') as f:
            ref_align_dict = json.loads(f.read())
    
    with open(forced_alignments,'r') as f:
        forced_align_dict = json.loads(f.read())
    
    forced_list = []
    for filename in filenames:
        if filename in forced_align_dict.keys():
            forced_list.append(forced_align_dict[filename])
        else:
            forced_list.append([])
    
    ref_list = []
    for filename in filenames:
        if os.path.exists(ref_alignments):
            if filename in ref_align_dict.keys():
                ref_list.append(ref_align_dict[filename])
            else:
                ref_list.append([])
        else:
            ref_list.append([])
            
    with open('output.json','a') as f:
        for wav, image, normal_text, romanized_text, ref, forced in zip(wavs,images,normal_texts,romanized_texts,ref_list,forced_list):
            input = {}
            
            input['audio_filepath'] = wav
            input['image_filepath'] = image 
            input['text'] = normal_text
            input['romanized_text'] = normalize_uroman(romanized_text)
            input['gt_alignments'] = ref
            input['forced_alignments'] = forced
            
            json.dump(input,f)
            f.write('\n')     
        

    
    
        
    
    