import torch, torchaudio
import sys
import json
import os

import wave
import numpy as np
from tqdm import tqdm
# instantiate the model
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection

# Dataset on which we search
input_json = sys.argv[1]
out_json = sys.argv[2]

model = Model.from_pretrained(
  "pyannote/segmentation-3.0", 
  use_auth_token="")
pipeline = VoiceActivityDetection(segmentation=model)
HYPER_PARAMETERS = {
  # remove speech regions shorter than that many seconds.
  "min_duration_on": 0.0,
  # fill non-speech regions shorter than that many seconds.
  "min_duration_off": 0.0
}
pipeline.instantiate(HYPER_PARAMETERS)

with open(input_json,'r') as f:
    rows = f.readlines()
    
audio_files = []
for row in rows:
  data = json.loads(row.strip())
  audio_files.append(data['audio_filepath'])  
    
vad_dict = {}
for audio in tqdm(audio_files):
    vad_dict[audio] = []
    try:
      vad = pipeline(audio)
      for speech in vad.get_timeline().support():
          vad_dict[audio].append([speech.start,speech.end])
    except:
      continue

with open(out_json,'w') as f:
    json.dump(vad_dict,f)
