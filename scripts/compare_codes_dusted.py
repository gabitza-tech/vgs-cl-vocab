import sys
import json
import torch
import torchaudio
from tqdm import tqdm

from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection
from utils.utils import extract_segments_with_mapping

# Arguments
input_json = sys.argv[1]
audio1_path = sys.argv[2]
audio2_path = sys.argv[3]

# Constants
search_word = "snow"
vad_path = "vad_train_10k_english.json"

# Load VAD
with open(vad_path, 'r') as f:
    vad_dict = json.load(f)

# Load JSON and extract only info for audio1 and audio2
forced_alignments = {}
with open(input_json, 'r') as f:
    for line in f:
        data = json.loads(line.strip())
        if data["audio_filepath"] in [audio1_path, audio2_path]:
            forced_alignments[data["audio_filepath"]] = data["forced_alignments_lemmatized"]
        if len(forced_alignments) == 2:
            break

# Load models
hubert, encode = torch.hub.load("bshall/dusted:main", "hubert", language="english", trust_repo=True)
hubert = hubert.cuda()
kmeans, segment = torch.hub.load("bshall/dusted:main", "kmeans", language="english", trust_repo=True)

def process_audio(audio_path):
    wav, _ = torchaudio.load(audio_path)
    #vad_segments = vad_dict[audio_path]
    #wav_vad, original_mapping = extract_segments_with_mapping(wav, vad_segments, 16000)
    xwav = wav.unsqueeze(0).cuda()

    x = encode(hubert, xwav).squeeze().cpu().numpy()
    xcodes, xboundaries = segment(x, kmeans.cluster_centers_, gamma=0.2)

    # Get code indices corresponding to "mountain"
    fa_indexes = []
    for align in forced_alignments[audio_path]:
        word = align[0]
        start_sec = align[1]
        end_sec = align[2]
        found_word = []
        if search_word in word:
            start = int(start_sec / 0.02)
            end = int(end_sec / 0.02)
            print(start, end)
            print(xboundaries)
            found_word = []
            for i, b in enumerate(xboundaries):
                if start <= b <= end:
                    found_word.append(i)
            fa_indexes.append(found_word)
    return [xcodes[i] for i in fa_indexes]

# Get codes
mountain_codes1 = process_audio(audio1_path)
mountain_codes2 = process_audio(audio2_path)

# Output
print(f"{search_word} codes for {audio1_path}: {mountain_codes1}")
print(f"{search_word} codes for {audio2_path}: {mountain_codes2}")
