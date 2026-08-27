import torch
import torchaudio

from typing import List
import IPython
import matplotlib.pyplot as plt
import re
import os
import json

import os
import torch
import torchaudio
from scipy.io.wavfile import write
from typing import List

import IPython
import matplotlib.pyplot as plt

from torchaudio.pipelines import MMS_FA as bundle
import numpy as np
import uroman as ur
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d

import time

def process_intervals_from_file(full_path):
    uroman = ur.Uroman()
    
    if not os.path.isdir(full_path):
        word_intervals = {}
        filename = full_path.split('.')[0]
        word_intervals[filename] = []
        # Regular expression to match intervals with words
        interval_pattern = re.compile(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"')

        encodings_to_try = ['utf-16', 'utf-8-sig', 'latin-1', 'iso-8859-1']
            
        for encoding in encodings_to_try:
            try:
                with open(full_path, 'r', encoding=encoding) as file:
                    file_content = file.read()
                break  # Break the loop if read is successful
            except Exception as e:
                print(f"Error reading with encoding {encoding}: {e}")
                continue  # Try the next encoding

        # Find all matches in the file content
        matches = interval_pattern.findall(file_content)

        # Process each match
        for match in matches:
            xmin, xmax, text = match
            if text.strip():  # Only add non-empty text
                uroman_text = uroman.romanize_string(text)
                word_intervals[filename].append([uroman_text, float(xmin), float(xmax)])

    else:
        word_intervals = {}
        for file in sorted(os.listdir(full_path)):
            if '.md' in file:
                continue
            
            filepath = os.path.join(full_path,file)
            filename = file.split('_0.')[0]
            word_intervals[filename] = []
            # Regular expression to match intervals with words
            interval_pattern = re.compile(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"')

            print(filepath)
             # Try reading the file with different encodings
            encodings_to_try = ['utf-16', 'utf-8-sig', 'latin-1', 'iso-8859-1']
            
            for encoding in encodings_to_try:
                try:
                    with open(filepath, 'r', encoding=encoding) as file:
                        file_content = file.read()
                    break  # Break the loop if read is successful
                except Exception as e:
                    print(f"Error reading with encoding {encoding}: {e}")
                    continue  # Try the next encoding

            # Find all matches in the file content
            matches = interval_pattern.findall(file_content)

            # Process each match
            for match in matches:
                xmin, xmax, text = match
                
                if text.strip():  # Only add non-empty text
                    uroman_text = uroman.romanize_string(text)
                    word_intervals[filename].append([uroman_text, float(xmin), float(xmax)])
            
    return word_intervals

def romanize(text):
    uroman = ur.Uroman()
    uroman_text = uroman.romanize_string(text)
    return uroman_text

def normalize_uroman(text):
    text = text.lower()
    text = text.replace("’", "'")
    text = re.sub("([^a-z' ])", " ", text)
    text = re.sub(' +', ' ', text)
    return text.strip()


def force_align(input_file, wav_dir,device='cuda'):
    
    wav_files = os.listdir(wav_dir)
     
    with open(input_file, 'r') as f:
        rows = f.readlines()
        
    model = bundle.get_model()
    model.to(device)

    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    word_intervals = {}
    for row in rows:
        row = row.strip().split()
        filename = row[0].split('.')[0]
        wav_name = 'S001_' + filename +'_0.wav'

        word_intervals[filename] = []

        if wav_name not in wav_files:
            continue
        
        text = ' '.join(row[1:])
        text_normalized = normalize_uroman(text)
        print(text_normalized)

        filepath = os.path.join(wav_dir,wav_name)

        # Step 1: Load the audio file (assuming it's a 48kHz, 2-channel file)
        try:
            waveform, sample_rate = torchaudio.load(filepath)
        except Exception as e:
            print(e)
            continue

        transcript = text_normalized.split()
        tokens = tokenizer(transcript)

        with torch.inference_mode():
            emission, _ = model(waveform.to(device))
            token_spans = aligner(emission[0], tokenizer(transcript))

        num_frames = emission.size(1)
        ratio = waveform.size(1) / num_frames
        
        for i,word in enumerate(transcript):
        
            x0 = int(ratio * token_spans[i][0].start)/16000
            x1 = int(ratio * token_spans[i][-1].end)/16000
            score = sum(s.score * len(s) for s in token_spans[i]) / sum(len(s) for s in token_spans[i])
            word_intervals[filename].append([word, float(x0), float(x1), score])
        
    return word_intervals    

def filter_vad(vad_seg,a0,an):
    """
    Based on a list of speech segments obtained using VAD, clean the DUSTED predictions,
    That are outside the speech intervals. It's like a filtering method/post-processing.
    """
    for start,end in vad_seg:
        overlap_start = max(start, a0)
        overlap_end = min(end, an)

        # If there's a valid overlap, add it to the results
        if overlap_start < overlap_end:
            return [overlap_start,overlap_end]
    
    return []


def extract_segments_with_mapping(wav, vad_segments, sample_rate):
    """
    Extracts segments from the audio based on VAD and keeps track of their original timestamps.
    
    Parameters:
        wav (Tensor): The audio waveform (1, num_samples).
        vad_segments (list of tuples): List of (start, end) times in seconds from VAD.
        sample_rate (int): The sample rate of the audio.
    
    Returns:
        concatenated (Tensor): Concatenated segments of the waveform.
        original_mapping (list of tuples): A list of tuples, each containing:
            - start time of the segment in the original audio.
            - end time of the segment in the original audio.
            - start time of the segment in the concatenated audio.
    """
    segments = []
    original_mapping = []
    total_previous_speech = 0.0
    cumulative_noise = 0.0  # Track the cumulative time in the concatenated audio
    
    for start, end in vad_segments:
        start_idx = int(start * sample_rate)
        end_idx = int(end * sample_rate)
        
        # Extract the segment
        segment = wav[:, start_idx:end_idx]
        segments.append(segment)
    
        # Update cumulative time in the concatenated audio
        cumulative_noise = (start - total_previous_speech)
        total_previous_speech += (end - start)
        
        # Record the mapping of this segment
        original_mapping.append((start, end, cumulative_noise))

    if segments:
        concatenated = torch.cat(segments, dim=1)  # Concatenate along the time dimension
    else:
        concatenated = None  # Return an empty tensor if no segments
    
    return concatenated, original_mapping

def remap_boundary_dfa(a0, an, boundaries, original_mapping):
    """
    Function used to map the timestamp extracted with DUSTED after applying VAD on the raw audios.
    We need to map the timestamps from the trimmed audio (after removing noise) back to the original audio length.
    """
    # Get boundary in time (relative to concatenated VAD audio)
    start_dusted = boundaries[a0] * 0.02  # Convert to seconds (0.02s per frame)
    end_dusted = boundaries[an] * 0.02

    mapped_start = None
    mapped_end = None
    output_intervals = []
    count = 0 
    for orig_start, orig_end, concat_offset in original_mapping:
        #print(f'Index interval speech: {count}')
        count += 1
        # Map back to original audio
        #print(f'Speech start:{orig_start}')
        #print(f'Speech end:{orig_end}')
        #print(f'Noise offset: {concat_offset}')

        if orig_start <= start_dusted + concat_offset <= orig_end and orig_start <= end_dusted + concat_offset <= orig_end:
            mapped_start = round((start_dusted + concat_offset),2)
            mapped_end = round((end_dusted + concat_offset),2)
            output_intervals.append((mapped_start,mapped_end))
        
        # If start and end of dusted segment is not inside a speech segment, we will split it in two, because 
        # there is noise inbetween
        if orig_start <= start_dusted + concat_offset <= orig_end and end_dusted + concat_offset > orig_end:
            mapped_start = round((start_dusted + concat_offset),2)
            output_intervals.append((mapped_start,round(orig_end,2)))
            
        if orig_start <= end_dusted + concat_offset <= orig_end and start_dusted + concat_offset < orig_start:
            mapped_end = round((end_dusted + concat_offset),2)
            output_intervals.append((round(orig_start,2),mapped_end))
    
    if len(output_intervals) > 0:
        return output_intervals
    else: 
        return None  # Shouldn't occur if mappings are accurate
    
def write_seg_disk(audio_name, interval, results, out_dir):
    start = interval[0]
    end = interval[1]
    audio1,_ = torchaudio.load(audio_name)
    out_wav = audio1[..., round(start*16000):round(end*16000)].squeeze().cpu().numpy()
    sample_rate = 16000
    result_status = 0
    for result in results: 
        if audio_name == result['name'] and start == result['segment'][0] and end == result['segment'][1]:
            if result['is-correct']:
                result_status = 1
            else:
                result_status = 0
            
    full_audio_name = os.path.splitext(os.path.basename(audio_name))[0]+"-"+str(round(start,2))+"-"+str(round(end,2))+"-"+str(result_status)+".wav"
    # Save to disk as a .wav file
    write(os.path.join(out_dir,full_audio_name), sample_rate, out_wav)

def write_pairs_disk(audio1,audio1_name,audio2,audio2_name,interval1,interval2,pair_dir1,pair_dir2):
    
    start_a1,end_a1 = interval1
    start_a2,end_a2 = interval2
    
    if not os.path.exists(pair_dir1):
        os.mkdir(pair_dir1)
    if not os.path.exists(pair_dir2):
        os.mkdir(pair_dir2)

    out_wav1 = audio1[..., round(start_a1*16000):round(end_a1*16000)].squeeze().cpu().numpy()
    out_wav2 = audio2[..., round(start_a2*16000):round(end_a2*16000)].squeeze().cpu().numpy()
    rate = 16000
    # Save to disk as a .wav file
    write(os.path.join(pair_dir1,os.path.basename(audio1_name)), rate, out_wav1)
    write(os.path.join(pair_dir1,os.path.basename(audio2_name)), rate, out_wav2)
    write(os.path.join(pair_dir2,os.path.basename(audio1_name)), rate, out_wav1)
    write(os.path.join(pair_dir2,os.path.basename(audio2_name)), rate, out_wav2)
    
def dusted(audio1, audio2, models, vad_before=True, vad_after=False, gamma=0.2, gap=1, min_duration=0.2, threshold=6, write_disk=False):
    """
    Takes 2 audios as input to be passed through DUSTED.
    It may use VAD before or after the raw audios (to filter noise).
    Return the start-end intervals in seconds for each audio for the detected pairs.
    List of lists: [[start_audio1,end_audio1],[start_audio2,end_audio2],...] 
    And multiple pairs of start-end for each audio.
    Returned in SECONDS.
    """
    pair_dir_root = 'output_pairs'
    if not os.path.exists(pair_dir_root):
        os.mkdir(pair_dir_root)
        
    subdir_name1 = os.path.splitext(os.path.basename(audio1))[0]
    if not os.path.exists(os.path.join(pair_dir_root,subdir_name1)):
        os.mkdir(os.path.join(pair_dir_root,subdir_name1))
    
    subdir_name2 = os.path.splitext(os.path.basename(audio2))[0]
    if not os.path.exists(os.path.join(pair_dir_root,subdir_name2)):
        os.mkdir(os.path.join(pair_dir_root,subdir_name2))
    
    pair = 0
    hubert, encode = models['hubert'],models['encode']
    kmeans, segment = models['kmeans'],models['segment']
    sim, match = models['sim'],models['match']
    pipeline = models['pyannote_pipeline']
    
    output_intervals = []
    
    if vad_before or vad_after:
        vad_dict = {}
        for audio in [audio1,audio2]:
            vad_dict[audio] = []
            vad = pipeline(audio)
            for speech in vad.get_timeline().support():
                vad_dict[audio].append([speech.start,speech.end])
                
    # FEATURE EXTRACTION USING HUBERT + CLUSTERING & DUSTED
    xwav_orig, _ = torchaudio.load(audio1)
    ywav_orig, _ = torchaudio.load(audio2)
    # If we apply VAD before raw audios
    if vad_before:
        xwav, x_original_mapping = extract_segments_with_mapping(xwav_orig, vad_dict[audio1],16000)
        ywav, y_original_mapping = extract_segments_with_mapping(ywav_orig, vad_dict[audio2],16000)
    xwav = xwav.unsqueeze(0).cuda()
    ywav = ywav.unsqueeze(0).cuda()
    print(xwav.shape)
    try:
        x = encode(hubert, xwav).squeeze().cpu().numpy()
        y = encode(hubert, ywav).squeeze().cpu().numpy()
    except:
        print(f"Could not encode with huber x or y.")
        return []
    xcodes, xboundaries = segment(x, kmeans.cluster_centers_, gamma=gamma)
    ycodes, yboundaries = segment(y, kmeans.cluster_centers_, gamma=gamma)
    
    # Similarity matching
    for path, a, b, similarity in match(xcodes, ycodes, sim, gap=gap, threshold=threshold):
        a0, b0 = path[0]
        an, bn = path[-1]
        
                    
        if vad_before:
            # Remap x boundaries
            a_intervals = remap_boundary_dfa(a0 - 1, an ,xboundaries, x_original_mapping)
            # Remap y boundaries
            b_intervals = remap_boundary_dfa(b0 - 1, bn, yboundaries, y_original_mapping)
            
            for (start_a1,end_a1), (start_a2,end_a2) in zip(a_intervals, b_intervals):
                if end_a1 - start_a1 <= min_duration or end_a2 - start_a2 <= min_duration:
                    continue
                output_intervals.append([[start_a1,end_a1],[start_a2,end_a2]])
                #print(output_intervals)
                pair_dir1 = os.path.join(pair_dir_root,subdir_name1,f'pair_{pair}')
                pair_dir2 = os.path.join(pair_dir_root,subdir_name2,f'pair_{pair}')
                
                if write_disk:
                    write_pairs_disk(xwav_orig,audio1,ywav_orig,audio2,[start_a1,end_a1],[start_a2,end_a2],pair_dir1,pair_dir2)

                pair+=1
        elif vad_after:
            try:
                start_a1, end_a1 = filter_vad(vad_dict[audio1],round(xboundaries[a0 - 1] * 0.02, 2),round(xboundaries[an] * 0.02, 2))
                start_a2, end_a2 = filter_vad(vad_dict[audio2],round(yboundaries[b0 - 1] * 0.02, 2),round(yboundaries[bn] * 0.02, 2))
                if end_a1 - start_a1 <= min_duration or end_a2 - start_a2 <= min_duration:
                    continue
                output_intervals.append([[start_a1,end_a1],[start_a2,end_a2]])
                
                if write_disk:
                    write_pairs_disk(xwav_orig,audio1,ywav_orig,audio2,[start_a1,end_a1],[start_a2,end_a2],pair_dir1,pair_dir2)

                pair += 1
                #print(output_intervals)
            except:
                continue
        else:
            start_a1 = round(xboundaries[a0 - 1] * 0.02,2)
            end_a1 = round(xboundaries[an] * 0.02,2)
            start_a2 = round(yboundaries[b0 - 1] * 0.02,2)
            end_a2 = round(yboundaries[bn] * 0.02,2)
            if end_a1 - start_a1 <= min_duration or end_a2 - start_a2 <= min_duration:
                    continue
            output_intervals.append([[start_a1,end_a1],[start_a2,end_a2]])
            
            if write_disk:
                write_pairs_disk(xwav_orig,audio1,ywav_orig,audio2,[start_a1,end_a1],[start_a2,end_a2],pair_dir1,pair_dir2)
            
            pair += 1
            
    return output_intervals

def cfa(audio1, audio2, models, alignments, vad=True):

    import seaborn as sns

    def get_frame_range(word_alignment, frame_shift=0.02):
        """
        Converts time-based alignment to frame indices.
        """
        return [(word, int(start / frame_shift), int(end / frame_shift)) 
                for word, start, end, _ in word_alignment]

    def plot_frame_level_heatmap(similarity_matrix, tokens1, tokens2, ranges1, ranges2, title=""):
        """
        Plots a heatmap where the axes are labeled by word spans.
        """
        plt.figure(figsize=(10, 8))
        ax = sns.heatmap(similarity_matrix, cmap='jet')

        # Set x-ticks in the middle of each token span
        x_ticks = [start + (end - start) // 2 for _, start, end in ranges2]
        x_labels = [word for word, _, _ in ranges2]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, rotation=90)

        y_ticks = [start + (end - start) // 2 for _, start, end in ranges1]
        y_labels = [word for word, _, _ in ranges1]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, rotation=0)

        plt.xlabel("Audio 1 (words)")
        plt.ylabel("Audio 2 (words)")
        plt.title(title)
        plt.tight_layout()
        plt.savefig('att.png')

    # Load HuBERT base model from torchaudio
    bundle = torchaudio.pipelines.HUBERT_BASE
    model_hubert = bundle.get_model().cuda()
    pipeline = models['pyannote_pipeline']

    if vad:
        vad_dict = {}
        for audio in [audio1,audio2]:
            vad_dict[audio] = []
            vad = pipeline(audio)
            for speech in vad.get_timeline().support():
                start = int(speech.start/0.02)
                end = int(speech.end/0.02)
                vad_dict[audio].append([start,end])#speech.start,speech.end])
                
    print(vad_dict)


    hubert, encode = models['hubert'],models['encode']
    # Extract HuBERT features
    def extract_hubert_features(waveform):
        with torch.inference_mode():
            features, _ = model_hubert(waveform)  # Output shape: [1, T, 768]
        return features.squeeze(0)  # [T, 768] — T depends on audio length

    xwav, _ = torchaudio.load(audio1)
    ywav, _ = torchaudio.load(audio2)
    xwav = xwav.unsqueeze(0).cuda()
    ywav = ywav.unsqueeze(0).cuda()


    print(xwav.shape)
    print(ywav.shape)

    try:
        #x = encode(hubert, xwav).squeeze().cpu().numpy()
        #y = encode(hubert, ywav).squeeze().cpu().numpy()
        x = extract_hubert_features(xwav.squeeze(0)).cpu().numpy()
        y = extract_hubert_features(ywav.squeeze(0)).cpu().numpy()
    except:
        print(f"Could not encode with huber x or y.")
        return []
    
    def filter_features(x,vad_segs):
        # Create a mask: start with all zeros (False), mark speech frames as True
        mask = np.zeros(x.shape[0], dtype=bool)
        for start, end in vad_segs:
            mask[start:end + 1] = True  # Include the 'end' frame

        # Zero out non-speech frames
        x[~mask] = 0
        
        return x
    
    if vad:
        x = filter_features(x,vad_dict[audio1])
        y = filter_features(y,vad_dict[audio2])
    print(x.shape)
    print(y.shape)

    # Compute attention
    attention = compute_similarity_matrix(x, y, method="cosine")  # or "dot"
    
    #min_val = np.nanmin(attention)
    attention = np.nan_to_num(attention, nan=0)#min_val)

    print(attention)
    print(attention.shape)

    forced_alignments1 = alignments[audio1]
    forced_alignments2 = alignments[audio2]
    
    print(x.shape)
    print(y.shape)
    print(forced_alignments1)
    print(forced_alignments2)

    # Convert to frame ranges
    ranges1 = get_frame_range(forced_alignments1)
    ranges2 = get_frame_range(forced_alignments2)
    
    plot_frame_level_heatmap(attention, [r[0] for r in ranges1], [r[0] for r in ranges2], ranges1, ranges2,
                         title="Frame-Level Attention Between Audio 1 and Audio 2")


def remove_short_intervals_old(arr, min_bins):
    """
    Set contiguous non-zero segments shorter than min_bins to 0.
    """
    arr = arr.copy()
    start = None

    for i, val in enumerate(arr):
        if val != 0 and start is None:
            start = i
        elif val == 0 and start is not None:
            if i - start < min_bins:
                arr[start:i] = 0
            start = None

    # Handle case where segment goes until the end
    if start is not None and len(arr) - start < min_bins:
        arr[start:] = 0

    return arr

def remove_short_intervals(arr, min_bins):
    """
    Remove contiguous non-zero segments shorter than min_bins.
    Fully vectorized (much faster).
    """
    arr = arr.copy()
    mask = arr != 0

    if not np.any(mask):
        return arr

    # Find segment boundaries
    diff = np.diff(mask.astype(np.int8))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1

    # Handle edge cases
    if mask[0]:
        starts = np.insert(starts, 0, 0)
    if mask[-1]:
        ends = np.append(ends, len(mask))

    lengths = ends - starts
    short_segments = lengths < min_bins

    # Zero out short segments
    for s, e in zip(starts[short_segments], ends[short_segments]):
        arr[s:e] = 0

    return arr

def compute_histogram_dfa(word_data, input_dataset, th_global=0.5, bin_size=0.02):
    """
    Given an input json that contains the output dictionary from DUSTED, compute histograms.
    """
    histograms = {}
    
    alignments = {}
    with open(input_dataset,'r') as f:
        rows = f.readlines()
        for row in rows:
            data = json.loads(row.strip())
            alignments[data['audio_filepath']] = data['forced_alignments_lemma']
    
    # First pass: compute histograms and find global peak if needed
    file_histograms = {}  # Temporary storage for histograms
    for file_path, data in word_data.items():
        total_dur = data["total_dur"]
        try:
            intervals = [interval for key in data['dfa'] for interval in data['dfa'][key]]
        except:
            intervals = [interval for key in data['dusted'] for interval in data['dusted'][key]]
        #print(f'For {file_path} we have {len(intervals)} alignments.')

        # Calculate number of bins
        num_bins = int((total_dur + bin_size) // bin_size)
        histogram = np.zeros(num_bins, dtype=int)

        # Process intervals and update histogram
        for start, end in intervals:
            start_bin = int(start // bin_size)
            end_bin = int((end - bin_size) // bin_size)  # Ensure end is inclusive
            for bin_idx in range(start_bin, end_bin + 1):
                histogram[bin_idx] += 1

        file_histograms[file_path] = {
            "histogram": histogram,
            "alignments": alignments[file_path],
            "total_dur": total_dur
        }

    # Second pass: apply threshold filtering
    for file_path, file_data in file_histograms.items():
        histogram = file_data["histogram"]
        alignments = file_data["alignments"]
        total_dur = file_data["total_dur"]
        
        # Compute peak value
        peak_value = max(histogram)
        tau = int(th_global * peak_value)

        # Filter bins below threshold
        filtered_histogram = [count if count >= tau else 0 for count in histogram]
        filtered_histogram = remove_short_intervals(np.array(filtered_histogram), 10).tolist() ##
        
        histograms[file_path] = {}
        if any(value != 0 for value in histogram.tolist()):
            histograms[file_path]['list'] = filtered_histogram#.tolist()
            histograms[file_path]['alignments'] = alignments
            histograms[file_path]['total_dur'] = total_dur

    return histograms

def compute_histogram_dfa_neg_mining(word_data, 
                                     input_dataset, 
                                     th_global=0.5, 
                                     min_dur_local=0.0,
                                     min_dur_global=0.0,
                                     neg_mining=True,
                                     bin_size=0.02):
    
    # ---- Load alignments efficiently ----
    alignments = {}
    with open(input_dataset,'r') as f:
        rows = f.readlines()
        for row in rows:
            data = json.loads(row.strip())
            alignments[data['audio_filepath']] = data['forced_alignments_lemma']
    
    histograms = {}
    
    # First pass: compute histograms and find global peak if needed
    file_histograms = {}  # Temporary storage for histograms
    for file_path, data in word_data.items():
        total_dur = data["total_dur"]
        
        intervals = [interval for key in data['dfa'] for interval in data['dfa'][key]]
        # Subtract negative samples in case we use Negative Mining
        # Else skip :) 
        if not neg_mining or "negative_dfa" not in data.keys():
            intervals_neg = []
        else:
            intervals_neg = [interval for key in data['negative_dfa'] for interval in data['negative_dfa'][key]]
    
        # Calculate number of bins
        num_bins = int((total_dur + bin_size) // bin_size)
        histogram = np.zeros(num_bins, dtype=int)

        #########
        #POSITIVE MINING
        #########
        # Process intervals and update histogram
        for start, end in intervals:
            
            # Remove short intervals for alignment pairs.
            if end-start < min_dur_local:
                continue
            
            start_bin = int(start // bin_size)
            end_bin = int((end - bin_size) // bin_size)  # Ensure end is inclusive
            for bin_idx in range(start_bin, end_bin + 1):
                histogram[bin_idx] += 1
        
        #########
        #NEGATIVE MINING
        #########
        
        for start, end in intervals_neg:
            # Remove short intervals for negative alignment pairs
            if end-start < min_dur_local:
                continue
            
            start_bin = int(start // bin_size)
            end_bin = int((end - bin_size) // bin_size)  # Ensure end is inclusive
            for bin_idx in range(start_bin, end_bin + 1):
                histogram[bin_idx] -= 1
    
        file_histograms[file_path] = {
            "histogram": histogram,
            "alignments": alignments[file_path],
            "total_dur": total_dur
        }

    # Second pass: apply threshold filtering
    for file_path, file_data in file_histograms.items():
        histogram = file_data["histogram"]
        alignments = file_data["alignments"]
        total_dur = file_data["total_dur"]
        
        # Compute peak value
        peak = max(histogram)
        tau = int(th_global * peak)

        # Filter bins below threshold
        filtered_histogram = [count if count >= tau else 0 for count in histogram]
        if min_dur_global:
            bins_min_dur_local = int(min_dur_global / bin_size)
            filtered_histogram = remove_short_intervals(np.array(filtered_histogram), bins_min_dur_local).tolist() ##
        
        histograms[file_path] = {}
        if any(value != 0 for value in histogram.tolist()):
            histograms[file_path]['list'] = filtered_histogram#.tolist()
            histograms[file_path]['alignments'] = alignments
            histograms[file_path]['total_dur'] = total_dur

    return histograms


def compute_histogram_cfa(word_data, input_dataset, th_local=0.7, th_global=0.5, bin_size=0.02):
    """
    Given an input json that contains the output dictionary from DUSTED, compute histograms.
    """
    
    alignments = {}
    with open(input_dataset,'r') as f:
        rows = f.readlines()
        for row in rows:
            data = json.loads(row.strip())
            alignments[data['audio_filepath']] = data['forced_alignments_lemma']
                    

    histograms = {}
    
    for audio1 in word_data.keys():
        aggregated = 0
        for audio2 in word_data[audio1]['cfa'].keys():
            # Filter each individual matrix
            threshold_local = th_local * np.max(word_data[audio1]['cfa'][audio2])
            sim_matrix = np.where(word_data[audio1]['cfa'][audio2] < threshold_local, 0, word_data[audio1]['cfa'][audio2])
            
            sim_matrix = remove_short_intervals(sim_matrix, 10) ##

            # Aggregate after filtering
            aggregated += sim_matrix
            total_dur = len(word_data[audio1]['cfa'][audio2])*bin_size
        
        # Smoothen agregated histogram
        aggregated= gaussian_filter1d(aggregated.astype(np.float32), sigma=1)
        # Filter aggregated histogram
        peak_value = max(aggregated)
        tau = int(th_global * peak_value)
        filtered_aggregated = [count if count >= tau else 0 for count in aggregated]
        
        filtered_aggregated = remove_short_intervals(np.array(filtered_aggregated), 10).tolist() ##

        
        histograms[audio1] = {}
        if any(value != 0 for value in filtered_aggregated):
            histograms[audio1] = {
                "list": filtered_aggregated,
                "alignments": alignments[audio1],
                "total_dur": total_dur
                }

    return histograms

def compute_histogram_cfa_neg_mining(
    word_data,
    input_dataset,
    th_local=0.7,
    th_global=0.5,
    min_dur_local=0.0,
    min_dur_global=0.0,
    neg_mining=True,
    bin_size=0.02,
):

    # ---- Load alignments efficiently ----
    alignments = {}
    with open(input_dataset, "r") as f:
        for row in f:
            data = json.loads(row)
            alignments[data["audio_filepath"]] = data["forced_alignments"]#_lemma"]

    histograms = {}

    for audio1, audio_data in word_data.items():

        aggregated = None
        total_dur = 0
        
        ################
        #POSITIVE MINING
        ################
        for sim in audio_data["cfa"].values():
            sim = np.asarray(sim)

            # Local threshold filtering of aggregated signal
            thr = th_local * sim.max()
            sim_f = sim.copy()
            sim_f[sim_f < thr] = 0

            # Filter short duration intervals for 2 aligned pairs
            if min_dur_local:
                bins_min_dur_local = int(min_dur_local / bin_size)
                sim_f = remove_short_intervals(sim_f, bins_min_dur_local)

            # Aggregate to global signal
            if aggregated is None:
                aggregated = sim_f
            else:
                aggregated += sim_f
                
        ################
        #NEGATIVE MINING
        ################
        if neg_mining and "negative_cfa" in audio_data.keys():
            for sim in audio_data["negative_cfa"].values():

                sim = np.asarray(sim)

                # Local threshold filtering
                thr = th_local * sim.max()
                sim_f = sim.copy()
                sim_f[sim_f < thr] = 0

                # Filter short duration intervals
                if min_dur_local:
                    bins_min_dur_local = int(min_dur_local / bin_size)
                    sim_f = remove_short_intervals(sim_f, bins_min_dur_local)

                # Subtract negatives
                if aggregated is None:
                    aggregated = -sim_f
                else:
                    aggregated -= sim_f

        if aggregated is None:
            continue
        
        total_dur = len(sim) * bin_size
        # ---- Smooth aggregated alignment signal ----
        aggregated = gaussian_filter1d(
            aggregated.astype(np.float32, copy=False), sigma=1
        )

        # Global threshold filtering of aggregated signal
        peak = aggregated.max()
        tau = th_global * peak
        aggregated[aggregated < tau] = 0

        # Filter short duration intervals for the aggregated alignment signal
        if min_dur_global:
            bins_min_dur_global = int(min_dur_global/bin_size)
            aggregated = remove_short_intervals(aggregated, bins_min_dur_global)

        if np.any(aggregated):
            histograms[audio1] = {
                "list": aggregated.tolist(),
                "alignments": alignments[audio1],
                "total_dur": total_dur,
            }

    return histograms


from numba import njit, prange

@njit(parallel=True, fastmath=True)
def aggregate_cfa_matrices(cfa_matrices, th_local):
    n_mats = len(cfa_matrices)
    length = cfa_matrices[0].shape[0]

    aggregated = np.zeros(length, dtype=np.float32)

    for i in prange(n_mats):
        mat = cfa_matrices[i]
        max_val = 0.0

        # manual max (faster in numba)
        for j in range(length):
            if mat[j] > max_val:
                max_val = mat[j]

        threshold = th_local * max_val

        for j in range(length):
            if mat[j] >= threshold:
                aggregated[j] += mat[j]

    return aggregated


def get_filtered_segments_dfa(word_data, input_dataset, th_global=0.5, bin_size=0.02):
    
    # Compute histograms
    histograms = compute_histogram_dfa(word_data, input_dataset, th_global, bin_size)
    
    segments = []
    for file_path, histogram in tqdm(histograms.items()):
        if not bool(histogram):  # Skip empty histograms
            continue

        #bin_counts = histogram['list']
        filtered_bin_counts = histogram['list']
        #alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        if not filtered_bin_counts:  # Handle empty or invalid histograms
            continue
        
        start = 0.0
        end = 0.0
        score = 0
        count_bins = 0
        start_up = False
        for i, bin in enumerate(filtered_bin_counts):
            if bin > 0 and not start_up:
                start = i * bin_size
                start_up = True
                score += bin
                count_bins += 1
            
            if bin > 0 and start_up:
                score += bin
                count_bins += 1
            
            if bin == 0 and start_up:
                end = i * bin_size
                avg_score = score/count_bins
                segments.append([[start,end],avg_score,file_path])
                
                start_up = False
                score = 0
                count_bins = 0
        
        if start_up:
            end = len(filtered_bin_counts)
            avg_score = score/count_bins
            segments.append([[start,end],avg_score,file_path])
    
    sorted_segments = sorted(segments, key=lambda x: x[1], reverse=True)
    final_segments = []
    for segment in sorted_segments:
        final_segments.append({"name":segment[2],"segment":(segment[0][0],segment[0][1]),"score":segment[1]})
        
    return final_segments

def get_filtered_segments_dfa_neg_mining(word_data, 
                                         input_dataset, 
                                         th_global=0.5,
                                         min_dur_local=0.2,
                                         min_dur_global=0.2,
                                         onset=0.0,
                                         offset=0.0,
                                         neg_mining=True,
                                         bin_size=0.02):
    
    start = time.time()
    # Compute histograms
    histograms = compute_histogram_dfa_neg_mining(word_data, 
                                                  input_dataset, 
                                                  th_global, 
                                                  min_dur_local,
                                                  min_dur_global,
                                                  neg_mining, 
                                                  bin_size)
    
    duration = time.time()-start
    print(f"Time taken for histograms: {duration}s")
    
    segments = []
    for file_path, histogram in tqdm(histograms.items()):
        if not bool(histogram):  # Skip empty histograms
            continue

        filtered_bin_counts = histogram['list']
        #alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        if not filtered_bin_counts:  # Handle empty or invalid histograms
            continue
        
        start = 0.0
        end = 0.0
        score = 0
        count_bins = 0
        start_up = False
        for i, bin in enumerate(filtered_bin_counts):
            if bin > 0 and not start_up:
                start = i * bin_size
                start_up = True
                score += bin
                count_bins += 1
            
            if bin > 0 and start_up:
                score += bin
                count_bins += 1
            
            if bin == 0 and start_up:
                end = i * bin_size
                avg_score = score/count_bins
                segments.append([[start,end],avg_score,file_path,total_dur])
                
                start_up = False
                score = 0
                count_bins = 0
        
        if start_up:
            end = len(filtered_bin_counts)
            avg_score = score/count_bins
            segments.append([[start,end],avg_score,file_path,total_dur])
    
    sorted_segments = sorted(segments, key=lambda x: x[1], reverse=True)
    final_segments = []
    for segment in sorted_segments:
        
        # ONSET and OFFSET computation
        start_segment = max(0, segment[0][0] - onset) # Add a buffer at beginning; Do not surpass start of audio
        end_segment = min(segment[0][1] + offset, segment[3]) # Add a buffer at the end; Do not surpass end of audio (segment[3])
        
        
        final_segments.append({"name":segment[2],"segment":(start_segment,end_segment),"score":segment[1]})
        
    return final_segments

def get_filtered_segments_cfa(word_data, input_dataset, th_local=0.4, th_global=0.7, bin_size=0.02):
    
    # Compute histograms
    histograms = compute_histogram_cfa(word_data, input_dataset, th_local, th_global, bin_size)
        
    segments = []
    for file_path, histogram in tqdm(histograms.items()):
        if not bool(histogram):  # Skip empty histograms
            continue

        #bin_counts = histogram['list']
        filtered_bin_counts = histogram['list']
        #alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        if not filtered_bin_counts:  # Handle empty or invalid histograms
            continue
        
        start = 0.0
        end = 0.0
        score = 0
        count_bins = 0
        start_up = False
        for i, bin in enumerate(filtered_bin_counts):
            if bin > 0 and not start_up:
                start = i * bin_size
                start_up = True
                score += bin
                count_bins += 1
            
            if bin > 0 and start_up:
                score += bin
                count_bins += 1
            
            if bin == 0 and start_up:
                end = i * bin_size
                avg_score = score/count_bins
                segments.append([[start,end],avg_score,file_path])
                
                start_up = False
                score = 0
                count_bins = 0
        
        if start_up:
            end = bin_size*len(filtered_bin_counts)
            avg_score = score/count_bins
            segments.append([[start,end],avg_score,file_path])
    
    sorted_segments = sorted(segments, key=lambda x: x[1], reverse=True)
    final_segments = []
    for segment in sorted_segments:
        final_segments.append({"name":segment[2],"segment":(segment[0][0],segment[0][1]),"score":segment[1]})
    
    return final_segments

def get_filtered_segments_cfa_neg_mining(word_data, 
                                         input_dataset, 
                                         th_local=0.4, 
                                         th_global=0.7, 
                                         min_dur_local=0.2,
                                         min_dur_global=0.2,
                                         onset=0.0,
                                         offset=0.0,
                                         neg_mining=True,
                                         bin_size=0.02):
    
    start = time.time()
    # Compute histograms
    histograms = compute_histogram_cfa_neg_mining(word_data, 
                                                  input_dataset, 
                                                  th_local, 
                                                  th_global,
                                                  min_dur_local,
                                                  min_dur_global,
                                                  neg_mining, 
                                                  bin_size)
    
    duration = time.time()-start
    print(f"Time taken for histograms: {duration}s")
    
    segments = []
    for file_path, histogram in tqdm(histograms.items()):
        if not bool(histogram):  # Skip empty histograms
            continue

        filtered_bin_counts = histogram['list']
        #alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        if not filtered_bin_counts:  # Handle empty or invalid histograms
            continue
        
        start = 0.0
        end = 0.0
        score = 0
        count_bins = 0
        start_up = False
        for i, bin in enumerate(filtered_bin_counts):
            if bin > 0 and not start_up:
                start = i * bin_size
                start_up = True
                score += bin
                count_bins += 1
            
            if bin > 0 and start_up:
                score += bin
                count_bins += 1
            
            if bin == 0 and start_up:
                end = i * bin_size
                avg_score = score/count_bins
                segments.append([[start,end],avg_score,file_path,total_dur])
                
                start_up = False
                score = 0
                count_bins = 0
        
        if start_up:
            end = bin_size*len(filtered_bin_counts)
            avg_score = score/count_bins
            segments.append([[start,end], avg_score, file_path, total_dur])
    
    sorted_segments = sorted(segments, key=lambda x: x[1], reverse=True)
    final_segments = []
    for segment in sorted_segments:
        
        # ONSET and OFFSET computation
        start_segment = max(0, segment[0][0] - onset) # Add a buffer at beginning; Do not surpass start of audio
        end_segment = min(segment[0][1] + offset, segment[3]) # Add a buffer at the end; Do not surpass end of audio (segment[3])
        
        final_segments.append({"name":segment[2],"segment":(start_segment,end_segment),"score":segment[1]})
    
    return final_segments

def get_top_audios_cfa(pred_segments, top_n, segs_per_audio=2):
    
    pred_segments_dict = {}
    for pred in pred_segments:
        if pred['name'] not in pred_segments_dict.keys():
            pred_segments_dict[pred['name']] = []
        
        pred_segments_dict[pred['name']].append({"segment":pred['segment'],"score":pred['score']})
        
    top_n_audios = []
    counter_audios = 0
    for pred in pred_segments:
        if pred['name'] not in top_n_audios: # add only once an audio
            top_n_audios.append(pred['name'])
            counter_audios +=1
        
        if counter_audios == top_n:
            break

    final_pred_segments = []
    k = 0 # Counter to keep only top 3 segments in each audio
    for audio in top_n_audios:
        for pred in pred_segments_dict[audio]:
            pred['name'] = audio
            final_pred_segments.append(pred)

            k +=1
            if k == segs_per_audio:
                break 
        k=0

    return final_pred_segments
    
def get_groundtruth_force_aligns(pred_segments, 
                                 alignments_dict, 
                                 word):
    true_segments = []
    already_seen_list = []

    
    for pred_seg in pred_segments:
        
        filename = pred_seg['name']        
        data = alignments_dict[filename] # Data for that audio

        if 'forced_alignments_lemma' in data.keys():
            forced_alignments = data["forced_alignments_lemma"]
        elif 'forced_alignments_lemmatized' in data.keys():
            forced_alignments = data["forced_alignments_lemmatized"]
        else:
            forced_alignments = data["forced_alignments"]
            
        if filename == data["audio_filepath"]:
            for align in forced_alignments:
                if align[0] == word:
                    instance = [data['audio_filepath'],align[1],align[2]]
                    if instance not in already_seen_list:
                        already_seen_list.append(instance)
                        true_segments.append({"name":data["audio_filepath"],"segment":(align[1],align[2])})

    return true_segments

def get_groundtruth_force_aligns_hindi(pred_segments, 
                                       alignments_dict, 
                                       word, 
                                       translated):
    true_segments = []
    already_seen_list = []

    word_list = translated[word]
    
    for pred_seg in pred_segments:
        filename = pred_seg['name']
        data = alignments_dict[filename] # Data for that audio
        
        if 'forced_alignments_lemma' in data.keys():
            forced_alignments = data["forced_alignments_lemma"]
        elif 'forced_alignments_lemmatized' in data.keys():
            forced_alignments = data["forced_alignments_lemmatized"]
        else:
            forced_alignments = data["forced_alignments"]
            
        if filename == data["audio_filepath"]:
            for align in forced_alignments:
                if align[0] in word_list:
                    instance = [data['audio_filepath'],align[1],align[2]]
                    if instance not in already_seen_list:
                        already_seen_list.append(instance)
                        true_segments.append({"name":data["audio_filepath"],"segment":(align[1],align[2])})

    return true_segments

def get_groundtruth_force_aligns_yoruba(pred_segments, 
                                       alignments_dict, 
                                       word, 
                                       translated):
    true_segments = []
    already_seen_list = []

    word_list = translated[word]
    
    for pred_seg in pred_segments:
        filename = pred_seg['name']
        data = alignments_dict[filename] # Data for that audio
        
        if 'gt_alignments' in data.keys():
            forced_alignments = data["gt_alignments"]
        elif 'forced_alignments_lemmatized' in data.keys():
            forced_alignments = data["forced_alignments_lemmatized"]
        else:
            forced_alignments = data["forced_alignments"]
            
        if filename == data["audio_filepath"]:
            for align in forced_alignments:
                if align[0] in word_list:
                    instance = [data['audio_filepath'],align[1],align[2]]
                    if instance not in already_seen_list:
                        already_seen_list.append(instance)
                        true_segments.append({"name":data["audio_filepath"],"segment":(align[1],align[2])})

    return true_segments

def compute_similarity_matrix(tensor1, tensor2, method="cosine"):
    """
    tensor1: np.ndarray of shape (T1, D)
    tensor2: np.ndarray of shape (T2, D)
    method: 'cosine' or 'dot'
    Returns: np.ndarray of shape (T1, T2)
    """
    
    # Convert to GPU tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Convert to torch tensor if not already
    if not isinstance(tensor1, torch.Tensor):
        t1 = torch.tensor(tensor1, dtype=torch.float32, device=device)
    else:
        # Move to GPU only if not already
        t1 = tensor1.to(device) if tensor1.device.type != device.type else tensor1
        
    if not isinstance(tensor2, torch.Tensor):
        t2 = torch.tensor(tensor2, dtype=torch.float32, device=device)
    else:
        t2 = tensor2.to(device) if tensor2.device.type != device.type else tensor2

    if method == "dot":
        sim = torch.matmul(t1, t2.T)
    elif method == "cosine":
        t1_norm = t1 / t1.norm(dim=1, keepdim=True)
        t2_norm = t2 / t2.norm(dim=1, keepdim=True)
        sim = torch.matmul(t1_norm, t2_norm.T)
    else:
        raise ValueError("Unsupported method")

    return sim#.cpu().numpy()  # Move back to CPU and convert to numpy


def create_directories(results_dir, input_embs, mode, lang, plot_histo, negative_mining, align_mode="cfa"):
    if not results_dir:
        if "dev" in input_embs:
            results_dir = f"results_{align_mode}_{lang}_dev"
        else:
            results_dir = f"results_{align_mode}_{lang}_test"
    
        if negative_mining == "semantic":
            results_dir = results_dir + "-neg_mining-semantic"
        elif negative_mining == "all":
            results_dir = results_dir + "-neg_mining"
        else:
            results_dir = results_dir
    

    # Create results dir
    if not os.path.exists(results_dir):
        os.mkdir(results_dir)    
    
    # Create mode dir (mode can be asr, translation, tags, etc.) and features combined
    mode_dir = os.path.join(results_dir, f"{mode}_{os.path.splitext(os.path.basename(input_embs))[0]}")
    if not os.path.exists(mode_dir):
        os.mkdir(mode_dir)    
        
    # Create histogram dir
    histogram_dir = os.path.join(results_dir, f"histogram_{mode}_{os.path.splitext(os.path.basename(input_embs))[0]}")
    if not os.path.exists(histogram_dir) and plot_histo:
        os.mkdir(histogram_dir)
    
    if align_mode == "dfa":
        pair_dir = os.path.join(results_dir, f"dusted_{mode}_{os.path.splitext(os.path.basename(input_embs))[0]}")
        return results_dir, mode_dir, histogram_dir, pair_dir
    else:
        return results_dir, mode_dir, histogram_dir

def create_alignment_dataset(input_json, translated_sets, words, mode, lang):
    # Read and parse JSON ONCE
    with open(input_json, 'r') as f:
        rows = [json.loads(line) for line in f]

    # Initialize outputs for all tags
    all_audios_tagged = {tag: [] for tag in words}
    alignments = {tag: {} for tag in words}
    for data in rows:
        # Extract file tags once
        if mode == "asr":
            if lang == "hindi":
                if "romanized_text_lemmatized" in data.keys():
                    file_tags = data['romanized_text_lemmatized'].split()
                else:
                    file_tags = data['romanized_text_lemma'].split()
            elif lang == "yoruba":
                file_tags = data['romanized_text']
            else:
                file_tags = data['text_lemma']

                
        else:
            file_tags = data[mode]

        file_tags_set = set(file_tags)
        audio_filepath = data['audio_filepath']
        forced_alignments = data['forced_alignments']

        # Handle hindi ASR separately
        if mode == "asr" and lang == "hindi":
            for tag, tr_set in translated_sets.items():
                if tr_set & file_tags_set:
                    all_audios_tagged[tag].append(audio_filepath)
                    alignments[tag][audio_filepath] = forced_alignments
        else:
            for tag in words:
                if tag in file_tags_set:
                    all_audios_tagged[tag].append(audio_filepath)
                    alignments[tag][audio_filepath] = forced_alignments
                    
    return all_audios_tagged, alignments

import torch
import torch.nn.functional as F

def CL2N_extracted_feats(extracted_feats, use_mean=True, use_std=False, eps=1e-10, device=None):
    """
    Center and L2-normalize embeddings stored in extracted_feats dict.

    Args:
        extracted_feats (dict): key -> dict containing 'feats_filtered' tensor
        use_mean (bool): subtract global mean
        use_std (bool): divide by global std
        eps (float): numerical stability
        device (torch.device or None): target device (e.g., "cuda"), if None uses current

    Returns:
        dict: key -> normalized tensor on `device`
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Collect tensors and track sizes
    tensors = [torch.tensor(extracted_feats[k]['feats_filtered'], dtype=torch.float32, device=device) 
               for k in extracted_feats]
    sizes = [t.shape[0] for t in tensors]
    
    # Concatenate all samples
    big_tensor = torch.cat(tensors, dim=0)  # (total_samples, embedding_dim)
    
    # Global mean / std
    if use_mean:
        mean = big_tensor.mean(dim=0, keepdim=True)
        big_tensor = big_tensor - mean
    
    if use_std:
        std = big_tensor.std(dim=0, keepdim=True)
        big_tensor = big_tensor / (std + eps)
    
    # L2 normalize per embedding
    big_tensor = F.normalize(big_tensor, p=2, dim=1)
    
    # Split back into original sizes
    split_tensors = torch.split(big_tensor, sizes, dim=0)
    
    # Reassign back into dict
    normalized_feats = {k: t for k, t in zip(extracted_feats.keys(), split_tensors)}
    
    return normalized_feats
