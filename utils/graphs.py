import json
import os
from scipy.io.wavfile import write
import wave
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib.patches import Rectangle
from utils.utils import compute_histogram_cfa,compute_histogram_dfa,compute_histogram_cfa_neg_mining,compute_histogram_dfa_neg_mining
import scipy.io.wavfile as wavfile
import seaborn as sns

def plot_histograms_under(json_data, bin_size=0.02, fig_width=50, fig_height=10, histogram_dir="output", vad_dict=None):
    # Position words under the histograms
    
    # Compute histograms
    histograms = compute_histogram_dfa(json_data)
    
    for file_path, histogram in histograms.items():
        print(f'Creating histogram for {file_path}!')
        if not bool(histogram):  # Skip empty histograms
            continue

        bin_counts = histogram['list']
        alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        num_bins = len(bin_counts)
        plt.figure(figsize=(fig_width, fig_height))

        # Plot the histogram
        plt.bar(range(num_bins), bin_counts, width=1.0, align='center', color='skyblue', edgecolor='blue')
        plt.title(f"Histogram for {file_path.split('/')[-1]}")
        plt.xlabel(f"Bins (each {bin_size} seconds)")
        plt.ylabel("Count")
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        # Add word alignments under the x-axis
        ax = plt.gca()  # Get current axis
        current_y = -0.5  # Starting height for the word labels

        for word, start, end, _ in alignments:
            # Convert start and end times (seconds) to bin indices
            start_bin = int(start / bin_size)
            end_bin = int(end / bin_size)

            # Calculate the rectangle width
            rect_width = end_bin - start_bin

            # Add a rectangle representing the word boundary
            rect = Rectangle(
                (start_bin, current_y - 0.2),  # Bottom-left corner of the rectangle
                width=rect_width,  # Rectangle width
                height=0.4,  # Rectangle height
                edgecolor='black',
                facecolor='lightgray',
                alpha=0.7
            )
            ax.add_patch(rect)

            # Dynamically calculate the font size to fit the word within the rectangle
            max_font_size = 12  # Maximum font size
            word_length = len(word)
            font_size = min(max_font_size, (rect_width * 10 / word_length))

            # Place the word text inside the rectangle
            text_x = (start_bin + end_bin) / 2  # Center horizontally
            ax.text(
                text_x, current_y, word,
                ha='center', va='center', fontsize=font_size, color='black'
            )

            # Add small x-axis labels at the rectangle's corners
            ax.text(
                start_bin, current_y - 0.3, f"{start:.2f}",
                ha='center', va='top', fontsize=8, color='gray'
            )
            ax.text(
                end_bin, current_y - 0.3, f"{end:.2f}",
                ha='center', va='top', fontsize=8, color='gray'
            )
            
            # Add VAD segments as vertical dotted lines or horizontal segments
            if vad_dict and file_path in vad_dict:
                vad_segments = vad_dict[file_path]
                for start, end in vad_segments:
                    # Convert start and end to bin indices
                    start_bin = int(start / bin_size)
                    end_bin = int(end / bin_size)

                    # Add vertical dotted lines
                    plt.axvline(x=start_bin, color='red', linestyle='--', linewidth=0.8, label='VAD Start')
                    plt.axvline(x=end_bin, color='green', linestyle='--', linewidth=0.8, label='VAD End')

                    # Add horizontal colored segments (optional)
                    plt.hlines(
                        y=current_y - 0.6, xmin=start_bin, xmax=end_bin,
                        colors='orange', linewidth=4, label='VAD Segment'
                    )

        # Adjust y-limits to make space only for the labels and words
        min_y_limit = current_y - 1  # Leave just enough space for the words
        plt.ylim(bottom=min_y_limit)

        # Save the plot
        plt.tight_layout()
        outfile = os.path.join(
            histogram_dir,  # Directory to save plots
            os.path.splitext(os.path.basename(file_path))[0] + '.jpg'
        )
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        plt.savefig(outfile, dpi=300)  # Save with higher resolution
        plt.close()
        
def plot_histograms_no_th(json_data, bin_size=0.02, fig_width=50, fig_height=10, histogram_dir="output", vad_dict=None):
    # Position words above histograms
    
    # Compute histograms
    histograms = compute_histogram_dfa(json_data)
    
    for file_path, histogram in histograms.items():
        print(f'Creating histogram for {file_path}!')
        if not bool(histogram):  # Skip empty histograms
            continue

        bin_counts = histogram['list']
        alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        num_bins = len(bin_counts)
        plt.figure(figsize=(fig_width, fig_height))

        # Plot the histogram
        plt.bar(range(num_bins), bin_counts, width=1.0, align='center', color='skyblue', edgecolor='blue')
        plt.title(f"Histogram for {file_path.split('/')[-1]}",fontsize=30)
        plt.xlabel(f"Bins (each {bin_size} seconds)",fontsize=28)
        plt.ylabel("Count",fontsize=28)
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        # Add word alignments above the histogram
        ax = plt.gca()  # Get current axis
        ax.tick_params(axis='both',which='major',labelsize=18)
        hist_height = max(bin_counts) if bin_counts else 1  # Maximum height of the histogram for scaling
        current_y = hist_height + 1  # Position words above the tallest histogram bar

        for word, start, end, _ in alignments:
            # Convert start and end times (seconds) to bin indices
            start_bin = int(start / bin_size)
            end_bin = int(end / bin_size)

            # Calculate the rectangle width (duration)
            rect_width = end_bin - start_bin

            # Add the word above the histogram
            text_x = (start_bin + end_bin) / 2  # Center horizontally above the bins
            ax.text(
                text_x, current_y, word,
                ha='center', va='bottom', fontsize=28, color='black',
                rotation=90  # Rotate text vertically
            )

            # Add a line connecting the word to its duration on the x-axis
            plt.hlines(
                y=current_y - 0.5, xmin=start_bin, xmax=end_bin,
                colors='gray', linewidth=3, linestyle='-'
            )

            # Optionally add VAD segments
            if vad_dict and file_path in vad_dict:
                vad_segments = vad_dict[file_path]
                for start, end in vad_segments:
                    # Convert start and end to bin indices
                    start_bin = int(start / bin_size)
                    end_bin = int(end / bin_size)

                    # Add vertical dotted lines for VAD
                    plt.axvline(x=start_bin, color='red', linestyle='--', linewidth=0.8, label='VAD Start')
                    plt.axvline(x=end_bin, color='green', linestyle='--', linewidth=0.8, label='VAD End')

        # Adjust y-limits to include words above the histogram
        plt.ylim(top=current_y + 2)  # Add space for text

        # Save the plot
        plt.tight_layout()
        outfile = os.path.join(
            histogram_dir,  # Directory to save plots
            os.path.splitext(os.path.basename(file_path))[0] + '.jpg'
        )
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        plt.savefig(outfile, dpi=300)  # Save with higher resolution
        plt.close()

def plot_histograms_old(json_data, bin_size=0.02, fig_width=50, fig_height=10, histogram_dir="output", vad_dict=None, th_global=0.5):
    """
    Generate and save histograms with word alignments, VAD segments, and filtered bins below a computed threshold.

    Args:
        json_data: The input JSON data.
        bin_size: Width of histogram bins in seconds.
        fig_width: Width of the figure in inches.
        fig_height: Height of the figure in inches.
        histogram_dir: Directory to save histograms.
        vad_dict: Voice activity detection (VAD) dictionary.
        th_global: Scaling factor for the threshold, between 0 and 1.
    """
    # Compute histograms
    histograms = compute_histogram_dfa(json_data, bin_size, th_global)
    
    for file_path, histogram in histograms.items():
        print(f'Creating histogram for {file_path}!')
        if not bool(histogram):  # Skip empty histograms
            continue

        #bin_counts = histogram['list']
        filtered_bin_counts = histogram['list']
        alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        if not filtered_bin_counts:  # Handle empty or invalid histograms
            continue

        # Compute threshold
        #peak_value = max(bin_counts)
        #tau = int(th_global * peak_value)

        # Filter bins below threshold
        #filtered_bin_counts = [count if count >= tau else 0 for count in bin_counts]

        num_bins = len(filtered_bin_counts)
        plt.figure(figsize=(fig_width, fig_height))

        print(filtered_bin_counts)
        # Plot the filtered histogram
        #plt.bar(range(num_bins), filtered_bin_counts, width=1.0, align='center', color='skyblue', edgecolor='blue')
        
        plt.plot(range(num_bins), filtered_bin_counts, color='royalblue', linewidth=6)#drawstyle='steps-post',
        plt.xticks([0, num_bins], labels=['', 'T'], fontsize=50, fontweight='bold')
        plt.yticks([0, max(filtered_bin_counts) + 2], labels=['0', 'N'], fontsize=50, fontweight='bold')

        #plt.title(f"Histogram for {file_path.split('/')[-1]}", fontsize=30)
        #plt.xlabel(f"Bins (each {bin_size} seconds)", fontsize=28)
        #plt.ylabel("Count", fontsize=28)
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        # Add word alignments above the histogram
        ax = plt.gca()  # Get current axis
        ax.spines['left'].set_position('zero')
        ax.spines['bottom'].set_position('zero')
        ax.set_xlim(left=-1, right=num_bins+1)
        
        ax.tick_params(axis='both', which='major', labelsize=24)
        hist_height = max(filtered_bin_counts) if filtered_bin_counts else 1  # Maximum height for scaling
        current_y = hist_height + 1  # Position words above the tallest bar

        for word, start, end, _ in alignments:
            # Convert start and end times (seconds) to bin indices
            start_bin = int(start / bin_size)
            end_bin = int(end / bin_size)

            # Calculate the rectangle width (duration)
            rect_width = end_bin - start_bin

            # Add the word above the histogram
            text_x = (start_bin + end_bin) / 2  # Center horizontally above the bins
            ax.text(
                text_x, current_y, word,
                ha='center', va='bottom', fontsize=50, color='black',
                rotation=90  # Rotate text vertically
            )

            # Add a line connecting the word to its duration on the x-axis
            plt.hlines(
                y=current_y - 0.5, xmin=start_bin, xmax=end_bin,
                colors='gray', linewidth=3, linestyle='-'
            )

            # Optionally add VAD segments
            k=0
            if vad_dict and file_path in vad_dict:
                vad_segments = vad_dict[file_path]
                for start, end in vad_segments:
                    # Convert start and end to bin indices
                    if k == 0:
                        start_graph=int(start_bin)
                        k+=1
                    start_bin = int(start / bin_size)
                    end_bin = int(end / bin_size)

                    # Add vertical dotted lines for VAD
                    plt.axvline(x=start_bin, color='red', linestyle='--', linewidth=0.8, label='VAD Start')
                    plt.axvline(x=end_bin, color='green', linestyle='--', linewidth=0.8, label='VAD End')

        # Adjust y-limits to include words above the histogram
        plt.ylim(top=current_y + 2)  # Add space for text
        
        # Save the plot
        plt.tight_layout()
        outfile = os.path.join(
            histogram_dir,  # Directory to save plots
            os.path.splitext(os.path.basename(file_path))[0] + '.jpg'
        )
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        plt.savefig(outfile, dpi=300)  # Save with higher resolution
        plt.close()
        
def plot_histogram_utterance(utterance_path, utterance_segment, json_data, bin_size=0.02, fig_width=50, fig_height=10, histogram_dir="output", vad_dict=None, th_global=0.5):
    """
    Generate and save histograms with word alignments, VAD segments, and filtered bins below a computed threshold.

    Args:
        json_data: The input JSON data.
        bin_size: Width of histogram bins in seconds.
        fig_width: Width of the figure in inches.
        fig_height: Height of the figure in inches.
        histogram_dir: Directory to save histograms.
        vad_dict: Voice activity detection (VAD) dictionary.
        th_global: Scaling factor for the threshold, between 0 and 1.
    """
    # Compute histograms
    histograms = compute_histogram_dfa(json_data, bin_size, th_global)
    
    for file_path, histogram in histograms.items():
        if file_path != utterance_path:
            continue
        
        print(f'Creating histogram for {file_path}!')
        if not bool(histogram):  # Skip empty histograms
            continue

        #bin_counts = histogram['list']
        filtered_bin_counts = histogram['list']
        alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        if not filtered_bin_counts:  # Handle empty or invalid histograms
            continue

        # Compute threshold
        #peak_value = max(bin_counts)
        #tau = int(th_global * peak_value)

        # Filter bins below threshold
        #filtered_bin_counts = [count if count >= tau else 0 for count in bin_counts]

        num_bins = len(filtered_bin_counts)
        plt.figure(figsize=(fig_width, fig_height))

        print(filtered_bin_counts)
        # Plot the filtered histogram
        #plt.bar(range(num_bins), filtered_bin_counts, width=1.0, align='center', color='skyblue', edgecolor='blue')
        
        start_limit_x = int(max(0,utterance_segment[0]/bin_size))
        end_limit_x = int(min(utterance_segment[1]/bin_size,num_bins))
        
        #plt.plot(range(num_bins), filtered_bin_counts, color='royalblue', linewidth=6)#drawstyle='steps-post',
        print(start_limit_x)
        print(end_limit_x)
        plt.plot(
                range(start_limit_x, start_limit_x+51),
                filtered_bin_counts[start_limit_x:start_limit_x+51],
                color='gray', linewidth=6
            )
        plt.plot(
                range(end_limit_x-50, end_limit_x),
                filtered_bin_counts[end_limit_x-50:end_limit_x],
                color='gray', linewidth=6
            )
        plt.plot(
                range(start_limit_x+49, end_limit_x-49),
                filtered_bin_counts[start_limit_x+49:end_limit_x-49],
                color='royalblue', linewidth=6
            )

        
        #plt.xticks([0, num_bins], labels=['', 'T'], fontsize=50, fontweight='bold')
        plt.xticks([start_limit_x, end_limit_x], labels=[f'{round(int(start_limit_x)*bin_size,2)}', f'{round(int(end_limit_x)*bin_size,2)}'], fontsize=50, fontweight='bold')
        plt.yticks([0, max(filtered_bin_counts) + 2], labels=['0', 'N'], fontsize=50, fontweight='bold')

        #plt.title(f"Histogram for {file_path.split('/')[-1]}", fontsize=30)
        #plt.xlabel(f"Bins (each {bin_size} seconds)", fontsize=28)
        #plt.ylabel("Count", fontsize=28)
        plt.grid(axis='y', linestyle='--', alpha=0.7)


        
        # Add word alignments above the histogram
        ax = plt.gca()  # Get current axis
        #ax.spines['left'].set_position('zero')
        #ax.spines['bottom'].set_position('zero')
        #ax.set_xlim(left=-1, right=num_bins+1)
        ax.set_xlim(left=start_limit_x,right=end_limit_x)
        
        ax.tick_params(axis='both', which='major', labelsize=24)
        hist_height = max(filtered_bin_counts) if filtered_bin_counts else 1  # Maximum height for scaling
        
        current_y = hist_height + 1  # Position words above the tallest bar

        for word, start, end, _ in alignments:
            if start < utterance_segment[0] or end > utterance_segment[1]:
                continue

            start_bin = int(start / bin_size)
            end_bin = int(end / bin_size)
            rect_width = end_bin - start_bin
            text_x = int((start_bin + end_bin) / 2)  # Center horizontally

            # Set vertical position (e.g., mid-bar height or a fixed height)
            #bar_height = filtered_bin_counts[text_x]# if text_x < len(filtered_bin_counts) else 0
            text_y = int(min(current_y, hist_height) * 0.5)  # 50% height of the bar

            
            ax.text(
                text_x, text_y, word.upper(),
                ha='center', va='center', fontsize=100, color='black',
                rotation=90  # Vertical text
            )
            """
            
            ax.text(
                text_x, current_y, word,
                ha='center', va='bottom', fontsize=90, color='black',
                #rotation=90  # Rotate text vertically
            )

            # Optional line from word to duration (can remove or adjust height)
            plt.hlines(
                y=current_y, xmin=start_bin, xmax=end_bin,
                colors='gray', linewidth=5, linestyle='-'
            )
            """
            
            plt.axvline(x=start_bin, color='gray', linestyle='--', linewidth=3, label='Word Start')
            plt.axvline(x=end_bin, color='gray', linestyle='--', linewidth=3, label='Word End')

        # Adjust y-limits to include words above the histogram
        plt.ylim(top=current_y + 2)  # Add space for text
        
        # Save the plot
        plt.tight_layout()
        outfile = os.path.join(
            histogram_dir,  # Directory to save plots
            os.path.splitext(os.path.basename(file_path))[0] + '.jpg'
        )
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        plt.savefig(outfile, dpi=300)  # Save with higher resolution
        plt.close()
                     
def plot_histogram_with_waveform(utterance_path, utterance_segment, image_path, word, json_data,
                                 bin_size=0.02, fig_width=50, fig_height=10,
                                 histogram_dir="output", vad_dict=None,
                                 th_global=0.5):
    histograms = compute_histogram_dfa(json_data, bin_size, th_global)

    for file_path, histogram in histograms.items():
        if file_path != utterance_path:
            continue

        print(f'Creating histogram for {file_path}!')
        if not histogram or not histogram['list']:
            continue

        filtered_bin_counts = histogram['list']
        alignments = histogram['alignments']
        num_bins = len(filtered_bin_counts)

        start_limit_x = int(max(0, utterance_segment[0] / bin_size))
        end_limit_x = int(min(utterance_segment[1] / bin_size, num_bins))

        # Load audio
        sample_rate, audio = wavfile.read(utterance_path)
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)  # Convert to mono if stereo

        # Extract only the relevant segment
        start_sample = int(utterance_segment[0] * sample_rate)
        end_sample = int(utterance_segment[1] * sample_rate)
        segment_audio = audio[start_sample:end_sample]
        segment_time = np.linspace(utterance_segment[0], utterance_segment[1], len(segment_audio))

        # Define highlight zones within the segment
        highlight_duration = 1.0  # seconds
        highlight_samples = int(highlight_duration * sample_rate)

        # Ensure we don't exceed bounds
        middle_start = min(highlight_samples, len(segment_audio))
        middle_end = max(len(segment_audio) - highlight_samples, middle_start)


        # Create subplot: waveform above, histogram below
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(fig_width, fig_height), height_ratios=[1, 4]
        )
        # Plot only the utterance segment, coloring blue at start and end, gray in middle
        ax1.plot(segment_time[:middle_start], segment_audio[:middle_start], color='gray', linewidth=9)
        ax1.plot(segment_time[middle_start:middle_end], segment_audio[middle_start:middle_end], color='blue', linewidth=9)
        ax1.plot(segment_time[middle_end:], segment_audio[middle_end:], color='gray', linewidth=9)
        ax1.set_xlim(utterance_segment)
        ax1.axis('off')
                
        # Plot histogram in ax2
        ax2.plot(
            range(start_limit_x, start_limit_x + 51),
            filtered_bin_counts[start_limit_x:start_limit_x + 51],
            color='gray', linewidth=9
        )
        ax2.plot(
            range(end_limit_x - 50, end_limit_x),
            filtered_bin_counts[end_limit_x - 50:end_limit_x],
            color='gray', linewidth=9
        )
        ax2.plot(
            range(start_limit_x + 49, end_limit_x - 49),
            filtered_bin_counts[start_limit_x + 49:end_limit_x - 49],
            color='royalblue', linewidth=9
        )

        ax2.set_xticks([start_limit_x, end_limit_x])
        ax2.set_xticklabels([f'{round(start_limit_x * bin_size, 2)}', f'{round(end_limit_x * bin_size, 2)}'],
                            fontsize=50, fontweight='bold')
        ax2.set_yticks([0, max(filtered_bin_counts) + 2])
        ax2.set_yticklabels(['0', 'N'], fontsize=50, fontweight='bold')
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        ax2.set_xlim(left=start_limit_x, right=end_limit_x)

        hist_height = max(filtered_bin_counts) if filtered_bin_counts else 1
        current_y = hist_height + 1

        for word, start, end, _ in alignments:
            if start < utterance_segment[0] or end > utterance_segment[1]:
                continue

            start_bin = int(start / bin_size)
            end_bin = int(end / bin_size)
            text_x = int((start_bin + end_bin) / 2)
            text_y = int(min(current_y, hist_height) * 0.5)

            ax2.text(
                text_x, text_y, word.upper(),
                ha='center', va='center', fontsize=70, color='black',
                rotation=90
            )

            ax2.axvline(x=start_bin, color='gray', linestyle='--', linewidth=6)
            ax2.axvline(x=end_bin, color='gray', linestyle='--', linewidth=6)

        ax2.set_ylim(top=current_y + 2)

        plt.tight_layout()
        outfile = os.path.join(
            histogram_dir,
            os.path.splitext(os.path.basename(file_path))[0] + '_with_waveform.jpg'
        )
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        plt.savefig(outfile, dpi=300)
        plt.close()
        

                     
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import numpy as np
import os
from scipy.io import wavfile


def plot_histogram_with_waveform_image(utterance_path, segments, image_path, word, state, input_dataset, json_data, neg_mining,
                                       bin_size=0.02, fig_width=15, fig_height=15,
                                       histogram_dir="output",
                                       th_local=0.7,th_global=0.6,
                                       min_duration_local=0.2,min_duration_global=0.2,
                                       onset=0.0,offset=0.1,
                                       left_collar=1,right_collar=1,):


    sr, audio = wavfile.read(utterance_path)

    duration = len(audio) / sr
    
    utterance_segment = (
            max(0,segments[0] - left_collar),
            min(segments[1] + right_collar, duration)
        )
    
    print(f"duration: {duration}; segment: {segments}; interval: {utterance_segment}")
    
    histograms = compute_histogram_cfa_neg_mining(json_data, 
                                                  input_dataset,  
                                                  th_local=th_local,
                                                  th_global=th_global,
                                                  min_dur_local=min_duration_local,
                                                  min_dur_global=min_duration_global,
                                                  neg_mining=neg_mining)
    
    for file_path, histogram in histograms.items():
        if file_path != utterance_path:
            continue

        print(f'Creating histogram for {file_path}!')
        if not histogram or not histogram['list']:
            continue

        filtered_bin_counts = histogram['list']
        alignments = histogram['alignments']
        num_bins = len(filtered_bin_counts)

        start_time = utterance_segment[0]
        end_time = utterance_segment[1]

        blue_start_time = segments[0] #start_time + left_collar
        blue_end_time = segments[1] #end_time - right_collar

        start_limit_x = int(max(0,start_time / bin_size))
        end_limit_x = int(min(end_time / bin_size, num_bins))
        blue_start_x = int(blue_start_time / bin_size)
        blue_end_x = int(blue_end_time / bin_size)

        # Load audio
        sample_rate, audio = wavfile.read(utterance_path)
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)  # Convert to mono

        start_sample = int(start_time * sample_rate)
        end_sample = int(end_time * sample_rate)
        segment_audio = audio[start_sample:end_sample]
        segment_time = np.linspace(start_time, end_time, len(segment_audio))

        blue_start_sample = int((blue_start_time - start_time) * sample_rate)
        blue_end_sample = int((blue_end_time - start_time) * sample_rate)

        fig = plt.figure(figsize=(fig_width, fig_height))
        gs = gridspec.GridSpec(3, 1, height_ratios=[1, 5, 6])

        # Row 1: Query
        ax0 = fig.add_subplot(gs[0])
        ax0.axis('off')
        ax0.text(0.5, 0.5, f"Query: {word}", fontsize=50, ha='center', va='center', fontweight='bold')
        ax0.text(0.77, 0.5, '✓' if state else '✗',
                 fontsize=80 if state else 55, ha='left', va='center',
                 fontweight='bold', color='green' if state else 'red')

        # Row 2: Image
        ax_img = fig.add_subplot(gs[1])
        ax_img.axis('off')
        ax_img.imshow(mpimg.imread(image_path))

        # Row 3: Waveform + Histogram
        gs_lower = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1, 4])
        ax1 = fig.add_subplot(gs_lower[0])
        ax2 = fig.add_subplot(gs_lower[1])

        # Waveform: gray-blue-gray
        ax1.plot(segment_time[:blue_start_sample], segment_audio[:blue_start_sample], color='gray', linewidth=9)
        ax1.plot(segment_time[blue_start_sample:blue_end_sample], segment_audio[blue_start_sample:blue_end_sample],
                 color='blue', linewidth=9)
        ax1.plot(segment_time[blue_end_sample:], segment_audio[blue_end_sample:], color='gray', linewidth=9)
        ax1.set_xlim(start_time, end_time)
        ax1.axis('off')

        # Histogram: gray-blue-gray
        x_vals = list(range(start_limit_x, end_limit_x))
        y_vals = filtered_bin_counts[start_limit_x:end_limit_x]
        ax2.plot(x_vals, y_vals, color='gray', linewidth=9)

        blue_x = list(range(blue_start_x-1, blue_end_x+1))
        blue_y = filtered_bin_counts[blue_start_x-1:blue_end_x+1]
        if len(blue_x) == len(blue_y):
            ax2.plot(blue_x, blue_y, color='royalblue', linewidth=9)

        # Styling
        ax2.set_xticks([start_limit_x, end_limit_x])
        ax2.set_xticklabels([f'{round(start_time, 2)}', f'{round(end_time, 2)}'],
                            fontsize=40, fontweight='bold')
        ax2.set_yticks([0, max(y_vals) + 2])
        ax2.set_yticklabels(['0', 'N'], fontsize=40, fontweight='bold')
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        ax2.set_xlim(left=start_limit_x, right=end_limit_x)
        ax2.set_ylim(top=max(y_vals) + 4)

        # Alignments
        for w, start, end, _ in alignments:
            if start < start_time or end > end_time:
                continue
            start_bin = int(start / bin_size)
            end_bin = int(end / bin_size)
            text_x = int((start_bin + end_bin) / 2)
            text_y = int(max(y_vals) * 0.5)
            ax2.text(text_x, text_y, w.upper(), ha='center', va='center',
                     fontsize=55, color='black', rotation=90)
            ax2.axvline(x=start_bin, color='gray', linestyle='--', linewidth=6)
            ax2.axvline(x=end_bin, color='gray', linestyle='--', linewidth=6)

        plt.tight_layout()
        outfile = os.path.join(histogram_dir,
                               os.path.splitext(os.path.basename(file_path))[0] + '_with_waveform.jpg')
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        plt.savefig(outfile, dpi=300)
        plt.close()
        
                     
def plot_histograms(json_data, dataset_json, bin_size=0.02, fig_width=50, fig_height=10, histogram_dir="output", vad_dict=None, th_local=0.7, th_global=0.4, align_mode='cfa'):
    """
    Generate and save histograms with word alignments, VAD segments, and filtered bins below a computed threshold.

    Args:
        json_data: The input JSON data.
        dataset_json: get alignments from it
        bin_size: Width of histogram bins in seconds.
        fig_width: Width of the figure in inches.
        fig_height: Height of the figure in inches.
        histogram_dir: Directory to save histograms.
        vad_dict: Voice activity detection (VAD) dictionary.
        th_global: Scaling factor for the threshold, between 0 and 1.
    """
    # Compute histograms
    if align_mode == "cfa":
        histograms = compute_histogram_cfa(json_data, dataset_json, th_local, th_global, bin_size=0.02)
    else:
        histograms = compute_histogram_dfa(json_data, dataset_json, bin_size, th_global, bin_size=0.02)
    
    for file_path, histogram in tqdm(histograms.items()):
        print(f'Creating histogram for {file_path}!')
        if not bool(histogram):  # Skip empty histograms
            continue

        #bin_counts = histogram['list']
        filtered_bin_counts = histogram['list']
        alignments = histogram['alignments']
        total_dur = histogram['total_dur']

        if not filtered_bin_counts:  # Handle empty or invalid histograms
            continue

        # Compute threshold

        num_bins = len(filtered_bin_counts)
        plt.figure(figsize=(fig_width, fig_height))

        # Plot the filtered histogram
        plt.bar(range(num_bins), filtered_bin_counts, width=1.0, align='center', color='skyblue', edgecolor='blue')
        plt.title(f"Histogram for {file_path.split('/')[-1]}", fontsize=30)
        plt.xlabel(f"Bins (each {bin_size} seconds)", fontsize=28)
        plt.ylabel("Count", fontsize=28)
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        # Add word alignments above the histogram
        ax = plt.gca()  # Get current axis
        ax.tick_params(axis='both', which='major', labelsize=18)
        hist_height = max(filtered_bin_counts) if filtered_bin_counts else 1  # Maximum height for scaling
        current_y = hist_height + 1  # Position words above the tallest bar

        for word, start, end, _ in alignments:
            # Convert start and end times (seconds) to bin indices
            start_bin = int(start / bin_size)
            end_bin = int(end / bin_size)

            # Calculate the rectangle width (duration)
            rect_width = end_bin - start_bin

            # Add the word above the histogram
            text_x = (start_bin + end_bin) / 2  # Center horizontally above the bins
            ax.text(
                text_x, current_y, word,
                ha='center', va='bottom', fontsize=28, color='black',
                rotation=90  # Rotate text vertically
            )

            # Add a line connecting the word to its duration on the x-axis
            plt.hlines(
                y=current_y - 0.5, xmin=start_bin, xmax=end_bin,
                colors='gray', linewidth=3, linestyle='-'
            )

            # Optionally add VAD segments
            if vad_dict and file_path in vad_dict:
                vad_segments = vad_dict[file_path]
                for start, end in vad_segments:
                    # Convert start and end to bin indices
                    start_bin = int(start / bin_size)
                    end_bin = int(end / bin_size)

                    # Add vertical dotted lines for VAD
                    plt.axvline(x=start_bin, color='red', linestyle='--', linewidth=0.8, label='VAD Start')
                    plt.axvline(x=end_bin, color='green', linestyle='--', linewidth=0.8, label='VAD End')

        # Adjust y-limits to include words above the histogram
        plt.ylim(top=current_y + 2)  # Add space for text

        # Save the plot
        plt.tight_layout()
        outfile = os.path.join(
            histogram_dir,  # Directory to save plots
            os.path.splitext(os.path.basename(file_path))[0] + '.jpg'
        )
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        plt.savefig(outfile, dpi=300)  # Save with higher resolution
        plt.close()

        
def get_frame_range(word_alignment, frame_shift=0.02):
    """
    Converts time-based alignment to frame indices.
    """
    return [(word, int(start / frame_shift), int(end / frame_shift)) 
            for word, start, end, _ in word_alignment]

def plot_frame_level_heatmap(similarity_matrix, tokens1, tokens2, ranges1, ranges2,pair, out_file):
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
    plt.title("Heatmap")
    plt.tight_layout()
    plt.savefig(out_file)

def plot_aggregated(aggregated_list, alignment_labels,out_file):
    max_y = max(aggregated_list)+10
    # Plotting
    plt.figure(figsize=(24, 6))
    plt.plot(aggregated_list, label="Feature Vector")
    plt.ylim([0, max_y])
    plt.title("Vector with Forced Alignments")
    plt.xlabel("Frame Index")
    plt.ylabel("Value")

    # Add word labels under the x-axis
    for word, start_idx, end_idx in alignment_labels:
        mid = (start_idx + end_idx) // 2
        plt.axvspan(start_idx, end_idx, color='black', alpha=0.2)
        plt.text(mid, -0.1, word, rotation=90, ha='center', va='top', fontsize=8)

    plt.tight_layout()
    
def plot_histo_audio(
    json_data,
    dataset_json,
    audio_filepath,
    bin_size=0.02,
    fig_width=20,
    fig_height=5,
    vad_dict=None,
    th_local=0.7,
    th_global=0.4,
    min_dur_local=0.2,
    min_dur_global=0.2,
    neg_mining=False,
    align_mode="cfa",
):
    """
    Generate histogram for a single audio file and return matplotlib figure.
    """
    print(audio_filepath)
    # Compute histograms
    if align_mode == "cfa":
        histograms = compute_histogram_cfa_neg_mining(
            json_data,
            dataset_json,
            th_local=th_local,
            th_global=th_global,
            min_dur_local=min_dur_local,
            min_dur_global=min_dur_global,
            neg_mining=neg_mining,
            bin_size=bin_size,
        )
    else:
        histograms = compute_histogram_dfa_neg_mining(
            json_data,
            dataset_json,
            th_global=th_global,
            min_dur_local=min_dur_local,
            min_dur_global=min_dur_global,
            neg_mining=neg_mining,
            bin_size=bin_size,
        )

    # Match only requested audio
    target_name = os.path.splitext(os.path.basename(audio_filepath))[0]

    matched_key = None
    for k in histograms.keys():
        if os.path.splitext(os.path.basename(k))[0] == target_name:
            matched_key = k
            break

    if matched_key is None:
        return None

    histogram = histograms[matched_key]

    if not histogram or not histogram["list"]:
        return None

    bin_counts = histogram["list"]
    alignments = histogram["alignments"]

    num_bins = len(bin_counts)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    ax.bar(
        range(num_bins),
        bin_counts,
        width=1.0,
        align="center",
        color="skyblue",
        edgecolor="blue",
    )

    ax.set_title(f"Histogram - {target_name}", fontsize=18)
    ax.set_xlabel(f"Bins ({bin_size}s)", fontsize=14)
    ax.set_ylabel("Count", fontsize=14)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    hist_height = max(bin_counts) if bin_counts else 1
    current_y = hist_height + 1

    for word, start, end, _ in alignments:
        start_bin = int(start / bin_size)
        end_bin = int(end / bin_size)

        text_x = (start_bin + end_bin) / 2

        ax.text(
            text_x,
            current_y,
            word,
            ha="center",
            va="bottom",
            fontsize=10,
            rotation=90,
        )

        ax.hlines(
            y=current_y - 0.5,
            xmin=start_bin,
            xmax=end_bin,
            colors="gray",
            linewidth=2,
        )

    ax.set_ylim(top=current_y + 2)

    plt.tight_layout()

    return fig