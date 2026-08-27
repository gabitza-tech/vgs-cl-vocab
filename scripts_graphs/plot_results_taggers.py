import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from matplotlib.patches import Patch

# Read CSV
df = pd.read_csv(sys.argv[1], sep="\t")

# Mapping replacements
mode_map = {"P": "Positive", "NM": "Negative Mining", "NMS": "Negative Mining Semantic"}
tagger_map = {"T": "Tag2Text", "B": "BLIP2", "G": "GIT", "A": "ASR"}

df['mode'] = df['mode'].map(mode_map)
df['tagger'] = df['tagger'].map(lambda x: ' ∩ '.join([tagger_map[t] for t in x.split('+')]))

# Preserve tagger order, excluding ASR
tagger_order = df[~df['tagger'].str.contains("ASR")]['tagger'].drop_duplicates().tolist()
modes = ["Positive", "Negative Mining", "Negative Mining Semantic"]

colors = {
    "Positive": "#1f77b4",
    "Negative Mining": "#ff7f0e",
    "Negative Mining Semantic": "#2ca02c"
}

for lang in df['lang'].unique():
    subset = df[df['lang'] == lang]
    method = subset['method'].iloc[0].upper()

    plt.figure(figsize=(10, 6))
    
    x = np.arange(len(tagger_order))

    # Plot lines for each mode
    for mode in modes:
        mode_data = subset[subset['mode'] == mode]
        y = mode_data[~mode_data['tagger'].str.contains("ASR")] \
            .set_index('tagger').reindex(tagger_order)['avg_score'].values
        
        plt.plot(x, y, marker='o', linewidth=2, color=colors[mode])

    # Plot ASR as horizontal dashed lines
    asr_data = subset[subset['tagger'].str.contains("ASR")]
    if not asr_data.empty:
        for mode in modes:
            y_asr = asr_data[asr_data['mode'] == mode]['avg_score'].values
            if len(y_asr) > 0:
                plt.hlines(y=y_asr[0], xmin=0, xmax=len(tagger_order)-1,
                           colors=colors[mode], linestyles='dashed', linewidth=2)

    # X-axis and labels
    plt.xticks(x, tagger_order, rotation=30)
    plt.ylabel("P@10")
    plt.title(f"{method} Results on {'Hindi' if lang=='hindi' else 'English'} test")
    
    # Minimalist style
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Legend (only solid lines, not dashed ASR)
    legend_handles = [Patch(facecolor=colors[mode], label=mode) for mode in modes]
    plt.legend(handles=legend_handles, frameon=False, ncol=3,
               loc='upper center', bbox_to_anchor=(0.5, 1.02))

    plt.tight_layout()
    
    # Save figures
    filename = f"{method}_{lang}_lineplot"
    plt.savefig(f"{filename}.pdf", bbox_inches='tight')
    plt.savefig(f"{filename}.png", dpi=300, bbox_inches='tight')
    
    plt.show()