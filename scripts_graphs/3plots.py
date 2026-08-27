import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from adjustText import adjust_text
import sys

from random import sample

sns.set(style="whitegrid")

# Same helper functions

def select_points_pareto(points, selected_words):
    filtered_points = [p for p in points if p[2] in selected_words]
    return filtered_points

def add_labels(ax, df, cols, selected_words):
    points = df[cols].values.tolist()
    points = [tuple(p) for p in points]
    xs = [x for x, _, _ in points]
    ys = [y for _, y, _ in points]
    points = select_points_pareto(points, selected_words)
    texts = [
        ax.text(
            x,
            y,
            word,
            ha="center",
            va="center",
            size=22,
            color='blue',
            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2')
        )
        for x, y, word in points
    ]
    adjust_text(
        texts,
        x=xs,
        y=ys,
        ax=ax,
        expand=(1.5, 2.5),
        force_text=(1, 1.5),
        arrowprops=dict(arrowstyle="->", color="blue", alpha=0.8, lw=1.2),
    )

# Handle input files
input_files = sys.argv[1:4]  # Expect 3 files
n = len(input_files)

fig, axes = plt.subplots(1, n, figsize=(10 * n, 9), sharey=True)

for i, filepath in enumerate(input_files):
    if 'co-oc' in filepath:
        x_metric = 'co_oc_perc'
        x_metric_name = 'Most Co-Occurring Word Percentage'
        selected_words = ['tower','people','hallway','walk','red','ice','building','people','cabinet','ring','alley','hill','food','large','sit','car','bus','windmill','coral','cockpit','snow','mountain','garden','window','field','child','tall','chair','red','window','closet','room','track','body','black']
    elif 'precision' in filepath:
        x_metric = 'PRECISION'
        x_metric_name = 'Captioning Precision'
        selected_words = ['woman','people','walk','plant','red','ice','building','people','cabinet','ring','alley','food','large','sit','car','green','beach','dog','fish','bus','windmill','coral','cockpit','snow','mountain','garden','window','field','child','boat','tall','red','window','closet','woman','room','field','body','black']
    elif 'counts' in filepath:
        x_metric = 'counts'
        x_metric_name = 'Number of Samples per Word'
        selected_words = ['tower','woman','people','walk','red','ice','building','people','cabinet','large','sit','car','beach','windmill','coral','snow','mountain','garden','window','field','child','boat','tall','chair','red','window','closet','woman','room','field','body','black']
    else:
        print(f"Unrecognized file pattern: {filepath}")
        continue

    df_raw = pd.read_csv(filepath, index_col=0)
    df = df_raw.T
    df[x_metric] = pd.to_numeric(df[x_metric])
    df['P@10'] = pd.to_numeric(df['P@10'])
    df['word'] = df.index

    ax = axes[i]
    sns.regplot(
        data=df,
        x=x_metric,
        y='P@10',
        scatter_kws={'color': 'blue', 's': 150},
        line_kws={'color': 'blue', 'lw': 3},
        ci=95,
        ax=ax
    )

    for poly in ax.collections:
        if poly.get_alpha() is not None and poly.get_alpha() < 0.5:
            poly.set_alpha(0.2)
            break

    x_min, x_max = df[x_metric].min(), df[x_metric].max()
    y_min, y_max = df['P@10'].min(), df['P@10'].max()
    x_margin = (x_max - x_min) * 0.05
    y_margin_down = (y_max - y_min) * 0.05
    y_margin_up = (y_max - y_min) * 0.2

    ax.set_xlim(x_min - x_margin, x_max + x_margin)
    ax.set_ylim(y_min - y_margin_down, y_max + y_margin_up)
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.set_xlabel(x_metric_name, fontsize=22)
    
    if i != 0:
        ax.set_ylabel("")  # Remove y-label from all but the first plot
    else:
        ax.set_ylabel('P@10', fontsize=22)

    add_labels(ax, df, [x_metric, 'P@10', 'word'], selected_words)

axes[0].set_ylabel('P@10', fontsize=22)
plt.tight_layout()
plt.savefig('p10_combined_plot.png')