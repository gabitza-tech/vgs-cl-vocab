import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from adjustText import adjust_text
import sys
import os

sns.set(style="whitegrid")

# =========================================================
# ✅ DEFINE WORDS HERE (or set to None for all)
# =========================================================
selected_words = [
    'people','bus','table','stand','person',
    'tree','field','building','woman','black',
    'bridge','golf','tower','bed','ski',
    'yellow','pool','train','car','wind',
    'park','large','young','road','wooden',
    'red','statue','beach','tent',
    'station','church','water','boat',
    'store','chair','fountain','white',
    'girl','sky','plant','body','dining',
    'bowling','closet','ice','grass','truck','machine'
]

metrics = ['total', 
           'precision', 
           'recall', 
           'co_occurring']

plots = [
    ('total', 'No. of Samples per Word'),
    ('precision', 'Captioning Precision'),
    #('recall', 'Captioning Recall'),
    ('co_occurring', 'Most Co-Occurring Word Percentage'),
]

# =========================================================
# ✅ LABEL FUNCTION (FIXED OVERLAP)
# =========================================================
def add_labels(ax, df, cols, selected_words=None):
    points = df[cols].values.tolist()
    points = [tuple(p) for p in points]

    # filter words
    if selected_words is not None:
        points = [p for p in points if p[2] in selected_words]

    xs = [x for x, _, _ in points]
    ys = [y for _, y, _ in points]

    texts = [
        ax.text(
            x,
            y,
            word,
            ha="center",
            va="center",
            size=16,
            color='blue',
            bbox=dict(
                facecolor='white',
                alpha=0.7,
                edgecolor='none',
                boxstyle='round,pad=0.3'
            )
        )
        for x, y, word in points
    ]

    adjust_text(
        texts,
        x=xs,
        y=ys,
        ax=ax,
        expand=(1.4, 1.6),
        force_text=(1.2, 1.5),
        force_points=(1, 1.2),
        lim=200,
        arrowprops=dict(
            arrowstyle="->",
            color="blue",
            alpha=0.8,
            lw=1.2
        ),
    )

# =========================================================
# ✅ INPUT
# =========================================================
input_file = sys.argv[1]
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)

# =========================================================
# ✅ LOAD DATA
# =========================================================
df_raw = pd.read_csv(input_file, index_col=0)

df = df_raw.T
df['word'] = df.index

# convert numeric
for col in metrics + ['P@10']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# =========================================================
# ✅ PLOT SETUP
# =========================================================
fig, axes = plt.subplots(1, len(plots), figsize=(10 * len(plots), 9), sharey=True)

# =========================================================
# ✅ PLOTTING
# =========================================================
for i, (metric, label) in enumerate(plots):
    ax = axes[i]

    sns.regplot(
        data=df,
        x=metric,
        y='P@10',
        scatter_kws={
            'color': 'blue',
            's': 180,
            'alpha': 0.9
        },
        line_kws={
            'color': 'blue',
            'lw': 3.5
        },
        ci=95,
        ax=ax
    )

    # soften CI band
    for poly in ax.collections:
        if poly.get_alpha() is not None and poly.get_alpha() < 0.5:
            poly.set_alpha(0.2)
            break

    # ---- margins ----
    x_min, x_max = df[metric].min(), df[metric].max()
    y_min, y_max = df['P@10'].min(), df['P@10'].max()

    x_margin = (x_max - x_min) * 0.05
    y_margin_down = (y_max - y_min) * 0.05
    y_margin_up = (y_max - y_min) * 0.2

    ax.set_xlim(x_min - x_margin, x_max + x_margin)
    ax.set_ylim(y_min - y_margin_down, y_max + y_margin_up)

    # ---- labels ----
    ax.tick_params(axis='both', labelsize=18)
    ax.set_xlabel(label, fontsize=20)

    # ---- average lines (subtle, no labels) ----
    ax.axvline(
        df[metric].mean(),
        linestyle='dotted',
        color='blue',
        lw=2.25,
        alpha=0.8
    )

    ax.axhline(
        df['P@10'].mean(),
        linestyle='dotted',
        color='blue',
        lw=2.25,
        alpha=0.8
    )
    
    if i == 0:
        ax.set_ylabel('P@10', fontsize=22)
    else:
        ax.set_ylabel("")

    # ---- LABELS ----
    add_labels(ax, df, [metric, 'P@10', 'word'], selected_words)

# =========================================================
# ✅ SAVE
# =========================================================
plt.tight_layout()

output_path = os.path.join(out_dir, "combined_p10_plots.png")
plt.savefig(output_path, dpi=300)

print(f"✅ Saved to {output_path}")