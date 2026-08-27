import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 20, 2000)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# ---- corrected smooth box with controlled asymmetry ----
def smooth_box(t, start, end, sharpness=8, amp=1.0, skew=0.2):
    """
    skew > 0  → faster decay on right side
    skew < 0  → faster decay on left side
    """

    sharp_left = sharpness * (1 + skew)
    sharp_right = sharpness * (1 - skew)

    left = 1 / (1 + np.exp(-(t - start) * sharp_left))
    right = 1 / (1 + np.exp(-(t - end) * sharp_right))

    return amp * (left - right)

# ---- activations (slight asymmetry + slight peak shift effect via skew) ----
env1 = smooth_box(t, 3, 5, sharpness=3.2, amp=0.3, skew=0.25)
env2 = smooth_box(t, 12, 16, sharpness=5.5, amp=0.9, skew=-0.35)

signal = env1 + env2

# ---- smooth wobble (your original logic) ----
np.random.seed(0)
raw_noise = np.random.normal(0, 1, len(t))

kernel = np.ones(60) / 60
smooth_noise = np.convolve(raw_noise, kernel, mode="same")

wobble = smooth_noise * signal * 0.08
signal_wobbly = signal + wobble

# ---- plot ----
#fig, ax = plt.subplots(figsize=(8, 4))
fig, ax = plt.subplots(figsize=(330/72, 170/72))

ax.plot(t, signal_wobbly, linewidth=4)

ax.set_xlim(0, 20)
ax.set_ylim(0, 1.2)

ax.set_xticks([])
ax.set_yticks([])

# clean spines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["bottom"].set_position(("data", 0))
ax.spines["left"].set_position(("data", 0))

ax.spines["bottom"].set_linewidth(2)
ax.spines["left"].set_linewidth(2)

# ---- axis arrows ----
ax.annotate(
    "",
    xy=(20.8, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle="-|>", linewidth=2.5),
    clip_on=False
)

ax.annotate(
    "",
    xy=(0, 1.25), xytext=(0, 0),
    arrowprops=dict(arrowstyle="-|>", linewidth=2.5),
    clip_on=False
)

plt.tight_layout()
plt.savefig("alignment_plot.png", dpi=300, bbox_inches="tight")
plt.show()