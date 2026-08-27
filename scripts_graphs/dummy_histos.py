import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
import sys

# Parameters
T1 = 10.0                  # Total time
bin_width = 0.2          # Width of each bin
start_active = 3       # Start of active interval
end_active = 5.2   # End of active interval
out = sys.argv[1]

# Create time bins
time_bins = np.arange(0, T1, bin_width)

# Create values: 1 if in active interval, else 0
#values = np.where((time_bins >= start_active) & (time_bins < end_active),1,0)# | (time_bins >= 6) & (time_bins < 8.4), 1, 0)

# Apply random values between 0.8 and 1.0 in the active interval
values = np.zeros_like(time_bins)
active_mask = (time_bins >= start_active) & (time_bins < end_active)
values[active_mask] = np.random.uniform(0.7, 1.0, size=np.sum(active_mask))


# Smooth the signal using cubic interpolation
# Remove zero-only regions to avoid interpolation over flat areas
x_active = time_bins[values > 0]
y_active = values[values > 0]

# Create a smoother x-axis
x_smooth = np.linspace(x_active.min(), x_active.max(), 500)
spline = make_interp_spline(x_active, y_active, k=3)  # Cubic spline
y_smooth = spline(x_smooth)

# Create a complete signal: zeros outside, smooth inside
x_full = np.concatenate([
   time_bins[time_bins < start_active],
   x_smooth,
   time_bins[time_bins >= end_active]
])

y_full = np.concatenate([
   np.zeros_like(time_bins[time_bins < start_active]),
   y_smooth,
   np.zeros_like(time_bins[time_bins >= end_active])
])


# Plot the histogram
plt.figure(figsize=(10, 4))
#plt.bar(time_bins, values, width=bin_width,align='center',color='skyblue',edgecolor='blue')
#plt.plot(time_bins, values, drawstyle='steps-post', color='royalblue', linewidth=6)
plt.plot(x_full, y_full, drawstyle='steps-post',color='royalblue', linewidth=6)

#plt.xlabel('Time (s)')
#plt.ylabel('Value')
#plt.title('Histogram with Active Interval from 2.4s to 4.6s')
#plt.grid(True)
plt.ylim(-0.1, 1.1)

plt.xticks([0, T1], labels=['0', 'T'], fontsize=24, fontweight='bold')
plt.yticks([0, 1], labels=['0', '1'], fontsize=24, fontweight='bold')

# Remove grid and spines
plt.grid(False)
#for spine in plt.gca().spines.values():
#    spine.set_visible(False)

# Save the figure
plt.tight_layout()
plt.savefig(out)
plt.close()

print("Histogram saved as 'histogram.png'")

