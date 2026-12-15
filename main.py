import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_FOLDER = "roi_csvs"  # Folder containing your Dragonfly CSV exports
OUTPUT_LUT = "material_lut.csv"  # Output Lookup Table filename
OUTPUT_PLOT = "material_peaks.png"  # Output validation plot
BIN_WIDTH = 5.0  # Histogram bin width in I_norm units (0 to 1000 scale)


# ==========================================
# GAUSSIAN FUNCTION FOR PEAK FITTING
# ==========================================
def gaussian(x, amp, mu, sigma):
  return amp * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def extract_voxel_values(filepath):
  """
    Reads Dragonfly exported CSV files robustly.
    Dragonfly typically exports columns like: X, Y, Z, Value (or Intensity).
    """
  df = pd.read_csv(filepath)

  # Look for standard Dragonfly intensity column names, otherwise take the last column
  possible_cols = [
      col
      for col in df.columns
      if any(k in col.lower() for k in ["val", "int", "gray", "norm", "scalar"])
  ]

  if possible_cols:
    values = df[possible_cols[0]].dropna().values
  else:
    values = df.iloc[:, -1].dropna().values

  return values.astype(float)


def process_materials():
  csv_files = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.csv")))

  if not csv_files:
    print(f"No CSV files found in '{INPUT_FOLDER}/'. Check your folder path.")
    return

  lut_records = []
  plt.figure(figsize=(12, 6), dpi=150)
  colors = plt.cm.tab10(np.linspace(0, 1, len(csv_files)))

  for idx, filepath in enumerate(csv_files):
    material_name = os.path.splitext(os.path.basename(filepath))[0]
    values = extract_voxel_values(filepath)

    if len(values) < 10:
      print(f"Skipping {material_name}: too few voxels ({len(values)}).")
      continue

    # 1. Raw descriptive stats
    raw_mean = np.mean(values)
    raw_std = np.std(values)
    median_val = np.median(values)

    # 2. Build histogram for Gaussian peak fitting
    # Trim extreme 1% tails during bin range setup to prevent outlier stretching
    p1, p99 = np.percentile(values, [1, 99])
    bins = np.arange(p1 - BIN_WIDTH * 2, p99 + BIN_WIDTH * 3, BIN_WIDTH)
    counts, bin_edges = np.histogram(values, bins=bins, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # 3. Fit Gaussian curve to isolate the true material peak from skewed tails
    try:
      p0 = [np.max(counts), median_val, raw_std]  # Initial guess: [amp, mu, sigma]
      bounds = ([0, p1, 0.1], [np.inf, p99, (p99 - p1)])
      popt, _ = curve_fit(gaussian, bin_centers, counts, p0=p0, bounds=bounds)
      fit_amp, fit_mu, fit_sigma = popt
      fit_sigma = abs(fit_sigma)
    except Exception as e:
      print(
          f"Warning: Curve fit failed for {material_name} ({e}). Falling back"
          " to raw stats."
      )
      fit_mu, fit_sigma = raw_mean, raw_std
      fit_amp = norm.pdf(fit_mu, fit_mu, fit_sigma)

    # Save to LUT list
    lut_records.append({
        "Material": material_name,
        "Voxel_Count": len(values),
        "Gaussian_Mean_Mu": round(fit_mu, 2),
        "Gaussian_Std_Sigma": round(fit_sigma, 2),
        "Raw_Mean": round(raw_mean, 2),
        "Raw_Std": round(raw_std, 2),
        "Recommended_Min_2Sigma": round(fit_mu - 2 * fit_sigma, 2),
        "Recommended_Max_2Sigma": round(fit_mu + 2 * fit_sigma, 2),
    })

    # Plot normalized histogram and fitted Gaussian curve
    color = colors[idx]
    plt.hist(
        values,
        bins=bins,
        density=True,
        alpha=0.25,
        color=color,
        label=f"{material_name} (Data)",
    )
    x_smooth = np.linspace(fit_mu - 4 * fit_sigma, fit_mu + 4 * fit_sigma, 300)
    plt.plot(
        x_smooth,
        gaussian(x_smooth, fit_amp, fit_mu, fit_sigma),
        color=color,
        linewidth=2,
        label=f"{material_name} Fit ($\mu$={fit_mu:.1f}, $\sigma$={fit_sigma:.1f})",
    )

  # Export LUT to CSV
  lut_df = pd.DataFrame(lut_records).sort_values(by="Gaussian_Mean_Mu")
  lut_df.to_csv(OUTPUT_LUT, index=False)

  print("\n=== GENERATED MATERIAL LOOKUP TABLE (LUT) ===")
  print(lut_df.to_string(index=False))
  print(f"\nSaved LUT to: {OUTPUT_LUT}")

  # Format and save plot
  plt.title("Normalized XCT Attenuation Peaks ($I_{norm}$) by PCB Material")
  plt.xlabel("Normalized Attenuation Index ($I_{norm}$: Air = 0, Pure Cu = 1000)")
  plt.ylabel("Probability Density")
  plt.xlim(-100, 1200)
  plt.grid(True, linestyle="--", alpha=0.4)
  plt.legend(loc="upper right", fontsize=8)
  plt.tight_layout()
  plt.savefig(OUTPUT_PLOT)
  print(f"Saved histogram validation plot to: {OUTPUT_PLOT}")


if __name__ == "__main__":
  process_materials()
