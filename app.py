import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm
import streamlit as st

st.set_page_config(page_title="XCT Material LUT Builder", layout="wide")
st.title("XCT Material Attenuation LUT Builder")
st.write(
    "Upload your eroded Dragonfly ROI voxel CSV files to fit Gaussian peaks"
    " and generate your normalized Lookup Table ($I_{norm}$)."
)

# Sidebar settings
bin_width = st.sidebar.slider(
    "Histogram Bin Width ($I_{norm}$ units)",
    min_value=1.0,
    max_value=20.0,
    value=5.0,
    step=0.5,
)


def gaussian(x, amp, mu, sigma):
  return amp * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def extract_voxel_values(uploaded_file):
  df = pd.read_csv(uploaded_file)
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


# File uploader widget
uploaded_files = st.file_uploader(
    "Drag and drop your Dragonfly ROI CSV files here (e.g., Copper.csv,"
    " Aluminum.csv)",
    type=["csv"],
    accept_multiple_files=True,
)

if uploaded_files:
  lut_records = []
  fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
  colors = plt.cm.tab10(np.linspace(0, 1, len(uploaded_files)))

  for idx, file in enumerate(uploaded_files):
    material_name = file.name.rsplit(".", 1)[0]
    values = extract_voxel_values(file)

    if len(values) < 10:
      st.warning(f"Skipping {material_name}: too few voxels ({len(values)}).")
      continue

    raw_mean = np.mean(values)
    raw_std = np.std(values)
    median_val = np.median(values)

    p1, p99 = np.percentile(values, [1, 99])
    bins = np.arange(p1 - bin_width * 2, p99 + bin_width * 3, bin_width)
    counts, bin_edges = np.histogram(values, bins=bins, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    try:
      p0 = [np.max(counts), median_val, raw_std]
      bounds = ([0, p1, 0.1], [np.inf, p99, (p99 - p1)])
      popt, _ = curve_fit(gaussian, bin_centers, counts, p0=p0, bounds=bounds)
      fit_amp, fit_mu, fit_sigma = popt
      fit_sigma = abs(fit_sigma)
    except Exception:
      st.warning(f"Curve fit fell back to raw stats for {material_name}.")
      fit_mu, fit_sigma = raw_mean, raw_std
      fit_amp = norm.pdf(fit_mu, fit_mu, fit_sigma)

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

    color = colors[idx]
    ax.hist(
        values,
        bins=bins,
        density=True,
        alpha=0.25,
        color=color,
        label=f"{material_name} (Data)",
    )
    x_smooth = np.linspace(fit_mu - 4 * fit_sigma, fit_mu + 4 * fit_sigma, 300)
    ax.plot(
        x_smooth,
        gaussian(x_smooth, fit_amp, fit_mu, fit_sigma),
        color=color,
        linewidth=2,
        label=f"{material_name} Fit ($\mu$={fit_mu:.1f}, $\sigma$={fit_sigma:.1f})",
    )

  if lut_records:
    lut_df = pd.DataFrame(lut_records).sort_values(by="Gaussian_Mean_Mu")

    st.subheader("Generated Material Lookup Table (LUT)")
    st.dataframe(lut_df, use_container_width=True)

    # Download button for the CSV
    csv_buffer = lut_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download material_lut.csv",
        data=csv_buffer,
        file_name="material_lut.csv",
        mime="text/csv",
    )

    # Display plot
    st.subheader("Normalized XCT Attenuation Peaks ($I_{norm}$)")
    ax.set_xlabel(
        "Normalized Attenuation Index ($I_{norm}$: Air = 0, Pure Cu = 1000)"
    )
    ax.set_ylabel("Probability Density")
    ax.set_xlim(-100, 1200)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)
    st.pyplot(fig)
