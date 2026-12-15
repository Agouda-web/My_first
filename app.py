import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm
import streamlit as st

st.set_page_config(page_title="XCT PCB Material Classifier", layout="wide")
st.title("XCT Material Calibration & Classification Suite")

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


# Create the two workflow tabs
tab1, tab2 = st.tabs(
    ["1. Build Calibration LUT", "2. Classify New PCB Scan"]
)

# ==========================================
# TAB 1: CALIBRATION & LUT GENERATION
# ==========================================
with tab1:
  st.header("Step 1: Build Material Lookup Table (LUT)")
  st.write(
      "Upload eroded Dragonfly ROI voxel CSV files from your SEM-EDS"
      " correlated scan."
  )

  uploaded_files = st.file_uploader(
      "Drag and drop ROI CSV files (e.g., Copper.csv, Aluminum.csv,"
      " Fiberglass.csv)",
      type=["csv"],
      accept_multiple_files=True,
      key="lut_uploader",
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
          label=(
              f"{material_name} Fit ($\mu$={fit_mu:.1f}, $\sigma$={fit_sigma:.1f})"
          ),
      )

    if lut_records:
      lut_df = pd.DataFrame(lut_records).sort_values(by="Gaussian_Mean_Mu")
      # Store in session state so Tab 2 can use it immediately without re-uploading
      st.session_state["active_lut"] = lut_df

      st.subheader("Generated Material Lookup Table (LUT)")
      st.dataframe(lut_df, use_container_width=True)

      csv_buffer = lut_df.to_csv(index=False).encode("utf-8")
      st.download_button(
          label="Download material_lut.csv",
          data=csv_buffer,
          file_name="material_lut.csv",
          mime="text/csv",
      )

      st.subheader("Normalized XCT Attenuation Peaks ($I_{norm}$)")
      ax.set_xlabel(
          "Normalized Attenuation Index ($I_{norm}$: Air = 0, Pure Cu = 1000)"
      )
      ax.set_ylabel("Probability Density")
      ax.set_xlim(-100, 1200)
      ax.grid(True, linestyle="--", alpha=0.4)
      ax.legend(loc="upper right", fontsize=8)
      st.pyplot(fig)

# ==========================================
# TAB 2: UNKNOWN SAMPLE CLASSIFICATION
# ==========================================
with tab2:
  st.header("Step 2: Classify New PCB Scan Without Chemical Analysis")
  st.write(
      "Upload your calibrated `material_lut.csv` and a normalized ($I_{norm}$)"
      " voxel or histogram CSV from a new PCB sample."
  )

  col1, col2 = st.columns(2)
  with col1:
    lut_file = st.file_uploader(
        "1. Upload material_lut.csv (or generate in Tab 1)",
        type=["csv"],
        key="lut_input",
    )
  with col2:
    sample_file = st.file_uploader(
        "2. Upload New PCB Scan CSV (Voxel export or Histogram CSV)",
        type=["csv"],
        key="sample_input",
    )

  # Load LUT either from uploaded file or Tab 1 session memory
  active_lut = None
  if lut_file is not None:
    active_lut = pd.read_csv(lut_file)
  elif "active_lut" in st.session_state:
    active_lut = st.session_state["active_lut"]
    st.info("Using the LUT just generated in Tab 1.")

  exclude_air = st.checkbox(
      "Exclude 'Air' / void space from solid PCB material percentages",
      value=True,
  )

  if active_lut is not None and sample_file is not None:
    sample_df = pd.read_csv(sample_file)

    # Detect if user uploaded a 2-column Histogram CSV (Bin, Count) or a Voxel list
    count_cols = [c for c in sample_df.columns if "count" in c.lower() or "freq" in c.lower()]
    if len(sample_df.columns) == 2 and count_cols:
      val_col = [c for c in sample_df.columns if c not in count_cols][0]
      intensities = sample_df[val_col].values.astype(float)
      weights = sample_df[count_cols[0]].values.astype(float)
    else:
      sample_file.seek(0)
      intensities = extract_voxel_values(sample_file)
      weights = np.ones_like(intensities)

    # Calculate Gaussian Probability Density for every material at each intensity
    materials = active_lut["Material"].tolist()
    mus = active_lut["Gaussian_Mean_Mu"].values
    sigmas = active_lut["Gaussian_Std_Sigma"].values

    # Shape: (num_points, num_materials)
    probs = np.column_stack(
        [norm.pdf(intensities, mu, sigma) for mu, sigma in zip(mus, sigmas)]
    )

    # Assign each voxel/bin to the material with the highest probability
    assigned_idx = np.argmax(probs, axis=1)

    results = []
    total_weight = np.sum(weights)

    for i, mat in enumerate(materials):
      mat_weight = np.sum(weights[assigned_idx == i])
      results.append({
          "Material": mat,
          "Estimated_Voxels": int(mat_weight),
          "Total_Volume_Percent": round((mat_weight / total_weight) * 100, 2),
      })

    res_df = pd.DataFrame(results)

    # Optionally recalculate percentages among solid PCB components only
    if exclude_air:
      solid_mask = ~res_df["Material"].str.lower().str.contains("air|void|pore")
      solid_total = res_df.loc[solid_mask, "Estimated_Voxels"].sum()
      if solid_total > 0:
        res_df["Solid_PCB_Percent"] = np.where(
            solid_mask,
            np.round((res_df["Estimated_Voxels"] / solid_total) * 100, 2),
            0.0,
        )

    st.subheader("Estimated Material Composition")
    st.dataframe(res_df, use_container_width=True)

    # Download composition report
    res_csv = res_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Composition Report (CSV)",
        data=res_csv,
        file_name="pcb_material_composition.csv",
        mime="text/csv",
    )

    # Plot sample histogram with LUT decision boundaries
    fig2, ax2 = plt.subplots(figsize=(11, 5), dpi=150)
    bins = np.arange(-50, 1150, bin_width)
    ax2.hist(
        intensities,
        bins=bins,
        weights=weights,
        density=True,
        color="gray",
        alpha=0.35,
        label="Unknown PCB Sample Histogram",
    )

    colors = plt.cm.tab10(np.linspace(0, 1, len(materials)))
    x_grid = np.linspace(-50, 1150, 600)
    for i, (mat, mu, sigma) in enumerate(zip(materials, mus, sigmas)):
      y_curve = norm.pdf(x_grid, mu, sigma)
      # Scale curve height visually to match sample peak
      ax2.plot(
          x_grid,
          y_curve,
          color=colors[i],
          linewidth=2,
          label=f"{mat} ($\mu$={mu:.1f})",
      )

    ax2.set_xlabel("Normalized Attenuation Index ($I_{norm}$)")
    ax2.set_ylabel("Probability Density")
    ax2.set_xlim(-50, 1150)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8)
    st.pyplot(fig2)
