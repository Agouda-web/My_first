import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.stats import norm
import streamlit as st

st.set_page_config(page_title="XCT Multi-Peak Material Classifier", layout="wide")
st.title("XCT Multi-Peak Calibration & Material Classifier")


def multi_gaussian(x, *params):
    y = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        amp = params[i]
        mu = params[i + 1]
        sigma = params[i + 2]
        y += amp * np.exp(-((x - mu) ** 2) / (2 * sigma**2))
    return y


def parse_dragonfly_csv(df, bin_width=1.0):
    cols = [c.strip() for c in df.columns]
    df.columns = cols

    start_cols = [c for c in cols if "start" in c.lower()]
    end_cols = [c for c in cols if "end" in c.lower()]
    val_cols = [
        c for c in cols if c.lower() in ["value", "count", "counts", "frequency"]
    ]

    if start_cols and end_cols and val_cols:
        bin_start = df[start_cols[0]].values.astype(float)
        bin_end = df[end_cols[0]].values.astype(float)
        x = 0.5 * (bin_start + bin_end)
        counts = df[val_cols[0]].values.astype(float)
        format_detected = "Dragonfly 3-Column Histogram (Bin Start, Bin End, Value)"
    elif len(cols) == 2:
        x = df[cols[0]].values.astype(float)
        counts = df[cols[1]].values.astype(float)
        format_detected = "2-Column Histogram (Bin Center, Count)"
    else:
        values = df[cols[-1]].dropna().values.astype(float)
        p01, p999 = np.percentile(values, [0.1, 99.9])
        bins = np.arange(p01, p999 + bin_width, bin_width)
        counts, edges = np.histogram(values, bins=bins)
        x = 0.5 * (edges[:-1] + edges[1:])
        format_detected = "Raw Voxel List"

    order = np.argsort(x)
    x, counts = x[order], counts[order]

    non_zero = counts > 0
    if np.any(non_zero):
        first_idx = max(0, np.argmax(non_zero) - 2)
        last_idx = min(len(counts), len(counts) - np.argmax(non_zero[::-1]) + 2)
        x = x[first_idx:last_idx]
        counts = counts[first_idx:last_idx]

    dx = np.median(np.diff(x)) if len(x) > 1 else 1.0
    total_area = np.sum(counts) * dx
    density = counts / total_area if total_area > 0 else counts

    return x, density, counts, format_detected


tab1, tab2 = st.tabs([
    "1. Multi-Peak Extraction & LUT Builder",
    "2. Classify New Scan",
])

with tab1:
    st.header("Step 1: Extract All Material Peaks from Global Histogram")
    st.write(
        "Upload your Dragonfly Histogram CSV (Bin Start, Bin End, Value) to"
        " fit individual Gaussian curves to every material peak."
    )

    uploaded_file = st.file_uploader(
        "Upload Dragonfly Histogram CSV",
        type=["csv"],
        key="global_hist_uploader",
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        x, density, raw_counts, fmt = parse_dragonfly_csv(df)
        st.success(f"Detected format: **{fmt}** ({len(x)} active bins)")

        st.sidebar.header("Peak Detection Settings")
        smooth_sigma = st.sidebar.slider(
            "Smoothing (for peak detection only)", 0.5, 5.0, 1.2, 0.2
        )
        prominence_pct = st.sidebar.slider(
            "Minimum Peak Prominence (% of max peak)", 0.2, 25.0, 1.5, 0.2
        )
        min_dist_bins = st.sidebar.slider(
            "Minimum Distance Between Peaks (bins)", 2, 40, 5, 1
        )
        use_log_detect = st.sidebar.checkbox(
            "Detect small metal peaks on Log scale (recommended)",
            value=True,
        )
        exclude_air_peak = st.sidebar.checkbox(
            "Ignore the background Air peak near 0 when fitting solid materials",
            value=False,
        )

        if exclude_air_peak:
            mask = x > 5.0
            x, density, raw_counts = x[mask], density[mask], raw_counts[mask]
            dx = np.median(np.diff(x)) if len(x) > 1 else 1.0
            density = raw_counts / (np.sum(raw_counts) * dx)

        y_smooth = gaussian_filter1d(density, sigma=smooth_sigma)
        detect_signal = np.log1p(y_smooth * 1000) if use_log_detect else y_smooth
        prominence_thresh = (prominence_pct / 100.0) * np.max(detect_signal)

        peak_indices, _ = find_peaks(
            detect_signal, prominence=prominence_thresh, distance=min_dist_bins
        )

        if len(peak_indices) == 0:
            st.warning(
                "No peaks detected. Try lowering 'Minimum Peak Prominence' in the"
                " left sidebar."
            )
        else:
            p0 = []
            lower_bounds = []
            upper_bounds = []
            x_span = np.max(x) - np.min(x)
            default_sigma = max(x_span / (len(peak_indices) * 8.0), 0.5)

            for idx in peak_indices:
                amp_guess = density[idx]
                mu_guess = x[idx]
                p0.extend([amp_guess, mu_guess, default_sigma])
                lower_bounds.extend([0.0, np.min(x), 0.1])
                upper_bounds.extend([np.max(density) * 2.0, np.max(x), x_span / 2.0])

            try:
                popt, _ = curve_fit(
                    multi_gaussian,
                    x,
                    density,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds),
                    maxfev=15000,
                )
            except Exception as e:
                st.warning(
                    f"Multi-Gaussian optimization used initial peak estimates ({e})."
                )
                popt = p0

            peaks_list = []
            for i in range(0, len(popt), 3):
                amp, mu, sigma = popt[i], popt[i + 1], abs(popt[i + 2])
                area = amp * sigma * np.sqrt(2 * np.pi)
                peaks_list.append({
                    "Amplitude": amp,
                    "Gaussian_Mean_Mu": round(mu, 2),
                    "Gaussian_Std_Sigma": round(sigma, 2),
                    "Area": area,
                })

            peaks_df = (
                pd.DataFrame(peaks_list)
                .sort_values(by="Gaussian_Mean_Mu")
                .reset_index(drop=True)
            )
            total_area = peaks_df["Area"].sum()
            peaks_df["Est_Volume_Percent"] = np.round(
                (peaks_df["Area"] / total_area) * 100, 2
            )
            peaks_df.insert(
                0,
                "Material",
                [f"Material_{i+1}" for i in range(len(peaks_df))],
            )

            st.subheader(
                f"Detected {len(peaks_df)} Attenuation Peaks (Edit Material Names"
                " Below)"
            )
            st.caption(
                "Double-click any cell in the 'Material' column to name your phases"
                " (e.g., Air, Slag_Matrix, Metal_Phase)."
            )

            display_cols = [
                "Material",
                "Gaussian_Mean_Mu",
                "Gaussian_Std_Sigma",
                "Est_Volume_Percent",
            ]
            edited_df = st.data_editor(
                peaks_df[display_cols],
                use_container_width=True,
                num_rows="dynamic",
                key="lut_editor",
            )

            st.session_state["active_lut"] = edited_df

            csv_buffer = edited_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download material_lut.csv",
                data=csv_buffer,
                file_name="material_lut.csv",
                mime="text/csv",
            )

            fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)
            dx = np.median(np.diff(x)) if len(x) > 1 else 1.0
            ax.bar(
                x,
                density,
                width=dx * 0.9,
                color="lightgray",
                edgecolor="none",
                label="Measured Sample Histogram",
            )

            x_dense = np.linspace(np.min(x), np.max(x), 1000)
            y_total_fit = multi_gaussian(x_dense, *popt)
            ax.plot(
                x_dense,
                y_total_fit,
                color="black",
                linestyle="--",
                linewidth=1.5,
                label="Combined Multi-Gaussian Fit",
            )

            colors = plt.cm.tab10(np.linspace(0, 1, len(peaks_df)))
            for idx, row in peaks_df.iterrows():
                mat_label = (
                    edited_df.iloc[idx]["Material"]
                    if idx < len(edited_df)
                    else row["Material"]
                )
                mu = row["Gaussian_Mean_Mu"]
                sigma = row["Gaussian_Std_Sigma"]
                amp = row["Amplitude"]
                y_ind = amp * np.exp(-((x_dense - mu) ** 2) / (2 * sigma**2))

                ax.plot(
                    x_dense,
                    y_ind,
                    color=colors[idx],
                    linewidth=2.2,
                    label=rf"{mat_label} ($\mu$={mu:.1f}, $\sigma$={sigma:.1f})",
                )
                ax.fill_between(x_dense, y_ind, color=colors[idx], alpha=0.15)

            ax.set_title("Multi-Material XCT Attenuation Decomposition")
            ax.set_xlabel("Calibrated Attenuation Scale (CU)")
            ax.set_ylabel("Probability Density")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="upper right", fontsize=8.5)
            st.pyplot(fig)

with tab2:
    st.header("Step 2: Classify New Scan Without Chemical Analysis")
    st.write(
        "Upload your calibrated material_lut.csv and a Dragonfly Histogram CSV"
        " (Bin Start, Bin End, Value) from a new scan."
    )

    col1, col2 = st.columns(2)
    with col1:
        lut_file = st.file_uploader(
            "1. Upload material_lut.csv (or use Tab 1)",
            type=["csv"],
            key="lut_input",
        )
    with col2:
        sample_file = st.file_uploader(
            "2. Upload New Scan Histogram CSV",
            type=["csv"],
            key="sample_input",
        )

    active_lut = None
    if lut_file is not None:
        active_lut = pd.read_csv(lut_file)
    elif "active_lut" in st.session_state:
        active_lut = st.session_state["active_lut"]
        st.info("Using the active LUT generated in Tab 1.")

    exclude_air = st.checkbox(
        "Exclude 'Air' / background space from solid material percentages",
        value=True,
    )

    if active_lut is not None and sample_file is not None:
        s_df = pd.read_csv(sample_file)
        intensities, _, weights, s_fmt = parse_dragonfly_csv(s_df)

        materials = active_lut["Material"].tolist()
        mus = active_lut["Gaussian_Mean_Mu"].values
        sigmas = active_lut["Gaussian_Std_Sigma"].values

        prob_cols = [
            norm.pdf(intensities, mu, sigma) for mu, sigma in zip(mus, sigmas)
        ]
        probs = np.column_stack(prob_cols)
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

        if exclude_air:
            solid_mask = ~res_df["Material"].str.lower().str.contains("air|void|pore")
            solid_total = res_df.loc[solid_mask, "Estimated_Voxels"].sum()
            if solid_total > 0:
                res_df["Solid_Material_Percent"] = np.where(
                    solid_mask,
                    np.round((res_df["Estimated_Voxels"] / solid_total) * 100, 2),
                    0.0,
                )

        st.subheader("Estimated Material Composition")
        st.dataframe(res_df, use_container_width=True)

        res_csv = res_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Composition Report (CSV)",
            data=res_csv,
            file_name="material_composition_report.csv",
            mime="text/csv",
        )
