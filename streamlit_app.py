import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from bruker_core import (
    MODEL_CONFIG,
    build_results_workbook,
    build_strange_spectra_workbook,
    load_model_assets,
    load_uploaded_spectra,
    run_all_models_for_dataset,
)


st.set_page_config(
    page_title="Teagasc MIR Soil Prediction Tool",
    layout="wide",
)


def get_secret(name, default=None):
    if name in st.secrets:
        return st.secrets[name]
    return os.getenv(name, default)


def check_login():
    expected_username = get_secret("APP_USERNAME")
    expected_password = get_secret("APP_PASSWORD")

    if not expected_username or not expected_password:
        return True

    if st.session_state.get("authenticated"):
        return True

    st.title("Teagasc MIR Soil Prediction Tool")
    st.subheader("Login")

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        if username == expected_username and password == expected_password:
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Invalid username or password.")

    st.stop()


def logo_path(filename):
    candidate = Path(__file__).with_name(filename)
    return candidate if candidate.exists() else None


def render_header():
    left_logo, _,right_logo = st.columns([1, 3, 1])
    left_path = logo_path("logo.png")
    right_path = logo_path("logo_right.png")

    with left_logo:
        if left_path:
            st.image(str(left_path), width=180)

    with right_logo:
        if right_path:
            st.image(str(right_path), width=180)

    st.title("Teagasc MIR Soil Prediction Tool")
    st.caption(
        "Upload Bruker MIR OPUS spectra, inspect the spectra, run the prediction models, and download the results."
    )


def dataset_loaded():
    return "dataset" in st.session_state and st.session_state["dataset"] is not None


def plot_selected_raw(dataset, sample_id):
    idx = list(dataset["ids"]).index(sample_id)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dataset["wav"], dataset["matrix_raw"][idx, :], lw=1.2)
    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("Intensity")
    ax.set_title(sample_id)
    ax.invert_xaxis()
    ax.grid(True)
    return fig


def plot_all_raw(dataset):
    fig, ax = plt.subplots(figsize=(10, 5))
    for row in dataset["matrix_raw"]:
        ax.plot(dataset["wav"], row, color="grey", alpha=0.35)
    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("Intensity")
    ax.set_title("All valid raw MIR spectra")
    ax.invert_xaxis()
    ax.grid(True)
    return fig


def plot_preprocessed(dataset):
    fig, ax = plt.subplots(figsize=(10, 5))
    for row in dataset["matrix_pp"]:
        ax.plot(dataset["wav_pp"], row, color="blue", alpha=0.35)
    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("1st derivative")
    ax.set_title("Pre-processed MIR spectra")
    ax.invert_xaxis()
    ax.grid(True)
    return fig


def plot_calibration_vs_new(dataset, model_name):
    cfg = MODEL_CONFIG[model_name]
    wav_cal, xcal, _ = load_model_assets(cfg)

    c_idx = abs(dataset["wav_pp"][:, None] - wav_cal).argmin(axis=0)
    matrix_aligned = dataset["matrix_pp"][:, c_idx]

    fig, ax = plt.subplots(figsize=(10, 5))
    for row in xcal:
        ax.plot(wav_cal, row, color="blue", alpha=0.15, lw=1)
    for row in matrix_aligned:
        ax.plot(wav_cal, row, color="red", alpha=0.5, lw=1.3)

    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("1st derivative")
    ax.set_title(f"{model_name}: Calibration (blue) vs New samples (red)")
    ax.invert_xaxis()
    ax.grid(True)
    return fig


def figure_download(fig, filename, label):
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=300, bbox_inches="tight")
    buffer.seek(0)
    st.download_button(
        label=label,
        data=buffer.getvalue(),
        file_name=filename,
        mime="image/png",
    )


def render_sidebar():
    st.sidebar.header("Inputs")
    uploaded_files = st.sidebar.file_uploader(
        "Upload Bruker OPUS files (.0 / .1)",
        accept_multiple_files=True,
        type=["0", "1"],
    )

    if st.sidebar.button("Load spectra", use_container_width=True):
        if not uploaded_files:
            st.sidebar.warning("Upload at least one .0 or .1 file first.")
        else:
            try:
                st.session_state["dataset"] = load_uploaded_spectra(uploaded_files)
                st.session_state["results"] = None
                st.session_state["results_ctr"] = None
                st.sidebar.success("Spectra loaded.")
            except Exception as exc:
                st.sidebar.error(str(exc))

    export_name = st.sidebar.text_input("Output file name", value="bruker_mir_predictions")
    model_name = st.sidebar.selectbox("Calibration plot model", list(MODEL_CONFIG.keys()))

    return export_name.strip() or "bruker_mir_predictions", model_name


def render_upload_summary(dataset):
    st.success(
        f"Loaded {len(dataset['ids'])} valid spectra and excluded {len(dataset['strange_ids'])} abnormal spectra."
    )

    if dataset["bad_files"]:
        with st.expander("Ignored files"):
            for file_name, reason in dataset["bad_files"]:
                st.write(f"{file_name}: {reason}")


def render_plots(dataset, selected_model):
    st.subheader("Spectra inspection")

    sample_id = st.selectbox("Sample", dataset["ids"])
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("Plot selected raw spectrum", use_container_width=True):
            st.session_state["active_fig"] = plot_selected_raw(dataset, sample_id)
    with col2:
        if st.button("Plot all raw spectra", use_container_width=True):
            st.session_state["active_fig"] = plot_all_raw(dataset)
    with col3:
        if st.button("Plot pre-processed spectra", use_container_width=True):
            st.session_state["active_fig"] = plot_preprocessed(dataset)
    with col4:
        if st.button("Plot calibration vs new", use_container_width=True):
            st.session_state["active_fig"] = plot_calibration_vs_new(dataset, selected_model)

    active_fig = st.session_state.get("active_fig")
    if active_fig is not None:
        st.pyplot(active_fig, clear_figure=False)
        figure_download(active_fig, "bruker_plot.png", "Download current plot")


def render_predictions(dataset, export_name):
    st.subheader("Predictions")

    if st.button("Run soil attributes prediction", type="primary"):
        try:
            df, df_ctr = run_all_models_for_dataset(dataset)
            st.session_state["results"] = df
            st.session_state["results_ctr"] = df_ctr
        except Exception as exc:
            st.error(str(exc))

    results = st.session_state.get("results")
    results_ctr = st.session_state.get("results_ctr")

    if results is None or results_ctr is None:
        return

    st.write("Results without control chart")
    st.dataframe(results, use_container_width=True)

    st.write("Results using control chart")
    st.dataframe(results_ctr, use_container_width=True)

    workbook_bytes = build_results_workbook(results, results_ctr)
    st.download_button(
        label="Download Excel results",
        data=workbook_bytes,
        file_name=f"{export_name}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    strange_bytes = build_strange_spectra_workbook(dataset)
    if strange_bytes is not None:
        st.download_button(
            label="Download abnormal spectra",
            data=strange_bytes,
            file_name="strange_spectra.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def render_footer():
    st.divider()
    st.caption(
        "This graphical user interface and the associated spectroscopy prediction models were developed by "
        "Teagasc - the Agriculture and Food Development Authority. Contact: Felipe Bachion de Santana, "
        "felipe.bachiondesanta@teagasc.ie"
    )
    st.caption(
        "Deployment note: the model paths in the configuration still point to local Windows folders. "
        "For Render or another server, move the model files into the project or a mounted storage location."
    )


def main():
    check_login()
    render_header()
    export_name, selected_model = render_sidebar()

    if not dataset_loaded():
        st.info("Upload your Bruker .0/.1 files in the sidebar and click Load spectra.")
        render_footer()
        return

    dataset = st.session_state["dataset"]
    render_upload_summary(dataset)
    render_plots(dataset, selected_model)
    render_predictions(dataset, export_name)
    render_footer()


if __name__ == "__main__":
    main()
