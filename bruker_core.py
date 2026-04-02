import io
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from brukeropus import read_opus
from scipy.signal import savgol_filter
from scipy.stats import chi2, f
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


MODEL_CONFIG = {
    "PSD": {
        "bundle_path": r"D:\python_models\PSA\sandsiltclay_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal_merge",
        "predictions": [
            {"label": "Sand %", "bundle_key": "results_gpr_sand", "nested_key": "GPR model"},
            {"label": "Silt %", "bundle_key": "results_gpr_silt", "nested_key": "GPR model"},
            {"label": "Clay %", "bundle_key": "results_gpr_clay", "nested_key": "GPR model"},
        ],
        "closure": True,
        "log_transform": False,
    },
    "TC / TOC / TN": {
        "bundle_path": r"D:\python_models\TC_TOC_TN\tctoctn_gpr_model.pkl",
        "wav_path": r"D:\python_models\TC_TOC_TN\wav.pkl",
        "wav_key": "wav",
        "xcal_path": r"D:\python_models\TC_TOC_TN\tctoctn_matrix.pkl",
        "xcal_key": "xcal_merge",
        "predictions": [
            {"label": "TC g/kg", "bundle_key": "model_tc_gpr"},
            {"label": "TOC g/kg", "bundle_key": "model_toc_gpr"},
            {"label": "TN g/kg", "bundle_key": "model_tn_gpr"},
        ],
        "log_transform": True,
    },
    "OM - LOI %": {
        "bundle_path": r"D:\python_models\OM\om_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "OM - LOI %", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
    "BD g/cm3": {
        "bundle_path": r"D:\python_models\Bulk_density\bd_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal_merge",
        "predictions": [
            {"label": "BD g/cm3", "bundle_key": "gpr_model_bd"},
        ],
        "log_transform": False,
    },
    "pH water": {
        "bundle_path": r"D:\python_models\ph_W\phw_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal_merge",
        "predictions": [
            {"label": "pH water", "bundle_key": "gpr_model_phw"},
        ],
        "log_transform": True,
    },
    "pH SMP": {
        "bundle_path": r"D:\python_models\PHSMP\phsmp_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal_merge",
        "predictions": [
            {"label": "pH SMP", "bundle_key": "phsmp_gpr_model"},
        ],
        "log_transform": True,
    },
    "pH CaCl2": {
        "bundle_path": r"D:\python_models\ph_cacl2\ph_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "pH CaCl2", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
    "Ca % - Total": {
        "bundle_path": r"D:\python_models\ca\ca_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "Ca % - Total", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
    "Fe % - Total": {
        "bundle_path": r"D:\python_models\Fe\fe_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "Fe % - Total", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
    "Cr - Total (mg/kg)": {
        "bundle_path": r"D:\python_models\cr\cr_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "Cr - Total (mg/kg)", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
    "Co - Total (mg/kg)": {
        "bundle_path": r"D:\python_models\co\co_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "Co - Total (mg/kg)", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
    "Mg - Total (mg/kg)": {
        "bundle_path": r"D:\python_models\mg\mg_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "Mg - Total (mg/kg)", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
    "CEC BaCl2 - cmol_c kg-1": {
        "bundle_path": r"D:\python_models\CEC_Bacl2\cec_gpr_model.pkl",
        "wav_key": "wav",
        "xcal_key": "xcal",
        "predictions": [
            {"label": "CEC BaCl2 - cmol_c kg-1", "bundle_key": "gpr_model"},
        ],
        "log_transform": True,
    },
}


MIR_CROP_START = 2097
MIR_CROP_END = 4476
SAVGOL_WINDOW = 11
SAVGOL_POLYORDER = 2
SAVGOL_DERIV = 1
OUTLIER_INDEX = 2725
LOW_SIGNAL_THRESHOLD = 0.1
HIGH_SIGNAL_THRESHOLD = 2.0


def normalize_soil_texture(y_clay, y_sand, y_silt):
    predictions = np.vstack([y_clay, y_sand, y_silt]).T
    row_sums = np.sum(predictions, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    normalized = (predictions / row_sums) * 100
    return normalized[:, 0], normalized[:, 1], normalized[:, 2]


def control_chart(matrix_der, xval, alpha=0.01):
    scaler = StandardScaler(with_std=False)
    data_std = scaler.fit_transform(matrix_der)

    pca_full = PCA()
    pca_full.fit(data_std)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = np.argmax(cum_var >= 0.95) + 1

    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(data_std)
    loadings = pca.components_.T
    explained_var = pca.explained_variance_

    reconstructed_matrix = np.dot(scores, loadings.T)
    residuals = data_std - reconstructed_matrix

    q_residuals = np.sum(residuals**2, axis=1)
    t2 = np.sum((scores / np.sqrt(explained_var)) ** 2, axis=1)

    n, _ = data_std.shape
    t2_lim = (n_comp * (n - 1) / (n - n_comp)) * f.ppf(1 - alpha, n_comp, n - n_comp)

    excluded_eigenvalues = pca_full.explained_variance_[n_comp:]
    theta1 = np.sum(excluded_eigenvalues)
    theta2 = np.sum(excluded_eigenvalues**2)
    theta3 = np.sum(excluded_eigenvalues**3)

    if theta1 <= 0 or theta2 <= 0:
        q_lim = np.inf
    else:
        h0 = 1 - (2 * theta1 * theta3) / (3 * theta2**2)
        h0 = max(h0, 0.001)
        ca = np.sqrt(2) * chi2.ppf(1 - alpha, df=1)
        term1 = ca * np.sqrt(2 * theta2 * h0**2) / theta1
        term2 = theta2 * h0 * (h0 - 1) / (theta1**2)
        q_lim = theta1 * (1 + term1 + term2) ** (1 / h0)

    q_exceed_cal = np.where(q_residuals > q_lim)[0]
    t2_exceed_cal = np.where(t2 > t2_lim)[0]

    xval_std = scaler.transform(xval)
    xval_scores = np.dot(xval_std, loadings)
    xval_reconstructed = np.dot(xval_scores, loadings.T)
    xval_residuals = xval_std - xval_reconstructed

    xval_q_residuals = np.sum(xval_residuals**2, axis=1)
    xval_t2 = np.sum((xval_scores / np.sqrt(explained_var)) ** 2, axis=1)

    q_exceed_xval = np.where(xval_q_residuals > q_lim)[0]
    t2_exceed_xval = np.where(xval_t2 > t2_lim)[0]

    return {
        "Q_exceed_cal": q_exceed_cal,
        "T2_exceed_cal": t2_exceed_cal,
        "Both_exceed_cal": np.intersect1d(q_exceed_cal, t2_exceed_cal),
        "Q_exceed_ext": q_exceed_xval,
        "T2_exceed_ext": t2_exceed_xval,
        "Both_exceed_ext": np.intersect1d(q_exceed_xval, t2_exceed_xval),
    }


def load_model_assets(cfg):
    bundle = joblib.load(cfg["bundle_path"])

    if "wav_path" in cfg:
        wav_bundle = joblib.load(cfg["wav_path"])
        wav_cal = wav_bundle[cfg["wav_key"]]
    else:
        wav_cal = bundle[cfg["wav_key"]]

    if "xcal_path" in cfg:
        xcal_bundle = joblib.load(cfg["xcal_path"])
        xcal = xcal_bundle[cfg["xcal_key"]]
    else:
        xcal = bundle[cfg["xcal_key"]]

    models = []
    for pred_cfg in cfg["predictions"]:
        model_obj = bundle[pred_cfg["bundle_key"]]
        if "nested_key" in pred_cfg:
            model_obj = model_obj[pred_cfg["nested_key"]]
        models.append((pred_cfg["label"], model_obj))

    return wav_cal, xcal, models


def preprocess_bruker_mir(wav_raw, matrix_raw):
    wav_ext = np.round(np.asarray(wav_raw, dtype=float))
    matrix_x = np.asarray(matrix_raw, dtype=float)

    wav_ext = wav_ext[MIR_CROP_START:MIR_CROP_END]
    matrix_x = matrix_x[:, MIR_CROP_START:MIR_CROP_END]

    wav_ext = wav_ext[::-1]
    matrix_x = matrix_x[:, ::-1]
    matrix_pp = savgol_filter(
        matrix_x,
        window_length=SAVGOL_WINDOW,
        polyorder=SAVGOL_POLYORDER,
        deriv=SAVGOL_DERIV,
        axis=1,
    )
    return wav_ext, matrix_pp


def run_model(cfg, wav_ext, matrix_pp, df, df_ctr, alpha=0.01):
    wav_cal, xcal, models = load_model_assets(cfg)

    c_idx = np.abs(wav_ext[:, None] - wav_cal).argmin(axis=0)
    matrix_aligned = matrix_pp[:, c_idx]

    chart = control_chart(xcal, matrix_aligned, alpha=alpha)
    idx_val = chart["T2_exceed_ext"]
    idx_val2 = chart["Q_exceed_ext"]
    idx_valm = np.unique(np.concatenate((idx_val, idx_val2)))

    for label, model_obj in models:
        y_pred = model_obj.predict(matrix_aligned)
        if cfg.get("log_transform", False):
            y_pred = np.expm1(y_pred)

        y_pred = np.round(y_pred, 2)
        df[label] = y_pred

        y_ctr = y_pred.astype(object)
        if idx_valm.size > 0:
            y_ctr[idx_valm] = "Unrepresentative"
        df_ctr[label] = y_ctr

    if cfg.get("closure", False):
        clay = df["Clay %"].to_numpy(dtype=float)
        sand = df["Sand %"].to_numpy(dtype=float)
        silt = df["Silt %"].to_numpy(dtype=float)
        clay, sand, silt = normalize_soil_texture(clay, sand, silt)
        df["Clay %"] = np.round(clay, 2)
        df["Sand %"] = np.round(sand, 2)
        df["Silt %"] = np.round(silt, 2)

        valid_mask = ~df_ctr[["Clay %", "Sand %", "Silt %"]].eq("Unrepresentative").any(axis=1)
        if valid_mask.any():
            clay_ctr = df.loc[valid_mask, "Clay %"].to_numpy()
            sand_ctr = df.loc[valid_mask, "Sand %"].to_numpy()
            silt_ctr = df.loc[valid_mask, "Silt %"].to_numpy()
            clay_ctr, sand_ctr, silt_ctr = normalize_soil_texture(clay_ctr, sand_ctr, silt_ctr)
            df_ctr.loc[valid_mask, "Clay %"] = np.round(clay_ctr, 2)
            df_ctr.loc[valid_mask, "Sand %"] = np.round(sand_ctr, 2)
            df_ctr.loc[valid_mask, "Silt %"] = np.round(silt_ctr, 2)

    return df, df_ctr, idx_valm, wav_cal, xcal, matrix_aligned


def _read_uploaded_opus_file(uploaded_file):
    suffix = Path(uploaded_file.name).suffix or ".0"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name

    try:
        opus_file = read_opus(temp_path)
        ty = np.asarray(opus_file.a.y, dtype=float)
        wav = np.asarray(opus_file.a.x, dtype=float)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    if len(ty) == 4478:
        ty = ty[1:]
        wav = wav[1:]
    elif len(ty) != 4477:
        raise ValueError(f"{uploaded_file.name} has {len(ty)} points, expected 4477 or 4478.")

    return uploaded_file.name, wav, ty


def load_uploaded_spectra(uploaded_files):
    ids = []
    spectra = []
    wav_axis = None
    bad_files = []

    for uploaded_file in uploaded_files:
        try:
            file_id, wav, ty = _read_uploaded_opus_file(uploaded_file)
            ids.append(file_id)
            spectra.append(ty)
            wav_axis = wav
        except Exception as exc:
            bad_files.append((uploaded_file.name, str(exc)))

    if not spectra:
        raise ValueError("No valid Bruker OPUS files were uploaded.")

    matrix_raw = np.vstack(spectra)
    ids = np.asarray(ids)

    low_idx = np.where(matrix_raw[:, OUTLIER_INDEX] < LOW_SIGNAL_THRESHOLD)[0]
    matrix_after_low = np.delete(matrix_raw, low_idx, axis=0)
    ids_after_low = np.delete(ids, low_idx, axis=0)

    high_idx = np.where(matrix_after_low[:, OUTLIER_INDEX] > HIGH_SIGNAL_THRESHOLD)[0]
    strange_low_ids = ids[low_idx]
    strange_low_matrix = matrix_raw[low_idx] if low_idx.size > 0 else np.empty((0, matrix_raw.shape[1]))
    strange_high_ids = ids_after_low[high_idx]
    strange_high_matrix = matrix_after_low[high_idx] if high_idx.size > 0 else np.empty((0, matrix_after_low.shape[1]))

    valid_ids = np.delete(ids_after_low, high_idx, axis=0)
    valid_matrix = np.delete(matrix_after_low, high_idx, axis=0)

    if valid_matrix.shape[0] == 0:
        raise ValueError("All uploaded spectra were excluded as abnormal. No valid spectra remain to process.")

    strange_ids_parts = [arr for arr in [strange_low_ids, strange_high_ids] if arr.size > 0]
    strange_matrix_parts = [arr for arr in [strange_low_matrix, strange_high_matrix] if arr.size > 0]

    strange_ids = np.concatenate(strange_ids_parts, axis=0) if strange_ids_parts else np.array([])
    strange_matrix = np.vstack(strange_matrix_parts) if strange_matrix_parts else np.empty((0, valid_matrix.shape[1]))

    wav_pp, matrix_pp = preprocess_bruker_mir(wav_axis, valid_matrix)

    return {
        "ids": valid_ids,
        "wav": np.asarray(wav_axis, dtype=float),
        "matrix_raw": valid_matrix,
        "wav_pp": wav_pp,
        "matrix_pp": matrix_pp,
        "strange_ids": strange_ids,
        "strange_matrix": strange_matrix,
        "bad_files": bad_files,
    }


def run_all_models_for_dataset(dataset):
    df = pd.DataFrame({"IDs": dataset["ids"]})
    df_ctr = df.copy()

    for cfg in MODEL_CONFIG.values():
        df, df_ctr, _, _, _, _ = run_model(
            cfg=cfg,
            wav_ext=dataset["wav_pp"],
            matrix_pp=dataset["matrix_pp"],
            df=df,
            df_ctr=df_ctr,
        )

    return df, df_ctr


def build_results_workbook(df, df_ctr):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results_without_control_chart", index=False)
        df_ctr.to_excel(writer, sheet_name="Results_using_control_chart", index=False)
    output.seek(0)
    return output.getvalue()


def build_strange_spectra_workbook(dataset):
    if dataset["strange_matrix"].size == 0:
        return None

    output = io.BytesIO()
    df_strange = pd.DataFrame(dataset["strange_matrix"], columns=dataset["wav"])
    df_strange.insert(0, "Sample", dataset["strange_ids"])
    df_strange.to_excel(output, index=False, engine="openpyxl")
    output.seek(0)
    return output.getvalue()
