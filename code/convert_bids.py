"""Convert the OSF jaq8e release (SEEG speech-envelope tracking, preprocessed per-subject signals, CC-BY-4.0)
to a BIDS iEEG tree.

Usage: python convert_bids.py <osf_jaq8e_dir> <out_tree>
  <osf_jaq8e_dir>: downloaded OSF project folder containing PreprocessedSEEG/
                   (TMP-sub<i>_pre.mat, TMP-sub<i>_pre_cut.mat, ENV_*.mat, H-ec_brain-new.mat)
  <out_tree>:      output BIDS directory (created if missing)
Writes sub-*/ieeg, sourcedata/osf-jaq8e/, participants.*, and a copy of the code in <out_tree>/code/.
README, CHANGES, LICENSE and dataset_description.json are curated by hand and are not written by this script.
Prints CONVERT_DONE when every run reads back exactly.
"""
import glob, hashlib, json, os, re, shutil, sys, zipfile

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bids_io_helpers import wjson, wtsv, write_vhdr, scrub_mat_header, add_electrodes_na, sha256_file  # noqa: E402
import mne  # noqa: E402

mne.set_log_level("ERROR")
SRC, OUT = sys.argv[1], sys.argv[2]
QD = []

COLS = ["name", "type", "units", "low_cutoff", "high_cutoff", "sampling_frequency", "reference", "group", "status", "status_description", "description"]
QD = []


def copy_scrubbed_mat(src, dst):
    b = open(src, "rb").read()
    nb, _ = scrub_mat_header(b)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(nb)
    return len(nb) == len(b) and nb[116:] == b[116:]


def write_run(D, stem, X, fs, names, comment, units=None):
    """X: samples x channels. int16 -> INT_16 (exact); float -> IEEE_FLOAT_32. Returns (roundtrip_exact, n_not_exact, mne_ok)."""
    if X.dtype == np.int16:
        Xw, fmt = np.ascontiguousarray(X.astype("<i2")), "INT_16"
        n_inexact = 0
    else:
        X = X.astype(np.float64)
        Xw, fmt = np.ascontiguousarray(X.astype("<f4")), "IEEE_FLOAT_32"
        n_inexact = int(np.sum(Xw.astype(np.float64) != X)) - int(np.sum(np.isnan(X)))
    Xw.tofile(os.path.join(D, stem + ".eeg"))
    write_vhdr(os.path.join(D, stem), X.shape[1], fs, names, units or ["n/a"] * X.shape[1], fmt=fmt, comment=comment)
    back = np.fromfile(os.path.join(D, stem + ".eeg"), dtype=Xw.dtype).reshape(X.shape)
    rt = bool(np.array_equal(back, Xw, equal_nan=True)) and (fmt == "IEEE_FLOAT_32" or bool(np.array_equal(back, X)))
    raw = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=True)
    g = raw.get_data().T
    ref = Xw.astype(np.float64)
    mne_ok = raw.n_times == X.shape[0] and len(raw.ch_names) == X.shape[1] and any(
        np.allclose(g, ref * k, rtol=1e-6, atol=0, equal_nan=True) for k in (1.0, 1e-6))
    if fmt == "IEEE_FLOAT_32":
        fin = np.isfinite(X)
        QD.append(dict(stem=stem, max_rel_err_f32=float(np.max(np.abs(ref[fin] - X[fin]) / np.maximum(np.abs(X[fin]), 1e-300))) if fin.any() else 0.0))
    else:
        QD.append(dict(stem=stem, max_rel_err_f32=0.0, int16_exact=True))
    return rt, n_inexact, bool(mne_ok)


def s_(x):
    """MATLAB cell/char -> python str."""
    while isinstance(x, np.ndarray) and x.dtype == object and x.size == 1:
        x = x.flat[0]
    if isinstance(x, np.ndarray):
        if x.dtype.kind in "US":
            return "".join(x.ravel().tolist()) if x.size else ""
        if x.size == 1:
            v = x.flat[0]
            return str(int(v)) if float(v).is_integer() else repr(float(v))
        if x.size == 0:
            return "n/a"
        return " ".join(str(v) for v in x.ravel().tolist())
    return str(x)




# ================================================================================================ jaq
def jaq():
    """OSF jaq8e (SEEG_linear_phase_property; Cortex 2025 'Linear phase property of speech envelope tracking response in Heschl's
    gyrus and superior temporal gyrus'; OSF licence CC-By Attribution 4.0 International): PreprocessedSEEG/TMP-sub<i>_pre.mat
    (`data_pre`, contacts x samples, float64; contacts without epileptic spikes) and TMP-sub<i>_pre_cut.mat (contacts with spikes),
    8 speech trials concatenated (ENV_duration.mat `e_dura` per trial, s), same length as the 128 Hz speech envelope
    (ENV_low-fullwave.mat `ENV`, fs 128) -> 128 Hz. One run per subject: _pre contacts (good) + _pre_cut contacts (status bad,
    'epileptic spikes') + the speech envelope as MISC channel; events = the 8 trials. Contact table H-ec_brain-new.mat (subject,
    electrode, hemisphere, region, sub-region, X, Y, Z, CUT flag) gives names/coordinates when its row counts match the data."""
    import h5py
    import scipy.io as sio
    P = f"{SRC}/PreprocessedSEEG"
    env = sio.loadmat(f"{P}/ENV_low-fullwave.mat"); ENV = env["ENV"].ravel().astype(np.float64); fs_env = float(np.asarray(env["fs"]).ravel()[0])
    dura = sio.loadmat(f"{P}/ENV_duration.mat")["e_dura"].ravel().astype(float)
    assert abs(dura.sum() * fs_env - ENV.size) < 1, (dura.sum(), fs_env, ENV.size)
    fs = fs_env
    he = sio.loadmat(f"{P}/H-ec_brain-new.mat")["head_ec"]
    tab = [[s_(he[i, j]) for j in range(he.shape[1])] for i in range(he.shape[0])]
    bd = sio.loadmat(f"{P}/bad-contacts.mat")["bd_set"]
    bad_shafts = [[s_(x) for x in np.asarray(bd[0, i]).ravel()] if np.asarray(bd[0, i]).dtype == object else [] for i in range(bd.shape[1])]
    SD = os.path.join(OUT, "sourcedata", "osf-jaq8e"); os.makedirs(SD, exist_ok=True)
    wtsv(os.path.join(SD, "H-ec_brain-new_contacts.tsv"), ["subject", "electrode", "hemisphere", "region", "subregion", "x", "y", "z", "spike_flag"], tab)
    wjson(os.path.join(SD, "bad-contacts_bd_set.json"), {"description": "bad-contacts.mat bd_set: per release subject index (1-based) the electrode shafts with epileptic spikes", "bd_set": {str(i + 1): v for i, v in enumerate(bad_shafts)}})
    wjson(os.path.join(SD, "ENV_duration.json"), {"e_dura_s": dura.tolist(), "description": "ENV_duration.mat: duration of each of the 8 speech trials (s); sum x 128 Hz = samples of the concatenated data"})
    recs, subs = [], []; QC = {}
    files = sorted(glob.glob(f"{P}/TMP-sub*_pre.mat"), key=lambda p_: int(re.search(r"sub(\d+)_pre", p_).group(1)))
    for fp in files:
        i = int(re.search(r"sub(\d+)_pre", fp).group(1))
        fc = fp.replace("_pre.mat", "_pre_cut.mat")
        with h5py.File(fp, "r") as f:
            A = np.asarray(f["data_pre"])  # h5py: (samples, contacts) for a MATLAB (contacts x samples) array
        A = A if A.shape[0] == ENV.size else A.T
        assert A.shape[0] == ENV.size, (fp, A.shape)
        C = None
        if os.path.exists(fc):
            with h5py.File(fc, "r") as f:
                C = np.asarray(f["data_pre"])
            C = C if C.shape[0] == ENV.size else C.T
            assert C.shape[0] == ENV.size, (fc, C.shape)
        rows = [r for r in tab if r[0] == f"s{i}"]
        good = [r for r in rows if r[8].upper() != "CUT"]; cut = [r for r in rows if r[8].upper() == "CUT"]
        nC = 0 if C is None else C.shape[1]
        match = len(good) == A.shape[1] and len(cut) == nC
        QC[i] = dict(n_pre=A.shape[1], n_cut=nC, table_good=len(good), table_cut=len(cut), names_from_table=match)
        if match:
            names = [r[1] for r in good] + [r[1] for r in cut]
            if len(set(names)) != len(names):
                names = [f"{n}_{k + 1}" for k, n in enumerate(names)]
        else:
            names = [f"pre{k + 1:03d}" for k in range(A.shape[1])] + [f"cut{k + 1:03d}" for k in range(nC)]
        X = A if C is None else np.concatenate([A, C], axis=1)
        X = np.concatenate([X, ENV[:, None]], axis=1)
        names = names + ["ENV"]
        sub = f"sub-{i:02d}"
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        stem = f"{sub}_task-speech_ieeg"
        rt, ninex, mok = write_run(D, stem, X, fs, names, comment=f"convert_bids.py: OSF jaq8e TMP-sub{i}_pre(+_cut).mat data_pre + ENV_low-fullwave ENV, float32")
        crow = []
        for k, n in enumerate(names):
            if n == "ENV":
                crow.append([n, "MISC", "n/a", "n/a", "n/a", fs, "n/a", "n/a", "good", "n/a", "speech envelope of the 8 concatenated trials (release ENV_low-fullwave.mat, log scale), same for every subject"])
            elif k < A.shape[1]:
                r = good[k] if match else None
                crow.append([n, "SEEG", "n/a", "n/a", "n/a", fs, "n/a", re.match(r"^([A-Za-z]+'?)", n).group(1) if match and re.match(r"^[A-Za-z]", n) else "n/a", "good", "n/a",
                             f"release TMP-sub{i}_pre row {k + 1}" + (f"; {r[2]} {r[3]} / {r[4]}" if r else "")])
            else:
                r = cut[k - A.shape[1]] if match else None
                crow.append([n, "SEEG", "n/a", "n/a", "n/a", fs, "n/a", re.match(r"^([A-Za-z]+'?)", n).group(1) if match and re.match(r"^[A-Za-z]", n) else "n/a", "bad", "epileptic spikes (release _pre_cut file)",
                             f"release TMP-sub{i}_pre_cut row {k - A.shape[1] + 1}" + (f"; {r[2]} {r[3]} / {r[4]}" if r else "")])
        wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS, crow)
        on = np.concatenate([[0.0], np.cumsum(dura)[:-1]])
        wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"), ["onset", "duration", "trial_type", "trial"],
             [[round(float(o), 6), round(float(d_), 6), "speech_trial", k + 1] for k, (o, d_) in enumerate(zip(on, dura))])
        dur = X.shape[0] / fs
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": "speech", "TaskDescription": "Passive listening to natural speech (8 trials, concatenated); speech-envelope tracking study (OSF jaq8e; Cortex 2025, doi:10.1016/j.cortex.2025.02.015).",
            "SamplingFrequency": fs, "PowerLineFrequency": 50,
            "SoftwareFilters": {"AuthorsPreprocessing": {"Description": "preprocessed by the authors (release folder 'PreprocessedSEEG'; resampled to 128 Hz, the rate of the released speech envelope with the same number of samples)"}},
            "iEEGReference": "n/a (not stated in the release files)", "iEEGGround": "n/a", "iEEGPlacementScheme": "stereotactic depth electrodes",
            "SEEGChannelCount": len(names) - 1, "ECOGChannelCount": 0, "MiscChannelCount": 1, "RecordingType": "discontinuous", "RecordingDuration": round(dur, 6)})
        if match:
            el = [[r[1] if len(set(names)) == len(names) else names[k], r[5], r[6], r[7], "n/a", re.match(r"^([A-Za-z]+'?)", r[1]).group(1) if re.match(r"^[A-Za-z]", r[1]) else "n/a", r[2], r[3], r[4]]
                  for k, r in enumerate(good + cut)]
            el = [[e[0]] + [("n/a" if x in ("", "nan", "NaN") else x) for x in e[1:]] for e in el]
            wtsv(os.path.join(D, f"{sub}_space-Other_electrodes.tsv"), ["name", "x", "y", "z", "size", "group", "hemisphere", "region", "subregion"], el)
            wjson(os.path.join(D, f"{sub}_space-Other_electrodes.json"), {"SpatialReference": "n/a (coordinate space not stated in the release)",
                  "hemisphere": {"Description": "hemisphere (H-ec_brain-new.mat column 3)"}, "region": {"Description": "cortex region (column 4)"},
                  "subregion": {"Description": "sub-region (column 5)"}})
            wjson(os.path.join(D, f"{sub}_space-Other_coordsystem.json"), {"iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "mm",
                  "iEEGCoordinateSystemDescription": "Coordinates as released in H-ec_brain-new.mat columns 6-8 (X, Y, Z); the coordinate space is not stated in the release (likely a standard template space)."})
        for src_ in [fp] + ([fc] if os.path.exists(fc) else []):
            ok = copy_scrubbed_mat(src_, os.path.join(SD, os.path.basename(src_)))
            QC[i]["mat_identical_after_header_" + os.path.basename(src_)] = ok
        recs.append(dict(file=os.path.basename(fp), cut_file=os.path.basename(fc) if os.path.exists(fc) else None, subject=i, stem=stem, n_samples=X.shape[0],
                         n_channels=X.shape[1], sfreq=fs, dur_s=dur, roundtrip=bool(rt), mne_ok=bool(mok), n_values_not_float32_exact=int(ninex), **QC[i]))
        subs.append(sub)
        print(stem, X.shape, "match", match, "rt", rt, "mne", mok, flush=True)
        del A, C, X
    if not all(QC[k]["names_from_table"] for k in QC):
        add_electrodes_na(OUT, "Contact table rows did not match the data rows for this subject; no coordinates written (release table in sourcedata/osf-jaq8e/).", types=("SEEG",))
    for f in ("ENV_low-fullwave.mat", "ENV_low-fullwave-trials.mat", "ENV_duration.mat", "bad-contacts.mat", "H-ec_brain-new.mat"):
        copy_scrubbed_mat(f"{P}/{f}", os.path.join(SD, f))
    # H-ec_brain-all.mat as TSV per release subject (its cells hold 'N/A' and 'L/R' strings that the MAT path/date scanner flags)
    ha = sio.loadmat(f"{P}/H-ec_brain-all.mat")
    cols = [s_(x) for x in np.asarray(ha["col_name"]).ravel()]
    for k_, cell in enumerate(np.asarray(ha["H_ec"]).ravel()):
        cell = np.asarray(cell)
        if cell.size == 0 or cell.ndim != 2:
            continue
        wtsv(os.path.join(SD, "H-ec_brain-all", f"subject{k_ + 1:02d}_contacts.tsv"), cols if len(cols) == cell.shape[1] else [f"col{j + 1}" for j in range(cell.shape[1])],
             [[s_(cell[r_, c_]) for c_ in range(cell.shape[1])] for r_ in range(cell.shape[0])])
    for f in ("README_for_PreprocessedSEEG.txt", "README_for_Analysis.txt"):
        shutil.copyfile(f"{SRC}/{f}", os.path.join(SD, f))
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_id"], [[s, f"sub{int(s[4:])}"] for s in subs])
    wjson(os.path.join(OUT, "participants.json"), {"release_id": {"Description": "subject number in the release file names (TMP-sub<i>_pre.mat); H-ec table subject 's<i>'"}})
    hrs = sum(r["dur_s"] for r in recs) / 3600
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, subs, hrs, all(all(v for k_, v in q.items() if k_.startswith("mat_identical")) for q in QC.values()), dict(qc=QC)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    recs, subs, hrs, src_ok, extra = jaq()
    os.makedirs(os.path.join(OUT, "code"), exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for f in (os.path.abspath(__file__), os.path.join(here, "bids_io_helpers.py")):
        shutil.copy(f, os.path.join(OUT, "code", os.path.basename(f)))
    json.dump(recs, open(os.path.join(OUT, "code", "conversion_report.json"), "w"), indent=0, default=str)
    json.dump(QD, open(os.path.join(OUT, "code", "precision_report.json"), "w"), indent=0, default=str)
    ok = all(r["roundtrip"] and r["mne_ok"] for r in recs) and src_ok
    summ = dict(runs=len(recs), subjects=subs, n_subjects=len(subs), hours=hrs, rt_all=ok, sourcedata_identical_after_header=src_ok,
                max_rel_err_f32=max((q["max_rel_err_f32"] or 0.0 for q in QD), default=0.0), **extra)
    json.dump(summ, open(os.path.join(OUT, "code", "summary.json"), "w"), indent=1)
    print(json.dumps(summ))
    print("CONVERT_DONE" if ok else "CONVERT_RT_FAIL")
