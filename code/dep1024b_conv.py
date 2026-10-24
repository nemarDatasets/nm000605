"""dep1024b (REVIEW-114 tier 1 wave, subagent 9c9d86d8; Bruno 22 Oct 13:36 CEST "push everything to nemar private ASAP",
23 Oct 18:23 CEST "private, and yes preprocessed... if we have raw", 18:42 "epoch data can count! if there is timeseries, count!!!"):
human iEEG time-series releases -> PRIVATE, never-published BIDS-iEEG trees. Helpers copied from dep1023e_conv.py.

Modes (one per release; see each function's docstring):
  bnd : figshare 4766608 (Bandt et al. 2017 PLoS One, intraoperative ECoG in high-grade glioma; BCI2000 exports, 6 patients)
  mls : Zenodo 14894225 -> v2 23259894 (ML-STIM, STN microelectrode recordings, NeuroSet + AlphaMap cohorts)
  jaq : OSF jaq8e (SEEG speech-envelope tracking, preprocessed per-subject signals; CC-BY-4.0 per OSF licence)
Every run is read back (raw bytes and MNE) and compared with the release values.
Usage: python dep1024b_conv.py <mode> <out_tree>     Prints CONVERT_DONE when every run reads back exactly.
"""
import glob, hashlib, json, os, re, shutil, sys, zipfile

import numpy as np
import scipy.io as sio

R = "/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261005"
W = f"{R}/work/dep1024b"
sys.path.insert(0, f"{R}/harness")
from b3w3_common import wjson, wtsv, write_vhdr, scrub_mat_header, add_electrodes_na, sha256_file  # noqa: E402
import mne  # noqa: E402

mne.set_log_level("ERROR")
MODE, OUT = sys.argv[1], sys.argv[2]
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


def write_run_lean(D, stem, ds, fs, names, comment, chunk=500000):
    """Big (samples x channels) array-like (h5py dataset): stream to float32 BrainVision in sample chunks; read back every chunk
    (raw bytes vs float32 cast) and check MNE on the first, a middle and the last chunk. Returns (rt, n_not_f32_exact, mne_ok, absmax, std)."""
    ns, nch = ds.shape
    path = os.path.join(D, stem + ".eeg")
    n_inexact = 0; mre = 0.0; amax = 0.0; s1 = 0.0; s2 = 0.0; cnt = 0
    with open(path, "wb") as fo:
        for a in range(0, ns, chunk):
            x = np.asarray(ds[a:a + chunk], dtype=np.float64)
            x32 = x.astype("<f4")
            fo.write(np.ascontiguousarray(x32).tobytes())
            fin = np.isfinite(x)
            n_inexact += int(np.sum(x32.astype(np.float64)[fin] != x[fin]))
            if fin.any():
                mre = max(mre, float(np.max(np.abs(x32.astype(np.float64)[fin] - x[fin]) / np.maximum(np.abs(x[fin]), 1e-300))))
                amax = max(amax, float(np.max(np.abs(x[fin])))); s1 += float(x[fin].sum()); s2 += float((x[fin] ** 2).sum()); cnt += int(fin.sum())
    write_vhdr(os.path.join(D, stem), nch, fs, names, ["n/a"] * nch, comment=comment)
    rt = os.path.getsize(path) == ns * nch * 4
    mm = np.memmap(path, dtype="<f4", mode="r", shape=(ns, nch))
    for a in range(0, ns, chunk):
        if not np.array_equal(np.asarray(mm[a:a + chunk]), np.asarray(ds[a:a + chunk], dtype=np.float64).astype("<f4"), equal_nan=True):
            rt = False; break
    raw = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=False)
    mok = raw.n_times == ns and len(raw.ch_names) == nch
    for a in sorted({0, max(0, ns // 2 - chunk // 2), max(0, ns - chunk)}):
        b = min(ns, a + chunk)
        g = raw.get_data(start=a, stop=b).T
        ref = np.asarray(mm[a:b], dtype=np.float64)
        mok = mok and any(np.allclose(g, ref * k, rtol=1e-6, atol=0, equal_nan=True) for k in (1.0, 1e-6))
    del mm
    QD.append(dict(stem=stem, max_rel_err_f32=mre))
    std = (s2 / cnt - (s1 / cnt) ** 2) ** 0.5 if cnt else 0.0
    return bool(rt), n_inexact, bool(mok), amax, std


def priv_text(rec, lic_sentence):
    return (f"Private NEMAR copy of {rec}; do not publish. {lic_sentence} This copy was deposited as a PRIVATE, never-published "
            "NEMAR dataset by decision of Bruno Aristimunha (October 2026: \"push everything to nemar private\"; then: preprocessed "
            "and epoched time series count). Publication, release or any change of visibility is not authorised for this copy.")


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




def topy(x):
    """MATLAB (squeeze_me) value -> JSON-able python."""
    if hasattr(x, "_fieldnames"):
        return {f: topy(getattr(x, f)) for f in x._fieldnames}
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return [topy(v) for v in x.ravel()]
        if x.dtype.kind in "US":
            return [str(v) for v in x.ravel()] if x.ndim else str(x)
        return x.ravel().tolist() if x.size != 1 else x.ravel()[0].item()
    if isinstance(x, (np.generic,)):
        return x.item()
    return x


# BCI2000 parameters that can identify a person, a place or a date: never copied (only "present, withheld" is recorded)
BND_WITHHELD = {"SubjectName", "DataDirectory", "StorageTime", "UserComment", "SignalSourceIP", "ApplicationIP", "SignalProcessingIP",
                "ConnectorInputAddress", "ConnectorOutputAddress", "SignalSourcePort", "ApplicationPort", "SignalProcessingPort",
                "ID_System", "ID_Amp", "ID_Montage", "DeviceIDMaster", "DeviceIDs", "SubjectSession", "SubjectRun"}


DATE_RX = [re.compile(r"\b\d{1,2}:\d{2}:\d{2} [A-Z][a-z]{2} +\d{1,2} \d{4}\b"), re.compile(r"\b[A-Z][a-z]{2} +\d{1,2},? \d{4}\b"),
           re.compile(r"\b\d{1,2} [A-Z][a-z]{2,8} \d{4}\b"), re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), re.compile(r"\b\d{1,2}[/.]\d{1,2}[/.]\d{2,4}\b")]
UNDATED = [0]


def undate(v):
    """Replace date strings inside release metadata (e.g. BCI2000 software build stamps) by '[date omitted]'."""
    if isinstance(v, dict):
        return {k: undate(x) for k, x in v.items()}
    if isinstance(v, list):
        return [undate(x) for x in v]
    if isinstance(v, str):
        for rx in DATE_RX:
            v, n = rx.subn("[date omitted]", v); UNDATED[0] += n
    return v


# ================================================================================================ bnd
def bnd():
    """figshare 4766608 (Bandt, Roland, ... Leuthardt 2017, PLoS One 12(3):e0173448, 'The impact of high grade glial neoplasms on
    human cortical electrophysiology'): S1/S3/.../S11 File.mat = 'Patient<A-F>data' (variable `signals`, samples x channels,
    float32, BCI2000 export), S2/.../S12 = 'Patient<A-F>params' (BCI2000 parameter struct). One continuous baseline ECoG run per
    patient. BrainVision float32 = the stored float32 values (exact). The params MATs are NOT copied (SubjectName, DataDirectory,
    StorageTime, network addresses); the non-identifying parameters are written as JSON in sourcedata/."""
    import scipy.io as sio
    S = f"{W}/fig-4766608/src"
    recs, subs = [], []
    SD = os.path.join(OUT, "sourcedata", "figshare-4766608"); os.makedirs(SD, exist_ok=True)
    withheld_seen = {}
    for k, pt in enumerate("ABCDEF"):
        fd, fp = f"{S}/S{2 * k + 1}_File.mat", f"{S}/S{2 * k + 2}_File.mat"
        d = sio.loadmat(fd)
        keys = [x for x in d if not x.startswith("__")]
        assert "signals" in keys and set(keys) <= {"signals", "states", "params"}, (fd, keys)
        X = d["signals"]
        if "states" in keys:  # BCI2000 state vector (numeric per-sample states); embedded `params` are never copied
            st = d["states"]; st = st.flat[0] if st.dtype == object or st.dtype.names else st
            sv = {f: np.asarray(st[f]).squeeze() for f in (st.dtype.names or [])}
            np.savez_compressed(os.path.join(SD, f"Patient{pt}_states.npz"), **sv)
            withheld_seen.setdefault("states_written", []).append(True)
        assert X.dtype == np.float32 and X.ndim == 2 and X.shape[0] > X.shape[1], (X.dtype, X.shape)
        P = sio.loadmat(fp, squeeze_me=True, struct_as_record=False)["params"]
        P = P.flat[0] if isinstance(P, np.ndarray) else P
        par = {}
        for f in P._fieldnames:
            e = getattr(P, f)
            e = e.flat[0] if isinstance(e, np.ndarray) and e.dtype == object and e.size == 1 else e
            v = topy(e)
            if f in BND_WITHHELD:
                val = v.get("Value") if isinstance(v, dict) else v
                nonempty = bool(val) and val not in ("", [""], [], 0)
                withheld_seen.setdefault(f, []).append(bool(nonempty))
                par[f] = {"Comment": v.get("Comment") if isinstance(v, dict) else None, "Value": "[withheld: may identify a person, place or date]" if nonempty else "(empty in release)"}
            else:
                par[f] = undate(v)
        num = lambda f: par[f]["NumericValue"] if isinstance(par.get(f), dict) else None
        fs = float(num("SamplingRate")); nch_p = int(num("SourceCh"))
        assert nch_p == X.shape[1], (nch_p, X.shape)
        gains = num("SourceChGain"); offs = num("SourceChOffset")
        gains = gains if isinstance(gains, list) else [gains]; offs = offs if isinstance(offs, list) else [offs]
        cn = par["ChannelNames"]["Value"] if isinstance(par.get("ChannelNames"), dict) else []
        cn = [c for c in (cn if isinstance(cn, list) else [cn]) if c]
        names = cn if len(cn) == X.shape[1] else [f"E{i + 1:02d}" for i in range(X.shape[1])]
        sub = f"sub-{pt}"
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        stem = f"{sub}_task-rest_ieeg"
        rt, ninex, mok = write_run(D, stem, X, fs, names, comment=f"dep1024b_conv.py: figshare 4766608 S{2 * k + 1} File.mat (Patient{pt}data) signals, float32 exact")
        flt = {f: (par[f]["Value"] if isinstance(par.get(f), dict) else None) for f in ("FilterEnabled", "FilterHighPass", "FilterLowPass", "FilterModelOrder", "FilterType", "NotchEnabled", "NotchHighPass", "NotchLowPass", "CommonReference", "CommonGround", "SignalType", "AcquisitionMode")}
        wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS,
             [[n, "ECOG", "n/a", "n/a", "n/a", fs, "n/a", "grid", "good", "n/a", f"release column {i + 1} of `signals` (BCI2000 gain {gains[i] if i < len(gains) else gains[0]}, offset {offs[i] if i < len(offs) else offs[0]})"] for i, n in enumerate(names)])
        dur = X.shape[0] / fs
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": "rest", "TaskDescription": "Baseline intraoperative electrocorticography acquired before tumour resection during an awake craniotomy (Bandt et al. 2017, Methods: 'Following acquisition of a baseline ECoG signal, surgical resection ...'); release file 'Patient" + pt + "data'.",
            "SamplingFrequency": fs, "PowerLineFrequency": 60, "SoftwareFilters": "n/a",
            "HardwareFilters": {"BCI2000 parameters (release params file)": {k_: v_ for k_, v_ in flt.items() if v_ is not None}},
            "iEEGReference": "n/a (not stated in the release; BCI2000 CommonReference parameter in sourcedata JSON)", "iEEGGround": "n/a",
            "iEEGPlacementScheme": "intraoperative subdural grid over the tumour and surrounding cortex (Bandt et al. 2017)",
            "ECOGChannelCount": X.shape[1], "SEEGChannelCount": 0, "RecordingType": "continuous", "RecordingDuration": round(dur, 6),
            "InstitutionName": "Washington University School of Medicine, St. Louis", "SoftwareVersions": "BCI2000 (release parameter file)"})
        wjson(os.path.join(SD, f"Patient{pt}_params_nonidentifying.json"), par)
        recs.append(dict(file=os.path.basename(fd), params=os.path.basename(fp), subject=pt, stem=stem, n_samples=X.shape[0], n_channels=X.shape[1],
                         sfreq=fs, dur_s=dur, sha256_signals_mat=sha256_file(fd), roundtrip=bool(rt), mne_ok=bool(mok), n_values_not_float32_exact=ninex,
                         gains=sorted(set(map(float, gains))), offsets=sorted(set(map(float, offs))), channel_names_in_release=len(cn)))
        subs.append(sub)
        print(stem, X.shape, fs, "rt", rt, "mne", mok, flush=True)
    add_electrodes_na(OUT, "No electrode coordinates are released (figshare 4766608); intraoperative grid over the tumour and surrounding cortex.", types=("ECOG",))
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_label", "group"], [[f"sub-{p}", f"Patient{p}", "high-grade glioma (glioblastoma), awake craniotomy"] for p in "ABCDEF"])
    wjson(os.path.join(OUT, "participants.json"), {"release_label": {"Description": "patient label in the release file captions (S<n> File: Patient<X>data / Patient<X>params)"},
                                                  "group": {"Description": "cohort per Bandt et al. 2017 (inclusion required glioblastoma on pathology)"}})
    hrs = sum(r["dur_s"] for r in recs) / 3600
    lic = "The figshare record is openly released under CC BY 4.0."
    priv = priv_text("figshare record 10.6084/m9.figshare.4766608 (PLoS One supporting information)", lic)
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Intraoperative ECoG in high-grade glioma (Bandt et al. 2017; figshare 4766608) - private NEMAR copy",
        "BIDSVersion": "1.10.0", "DatasetType": "raw", "License": "CC-BY-4.0",
        "Authors": ["S. Kathleen Bandt", "Jarod L. Roland", "Mrinal Pahwa", "Carl D. Hacker", "David T. Bundy", "Jonathan D. Breshears", "Mohit Sharma", "Joshua S. Shimony", "Eric C. Leuthardt"],
        "HowToAcknowledge": "Cite Bandt SK, Roland JL, Pahwa M, et al. (2017) The impact of high grade glial neoplasms on human cortical electrophysiology. PLoS ONE 12(3): e0173448, doi:10.1371/journal.pone.0173448, and the figshare record doi:10.6084/m9.figshare.4766608.",
        "ReferencesAndLinks": ["https://doi.org/10.1371/journal.pone.0173448", "https://doi.org/10.6084/m9.figshare.4766608"],
        "EthicsApprovals": ["Human Research and Protection Organization at Washington University School of Medicine (Bandt et al. 2017)"],
        "SourceDatasets": [{"DOI": "doi:10.6084/m9.figshare.4766608", "URL": "https://figshare.com/articles/dataset/4766608"}],
        "GeneratedBy": [{"Name": "dep1024b_conv.py", "Description": "BCI2000 `signals` exports written as BrainVision float32 (stored values exact); non-identifying BCI2000 parameters as JSON in sourcedata/. Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# Intraoperative ECoG in patients with high-grade glioma (Bandt et al. 2017) - PRIVATE NEMAR COPY

{priv}

## Source and licence
- figshare: "The impact of high grade glial neoplasms on human cortical electrophysiology", doi:10.6084/m9.figshare.4766608
  (supporting information of Bandt SK, Roland JL, Pahwa M, Hacker CD, Bundy DT, Breshears JD, Sharma M, Shimony JS,
  Leuthardt EC, PLoS ONE 12(3): e0173448, 2017). Licence stated by the record: CC BY 4.0.
- 12 files: S1/S3/S5/S7/S9/S11 File.mat = "Patient A..F data" (BCI2000 `signals`, samples x channels, float32);
  S2/S4/.../S12 File.mat = "Patient A..F params" (BCI2000 parameter set).

## Contents
- 6 participants (`sub-A` .. `sub-F` = the release's Patient A..F), one continuous run each (`task-rest`: baseline
  intraoperative ECoG before tumour resection during an awake craniotomy), {hrs:.4f} h in total, {recs[0]['sfreq']:g} Hz.
- Values: exactly the stored float32 values of `signals` (byte-for-byte read-back and MNE read-back checked for every run).
  Units are not stated in the release (BCI2000 gain/offset per channel are listed in channels.tsv), so `units` is n/a.
- Channel names are not given in the release (BCI2000 ChannelNames empty): channels are named E01..E64 in release column order.
  No electrode coordinates are released (electrodes.tsv lists names with n/a coordinates).

## Privacy
The BCI2000 parameter MAT files are NOT copied: fields that can identify a person, place or date (SubjectName, DataDirectory,
StorageTime, user comment, network addresses, device ids, session/run numbers) are replaced by "[withheld]" (or "(empty in
release)"), and date strings inside the other parameters (software build stamps) by "[date omitted]"; all other parameters are in `sourcedata/figshare-4766608/Patient<X>_params_nonidentifying.json`. The signal MAT
files are not copied either (their content is the BrainVision data; their SHA-256 is in code/conversion_report.json). Where a
signal file also holds the BCI2000 `states` (per-sample state vector), the states are written to
`sourcedata/figshare-4766608/Patient<X>_states.npz`; parameters embedded in a signal file are not copied.

## Ethics (quoted from the article)
"Study protocol was approved by the Human Research and Protection Organization at Washington University School of Medicine.
Before inclusion, all patients provided written informed consent for study participation." (Bandt et al. 2017, Methods)
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, subs, hrs, True, dict(withheld_fields_nonempty={k_: sum(v_) for k_, v_ in withheld_seen.items()}, date_strings_omitted=UNDATED[0])


# ================================================================================================ mls
MLS_FS = {"NeuroSet": 20000.0, "AlphaMap": 12000.0}
MLS_HP = {"NeuroSet": 200.0, "AlphaMap": 100.0}


def mls():
    """Zenodo 14894225 -> latest version 23259894 (ML-STIM v2.0.0, Sciscenti, Agostini, Rizzi, Lanotte, Ghislieri): intraoperative
    STN microelectrode recordings (MER) of 122 Parkinson's disease patients (Turin): NeuroSet cohort 36 patients (20 kHz, HP 200 Hz),
    AlphaMap cohort 86 patients (12 kHz, HP 100 Hz); per patient and hemisphere one .npz (N recordings x max length, values in uV,
    rows zero-padded to the longest recording) and one .csv (patient, side, electrode, depth um, length samples, class 0/1).
    One run per patient x hemisphere: the N recordings (one per depth) written back to back (row[:length], release order) as a
    discontinuous single-channel run; events.tsv = one row per recording (depth, class, electrode). float32 BrainVision; values
    checked against the release row (NeuroSet float32 exact; AlphaMap float64 -> float32 exactness counted)."""
    import csv as _csv
    X0 = f"{W}/zen-14894225/extracted"
    det = {}
    with open(f"{W}/zen-14894225/src/subject_details_v2.csv", encoding="utf-8-sig") as f:
        for r in _csv.DictReader(f, delimiter=";"):
            det[r["patient"]] = r
    recs, subs = [], []
    nrows_total = 0; pad_nonzero = 0; tot_s = 0.0; zero_rows = []
    for system in ("NeuroSet", "AlphaMap"):
        fs = MLS_FS[system]
        for pd_ in sorted(glob.glob(f"{X0}/{system}/*")):
            pt = os.path.basename(pd_)
            assert re.match(r"^P\d+$", pt), pt
            sub = f"sub-{pt}"
            for npz in sorted(glob.glob(f"{pd_}/{pt}_*.npz")):
                side = re.match(rf"^{pt}_(LEFT|RIGHT)\.npz$", os.path.basename(npz)).group(1)
                cf = npz[:-4] + ".csv"
                sep = ";" if ";" in open(cf, encoding="utf-8-sig").readline() else ","
                rows = list(_csv.DictReader(open(cf, encoding="utf-8-sig"), delimiter=sep))
                z = np.load(npz, allow_pickle=False)
                assert len(z.files) == 1, z.files
                A = z[z.files[0]]
                assert A.ndim == 2 and A.shape[0] == len(rows), (npz, A.shape, len(rows))
                segs = []; keep = []
                for i, r in enumerate(rows):
                    L = int(r["length"]); assert 0 <= L <= A.shape[1], (npz, i, L, A.shape)
                    if L == 0:  # release row with no samples (length 0): nothing to write, listed in the report
                        zero_rows.append(dict(file=f"{system}/{pt}/{os.path.basename(npz)}", release_row=i + 1, all_zero=bool(np.all(A[i] == 0)), depth=r["depth"], cls=r["class"]))
                        continue
                    keep.append(i)
                    tail = A[i, L:]
                    if tail.size and np.any(tail != 0) and not np.all(np.isnan(tail)):
                        pad_nonzero += 1
                    segs.append(A[i, :L])
                X = np.concatenate(segs)[:, None]
                D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
                stem = f"{sub}_task-stnmapping_acq-{side.lower()}_ieeg"
                rt, ninex, mok = write_run(D, stem, X if X.dtype == np.float32 else X.astype(np.float64), fs, ["MER"],
                                           comment=f"dep1024b_conv.py: Zenodo 23259894 {system}/{pt}/{os.path.basename(npz)}: {len(rows)} recordings back to back (row[:length], release order), uV", units=["uV"])
                ev = []; on = 0
                for i, r in enumerate(rows):
                    if i not in keep: continue
                    L = int(r["length"])
                    dep = int(float(r["depth"])) if str(r["depth"]).strip() else "n/a"
                    cl = int(float(r["class"])) if str(r["class"]).strip() else "n/a"
                    ev.append([round(on / fs, 6), round(L / fs, 6), "mer_recording", i + 1, r["electrode"] or "n/a", dep, cl,
                               {1: "inside STN", 0: "outside STN"}.get(cl, "n/a")])
                    on += L
                wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"),
                     ["onset", "duration", "trial_type", "release_row", "electrode", "depth_um", "class", "class_label"], ev)
                wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS,
                     [["MER", "SEEG", "uV", MLS_HP[system], "n/a", fs, "n/a", f"{side.lower()} STN trajectory", "good", "n/a",
                       f"single-microelectrode recording (MER) along the {side.lower()} STN trajectory, {system} system; BIDS has no type for microelectrodes, SEEG is used; the release electrode label of each recording is in events.tsv"]])
                dur = X.shape[0] / fs; tot_s += dur
                wjson(os.path.join(D, stem + ".json"), {
                    "TaskName": "stnmapping", "TaskDescription": "Intraoperative microelectrode recording (MER) for subthalamic nucleus (STN) targeting during DBS surgery in Parkinson's disease; one recording per depth along the trajectory, labelled inside/outside STN by the authors.",
                    "SamplingFrequency": fs, "PowerLineFrequency": 50, "SoftwareFilters": "n/a",
                    "HardwareFilters": {"HighpassFilter": {"CutoffFrequency": MLS_HP[system], "Description": "high-pass during acquisition (release README)"}},
                    "Manufacturer": "NeuroStar (NeuroSet)" if system == "NeuroSet" else "Alpha Omega Engineering (AlphaMap)",
                    "iEEGReference": "n/a", "iEEGGround": "n/a", "iEEGPlacementScheme": "intraoperative microelectrode trajectory to the subthalamic nucleus",
                    "SEEGChannelCount": 1, "ECOGChannelCount": 0, "RecordingType": "discontinuous", "RecordingDuration": round(dur, 6),
                    "InstitutionName": "University of Turin, Stereotactic and Functional Neurosurgery Unit"})
                recs.append(dict(file=f"{system}/{pt}/{os.path.basename(npz)}", system=system, subject=pt, side=side, stem=stem, n_recordings=len(keep), n_release_rows=len(rows), n_samples=int(X.shape[0]),
                                 sfreq=fs, dur_s=dur, dtype=str(A.dtype), n_values_not_float32_exact=int(ninex), roundtrip=bool(rt), mne_ok=bool(mok), sha256_npz=sha256_file(npz)))
                nrows_total += len(keep)
                print(stem, len(rows), X.shape[0], A.dtype, "rt", rt, "mne", mok, "inexact", ninex, flush=True)
            if os.path.isdir(os.path.join(OUT, sub)):
                subs.append(sub)
            SDp = os.path.join(OUT, "sourcedata", "zenodo-23259894", system, pt); os.makedirs(SDp, exist_ok=True)
            for cf in sorted(glob.glob(f"{pd_}/*.csv")):
                shutil.copyfile(cf, os.path.join(SDp, os.path.basename(cf)))
    add_electrodes_na(OUT, "No coordinates are released; one microelectrode per hemisphere trajectory (depth of each recording relative to the estimated target in events.tsv).", types=("SEEG",))
    part = []
    for sub in subs:
        pt = sub[4:]
        d = det.get(pt) or det.get("P" + str(int(pt[1:]))) or {}
        part.append([sub, d.get("acquisition_system", "n/a"), d.get("dataset_version", "n/a"), d.get("gender") or "n/a", d.get("age") or "n/a", d.get("disease_duration") or "n/a"])
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "acquisition_system", "dataset_version", "sex", "age", "disease_duration"], part)
    wjson(os.path.join(OUT, "participants.json"), {"acquisition_system": {"Description": "MER system (release subject_details_v2.csv)"},
        "dataset_version": {"Description": "release version that first contained the patient (1.0.0 or 2.0.0)"},
        "sex": {"Description": "release column 'gender'", "Levels": {"M": "male", "F": "female"}}, "age": {"Description": "age", "Units": "year"},
        "disease_duration": {"Description": "time since Parkinson's disease diagnosis", "Units": "year"}})
    wjson(os.path.join(OUT, "task-stnmapping_events.json"), {"release_row": {"Description": "row of the release .npz/.csv (1-based)"},
        "electrode": {"Description": "release electrode label"}, "depth_um": {"Description": "estimated distance from the surgical target", "Units": "um"},
        "class": {"Description": "authors' label", "Levels": {"0": "outside STN", "1": "inside STN"}}, "class_label": {"Description": "text of class"}})
    SD = os.path.join(OUT, "sourcedata", "zenodo-23259894")
    for f in ("subject_details_v2.csv",):  # README_v2.txt / CHANGELOG.md not copied (author e-mail addresses, release dates); summarised in README
        shutil.copyfile(f"{W}/zen-14894225/src/{f}", os.path.join(SD, f))
    hrs = tot_s / 3600
    lic = "The record is openly released under CC-BY-4.0 (\"Creative Commons Attribution 4.0 International\")."
    priv = priv_text("Zenodo record 10.5281/zenodo.23259894 (ML-STIM v2.0.0; concept 10.5281/zenodo.14894225)", lic)
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "ML-STIM: intraoperative STN microelectrode recordings in Parkinson's disease (Sciscenti et al.; Zenodo 14894225 v2.0.0) - private NEMAR copy",
        "BIDSVersion": "1.10.0", "DatasetType": "raw", "License": "CC-BY-4.0",
        "Authors": ["Fabrizio Sciscenti", "Valentina Agostini", "Laura Rizzi", "Michele Lanotte", "Marco Ghislieri"],
        "HowToAcknowledge": "Cite the Zenodo record doi:10.5281/zenodo.23259894 (ML-STIM v2.0.0) and Sciscenti F, Agostini V, Rizzi L, Lanotte M, Ghislieri M (2025) ML-STIM: Machine Learning for SubThalamic nucleus Intraoperative Mapping. Journal of Neural Engineering, doi:10.1088/1741-2552/adf579.",
        "ReferencesAndLinks": ["https://doi.org/10.5281/zenodo.23259894", "https://doi.org/10.5281/zenodo.14894225", "https://doi.org/10.1088/1741-2552/adf579"],
        "SourceDatasets": [{"DOI": "doi:10.5281/zenodo.23259894", "URL": "https://zenodo.org/records/23259894", "Version": "2.0.0"}],
        "GeneratedBy": [{"Name": "dep1024b_conv.py", "Description": "Per patient x hemisphere, the release MER rows (trimmed to their stated length) written back to back as BrainVision float32 in uV; per-recording depth/class in events.tsv. Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# ML-STIM: intraoperative STN microelectrode recordings (MER) in Parkinson's disease - PRIVATE NEMAR COPY

{priv}

## Source and licence
- Zenodo: Sciscenti F, Agostini V, Rizzi L, Lanotte M, Ghislieri M, "ML-STIM: Machine Learning for SubThalamic nucleus
  Intraoperative Mapping", version 2.0.0, doi:10.5281/zenodo.23259894 (all versions: 10.5281/zenodo.14894225; v1.0.0 =
  10.5281/zenodo.14894226 = the NeuroSet cohort, unchanged in v2). Licence stated by the record: CC-BY-4.0.
- Release README: "intraoperative MicroElectrode Recordings (MERs) and associated de-identified patient/recording metadata for
  SubThalamic Nucleus (STN) mapping in patients with Parkinson's disease undergoing Deep Brain Stimulation (DBS) surgery";
  NeuroSet (NeuroStar) 20 kHz, high-pass 200 Hz, 36 patients; AlphaMap (Alpha Omega) 12 kHz, high-pass 100 Hz, 86 patients;
  "Raw MERs data are already expressed in 'uV'"; Stereotactic and Functional Neurosurgery Unit, University of Turin.

## Contents
- {len(subs)} participants (`sub-P01`..`sub-P36` = NeuroSet, `sub-P001`.. = AlphaMap; release codes), {len(recs)} runs
  (`acq-left` / `acq-right` = hemisphere), {nrows_total} MER recordings, {hrs:.4f} h of signal in total.
- Each run = the release recordings of one hemisphere written back to back in release order, each trimmed to its stated
  `length` (the release pads rows to the longest recording); the run is therefore DISCONTINUOUS at every recording boundary.
  `events.tsv` gives per recording the onset/duration in the run, the release row, electrode label, depth relative to the
  estimated target (um) and the authors' class (1 = inside STN, 0 = outside STN). Release rows whose stated `length` is 0
  (no samples) are not written; they are listed in code/summary.json (`rows_with_zero_length`).
- Values in uV (release README). NeuroSet rows are stored as float32 in the release and written exactly; AlphaMap rows are
  float64 in the release and written as float32 (values not exactly representable: see code/conversion_report.json,
  `n_values_not_float32_exact`; the release .npz SHA-256 are listed there).
- `sourcedata/zenodo-23259894/`: the per-hemisphere metadata CSV files and subject_details_v2.csv as released (the release
  README_v2.txt / CHANGELOG.md are summarised above, not copied: they hold the authors' e-mail addresses). participants.tsv
  repeats sex, age and disease duration from subject_details_v2.csv.
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, subs, hrs, True, dict(n_mer_recordings=nrows_total, rows_with_zero_length=zero_rows, rows_with_nonzero_padding=pad_nonzero,
                                       n_values_not_float32_exact=sum(r["n_values_not_float32_exact"] for r in recs))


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
    P = f"{W}/osf-jaq8e/src/PreprocessedSEEG"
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
        rt, ninex, mok = write_run(D, stem, X, fs, names, comment=f"dep1024b_conv.py: OSF jaq8e TMP-sub{i}_pre(+_cut).mat data_pre + ENV_low-fullwave ENV, float32")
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
        shutil.copyfile(f"{W}/osf-jaq8e/src/{f}", os.path.join(SD, f))
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_id"], [[s, f"sub{int(s[4:])}"] for s in subs])
    wjson(os.path.join(OUT, "participants.json"), {"release_id": {"Description": "subject number in the release file names (TMP-sub<i>_pre.mat); H-ec table subject 's<i>'"}})
    hrs = sum(r["dur_s"] for r in recs) / 3600
    lic = "The OSF project states the licence \"CC-By Attribution 4.0 International\" (CC-BY-4.0)."
    priv = priv_text("OSF project osf.io/jaq8e (SEEG_linear_phase_property)", lic)
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Speech envelope tracking in Heschl's gyrus and STG: preprocessed SEEG (OSF jaq8e) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative", "License": "CC-BY-4.0", "Authors": ["OSF jaq8e contributors (wenyuan)"],
        "HowToAcknowledge": "Cite the OSF project https://osf.io/jaq8e/ and the article 'Linear phase property of speech envelope tracking response in Heschl's gyrus and superior temporal gyrus', Cortex (2025), doi:10.1016/j.cortex.2025.02.015.",
        "ReferencesAndLinks": ["https://osf.io/jaq8e/", "https://doi.org/10.1016/j.cortex.2025.02.015"],
        "SourceDatasets": [{"URL": "https://osf.io/jaq8e/"}],
        "GeneratedBy": [{"Name": "Authors' preprocessing (OSF jaq8e 'PreprocessedSEEG')", "Description": "Preprocessed SEEG at 128 Hz, 8 speech trials concatenated; contacts with/without epileptic spikes in separate files."},
                        {"Name": "dep1024b_conv.py", "Description": "Per subject one BrainVision float32 run (pre + pre_cut contacts + speech envelope); release MATs in sourcedata (header day 01). Code in code/."}]})
    nmatch = sum(1 for k in QC if QC[k]["names_from_table"])
    open(os.path.join(OUT, "README"), "w").write(f"""# Speech-envelope tracking SEEG, preprocessed (OSF jaq8e) - PRIVATE NEMAR COPY, DERIVATIVE

{priv}

## Source and licence
- OSF project "SEEG_linear_phase_property" (https://osf.io/jaq8e/): "data and code associated with the paper titled 'Linear
  phase property of speech envelope tracking response in Heschl's gyrus and superior temporal gyrus' (accepted in Cortex)".
  Licence on the OSF project: "CC-By Attribution 4.0 International".
- Release README: "TMP-subj[i]_pre.mat: SEEG signal of contacts without epileptic spikes for subject i";
  "TMP-subj[i]_pre_cut.mat: SEEG signal of contacts with epileptic spikes for subject i. Note: Not all subjects have epileptic
  spikes"; "ENV_low_fullwave.mat: Concatenated envelope of 8 trials"; "H-ec_brain-new.mat: Information about all contacts".

## Contents
- {len(subs)} participants (`sub-NN` = release subject number; subjects 6, 12 and 15 are not in the release), one run each
  (`task-speech`), {hrs:.4f} h in total. PREPROCESSED by the authors, not raw.
- Sampling rate: the release does not state it for the SEEG arrays. Every array has exactly as many samples as the released
  speech envelope (`fs` = 128 in ENV_low-fullwave.mat), and the 8 trial durations in ENV_duration.mat sum to that length at
  128 Hz, so the runs are written at 128 Hz.
- Each run = the 8 speech trials concatenated by the authors (discontinuous at trial boundaries; `events.tsv` gives the trials).
  Channels: contacts of `_pre` (status good) followed by contacts of `_pre_cut` (status bad, "epileptic spikes"), then `ENV`
  (MISC) = the released speech envelope (same stimulus for every subject). Names and coordinates come from H-ec_brain-new.mat
  when its rows for the subject match the data rows ({nmatch} of {len(subs)} subjects); otherwise channels are named
  pre001.../cut001... and no coordinates are written. Coordinates are as released (space not stated).
- Values: float32 of the release float64 (relative error <= 6e-8, code/precision_report.json). The exact release MATs are in
  `sourcedata/osf-jaq8e/` (MAT text-header creation day set to 01, data bytes identical), with the contact tables as TSV
  (H-ec_brain-new.mat also as MAT; H-ec_brain-all.mat only as one TSV per release subject index).
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, subs, hrs, all(all(v for k_, v in q.items() if k_.startswith("mat_identical")) for q in QC.values()), dict(qc=QC)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fn = {"bnd": bnd, "mls": mls, "jaq": jaq}[MODE]
    recs, subs, hrs, src_ok, extra = fn()
    os.makedirs(os.path.join(OUT, "code"), exist_ok=True)
    for f in (os.path.abspath(__file__), f"{R}/harness/b3w3_common.py"):
        shutil.copy(f, os.path.join(OUT, "code", os.path.basename(f)))
    json.dump(recs, open(os.path.join(OUT, "code", "conversion_report.json"), "w"), indent=0, default=str)
    json.dump(QD, open(os.path.join(OUT, "code", "precision_report.json"), "w"), indent=0, default=str)
    ok = all(r["roundtrip"] and r["mne_ok"] for r in recs) and src_ok
    summ = dict(mode=MODE, runs=len(recs), subjects=subs, n_subjects=len(subs), hours=hrs, rt_all=ok, sourcedata_identical_after_header=src_ok,
                max_rel_err_f32=max((q["max_rel_err_f32"] or 0.0 for q in QD), default=0.0), **extra)
    json.dump(summ, open(os.path.join(OUT, "code", "summary.json"), "w"), indent=1)
    print(json.dumps(summ))
    print("CONVERT_DONE" if ok else "CONVERT_RT_FAIL")
