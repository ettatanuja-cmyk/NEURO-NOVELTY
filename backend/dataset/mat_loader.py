"""MATLAB .mat file loader supporting scipy.io, optional mat73, and h5py."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import scipy.io

try:
    import mat73  # type: ignore
    HAS_MAT73 = True
except Exception:
    mat73 = None
    HAS_MAT73 = False


@dataclass
class ExtractedBlock:
    block_index: int
    start_idx: int
    stim_start_idx: int
    end_idx: int
    target_stimulus: Optional[int]
    stimulus_events: List[Tuple[int, int]]  # (sample_idx, stimulus_code)
    has_valid_target: bool


@dataclass
class LoadedEEGFile:
    file_path: str
    loader_used: str
    status: str  # ok | error | unsupported
    error_message: Optional[str] = None
    signal: Optional[np.ndarray] = None  # shape (channels, timepoints)
    trigger: Optional[np.ndarray] = None  # shape (timepoints,)
    channel_count: int = 0
    num_samples: int = 0
    blocks: List[ExtractedBlock] = field(default_factory=list)
    unique_triggers: List[int] = field(default_factory=list)
    raw_keys: List[str] = field(default_factory=list)


def load_raw_mat(path: Path) -> Tuple[str, Dict[str, Any]]:
    """Load a .mat file using scipy.io, then mat73 (if installed), then h5py."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        data = scipy.io.loadmat(str(path), struct_as_record=False, squeeze_me=True)
        return "scipy.io", {k: v for k, v in data.items() if not k.startswith("__")}
    except NotImplementedError:
        # MATLAB v7.3 HDF5 file
        if HAS_MAT73 and mat73 is not None:
            try:
                data = mat73.loadmat(str(path))
                return "mat73", data
            except Exception:
                pass
        with h5py.File(str(path), "r") as f:
            out: Dict[str, Any] = {}
            for k in f.keys():
                obj = f[k]
                if isinstance(obj, h5py.Dataset):
                    arr = np.array(obj)
                    # HDF5 stores MATLAB arrays transposed
                    if arr.ndim == 2 and arr.shape[0] > arr.shape[1]:
                        arr = arr.T
                    out[k] = arr
                elif isinstance(obj, h5py.Group):
                    out[k] = {sk: np.array(obj[sk]) for sk in obj.keys() if isinstance(obj[sk], h5py.Dataset)}
            return "h5py", out


def _extract_signal_and_trigger(raw: Dict[str, Any]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    sig: Optional[np.ndarray] = None
    trig: Optional[np.ndarray] = None

    # Standard keys observed across dataset: sig / sig_vec, trig / trigger
    for sk in ("sig_vec", "sig", "signal"):
        if sk in raw and isinstance(raw[sk], np.ndarray):
            sig = np.asarray(raw[sk], dtype=np.float32)
            break

    for tk in ("trigger", "trig"):
        if tk in raw and isinstance(raw[tk], np.ndarray):
            trig = np.asarray(raw[tk]).ravel()
            break

    # Support Data.signal / Data.trigger nested struct from README description
    if (sig is None or trig is None) and "Data" in raw:
        data_obj = raw["Data"]
        if hasattr(data_obj, "signal") and sig is None:
            sig = np.asarray(data_obj.signal, dtype=np.float32)
        if hasattr(data_obj, "trigger") and trig is None:
            trig = np.asarray(data_obj.trigger).ravel()
        if isinstance(data_obj, dict):
            if "signal" in data_obj and sig is None:
                sig = np.asarray(data_obj["signal"], dtype=np.float32)
            if "trigger" in data_obj and trig is None:
                trig = np.asarray(data_obj["trigger"]).ravel()

    if sig is not None and sig.ndim == 2 and sig.shape[0] > sig.shape[1]:
        # Ensure [channels, time]
        sig = sig.T

    if trig is not None:
        trig = np.rint(trig).astype(np.int32)

    return sig, trig


def parse_blocks_from_trigger(trig: np.ndarray, valid_stim_max: int = 6) -> List[ExtractedBlock]:
    """
    Parse oddball BCI blocks from trigger vector:
    11 = block start, target_stim (1..6) between 11 and 12,
    12 = stimulation start, stimulus flashes (1..6), 13 = block end.
    Handles edge cases gracefully (e.g., missing target between 11 and 12).
    """
    nz_idx = np.where(trig != 0)[0]
    nz_val = trig[nz_idx]
    blocks: List[ExtractedBlock] = []
    n = len(nz_idx)
    i = 0
    block_counter = 0

    while i < n:
        val = int(nz_val[i])
        if val in (11, 12):
            # Look for paired 11/12/13
            if val == 11:
                start_idx = int(nz_idx[i])
                j = i + 1
                target_cands: List[int] = []
                stim_start_idx: Optional[int] = None
                while j < n and int(nz_val[j]) not in (11, 13):
                    jv = int(nz_val[j])
                    if jv == 12:
                        stim_start_idx = int(nz_idx[j])
                        break
                    if 1 <= jv <= valid_stim_max:
                        target_cands.append(jv)
                    j += 1

                if stim_start_idx is None:
                    # Incomplete block (no 12 found)
                    i += 1
                    continue

                # Collect stimulus flashes after 12 until 13 or next 11
                k = j + 1
                stim_events: List[Tuple[int, int]] = []
                end_idx = int(trig.shape[0] - 1)
                while k < n:
                    kv = int(nz_val[k])
                    if kv == 13:
                        end_idx = int(nz_idx[k])
                        k += 1
                        break
                    if kv == 11:
                        end_idx = int(nz_idx[k])
                        break
                    if 1 <= kv <= valid_stim_max:
                        stim_events.append((int(nz_idx[k]), kv))
                    k += 1

                target_stim = target_cands[0] if len(target_cands) == 1 else None
                blocks.append(
                    ExtractedBlock(
                        block_index=block_counter,
                        start_idx=start_idx,
                        stim_start_idx=stim_start_idx,
                        end_idx=end_idx,
                        target_stimulus=target_stim,
                        stimulus_events=stim_events,
                        has_valid_target=(target_stim is not None),
                    )
                )
                block_counter += 1
                i = k
            else:
                # 12 occurred before 11 (seen in AirConditioner testing files)
                stim_start_idx = int(nz_idx[i])
                start_idx = stim_start_idx
                k = i + 1
                stim_events = []
                end_idx = int(trig.shape[0] - 1)
                while k < n:
                    kv = int(nz_val[k])
                    if kv == 13:
                        end_idx = int(nz_idx[k])
                        k += 1
                        break
                    if kv == 12:
                        end_idx = int(nz_idx[k])
                        break
                    if 1 <= kv <= valid_stim_max:
                        stim_events.append((int(nz_idx[k]), kv))
                    k += 1
                if stim_events:
                    blocks.append(
                        ExtractedBlock(
                            block_index=block_counter,
                            start_idx=start_idx,
                            stim_start_idx=stim_start_idx,
                            end_idx=end_idx,
                            target_stimulus=None,
                            stimulus_events=stim_events,
                            has_valid_target=False,
                        )
                    )
                    block_counter += 1
                i = k
        else:
            i += 1

    return blocks


def load_eeg_file(path: Path, load_arrays: bool = True) -> LoadedEEGFile:
    """Load an EEG .mat file and extract signal, trigger, and block metadata."""
    try:
        loader_used, raw = load_raw_mat(path)
    except Exception as exc:
        return LoadedEEGFile(
            file_path=str(path),
            loader_used="none",
            status="error",
            error_message=str(exc),
        )

    raw_keys = sorted(raw.keys())
    sig, trig = _extract_signal_and_trigger(raw)
    if sig is None or trig is None:
        return LoadedEEGFile(
            file_path=str(path),
            loader_used=loader_used,
            status="unsupported",
            error_message=f"Expected EEG signal and trigger arrays; found keys={raw_keys}",
            raw_keys=raw_keys,
        )

    if sig.ndim != 2 or sig.shape[1] != trig.shape[0]:
        return LoadedEEGFile(
            file_path=str(path),
            loader_used=loader_used,
            status="error",
            error_message=f"Shape mismatch: sig={sig.shape}, trig={trig.shape}",
            raw_keys=raw_keys,
        )

    blocks = parse_blocks_from_trigger(trig)
    unique_trigs = sorted([int(x) for x in np.unique(trig) if x != 0])

    return LoadedEEGFile(
        file_path=str(path),
        loader_used=loader_used,
        status="ok",
        signal=sig if load_arrays else None,
        trigger=trig if load_arrays else None,
        channel_count=int(sig.shape[0]),
        num_samples=int(sig.shape[1]),
        blocks=blocks,
        unique_triggers=unique_trigs,
        raw_keys=raw_keys,
    )


def load_param_mat(path: Path) -> Dict[str, Any]:
    """Extract metadata from param.mat (observed in AirConditioner)."""
    _, raw = load_raw_mat(path)
    p = raw.get("param")
    if p is None:
        return {}
    out: Dict[str, Any] = {}
    fields = getattr(p, "_fieldnames", [])
    for k in ("Fs", "dFs", "NumCh", "nbchan", "Epoctime", "Basetime", "Epocline", "Baseline", "Totalepoc", "NumRep", "NumStims", "Stims", "Ch"):
        if k in fields:
            val = getattr(p, k)
            if isinstance(val, np.ndarray):
                out[k] = [str(x) if val.dtype.kind in ("U", "S", "O") else (int(x) if float(x).is_integer() else float(x)) for x in val.ravel()]
            elif isinstance(val, (np.integer, int)):
                out[k] = int(val)
            elif isinstance(val, (np.floating, float)):
                out[k] = float(val)
            else:
                out[k] = str(val)
    return out
