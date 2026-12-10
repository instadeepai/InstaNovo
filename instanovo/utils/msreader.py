import re
from collections.abc import Iterator
from typing import Any

from pyteomics import mzml, mzxml
from pyteomics.auxiliary import cvquery

from instanovo.__init__ import console
from instanovo.utils.colorlogging import ColorLog

logger = ColorLog(console, __name__).logger

# Seconds per time unit of a retention time, keyed by unit name and by UO accession: pyteomics
# reports the unit's name, or its accession when the file gives no name.
_SECONDS_PER_TIME_UNIT = {
    "second": 1.0,
    "UO:0000010": 1.0,
    "minute": 60.0,
    "UO:0000031": 60.0,
    "hour": 3600.0,
    "UO:0000032": 3600.0,
    "millisecond": 1e-3,
    "UO:0000028": 1e-3,
}
_warned_time_units: set[str] = set()

# Spectra read before a batch is handed on. The caller that streams a file reads
# one batch, writes it and drops it, so this sets the memory a conversion needs
# however large the file is. 50,000 is about a fifth of a 90-minute timsTOF run.
DEFAULT_BATCH_SIZE = 50_000

# Bytes read from the start of an mzML or mzXML file to find its root element. The XML declaration and any
# comments before the root fit in far less.
_ROOT_SNIFF_BYTES = 64 * 1024

# Reader for each root element an mzML or mzXML file can open with.
_FORMAT_OF_ROOT = {"mzML": "mzml", "indexedmzML": "mzml", "mzXML": "mzxml"}

_COMMENT = re.compile(rb"<!--.*?-->", re.S)
_ROOT = re.compile(rb"<(?:[\w.-]+:)?([\w.-]+)[\s>/]")


def xml_spectra_format(file_path: str, declared: str) -> str:
    """The reader for an mzML or mzXML file, chosen from the file's root element.

    Files are renamed by hand and by converters, so an mzML file can end in ``.mzXML`` and the other way
    round. The root element says which it is: ``mzML`` or ``indexedmzML`` is read as mzML, ``mzXML`` as
    mzXML. When that differs from `declared`, a warning names both and the root element wins. A file whose
    root element is neither keeps `declared`, and its reader reports what is wrong with it.

    Args:
        file_path: Path to the file.
        declared: ``"mzml"`` or ``"mzxml"``, the format the file's extension or caller names.

    Returns:
        ``"mzml"`` or ``"mzxml"``.
    """
    with open(file_path, "rb") as f:
        head = _COMMENT.sub(b"", f.read(_ROOT_SNIFF_BYTES))
    # The XML declaration (<?xml) and a doctype (<!DOCTYPE) do not match, so the first match is the root.
    match = _ROOT.search(head)
    root = match.group(1).decode("ascii", "replace") if match else ""
    found = _FORMAT_OF_ROOT.get(root)
    if found is None:
        return declared
    if found != declared:
        logger.warning(f"{file_path} is named as {declared} but holds {found} (root element <{root}>); reading it as {found}.")
    return found


def precursor_charge(value: Any) -> int | None:
    """A precursor charge as read from a file, or None when the file gives none.

    A spectrum without a charge, as in DIA data or some DDA conversions, has the charge left out, empty, or
    written as 0. All three are read as None, a missing charge.
    """
    if value is None or value == "":
        return None
    try:
        charge = int(value)
    except (TypeError, ValueError):
        return None
    return charge or None


def _retention_time_to_seconds(value: Any) -> float | None:
    """Convert a retention time read by pyteomics to seconds, honouring its unit.

    pyteomics returns the value as a ``unitfloat`` carrying ``unit_info``: the CV unit of an mzML
    ``scan start time``, or ``minute`` for an mzXML ``retentionTime`` (an ``xs:duration``). Seconds, minutes, hours
    and milliseconds are converted. A value without a unit is taken to be in seconds, the unit
    SpectrumDataFrame uses throughout (MGF files are read with matchms, which reports
    ``RTINSECONDS`` in seconds). An unrecognised unit is also taken as seconds, with a warning.
    """
    if value is None:
        return None
    unit = getattr(value, "unit_info", None)
    if not unit:
        return float(value)
    unit = str(unit)
    factor = _SECONDS_PER_TIME_UNIT.get(unit, _SECONDS_PER_TIME_UNIT.get(unit.lower()))
    if factor is None:
        if unit not in _warned_time_units:
            _warned_time_units.add(unit)
            logger.warning(f"Unrecognised retention time unit {unit!r}; treating retention times as seconds.")
        return float(value)
    return float(value) * factor


def iter_mzml(
    file_path: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[dict[str, list[Any]]]:
    """Read an mzml file a batch of spectra at a time.

    Args:
        file_path: Path to the mzML file.
        batch_size: Spectra per batch. Zero or less reads the whole file into
            one batch, which is what `read_mzml` asks for.

    Yields:
        One data dict per batch, in file order. The last batch is short unless
        the spectra divide exactly, and a file holding no MS2 spectra yields
        nothing at all.
    """
    data = _initialize_data_dict()

    ms_vocab = {
        "ms_level": "MS:1000511",
        "sequence": "MS:1000889",
        # Prefer the selected-ion m/z (the true precursor) over the generic / isolation-window m/z.
        "precursor_mz": ["MS:1000744", "MS:1000040", "MS:1000827"],
        "precursor_charge": "MS:1000041",
        "retention_time": "MS:1000016",
        "mz_array": "MS:1000514",
        "intensity_array": "MS:1000515",
    }

    with mzml.read(file_path) as reader:
        for spectrum in reader:
            spectrum_dict = cvquery(spectrum)
            if spectrum_dict.get(ms_vocab["ms_level"]) == 2:  # Ensure it's an MS2 spectrum
                data["scan_number"].append(spectrum.get("id", ""))
                data["spectrum_index"].append(spectrum.get("index"))

                data["sequence"].append(spectrum_dict.get(ms_vocab["sequence"], ""))

                # Find the first matching precursor mz term
                pre_mz_key = next(
                    (key for key in ms_vocab["precursor_mz"] if key in spectrum_dict),
                    "",
                )
                data["precursor_mz"].append(spectrum_dict.get(pre_mz_key, 0))
                data["precursor_charge"].append(precursor_charge(spectrum_dict.get(ms_vocab["precursor_charge"])))
                data["retention_time"].append(_retention_time_to_seconds(spectrum_dict.get(ms_vocab["retention_time"])))
                data["mz_array"].append(spectrum_dict.get(ms_vocab["mz_array"]))
                data["intensity_array"].append(spectrum_dict.get(ms_vocab["intensity_array"]))

                if 0 < batch_size <= len(data["scan_number"]):
                    yield data
                    data = _initialize_data_dict()

    if data["scan_number"]:
        yield data


def read_mzml(file_path: str) -> dict[str, list[Any]]:
    """Read an mzml file and return a data dict."""
    return _one_batch(iter_mzml(file_path, batch_size=0))


def iter_mzxml(
    file_path: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[dict[str, list[Any]]]:
    """Read an mzxml file a batch of spectra at a time.

    Args:
        file_path: Path to the mzXML file.
        batch_size: Spectra per batch. Zero or less reads the whole file into
            one batch, which is what `read_mzxml` asks for.

    Yields:
        One data dict per batch, in file order.
    """
    data = _initialize_data_dict()

    with mzxml.read(file_path) as reader:
        for position, spectrum in enumerate(reader):
            if spectrum.get("msLevel", 0) == 2:  # Ensure it's an MS2 spectrum
                data["scan_number"].append(spectrum.get("num", ""))
                data["spectrum_index"].append(position)
                data["sequence"].append(spectrum.get("peptide", ""))
                precursor = spectrum.get("precursorMz", [{}])[0]
                # A <precursorMz> without attributes parses as its bare m/z.
                if not isinstance(precursor, dict):
                    precursor = {"precursorMz": float(precursor)}
                data["precursor_mz"].append(precursor.get("precursorMz", 0))
                data["precursor_charge"].append(precursor_charge(precursor.get("precursorCharge")))
                data["retention_time"].append(_retention_time_to_seconds(spectrum.get("retentionTime")))
                data["mz_array"].append(spectrum.get("m/z array"))
                data["intensity_array"].append(spectrum.get("intensity array"))

                if 0 < batch_size <= len(data["scan_number"]):
                    yield data
                    data = _initialize_data_dict()

    if data["scan_number"]:
        yield data


def read_mzxml(file_path: str) -> dict[str, list[Any]]:
    """Read an mzxml file and return a data dict."""
    return _one_batch(iter_mzxml(file_path, batch_size=0))


def _one_batch(batches: Iterator[dict[str, list[Any]]]) -> dict[str, list[Any]]:
    """Collapse batches into the single dict the unbatched readers return.

    Later batches are appended to the first rather than copied into a new dict, so the
    result holds each spectrum once. With `batch_size=0` there is only one batch, and it
    is returned as it is.
    """
    merged: dict[str, list[Any]] | None = None
    for batch in batches:
        if merged is None:
            merged = batch
            continue
        for column, values in batch.items():
            merged[column].extend(values)
    return merged if merged is not None else _initialize_data_dict()


def _initialize_data_dict() -> dict[str, list[Any]]:
    return {
        "scan_number": [],
        "spectrum_index": [],
        "sequence": [],
        "precursor_mz": [],
        "precursor_charge": [],
        "retention_time": [],
        "mz_array": [],
        "intensity_array": [],
    }
