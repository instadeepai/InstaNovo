"""Tests for how `instanovo.utils.msreader` converts retention times to seconds."""

from pathlib import Path
from unittest.mock import patch

import pytest
from pyteomics.auxiliary import unitfloat

from instanovo.utils import msreader
from instanovo.utils.msreader import _retention_time_to_seconds, read_mzxml


@pytest.mark.parametrize(
    ("unit", "value", "seconds"),
    [
        ("second", 120.0, 120.0),
        ("UO:0000010", 120.0, 120.0),
        ("minute", 2.5, 150.0),
        ("UO:0000031", 2.5, 150.0),
        ("Minute", 2.5, 150.0),
        ("hour", 0.5, 1800.0),
        ("UO:0000032", 0.5, 1800.0),
        ("millisecond", 1500.0, 1.5),
        ("UO:0000028", 1500.0, 1.5),
    ],
)
def test_retention_time_to_seconds_converts_each_unit(unit: str, value: float, seconds: float) -> None:
    """Each time unit, given by name or by UO accession, is converted to seconds."""
    assert _retention_time_to_seconds(unitfloat(value, unit)) == pytest.approx(seconds)


def test_retention_time_without_unit_is_seconds() -> None:
    """A value without a unit is already in seconds, a missing value stays missing."""
    assert _retention_time_to_seconds(90.0) == pytest.approx(90.0)
    assert _retention_time_to_seconds(unitfloat(90.0, None)) == pytest.approx(90.0)
    assert _retention_time_to_seconds(None) is None


def test_unrecognised_unit_is_seconds_and_warns_once() -> None:
    """An unknown unit is taken as seconds, with one warning per unit."""
    with patch.object(msreader.logger, "warning") as warning:
        assert _retention_time_to_seconds(unitfloat(42.0, "fortnight")) == pytest.approx(42.0)
        assert _retention_time_to_seconds(unitfloat(43.0, "fortnight")) == pytest.approx(43.0)
    warning.assert_called_once()
    assert "fortnight" in warning.call_args.args[0]


_MZXML = """<?xml version="1.0" encoding="UTF-8"?>
<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">
  <msRun scanCount="1">
    <scan num="7" msLevel="2" peaksCount="2" retentionTime="{retention_time}" centroided="1">
      <precursorMz precursorCharge="2">500.25</precursorMz>
      <peaks precision="64" byteOrder="network" contentType="m/z-int" compressionType="none"
        compressedLen="0">QFkAAAAAAABAJAAAAAAAAEBpEAAAAAAAQDQAAAAAAAA=</peaks>
    </scan>
  </msRun>
</mzXML>
"""


@pytest.mark.parametrize(("retention_time", "seconds"), [("PT90.5S", 90.5), ("PT1M30.5S", 90.5), ("PT2M", 120.0)])
def test_read_mzxml_retention_time_is_seconds(tmp_path: Path, retention_time: str, seconds: float) -> None:
    """An mzXML ``retentionTime`` is read in seconds, the unit mzML and MGF files are read in."""
    path = tmp_path / "example.mzXML"
    path.write_text(_MZXML.format(retention_time=retention_time))
    assert read_mzxml(str(path))["retention_time"] == [pytest.approx(seconds)]
