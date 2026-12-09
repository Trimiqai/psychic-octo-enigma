import hashlib
import json
from pathlib import Path
import zipfile

BUNDLE = Path(__file__).resolve().parents[1]
WHEELS = BUNDLE / "wheels"


def test_wheel_checksums():
    recorded = {}
    for line in (BUNDLE / "metadata" / "wheels.sha256").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        recorded[Path(filename.strip().removeprefix("*")).name] = digest
    sources = {
        item["filename"]: item
        for item in json.loads(
            (BUNDLE / "metadata" / "wheels.json").read_text()
        )
    }

    for wheel in WHEELS.glob("*.whl"):
        actual = hashlib.sha256(wheel.read_bytes()).hexdigest()
        assert actual == recorded[wheel.name]
        assert actual == sources[wheel.name]["sha256"]
        assert actual == sources[wheel.name]["source_reported_sha256"]

    assert set(recorded) == {wheel.name for wheel in WHEELS.glob("*.whl")}


def test_vendored_source_checksums():
    recorded = {}
    for line in (BUNDLE / "metadata" / "vendor.sha256").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        relative = Path(filename.strip().removeprefix("*"))
        recorded[relative] = digest

    source_files = {
        path.relative_to(BUNDLE)
        for path in (BUNDLE / "vendor").rglob("*")
        if path.is_file() and path.suffix in {".py", ".yaml"}
    }
    assert set(recorded) == source_files
    for relative, expected in recorded.items():
        actual = hashlib.sha256((BUNDLE / relative).read_bytes()).hexdigest()
        assert actual == expected


def test_wheel_metadata_has_requested_version():
    expected = json.loads(
        (BUNDLE / "metadata" / "manifest.json").read_text()
    )["exact_wheel_versions"]
    for wheel in WHEELS.glob("*.whl"):
        with zipfile.ZipFile(wheel) as archive:
            metadata_names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            assert len(metadata_names) == 1
            metadata = archive.read(metadata_names[0]).decode("utf-8")
            fields = {
                line.split(": ", 1)[0]: line.split(": ", 1)[1]
                for line in metadata.splitlines()
                if line.startswith(("Name: ", "Version: "))
            }
            distribution = fields["Name"].lower().replace("_", "-")
            assert expected[distribution] == fields["Version"]
