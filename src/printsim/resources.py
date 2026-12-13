"""Root of shipped read-only resources in a checkout or a wheel."""

from pathlib import Path

_PACKAGED = Path(__file__).resolve().parent / "_resources"
RESOURCE_ROOT = _PACKAGED if _PACKAGED.is_dir() else Path(__file__).resolve().parents[2]

SIL_REFERENCE_SPEC = "docs/dual_ouroboros_reference_spec.yaml"


def resolve_sil_spec_path(raw: str) -> Path:
    """Never let an unrelated working directory shadow the shipped default."""
    path = Path(raw).expanduser()
    if raw == SIL_REFERENCE_SPEC or (not path.is_absolute() and not path.is_file()):
        return RESOURCE_ROOT / path
    return path
