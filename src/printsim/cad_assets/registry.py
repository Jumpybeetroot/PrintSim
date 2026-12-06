"""Runtime hardware superelement registry & cached loader (strict SI internals)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from printsim.schema import get_material

ASSETS_ROOT: Path = Path(__file__).resolve().parent.parent / "assets" / "hardware"

_DEFAULT_CATEGORIES: tuple[str, ...] = (
    "hotends",
    "toolheads",
    "assemblies",
    "gantry_brackets",
    "frame_braces",
    "x_beams",
    "carriages",
    "probes",
    "toolhead_boards",
    "mounts",
    "extruders",
)

HARDWARE_CATEGORIES: tuple[str, ...] = _DEFAULT_CATEGORIES


@dataclass(frozen=True)
class SubpartRecoveryData:
    """Compact Craig-Bampton boundary-to-subpart recovery operators (strict SI internals).

    Maps any 12-DOF boundary displacement vector ``q_b = [u0(3), r0(3), u1(3), r1(3)]``
    (from static FEA or a modal eigenvector) directly to per-subpart strain energy,
    kinetic energy, local elastic deflection, and peak von Mises stress in pure NumPy.
    """

    names: tuple[str, ...]
    materials: tuple[str, ...]
    mass_kg: np.ndarray  # (P,)
    com_m: np.ndarray  # (P, 3)
    K_bb: np.ndarray  # (P, 12, 12)
    M_bb: np.ndarray  # (P, 12, 12)
    disp_op: np.ndarray  # (P, 3, 12)
    stress_op: np.ndarray  # (P, 6, 12)
    field_points_m: np.ndarray | None = None  # (K, 3) CAD meters
    field_disp_op: np.ndarray | None = None  # (K, 3, 12)
    field_stress_op: np.ndarray | None = None  # (K, 6, 12)
    field_subpart_idx: np.ndarray | None = None  # (K,)
    _list_cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False, hash=False)

    def _cached_points_mm_list(self) -> list[list[float]]:
        cached = self._list_cache.get("points_mm")
        if cached is None:
            if self.field_points_m is None or len(self.field_points_m) == 0:
                cached = []
            else:
                cached = np.round(self.field_points_m.astype(np.float64) * 1e3, 2).tolist()
            self._list_cache["points_mm"] = cached
        return cached

    def _cached_subpart_idx_list(self) -> list[int]:
        cached = self._list_cache.get("subpart_idx")
        if cached is None:
            cached = (
                self.field_subpart_idx.astype(int).tolist()
                if self.field_subpart_idx is not None
                else []
            )
            self._list_cache["subpart_idx"] = cached
        return cached

    def _cached_com_mm_lists(self) -> list[list[float]]:
        cached = self._list_cache.get("com_mm")
        if cached is None:
            cached = np.round(self.com_m * 1e3, 2).tolist()
            self._list_cache["com_mm"] = cached
        return cached

    def scaled(self, scale_k: float, scale_m: float) -> "SubpartRecoveryData":
        sk = float(scale_k)
        sm = float(scale_m)
        if sk == 1.0 and sm == 1.0:
            return self
        return SubpartRecoveryData(
            names=self.names,
            materials=self.materials,
            mass_kg=self.mass_kg * sm,
            com_m=self.com_m,
            K_bb=self.K_bb * sk,
            M_bb=self.M_bb * sm,
            disp_op=self.disp_op,
            stress_op=self.stress_op * sk,
            field_points_m=self.field_points_m,
            field_disp_op=self.field_disp_op,
            field_stress_op=(
                self.field_stress_op * np.float32(sk)
                if (self.field_stress_op is not None and self.field_stress_op.dtype == np.float32)
                else (self.field_stress_op * sk if self.field_stress_op is not None else None)
            ),
            field_subpart_idx=self.field_subpart_idx,
            _list_cache=self._list_cache,
        )

    def scaled_per_subpart(
        self, scale_k_arr: np.ndarray, scale_m_arr: np.ndarray
    ) -> "SubpartRecoveryData":
        """Scale each subpart's stiffness/mass/stress operators individually."""
        sk = np.asarray(scale_k_arr, dtype=np.float64).reshape(-1)
        sm = np.asarray(scale_m_arr, dtype=np.float64).reshape(-1)
        field_stress_scaled: np.ndarray | None = None
        if self.field_stress_op is not None:
            if self.field_subpart_idx is not None and len(sk) > 0:
                idx = np.clip(self.field_subpart_idx.astype(int), 0, len(sk) - 1)
                f_sk = sk[idx].astype(self.field_stress_op.dtype)
                field_stress_scaled = self.field_stress_op * f_sk[:, None, None]
            else:
                field_stress_scaled = self.field_stress_op * float(np.mean(sk))
        return SubpartRecoveryData(
            names=self.names,
            materials=self.materials,
            mass_kg=self.mass_kg * sm,
            com_m=self.com_m,
            K_bb=self.K_bb * sk[:, None, None],
            M_bb=self.M_bb * sm[:, None, None],
            disp_op=self.disp_op,
            stress_op=self.stress_op * sk[:, None, None],
            field_points_m=self.field_points_m,
            field_disp_op=self.field_disp_op,
            field_stress_op=field_stress_scaled,
            field_subpart_idx=self.field_subpart_idx,
            _list_cache=self._list_cache,
        )

    def _recover_field_arrays(
        self, q_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, float] | None:
        """Compute rounded flex (µm) and von Mises stress (MPa) NumPy arrays plus raw maxima."""
        if (
            self.field_points_m is None
            or self.field_disp_op is None
            or self.field_stress_op is None
            or len(self.field_points_m) == 0
        ):
            return None
        q = np.asarray(q_b, dtype=np.float64).reshape(12)
        # Flatten (K, 3, 12) -> (K*3, 12) for fast BLAS matvec (avoids einsum overhead).
        k_pts = self.field_disp_op.shape[0]
        du = (self.field_disp_op.reshape(k_pts * 3, 12) @ q).reshape(k_pts, 3)
        flex_um = np.sqrt(np.sum(du * du, axis=1)) * 1e6
        sig = (self.field_stress_op.reshape(k_pts * 6, 12) @ q).reshape(k_pts, 6)
        sxx, syy, szz = sig[:, 0], sig[:, 1], sig[:, 2]
        txy, tyz, txz = sig[:, 3], sig[:, 4], sig[:, 5]
        vm2 = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
            txy * txy + tyz * tyz + txz * txz
        )
        vm_mpa = np.sqrt(np.maximum(vm2, 0.0)) * 1e-6
        max_flex = float(np.max(flex_um)) if k_pts > 0 else 0.0
        max_vm = float(np.max(vm_mpa)) if k_pts > 0 else 0.0
        return np.round(flex_um, 3), np.round(vm_mpa, 3), max_flex, max_vm

    def recover_field(self, q_b: np.ndarray) -> dict[str, Any] | None:
        """Evaluate exact 3D Tet4 internal flex (µm) and von Mises stress (MPa) at sampled points."""
        raw = self._recover_field_arrays(q_b)
        if raw is None:
            return None
        flex_r, vm_r, max_flex, max_vm = raw
        return {
            "source": "cad_3d_tet4",
            "points_mm": self._cached_points_mm_list(),
            "flex_um": flex_r.tolist(),
            "stress_mpa": vm_r.tolist(),
            "max_flex_um": round(max_flex, 3),
            "max_stress_mpa": round(max_vm, 3),
            "subpart_idx": self._cached_subpart_idx_list(),
        }

    def recover(self, q_b: np.ndarray) -> list[dict[str, Any]]:
        """Evaluate exact per-subpart strain/kinetic energy, local flex, and von Mises stress."""
        q = np.asarray(q_b, dtype=np.float64).reshape(12)
        n_parts = len(self.names)
        if n_parts == 0:
            return []
        kq = self.K_bb @ q  # (P, 12)
        mq = self.M_bb @ q  # (P, 12)
        u_arr = np.maximum(0.0, 0.5 * (kq @ q))
        t_arr = np.maximum(0.0, 0.5 * (mq @ q))
        du = self.disp_op @ q  # (P, 3)
        flex_um = np.sqrt(np.sum(du * du, axis=1)) * 1e6
        sv = self.stress_op @ q  # (P, 6)
        sxx, syy, szz = sv[:, 0], sv[:, 1], sv[:, 2]
        txy, tyz, txz = sv[:, 3], sv[:, 4], sv[:, 5]
        vm2 = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
            txy * txy + tyz * tyz + txz * txz
        )
        vm_mpa = np.sqrt(np.maximum(vm2, 0.0)) * 1e-6
        u_tot = float(np.sum(u_arr))
        t_tot = float(np.sum(t_arr))
        u_scale = (100.0 / u_tot) if u_tot > 1e-18 else 0.0
        t_scale = (100.0 / t_tot) if t_tot > 1e-18 else 0.0
        com_lists = self._cached_com_mm_lists()
        mass_g = self.mass_kg * 1e3
        out: list[dict[str, Any]] = []
        for i in range(n_parts):
            ui = float(u_arr[i])
            ti = float(t_arr[i])
            out.append(
                {
                    "name": self.names[i],
                    "material_id": self.materials[i],
                    "mass_g": round(float(mass_g[i]), 2),
                    "com_mm": com_lists[i],
                    "strain_energy_j": ui,
                    "strain_energy_pct": round(ui * u_scale, 2),
                    "kinetic_energy": ti,
                    "kinetic_energy_pct": round(ti * t_scale, 2),
                    "local_flex_um": round(float(flex_um[i]), 3),
                    "stress_mpa": round(float(vm_mpa[i]), 3),
                }
            )
        return out


@dataclass
class LoadedHardwareAsset:
    """In-memory Craig-Bampton superelement bundle for a CAD-backed hardware component."""

    category: str
    asset_id: str
    manifest: dict[str, Any]
    K_cb: np.ndarray
    M_cb: np.ndarray
    K_bb: np.ndarray
    port_coords_m: np.ndarray
    fixed_interface_freqs_hz: list[float]
    com_m: np.ndarray
    inertia_kg_m2: np.ndarray
    visual_glb_path: Path | None
    stiffness_scale_applied: float = 1.0
    mass_scale_applied: float = 1.0
    subpart_recovery: SubpartRecoveryData | None = None
    braced_port_active: bool = False


@dataclass(frozen=True)
class _RawCachedVariant:
    """Alternate boundary-condition superelement variant stored in the same ``superelement.npz``."""

    K_cb: np.ndarray
    M_cb: np.ndarray
    K_bb: np.ndarray
    fixed_interface_freqs_hz: tuple[float, ...]
    subpart_recovery: SubpartRecoveryData | None = None


@dataclass(frozen=True)
class _RawCachedAsset:
    """Immutable on-disk bundle cached in memory for <0.05 ms instantiation."""

    manifest: dict[str, Any]
    K_cb: np.ndarray
    M_cb: np.ndarray
    K_bb: np.ndarray
    port_coords_m: np.ndarray
    fixed_interface_freqs_hz: tuple[float, ...]
    com_m: np.ndarray
    inertia_kg_m2: np.ndarray
    visual_glb_path: Path | None
    subpart_recovery: SubpartRecoveryData | None = None
    braced_variant: _RawCachedVariant | None = None


_ASSET_CACHE: dict[tuple[str, str], _RawCachedAsset] = {}
_VISUAL_MANIFEST_CACHE: dict[tuple[str, str], tuple[dict[str, Any], Path]] = {}
_MANIFEST_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_SUPERELEMENT_FETCHER: Callable[[str, str, Path], bool] | None = None


def set_superelement_fetcher(fn: Callable[[str, str, Path], bool] | None) -> None:
    """Register an optional on-demand superelement fetcher ``(category, asset_id, npz_path) -> bool``.

    Used by browser/WASM runtimes to fetch ``superelement.npz`` over HTTP/IndexedDB on first
    demand without bundling all binary superelements into the initial archive. Pass ``None``
    to restore pure local-disk behavior.
    """
    global _SUPERELEMENT_FETCHER
    _SUPERELEMENT_FETCHER = fn


def get_superelement_fetcher() -> Callable[[str, str, Path], bool] | None:
    """Return the currently registered on-demand superelement fetcher, or ``None``."""
    return _SUPERELEMENT_FETCHER

# PrintDB-calibrated printed-polymer gantry-bracket creep, HDT & moisture knockdown defaults.
# Hydrated lazily from PrintDB records (``materials/generic-abs``, ``materials/bambu-pet-cf``,
# ``materials/generic-pa12-cf15``, ``materials/treed-pc-pbt-gf``, ``materials/bambu-ppa-cf``,
# ``materials/bambu-pps-cf``) with WASM-safe built-in fallbacks.
_POLYMER_PRINTDB_IDS: dict[str, str] = {
    "abs_printed": "materials/generic-abs",
    "abs_gf_printed": "materials/qidi-abs-gf25",
    "pet_cf_printed": "materials/bambu-pet-cf",
    "pa12_cf_printed": "materials/generic-pa12-cf15",
    "pc_pbt_gf_printed": "materials/treed-pc-pbt-gf",
    "ppa_cf_printed": "materials/bambu-ppa-cf",
    "pps_cf_printed": "materials/bambu-pps-cf",
}

_POLYMER_CREEP_FALLBACKS: dict[str, dict[str, float]] = {
    "abs_printed": {
        "hdt_c": 95.0,
        "tg_c": 105.0,
        "creep_limit_n": 45.0,
        "water_absorption_pct": 0.25,
        "infill_shell_factor": 0.78,
    },
    "abs_gf_printed": {
        "hdt_c": 81.0,
        "tg_c": 103.0,
        "creep_limit_n": 62.0,
        "water_absorption_pct": 0.25,
        "infill_shell_factor": 0.78,
    },
    "pet_cf_printed": {
        "hdt_c": 182.0,
        "tg_c": 75.0,
        "creep_limit_n": 85.0,
        "water_absorption_pct": 0.37,
        "infill_shell_factor": 0.78,
    },
    "pa12_cf_printed": {
        "hdt_c": 135.0,
        "tg_c": 56.0,
        "creep_limit_n": 65.0,
        "water_absorption_pct": 1.60,
        "infill_shell_factor": 0.78,
    },
    "pc_pbt_gf_printed": {
        "hdt_c": 120.0,
        "tg_c": 138.0,
        "creep_limit_n": 72.0,
        "water_absorption_pct": 0.30,
        "infill_shell_factor": 0.78,
    },
    "ppa_cf_printed": {
        "hdt_c": 196.0,
        "tg_c": 85.0,
        "creep_limit_n": 120.0,
        "water_absorption_pct": 0.65,  # annealed conditioned effective uptake (1.30% raw TDS)
        "infill_shell_factor": 0.78,
    },
    "pps_cf_printed": {
        "hdt_c": 235.0,
        "tg_c": 100.0,
        "creep_limit_n": 140.0,
        "water_absorption_pct": 0.05,
        "infill_shell_factor": 0.78,
    },
}

_POLYMER_CREEP_CACHE: dict[str, dict[str, float]] = {}


def _get_polymer_creep_params(material_id: str) -> dict[str, float]:
    """Return PrintDB-hydrated polymer HDT/creep/moisture calibration parameters (WASM-safe)."""
    cached = _POLYMER_CREEP_CACHE.get(material_id)
    if cached is not None:
        return cached

    base = dict(
        _POLYMER_CREEP_FALLBACKS.get(
            material_id,
            {
                "hdt_c": 110.0,
                "tg_c": 90.0,
                "creep_limit_n": 60.0,
                "water_absorption_pct": 0.50,
                "infill_shell_factor": 0.78,
            },
        )
    )
    rid = _POLYMER_PRINTDB_IDS.get(material_id)
    if rid is not None:
        try:
            from printsim.schema.printdb_bridge import get_record_specs

            raw = get_record_specs(rid, si=False)
            if raw:
                if raw.get("hd_temp_c") is not None:
                    base["hdt_c"] = float(raw["hd_temp_c"])
                if raw.get("glass_transition_c") is not None:
                    base["tg_c"] = float(raw["glass_transition_c"])
                if raw.get("creep_limit_n") is not None:
                    base["creep_limit_n"] = float(raw["creep_limit_n"])
                if raw.get("water_absorption_pct") is not None:
                    # Annealed PPA-CF halves equilibrium moisture plasticization vs raw unannealed TDS
                    wa = float(raw["water_absorption_pct"])
                    base["water_absorption_pct"] = 0.5 * wa if material_id == "ppa_cf_printed" else wa
        except Exception:
            pass

    _POLYMER_CREEP_CACHE[material_id] = base
    return base


def _orthotropic_effective_ratio(material_id: str) -> float:
    """Mean 3D structural modulus factor from FDM orthotropic ratios (1, e2_ratio, e3_ratio)."""
    mat = get_material(material_id)
    return float((1.0 + 0.65 * float(mat.e2_ratio) + 0.35 * float(mat.e3_ratio)) / 2.0)


EXPLICIT_JOINT_MODEL = "explicit"


def is_explicit_joint_asset(manifest: dict[str, Any] | None) -> bool:
    """True when the asset was baked as separate bodies joined by its CAD screws (pitfalls §1I).

    Such a bake already contains, for its reference material, what the lumped factors stood in
    for: the print structure of every printed body (solid skin, open-cell infill, layer direction
    turned to that body's build direction) and every bolted seam (contact patches and steel shanks
    for each screw, the mating metal as rigid ports). Callers use this to skip those factors.
    """
    return bool(manifest) and str(manifest.get("joint_model") or "") == EXPLICIT_JOINT_MODEL


def lumped_bolted_joint_factor(material_id: str, manifest: dict[str, Any] | None = None) -> float:
    """Bolted-seam stiffness factor to apply to a baked bracket when the spec picks ``material_id``.

    ``MaterialSpec.bolted_joint_stiffness_factor`` is a lumped correction for the mating-face
    contact of a bracket that was baked as one fused solid. An explicit bake (§1I) models the
    contact patches of its reference material directly, so only the change from that material is
    applied (1.0 when the spec keeps the reference material). A fused bake gets the full factor,
    as before.
    """
    f = float(get_material(material_id).bolted_joint_stiffness_factor)
    if not is_explicit_joint_asset(manifest):
        return f
    ref_id = str((manifest or {}).get("reference_material_id") or "") or None
    f_ref = float(get_material(ref_id).bolted_joint_stiffness_factor) if ref_id else 1.0
    return f / max(f_ref, 1e-6)


def xy_joint_needs_lumped_bolted_seams(manifest: dict[str, Any] | None) -> bool:
    """False when the XY-joint bake already holds its carriage pad and beam clamp screws (§1I)."""
    return not is_explicit_joint_asset(manifest)


def gantry_bracket_polymer_knockdown(
    material_id: str,
    chamber_temp_c: float = 25.0,
    *,
    reference_is_fdm: bool = False,
    reference_material_id: str | None = None,
    belt_tension_n: float | None = None,
    explicit_joints: bool = False,
) -> dict[str, float]:
    """Compute PrintDB-calibrated FDM anisotropy, moisture & HDT/creep stiffness knockdown for printed brackets.

    Calibrated against PrintDB polymer TDS & community creep records (Bambu PPA-CF/PPS-CF/PET-CF,
    Polymaker PA12-CF15, TreeD PC-PBT-GF, generic ABS). Returns exact factor decomposition and
    temperature-derated creep tension limit (N). For non-printed metals, returns neutral ``1.0`` factors.

    ``explicit_joints`` (an asset with ``"joint_model": "explicit"``, pitfalls §1I) changes only the
    first factor. What the explicit bake models, and so is not applied again:

    * the infill/shell knockdown (``infill_shell_factor``): each element already carries solid skin
      or open-cell infill from the slicer settings;
    * the layer-direction (anisotropy) knockdown of the reference material: each element's weak axis
      is already turned to its body's build direction. When the spec picks another printed filament,
      only the ratio of its anisotropy to the reference's is applied, as for any FDM-baked asset.
      A metal reference has no print structure in the bake, so a printed filament on it still gets
      the full infill/anisotropy factor.

    What the explicit bake does not model, and so still applies: moisture plasticization
    (``moisture_conditioning_factor``), sustained-load creep near the heat-deflection temperature
    (``hdt_creep_factor``) and sustained belt-tension creep (``tension_creep_factor``). The bake uses
    the dry room-temperature modulus. Short-term temperature softening is applied by the caller
    through ``MaterialSpec.effective_modulus_pa`` and is likewise kept.
    """
    mat = get_material(material_id)
    if not bool(mat.is_printed_polymer):
        return {
            "fdm_anisotropy_infill_factor": 1.0,
            "moisture_conditioning_factor": 1.0,
            "hdt_creep_factor": 1.0,
            "tension_creep_factor": 1.0,
            "total_stiffness_factor": 1.0,
            "hdt_c": float(mat.hdt_c or 300.0),
            "base_creep_limit_n": 250.0,
            "effective_creep_limit_n": 250.0,
        }

    params = _get_polymer_creep_params(material_id)
    aniso_cur = _orthotropic_effective_ratio(material_id)
    ref_printed = bool(reference_material_id) and bool(get_material(str(reference_material_id)).is_printed_polymer)
    if explicit_joints and ref_printed:
        # Print structure baked in (see docstring): only the filament-to-filament anisotropy change
        reference_is_fdm = True
    if reference_is_fdm and reference_material_id:
        aniso_ref = max(_orthotropic_effective_ratio(reference_material_id), 0.25)
        fdm_factor = float(np.clip(aniso_cur / aniso_ref, 0.55, 1.35))
    else:
        fdm_factor = float(params["infill_shell_factor"]) * aniso_cur

    # Conditioned ambient moisture plasticization (strongest for hygroscopic PA12-CF, ~0 for PPS-CF)
    water_pct = max(0.0, float(params["water_absorption_pct"]))
    moisture_factor = 1.0 / (1.0 + 0.11 * water_pct)

    # Sustained-load thermal creep secant-modulus knockdown vs PrintDB HDT @ 1.8 MPa
    hdt_c = max(float(params["hdt_c"]), 55.0)
    tau = max(0.0, (float(chamber_temp_c) - 25.0) / max(hdt_c - 25.0, 20.0))
    hdt_creep_factor = 1.0 / (1.0 + 0.18 * (tau**2.2))

    # Optional sustained belt-tension creep knockdown above 50% of PrintDB creep tension ceiling
    base_creep_n = max(float(params["creep_limit_n"]), 20.0)
    eff_creep_n = base_creep_n * hdt_creep_factor * moisture_factor
    if belt_tension_n is not None and float(belt_tension_n) > 0.0:
        load_ratio = float(belt_tension_n) / max(eff_creep_n, 1.0)
        tension_creep_factor = 1.0 / (1.0 + 0.22 * (max(load_ratio - 0.5, 0.0) ** 2.0))
    else:
        tension_creep_factor = 1.0

    total = float(np.clip(fdm_factor * moisture_factor * hdt_creep_factor * tension_creep_factor, 0.25, 1.10))
    return {
        "fdm_anisotropy_infill_factor": round(fdm_factor, 4),
        "moisture_conditioning_factor": round(moisture_factor, 4),
        "hdt_creep_factor": round(hdt_creep_factor, 4),
        "tension_creep_factor": round(tension_creep_factor, 4),
        "total_stiffness_factor": round(total, 4),
        "hdt_c": round(hdt_c, 1),
        "base_creep_limit_n": round(base_creep_n, 1),
        "effective_creep_limit_n": round(eff_creep_n, 1),
    }


def clear_asset_cache() -> None:
    """Clear the in-memory hardware superelement & visual manifest caches (useful after re-baking)."""
    _ASSET_CACHE.clear()
    _VISUAL_MANIFEST_CACHE.clear()
    _MANIFEST_CACHE.clear()
    _POLYMER_CREEP_CACHE.clear()
    _HARDWARE_CATALOG_CACHE.clear()


def _asset_dir(category: str, asset_id: str | None) -> Path | None:
    if not category or not asset_id:
        return None
    cat = str(category).strip()
    aid = str(asset_id).strip()
    if not cat or not aid or "/" in cat or "/" in aid or "\\" in cat or "\\" in aid:
        return None
    if cat in (".", "..") or aid in (".", ".."):
        return None
    return ASSETS_ROOT / cat / aid


def _manifest_with_visual_url(
    manifest: dict[str, Any],
    category: str,
    asset_id: str,
    *,
    has_superelement: bool | None = None,
) -> dict[str, Any]:
    out = dict(manifest)
    out["visual_url"] = f"/api/assets/hardware/{category}/{asset_id}/visual.glb"
    if has_superelement is not None:
        out["has_superelement"] = bool(has_superelement)
    return out


def _read_visual_only_manifest(
    category: str, asset_id: str
) -> tuple[dict[str, Any], Path] | None:
    """Read a lightweight visual-only bundle (``manifest.json`` + ``visual.glb`` without ``superelement.npz``)."""
    key = (category, asset_id)
    cached = _VISUAL_MANIFEST_CACHE.get(key)
    if cached is not None:
        return cached

    adir = _asset_dir(category, asset_id)
    if adir is None:
        return None
    manifest_path = adir / "manifest.json"
    if not manifest_path.is_file():
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    glb_name = str(manifest.get("visual_glb") or "visual.glb")
    glb_path = adir / glb_name
    if not glb_path.is_file():
        return None

    entry = (manifest, glb_path)
    _VISUAL_MANIFEST_CACHE[key] = entry
    return entry


def _read_manifest_only(category: str, asset_id: str) -> dict[str, Any] | None:
    """Read ``manifest.json`` without loading or fetching ``superelement.npz``."""
    key = (category, asset_id)
    cached_manifest = _MANIFEST_CACHE.get(key)
    if cached_manifest is not None:
        return cached_manifest
    cached_raw = _ASSET_CACHE.get(key)
    if cached_raw is not None:
        _MANIFEST_CACHE[key] = cached_raw.manifest
        return cached_raw.manifest

    adir = _asset_dir(category, asset_id)
    if adir is None:
        return None
    manifest_path = adir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _MANIFEST_CACHE[key] = manifest
    return manifest


def _manifest_declares_superelement(manifest: dict[str, Any]) -> bool:
    if "has_superelement" in manifest:
        return bool(manifest["has_superelement"])
    return not bool(manifest.get("visual_only", False))


def _read_raw_bundle(category: str, asset_id: str) -> _RawCachedAsset | None:
    key = (category, asset_id)
    cached = _ASSET_CACHE.get(key)
    if cached is not None:
        return cached

    adir = _asset_dir(category, asset_id)
    if adir is None:
        return None
    manifest_path = adir / "manifest.json"
    if not manifest_path.is_file():
        return None
    npz_path = adir / "superelement.npz"
    if not npz_path.is_file():
        if _SUPERELEMENT_FETCHER is None:
            return None
        manifest_preview = _read_manifest_only(category, asset_id)
        if manifest_preview is not None and not _manifest_declares_superelement(manifest_preview):
            return None
        fetched = bool(_SUPERELEMENT_FETCHER(category, asset_id, npz_path))
        if not (fetched and npz_path.is_file()):
            return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _MANIFEST_CACHE[key] = manifest
    subpart_recovery: SubpartRecoveryData | None = None
    braced_variant: _RawCachedVariant | None = None

    def _parse_subpart_recovery(data_obj: Any, prefix: str = "") -> SubpartRecoveryData | None:
        k_key = f"{prefix}subpart_K_bb"
        n_key = f"{prefix}subpart_names"
        if k_key not in data_obj.files or n_key not in data_obj.files:
            return None
        sp_names = tuple(str(x) for x in np.asarray(data_obj[n_key]).ravel())
        m_key = f"{prefix}subpart_materials"
        sp_mats = (
            tuple(str(x) for x in np.asarray(data_obj[m_key]).ravel())
            if m_key in data_obj.files
            else tuple(str(manifest.get("reference_material_id") or "") for _ in sp_names)
        )
        sp_mass = np.array(data_obj[f"{prefix}subpart_mass_kg"], dtype=np.float64).reshape(-1)
        sp_com = np.array(data_obj[f"{prefix}subpart_com_m"], dtype=np.float64).reshape(-1, 3)
        sp_K = np.array(data_obj[k_key], dtype=np.float64).reshape(-1, 12, 12)
        sp_M = np.array(data_obj[f"{prefix}subpart_M_bb"], dtype=np.float64).reshape(-1, 12, 12)
        sp_disp = np.array(data_obj[f"{prefix}subpart_disp_op"], dtype=np.float64).reshape(-1, 3, 12)
        sp_stress = np.array(data_obj[f"{prefix}subpart_stress_op"], dtype=np.float64).reshape(-1, 6, 12)
        for arr in (sp_mass, sp_com, sp_K, sp_M, sp_disp, sp_stress):
            arr.setflags(write=False)
        field_pts: np.ndarray | None = None
        field_disp: np.ndarray | None = None
        field_stress: np.ndarray | None = None
        field_sp_idx: np.ndarray | None = None
        fp_key = f"{prefix}field_points_m"
        fd_key = f"{prefix}field_disp_op"
        fs_key = f"{prefix}field_stress_op"
        fi_key = f"{prefix}field_subpart_idx"
        if fp_key in data_obj.files and fd_key in data_obj.files and fs_key in data_obj.files:
            field_pts = np.array(data_obj[fp_key], dtype=np.float32).reshape(-1, 3)
            field_disp = np.array(data_obj[fd_key], dtype=np.float32).reshape(-1, 3, 12)
            field_stress = np.array(data_obj[fs_key], dtype=np.float32).reshape(-1, 6, 12)
            field_sp_idx = (
                np.array(data_obj[fi_key], dtype=np.int16).reshape(-1)
                if fi_key in data_obj.files
                else None
            )
            for arr in (field_pts, field_disp, field_stress):
                arr.setflags(write=False)
            if field_sp_idx is not None:
                field_sp_idx.setflags(write=False)
        if len(sp_names) > 0 and sp_K.shape[0] == len(sp_names):
            return SubpartRecoveryData(
                names=sp_names,
                materials=sp_mats,
                mass_kg=sp_mass,
                com_m=sp_com,
                K_bb=sp_K,
                M_bb=sp_M,
                disp_op=sp_disp,
                stress_op=sp_stress,
                field_points_m=field_pts,
                field_disp_op=field_disp,
                field_stress_op=field_stress,
                field_subpart_idx=field_sp_idx,
            )
        return None

    with np.load(npz_path, allow_pickle=False) as data:
        K_cb = np.array(data["K_cb"], dtype=np.float64)
        M_cb = np.array(data["M_cb"], dtype=np.float64)
        K_bb = np.array(data["K_bb"], dtype=np.float64)
        port_coords_m = np.array(data["port_coords_m"], dtype=np.float64)
        freqs = tuple(float(x) for x in np.asarray(data["fixed_interface_freqs_hz"], dtype=np.float64).ravel())
        com_m = np.array(data["com_m"], dtype=np.float64).reshape(3)
        inertia_kg_m2 = np.array(data["inertia_kg_m2"], dtype=np.float64).reshape(3, 3)
        subpart_recovery = _parse_subpart_recovery(data, prefix="")
        if "braced_K_cb" in data.files and "braced_M_cb" in data.files and "braced_K_bb" in data.files:
            br_K_cb = np.array(data["braced_K_cb"], dtype=np.float64)
            br_M_cb = np.array(data["braced_M_cb"], dtype=np.float64)
            br_K_bb = np.array(data["braced_K_bb"], dtype=np.float64)
            for arr in (br_K_cb, br_M_cb, br_K_bb):
                arr.setflags(write=False)
            br_freqs = tuple(
                float(x)
                for x in np.asarray(
                    data["braced_fixed_interface_freqs_hz"]
                    if "braced_fixed_interface_freqs_hz" in data.files
                    else data["fixed_interface_freqs_hz"],
                    dtype=np.float64,
                ).ravel()
            )
            braced_variant = _RawCachedVariant(
                K_cb=br_K_cb,
                M_cb=br_M_cb,
                K_bb=br_K_bb,
                fixed_interface_freqs_hz=br_freqs,
                subpart_recovery=_parse_subpart_recovery(data, prefix="braced_"),
            )

    K_cb.setflags(write=False)
    M_cb.setflags(write=False)
    K_bb.setflags(write=False)
    port_coords_m.setflags(write=False)
    com_m.setflags(write=False)
    inertia_kg_m2.setflags(write=False)

    glb_name = str(manifest.get("visual_glb") or "visual.glb")
    glb_path = adir / glb_name
    visual_path = glb_path if glb_path.is_file() else None

    raw = _RawCachedAsset(
        manifest=manifest,
        K_cb=K_cb,
        M_cb=M_cb,
        K_bb=K_bb,
        port_coords_m=port_coords_m,
        fixed_interface_freqs_hz=freqs,
        com_m=com_m,
        inertia_kg_m2=inertia_kg_m2,
        visual_glb_path=visual_path,
        subpart_recovery=subpart_recovery,
        braced_variant=braced_variant,
    )
    _ASSET_CACHE[key] = raw
    return raw


def has_hardware_asset(category: str, asset_id: str | None) -> bool:
    """Return True if a baked superelement bundle exists for ``(category, asset_id)``."""
    adir = _asset_dir(category, asset_id)
    if adir is None:
        return False
    if not (adir / "manifest.json").is_file():
        return False
    if (adir / "superelement.npz").is_file():
        return True
    if _SUPERELEMENT_FETCHER is not None and asset_id is not None:
        manifest = _read_manifest_only(category, str(asset_id))
        if manifest is not None and _manifest_declares_superelement(manifest):
            return True
    return False


def has_visual_asset(category: str, asset_id: str | None) -> bool:
    """Return True if a baked ``visual.glb`` exists for ``(category, asset_id)``."""
    adir = _asset_dir(category, asset_id)
    if adir is None:
        return False
    if (adir / "visual.glb").is_file():
        return True
    return get_visual_glb_path(category, asset_id) is not None


def get_hardware_asset_manifest(category: str, asset_id: str | None) -> dict[str, Any] | None:
    """Return a copy of the baked ``manifest.json`` (with ``visual_url`` and ``has_superelement``) or ``None``."""
    if not asset_id:
        return None
    aid = str(asset_id)
    adir = _asset_dir(category, aid)
    if adir is None:
        return None
    manifest = _read_manifest_only(category, aid)
    if manifest is None:
        return None
    has_local_npz = (adir / "superelement.npz").is_file()
    if has_local_npz:
        return _manifest_with_visual_url(manifest, category, aid, has_superelement=True)
    if _SUPERELEMENT_FETCHER is not None:
        has_remote_se = bool(manifest.get("has_superelement", False))
        return _manifest_with_visual_url(manifest, category, aid, has_superelement=has_remote_se)
    glb_name = str(manifest.get("visual_glb") or "visual.glb")
    if (adir / glb_name).is_file():
        return _manifest_with_visual_url(manifest, category, aid, has_superelement=False)
    return None


def get_visual_glb_path(category: str, asset_id: str | None) -> Path | None:
    """Return the path to ``visual.glb`` for ``(category, asset_id)`` if present (supports visual-only bundles)."""
    if not asset_id:
        return None
    aid = str(asset_id)
    adir = _asset_dir(category, aid)
    if adir is None:
        return None
    cached_raw = _ASSET_CACHE.get((category, aid))
    if cached_raw is not None:
        return cached_raw.visual_glb_path
    vis = _read_visual_only_manifest(category, aid)
    if vis is not None:
        return vis[1]
    default_glb = adir / "visual.glb"
    return default_glb if default_glb.is_file() else None


_HARDWARE_CATALOG_CACHE: dict[tuple[Path, bool], dict[str, dict[str, dict[str, Any]]]] = {}
_EXPLICIT_JOINT_REPORT_KEYS: tuple[str, ...] = (
    "explicit_joint_report",
    "braced_explicit_joint_report",
)


def list_hardware_assets(
    *, include_explicit_joint_report: bool = True
) -> dict[str, dict[str, dict[str, Any]]]:
    """Discover all baked CAD hardware assets (superelements and visual-only bundles) grouped by category.

    Set ``include_explicit_joint_report=False`` for lightweight HTTP/UI payloads (strips multi-MB
    per-bracket internal FEA bake diagnostics unused by the browser viewport).
    """
    cache_key = (ASSETS_ROOT, bool(include_explicit_joint_report))
    cached = _HARDWARE_CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return cached

    catalog: dict[str, dict[str, dict[str, Any]]] = {cat: {} for cat in _DEFAULT_CATEGORIES}
    if not ASSETS_ROOT.is_dir():
        return catalog

    for cat_dir in sorted(p for p in ASSETS_ROOT.iterdir() if p.is_dir()):
        cat_name = cat_dir.name
        bucket = catalog.setdefault(cat_name, {})
        for asset_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            aid = asset_dir.name
            entry = get_hardware_asset_manifest(cat_name, aid)
            if entry is not None:
                if not include_explicit_joint_report:
                    for drop_k in _EXPLICIT_JOINT_REPORT_KEYS:
                        entry.pop(drop_k, None)
                bucket[aid] = entry
    _HARDWARE_CATALOG_CACHE[cache_key] = catalog
    return catalog


_CATEGORY_CHAR_THICKNESS_M: dict[str, float] = {
    "toolheads": 0.006,
    "carriages": 0.008,
    "gantry_brackets": 0.010,
    "frame_braces": 0.012,
    "assemblies": 0.006,
    "mounts": 0.008,
}


def _is_printed_material_id(material_id: str | None) -> bool:
    if not material_id:
        return False
    try:
        return bool(get_material(str(material_id)).is_printed_polymer)
    except KeyError:
        return False


def load_superelement(
    category: str,
    asset_id: str,
    material_id: str | None = None,
    chamber_temp_c: float = 25.0,
    stiffness_mult: float = 1.0,
    print_settings: Any | None = None,
    characteristic_thickness_m: float | None = None,
    subpart_print_settings: dict[str, Any] | None = None,
    use_braced_port: bool = False,
) -> LoadedHardwareAsset | None:
    """Load a baked CAD superelement with optional material/temperature/stiffness/print-settings scaling.

    For single-material assets (``not manifest["is_multi_material"]``), providing
    ``material_id`` scales ``K_cb`` and ``K_bb`` by ``E_eff(material_id, chamber_temp_c) / E_ref``,
    scales ``M_cb`` and ``inertia_kg_m2`` by ``rho / rho_ref``, and updates
    ``fixed_interface_freqs_hz`` by ``sqrt(scale_k / scale_m)``.
    For multi-material assets, only ``stiffness_mult`` (and printed-subpart ``print_settings``
    scaling when provided) is applied to ``K_cb`` and ``K_bb``.
    When ``use_braced_port=True`` and the asset stores a braced-port superelement variant
    (e.g. ``microwaved_bowden`` with its two lower Ti bottom-brace screws active on Port 1),
    that variant's boundary stiffness, mass, and subpart recovery operators are returned.
    """
    raw = _read_raw_bundle(category, asset_id)
    if raw is None:
        return None

    braced_active = bool(use_braced_port and raw.braced_variant is not None)
    raw_K_cb = raw.braced_variant.K_cb if braced_active else raw.K_cb
    raw_M_cb = raw.braced_variant.M_cb if braced_active else raw.M_cb
    raw_K_bb = raw.braced_variant.K_bb if braced_active else raw.K_bb
    raw_freqs = raw.braced_variant.fixed_interface_freqs_hz if braced_active else raw.fixed_interface_freqs_hz
    raw_subpart_rec = (
        raw.braced_variant.subpart_recovery
        if braced_active and raw.braced_variant.subpart_recovery is not None
        else raw.subpart_recovery
    )

    manifest = _manifest_with_visual_url(raw.manifest, category, asset_id, has_superelement=True)
    if braced_active:
        if isinstance(manifest.get("braced_port_stiffness_n_per_mm"), dict):
            manifest["port_stiffness_n_per_mm"] = dict(manifest["braced_port_stiffness_n_per_mm"])
        if isinstance(manifest.get("braced_port_rot_stiffness_nm_per_rad"), dict):
            manifest["port_rot_stiffness_nm_per_rad"] = dict(manifest["braced_port_rot_stiffness_nm_per_rad"])
        manifest["braced_port_active"] = True
    scale_k = float(stiffness_mult)
    scale_m = 1.0

    is_multi = bool(manifest.get("is_multi_material", False))
    if material_id is not None and not is_multi:
        mat = get_material(material_id)
        e_ref = float(manifest["reference_youngs_modulus_pa"])
        rho_ref = float(manifest["reference_density_kg_m3"])
        e_eff = float(mat.effective_modulus_pa(float(chamber_temp_c)))
        scale_k *= e_eff / max(e_ref, 1e-12)
        scale_m *= float(mat.density_kg_m3) / max(rho_ref, 1e-12)
        if category == "gantry_brackets" and bool(mat.is_printed_polymer):
            kd = gantry_bracket_polymer_knockdown(
                material_id,
                chamber_temp_c=float(chamber_temp_c),
                reference_is_fdm=bool(manifest.get("is_fdm_anisotropic", False)),
                reference_material_id=str(manifest.get("reference_material_id") or "") or None,
                explicit_joints=is_explicit_joint_asset(manifest),
            )
            scale_k *= float(kd["total_stiffness_factor"])
            manifest["polymer_knockdown_applied"] = kd

    subpart_scale_k_arr: np.ndarray | None = None
    subpart_scale_m_arr: np.ndarray | None = None
    if print_settings is not None or subpart_print_settings:
        from printsim.fea.print_structure import (
            print_settings_from_manifest,
            print_settings_scale_factors,
        )

        ref_ps = print_settings_from_manifest(manifest)
        char_t = (
            float(characteristic_thickness_m)
            if characteristic_thickness_m is not None
            else _CATEGORY_CHAR_THICKNESS_M.get(category, 0.008)
        )
        eff_mat_id = material_id or str(manifest.get("reference_material_id") or "")
        sp_map = subpart_print_settings or {}

        if raw_subpart_rec is not None and len(raw_subpart_rec.names) > 0:
            n_sp = len(raw_subpart_rec.names)
            sp_sk = np.full(n_sp, scale_k, dtype=np.float64)
            sp_sm = np.full(n_sp, scale_m, dtype=np.float64)
            ps_k_vec = np.ones(n_sp, dtype=np.float64)
            ps_m_vec = np.ones(n_sp, dtype=np.float64)
            any_printed = False
            for i, (sp_name, sp_mat) in enumerate(
                zip(raw_subpart_rec.names, raw_subpart_rec.materials)
            ):
                mat_check = eff_mat_id if (not is_multi and eff_mat_id) else (sp_mat or eff_mat_id)
                if not _is_printed_material_id(mat_check):
                    continue
                target_sp = sp_map.get(sp_name) or sp_map.get(f"cad_th_{sp_name}") or print_settings
                if target_sp is None:
                    continue
                any_printed = True
                pk, pm = print_settings_scale_factors(target_sp, ref_ps, char_t)
                ps_k_vec[i] = pk
                ps_m_vec[i] = pm
                sp_sk[i] *= pk
                sp_sm[i] *= pm

            if any_printed:
                masses = np.maximum(raw_subpart_rec.mass_kg, 0.0)
                m_tot = float(np.sum(masses))
                k_traces = np.array(
                    [max(0.0, float(np.trace(raw_subpart_rec.K_bb[i, 6:9, 6:9]))) for i in range(n_sp)],
                    dtype=np.float64,
                )
                k_tot = float(np.sum(k_traces))
                eff_ps_m = float(np.sum(masses * ps_m_vec) / m_tot) if m_tot > 1e-12 else float(np.mean(ps_m_vec))
                eff_ps_k = float(np.sum(k_traces * ps_k_vec) / k_tot) if k_tot > 1e-12 else eff_ps_m
                scale_k *= eff_ps_k
                scale_m *= eff_ps_m
                subpart_scale_k_arr = sp_sk
                subpart_scale_m_arr = sp_sm
                rep_ps = print_settings or next(iter(sp_map.values()), ref_ps)
                manifest["print_settings_applied"] = {
                    "walls": int(rep_ps.walls),
                    "top_bottom_layers": int(rep_ps.top_bottom_layers),
                    "infill_pct": round(float(rep_ps.infill_fraction) * 100.0, 1),
                    "line_width_mm": round(float(rep_ps.line_width_m) * 1e3, 3),
                    "layer_height_mm": round(float(rep_ps.layer_height_m) * 1e3, 3),
                    "characteristic_thickness_mm": round(char_t * 1e3, 2),
                    "scale_k": round(eff_ps_k, 5),
                    "scale_m": round(eff_ps_m, 5),
                }
        elif print_settings is not None and _is_printed_material_id(eff_mat_id):
            ps_k, ps_m = print_settings_scale_factors(print_settings, ref_ps, char_t)
            scale_k *= ps_k
            scale_m *= ps_m
            manifest["print_settings_applied"] = {
                "walls": int(print_settings.walls),
                "top_bottom_layers": int(print_settings.top_bottom_layers),
                "infill_pct": round(float(print_settings.infill_fraction) * 100.0, 1),
                "line_width_mm": round(float(print_settings.line_width_m) * 1e3, 3),
                "layer_height_mm": round(float(print_settings.layer_height_m) * 1e3, 3),
                "characteristic_thickness_mm": round(char_t * 1e3, 2),
                "scale_k": round(ps_k, 5),
                "scale_m": round(ps_m, 5),
            }

    K_cb = raw_K_cb * scale_k
    K_bb = raw_K_bb * scale_k
    M_cb = raw_M_cb * scale_m
    inertia = raw.inertia_kg_m2 * scale_m
    freq_scale = math.sqrt(max(scale_k, 0.0) / max(scale_m, 1e-18))
    freqs = [f * freq_scale for f in raw_freqs]

    if raw_subpart_rec is None:
        subpart_rec = None
    elif subpart_scale_k_arr is not None and subpart_scale_m_arr is not None:
        subpart_rec = raw_subpart_rec.scaled_per_subpart(
            subpart_scale_k_arr, subpart_scale_m_arr
        )
    else:
        subpart_rec = raw_subpart_rec.scaled(scale_k, scale_m)

    return LoadedHardwareAsset(
        category=category,
        asset_id=asset_id,
        manifest=manifest,
        K_cb=K_cb,
        M_cb=M_cb,
        K_bb=K_bb,
        port_coords_m=raw.port_coords_m.copy(),
        fixed_interface_freqs_hz=freqs,
        com_m=raw.com_m.copy(),
        inertia_kg_m2=inertia,
        visual_glb_path=raw.visual_glb_path,
        stiffness_scale_applied=scale_k,
        mass_scale_applied=scale_m,
        subpart_recovery=subpart_rec,
        braced_port_active=braced_active,
    )


load_hardware_asset = load_superelement
