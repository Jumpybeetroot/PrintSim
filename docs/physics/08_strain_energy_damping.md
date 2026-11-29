# 08 — Modal Damping From Strain-Energy Shares and Measured Loss Factors

Scope: a per-mode damping budget built from measured component loss factors, reported beside the
calibrated frame damping ratio. Code: `fea/strain_energy_damping.py`, wired into `fea/modal.py`.
Tests: `tests/test_strain_energy_damping.py`. Data: six PrintDB reference records (section 3).

## 1. What it computes

For every reported mode the modal strain energy (MSE) method gives the loss factor as the
strain-energy-weighted mean of the loss factors of the parts that deform:

$$
\eta_{mode} = \frac{\sum_e \eta_e\,U_e}{\sum_e U_e}, \qquad U_e = \phi_e^T K_e\,\phi_e, \qquad \zeta = \eta/2
$$

`K_e` are the element blocks already held by the shared `GlobalSystem` (beams, MITC4 shells,
6-DOF springs, CAD superelements) and `phi` is the full mode vector. Nothing is re-assembled and
no shared array is modified.

Each `eta_e` is a **measured** value from PrintDB. A part with no measurement contributes zero and
its strain-energy share is reported as *uncovered*. The output is therefore the damping
**accounted for** by measured sources, with a low/high range. It is not a prediction of total
damping, and it does **not** replace `frame_damping_ratio`: input-shaper results still use the
calibrated value (section 5).

## 2. Beam elements are split by strain type

A beam's stiffness is uncoupled in its local frame, so `K_loc = T K_e T^T` separates exactly into
four blocks and the element energy into four parts:

| Part | Local DOFs | Used for |
| :--- | :--- | :--- |
| Axial | `u` at both ends | aluminium axial/torsion range |
| Torsion | `th_x` at both ends | aluminium axial/torsion range; carbon fibre torsion is uncovered |
| Bending about local z | `v`, `th_z` | Zener model across the section **width** |
| Bending about local y | `w`, `th_y` | Zener model across the section **height** |

The parts are rescaled to sum to the element energy exactly.

### Zener thermoelastic loss (aluminium bending)

$$
\eta(f) = \Delta\,\frac{f/f_Z}{1+(f/f_Z)^2}, \qquad \Delta = \frac{\alpha^2 E\,T}{\rho\,c_p}, \qquad f_Z = \frac{\pi k}{2\rho c_p h^2}
$$

`h` is the section depth in the bending direction: in global bending of a hollow extrusion the two
flanges are each at uniform strain, so heat has to cross the whole section, not one wall. For a
20 mm section `f_Z` is about 0.3 Hz, which puts every printer mode far above the peak, where the
loss falls to the measured non-bending floor (about 3e-5). Thermal constants come from the
`MATERIAL_CATALOG` entry, never from the member's effective material: the builder gives massless
links a density of 0.001 kg/m^3, which would inflate `Delta` by six orders of magnitude.

Check against measurement (NASA TM-104626 Table 3.4, 6061-T6, 1.592 mm, 22 C, vacuum), using the
catalog constants for `aluminum_6061_t6`:

| Frequency (Hz) | Measured loss factor | Model | Error |
| ---: | ---: | ---: | ---: |
| 124.7 | 14.9e-4 | 14.4e-4 | -3.5 % |
| 343.8 | 5.95e-4 | 5.74e-4 | -3.6 % |
| 673.5 | 3.10e-4 | 2.96e-4 | -4.4 % |

## 3. Loss-factor table

Every number is read from PrintDB through `get_reference_constant`, with the same value baked in
as the offline / browser fallback (`test_fallback_constants_match_printdb_when_available`).

| Part | Loss factor (low - high) | Basis | PrintDB record |
| :--- | :--- | :--- | :--- |
| Aluminium, bending | Zener(f, depth), floor 3e-5 | measured (solid bar) / extrapolated (hollow extrusion) | `references/materials_mechanics/aluminium-thermoelastic-zener-damping` |
| Aluminium, axial and torsion | 1e-4 - 1e-3 | extrapolated (order of magnitude, no conditions stated) | same |
| Aluminium panels | 3e-5 - Zener(f, thickness) | extrapolated | same |
| Carbon fibre, bending and axial | 0.0017 - 0.0028 (0.0118 for woven or 45 degree tube) | extrapolated (flat laminate beams in air) | `references/materials_mechanics/cfrp-laminate-flexural-loss-factor` |
| Printed ABS | 0.0114 - 0.065 | extrapolated (DMA at 1-3 Hz, 20-40 C) | `references/materials_mechanics/fdm-polymer-dma-loss-factor` |
| Printed PLA / PETG / ASA / PA | 0.03 / 0.02 / 0.03 / 0.05 - 0.075 | extrapolated | same |
| Rail carriage contacts | 0.006 - 0.031 (2 x dry damping ratio) | extrapolated (size 25 guide, no grease) | `references/dynamics/linear-ball-guide-damping-ratio` |
| Sorbothane feet | 0.57 - 0.65 | extrapolated | `references/dynamics/elastomer-loss-factor-frequency-temperature` |
| Bolted joints, panel and brace fasteners | none | no per-joint loss measured | `references/dynamics/bolted-joint-microslip-damping` |
| Printed PA-CF, PET-CF, PPA-CF, PPS-CF, PC-PBT-GF | none | no DMA of printed specimens | — |
| Steel, titanium, SLM metals, acrylic / PC / ACM panels, bed mounts, Z drive, rubber feet, multi-material CAD parts | none | no measurement in PrintDB | — |

Basis tiers: `measured` (used inside its tested conditions), `extrapolated` (a measured value
used outside its tested frequency, temperature, size or section), `none` (contributes zero).
A printed part hotter than the temperature up to which its tan delta stays flat keeps the value
and says so in its note.

The two ABS sources disagree by a factor of five (0.0114 at 1 Hz, 0.055-0.065 at 3 Hz), so they
are kept as the low and high bound.

## 4. Output

Per mode, `modal_fea.modes[i].damping_budget`:

| Field | Meaning |
| :--- | :--- |
| `accounted_damping_ratio_low` / `_high` | damping ratio (fraction of critical) from measured sources |
| `accounted_loss_factor_low` / `_high` | the same as a loss factor (2 x damping ratio) |
| `measured_strain_share_pct`, `extrapolated_strain_share_pct`, `uncovered_strain_share_pct` | strain energy behind each basis tier; they sum to 100 |
| `contributors[]` | per source: `id`, `label`, `basis`, `strain_share_pct`, `loss_factor_low/high`, `damping_ratio_low/high`, `reference_id`, `note` |

`modal_fea.strain_energy_damping` repeats the budget of the primary limiting mode and adds
`mode_number`, `frequency_hz`, `calibrated_frame_damping_ratio` and
`accounted_share_of_calibrated_low_pct` / `_high_pct`.

## 5. What the numbers say

Primary limiting mode of the reference builds (2026-11-29):

| Example | Mode (Hz) | Accounted damping ratio | Calibrated frame ratio | Uncovered strain energy | Largest uncovered part |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `corexy_voron_style` | 44.5 | 0.009 - 0.045 % | 4.6 % | 46.5 % | panel and brace fasteners (40 %) |
| `voron_trident_300` | 44.4 | 0.016 - 0.087 % | 4.6 % | 42.3 % | panel and brace fasteners (26 %) |
| `ratrig_vcore31_300` | 59.8 | 0.011 - 0.058 % | 4.4 % | 4.7 % | bed mounts and Z guides (4 %) |
| `corexy_awd_300` | 216.1 | 0.075 - 0.448 % | 3.9 % | 23.2 % | carbon fibre torsion (12 %) |
| `monolith_sheet_metal_v2` | 230.8 | 0.027 - 0.165 % | 4.3 % | 63.7 % | bolted joints (59 %) |
| `vzbot_330_awd` | 74.4 | 0.001 - 0.008 % | 4.7 % | 82.3 % | bed mounts and Z guides (40 %) |
| `cartesian_bedslinger` | 138.4 | 0.002 - 0.009 % | 4.6 % | 3.2 % | steel rods (2 %) |

Measured material and contact losses account for roughly 0.02 to 12 % of the calibrated frame
damping (all 22 example specs). The remainder has to come from sources with no usable measurement: microslip in bolted
joints and panel fasteners, which hold a quarter to two thirds of the strain energy on enclosed
frames, plus air, cables and whatever the frame stands on. Belts and motors are outside this
budget altogether; they enter at the drive-axis level in `_recommend_shaper`.

That is why the budget is a diagnostic and the shaper path is unchanged. Swapping the calibrated
`frame_damping_ratio` for the accounted value would cut frame damping by one to two orders of
magnitude and move every prediction that the real-machine shaper benchmark holds in place.

## 6. Limits

- Uncovered parts count as zero, so the budget is a floor on structural damping from the sources
  that have been measured, not an upper or lower bound on the real total.
- Nothing in the table was measured at 20-200 Hz and 50-70 C together; polymer values are 1-3 Hz
  DMA and the rail value is a dry size 25 guide.
- Joint damping rises with amplitude (energy per cycle follows force^2.4 to ^2.9 in the Sandia
  tests), so even a measured per-joint value would need a reference amplitude.
- A CAD superelement is treated as one material; screws and joints inside it are counted at the
  polymer value.
- The closest route to a per-joint loss factor is the Orion M4 beam (damping ratio 0.29 % loose to
  0.14 % tight): it needs the joint's strain-energy share in that beam, which the source does not
  give.
