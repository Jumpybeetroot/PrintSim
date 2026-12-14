# PrintSim Physics Audit 02: Modal FEA, Analytical Adjoint / Fox–Kapoor Sensitivities, RCSA / LM-FBS & Klipper Input Shapers

**Audit Scope (Read-Only):**
- `src/printsim/fea/modal.py`
- `src/printsim/fea/sensitivity.py`
- `src/printsim/fea/rcsa.py`
- `src/printsim/fea/klipper_shaper.py`

**Executive Summary:** PrintSim's structural dynamics core rests on sound first-principles formulations: exact 12-DOF/24-DOF generalized modal eigenanalysis, exact static adjoint and Fox–Kapoor (1968) eigenvalue sensitivities (verified to $\le 0.03\%$ against $\pm 0.1\%$ central finite differences and $0.0000\%$ on Euler sum identities), an exact state-space/transfer-matrix Timoshenko free–free beam receptance and LM-FBS coupler (static cantilever error $0.00005\%$, exact reciprocity $0.00$), and Klipper-exact `shaper_defs.py` / `shaper_calibrate.py` mathematics.

The audit identified **1 Critical Bug**, **9 Moderate Issues**, and **7 Minor Limitations**:
- **Resolved Bug (`rcsa.py:439`, fixed prior to 2026-12-05):** Carriage rotational damping in `Y_car[:, 1, 1]` previously multiplied $2\zeta_f\sqrt{k_{\text{rot}} J_{\text{car}}}$ by dimensionless $\omega/\omega_0$ instead of $\omega$ ($\text{rad/s}$); it now multiplies by $\omega$ directly, and metal substructure / bolted-joint J1–J2 damping ratios are hydrated from `modal_damping.LOSS_FACTOR_TABLE` (`rcsa_substructure_damping_ratio`, `rcsa_bolted_joint_damping_ratio`).
- **Top Moderate Issues:**
  1. `sensitivity.py:92, 114` & `modal.py:461`: Dense `scipy.linalg.eigh(K_ff, M_ff)` Cholesky-factorizes ill-conditioned $M_{ff}$ ($\kappa(M_{ff}) \approx 7.1\times 10^{11}$ from `m_floor = 1e-12`), causing $10^{-4}$–$10^{-3}\,\text{Hz}$ eigenvalue jitter on all presets with $n_{\text{free}} \le 500$.
  2. `sensitivity.py:825–834, 1039–1042`: Panel bay `stiffness_sens_hz` and `du_rel_dlnE_m` fold perimeter CBUSH fastener springs into `bay_acc` (+172% to +194% above shell-only $E$-sensitivity), and `hz_per_100g` assumes linear $t^1$ scaling instead of cubic $t^3$ plate bending (+322.6% error vs thickness FD).
  3. `sensitivity.py:125–149`: `_dailey_subspace_vector` performs fixed excitation-aligned subspace projection rather than Dailey (1989) $r\times r$ interaction-matrix eigenvalue splitting.
  4. `modal.py:485–488` & `sensitivity.py:487–490`: Bedslinger `fy_exc` applies a $2\,\text{N}$ dipole ($+1\,\text{N}$ on toolhead CoG, $-1\,\text{N}$ on bed) instead of a unit bed inertial load.
  5. `modal.py:614–618`: Subsystem KE shares use $\boldsymbol{\phi}_S^T(M_{ff}\boldsymbol{\phi})_S$, which is not guaranteed non-negative under consistent beam mass cross-terms and differs from `ke_panel` ($\boldsymbol{\phi}_p^T M_{ff}\boldsymbol{\phi}_p$).
  6. `modal.py:900–924`: `print_impact_score` normalizes purely relatively (`c_k / c_max` over only the first `k_ret` modes), assigning `100.0` ("critical") to every printer with any mode $\le 140\,\text{Hz}$ regardless of absolute stiffness.
  7. `sensitivity.py:952–954, 1080–1085`: Negative `"modal"` lens heat scores use different normalization denominators for structural elements (`max_neg_xy_net`) vs lumped masses (`max_mass_pen`).
  8. `klipper_shaper.py:105–158`: `get_shaper_pulses` returns unnormalized amplitudes ($\sum A_i \neq 1$) for the 5 stock Klipper shapers (`ZV`–`3HUMP_EI`) but unit-normalized amplitudes ($\sum A_i = 1$) for `NONE`, `ZVDD`, `SMOOTH_ZV`, `SMOOTH_EI`.
  9. `klipper_shaper.py:508, 589–591`: `_fit_single_shaper` evaluates a single damping ratio ($\zeta=0.10$) instead of Klipper's 3-damping worst-case envelope $[0.075, 0.10, 0.15]$, and searches only $[0.7 f_{\text{pk}}, 1.35 f_{\text{pk}}]$ instead of the full spectrum.

---

## 1. 3D Modal FEA & Structural Receptance (`src/printsim/fea/modal.py`)

### 1.1 Governing Equations & Assumptions

#### Generalized Eigenproblem (`modal.py:409–461`)
After applying Dirichlet boundary conditions (removing `fixed` 6-DOF and `pinned` 3-DOF constraints), the free-DOF structural stiffness $K_{ff} \in \mathbb{R}^{n_f \times n_f}$ and mass $M_{ff} \in \mathbb{R}^{n_f \times n_f}$ matrices are explicitly symmetrized:
$$K_{ff} \leftarrow \tfrac{1}{2}(K_{ff} + K_{ff}^T), \qquad M_{ff} \leftarrow \tfrac{1}{2}(M_{ff} + M_{ff}^T)$$
To prevent singular $M_{ff}$ on zero-mass rotational or massless virtual-link DOFs (`toolhead_mount`, `nozzle_stem`, `bed_arm_*`), a diagonal mass floor is added (`modal.py:420–422`):
$$m_{\text{floor}} = \max\!\left(10^{-12}\max_i M_{ff,ii},\; 10^{-12}\,\text{kg}\right), \qquad M_{ff} \leftarrow M_{ff} + \operatorname{diag}\!\left(\mathbb{1}[M_{ff,ii} < m_{\text{floor}}]\,m_{\text{floor}}\right)$$
The undamped free-vibration eigenproblem is:
$$K_{ff}\boldsymbol{\phi}_k = \lambda_k M_{ff}\boldsymbol{\phi}_k, \qquad \lambda_k = \omega_k^2 = (2\pi f_k)^2, \qquad m_{\text{gen},k} = \boldsymbol{\phi}_k^T M_{ff}\boldsymbol{\phi}_k$$
- For $n_f > 250$ (`modal.py:438–457`), the lowest $k_{\text{scan}}$ modes (`56` with panels, `max(num_modes, 16)` without) are extracted via ARPACK shift-invert Lanczos (`scipy.sparse.linalg.eigsh`) at $\sigma = 0$ with `OPinv = splu(K_ff).solve`, solving $K_{ff}^{-1} M_{ff}\boldsymbol{\phi}_k = \mu_k \boldsymbol{\phi}_k$ for largest $|\mu_k| = 1/\lambda_k$.
- For $n_f \le 250$ (or `RuntimeError` fallback, `modal.py:459–461`), `scipy.linalg.eigh(K_ff, M_ff, subset_by_index=[0, k_scan-1])` is used.

**Conditioning Assessment:** Because $m_{\text{floor}} = 10^{-12}$ and MITC4 shell drilling inertia $I_{\theta_z} = 10^{-6}\cdot\tfrac{1}{12}m_n t^2 \sim 10^{-12}$, $M_{ff}$ is severely ill-conditioned ($\kappa(M_{ff}) = 7.14\times 10^{11}$ on `corexy_voron_style.yaml`), whereas $K_{ff}$ is well-conditioned ($\kappa(K_{ff}) = 7.50\times 10^6$). Shift-invert `eigsh` LU-factorizes $K_{ff}$ and is accurate to machine precision, whereas dense `eigh(K_ff, M_ff)` Cholesky-factorizes $M_{ff}$ and loses 5–6 significant digits on eigenvalue differences (Section 2.2). On `corexy_voron_style.yaml` ($n_f=372$), `eigsh` and `eigh` agree to $1.80\times 10^{-5}\,\text{Hz}$ on mode 1 ($92.8294\,\text{Hz}$).

#### Modal Compliance / DC Receptance & Units (`modal.py:480–503, 661–703`)
For axis $a \in \{X, Y\}$, let $\hat{\mathbf{f}}_a$ be the unit inertial excitation pattern (dimensionless force distribution, $\sum_i \hat{f}_{a,i} = 1$ for CoreXY/Delta) and $\mathbf{c}_a^{\text{noz}} = \mathbf{e}_{\text{noz},a} - \mathbf{e}_{\text{bed},a}$, $\mathbf{c}_a^{\text{car}} = \mathbf{e}_{\text{th},a} - \mathbf{e}_{\text{bed},a}$. Each mode's signed static compliance contribution is:
$$C_{k,a}^{\text{noz}} = \frac{(\mathbf{c}_a^{\text{noz}\,T}\boldsymbol{\phi}_k)(\boldsymbol{\phi}_k^T \hat{\mathbf{f}}_a)}{m_{\text{gen},k}\,\omega_k^2}, \qquad R_{k,a} = \left|C_{k,a}^{\text{noz}}\right|$$
**Dimensional Check:** For arbitrary eigenvector scaling $[u]$:
$$\left[C_{k,a}^{\text{noz}}\right] = \frac{[u]\cdot [u]}{([u]^2\cdot\text{kg})\cdot \text{s}^{-2}} = \frac{1}{\text{kg}\cdot\text{s}^{-2}} = \frac{\text{m}}{\text{N}}$$
By the spectral expansion $K_{ff}^{-1} = \sum_{k=1}^{n_f} \frac{\boldsymbol{\phi}_k\boldsymbol{\phi}_k^T}{m_{\text{gen},k}\omega_k^2}$, $\sum_{k=1}^{n_f} C_{k,a}^{\text{noz}} = \mathbf{c}_a^{\text{noz}\,T} K_{ff}^{-1}\hat{\mathbf{f}}_a$ is exact static compliance in $\text{m/N}$.

**Bedslinger Y-Excitation Issue (`modal.py:485–488`):** For `cartesian_bedslinger`, `fy_exc` sets `+1.0` at `cog_idx` and `-1.0` at `bed_idx` ($\|\hat{\mathbf{f}}_y\|_1 = 2$). Physically, only the heated bed accelerates along Y; its belt reaction enters the base frame, not the stationary Z-portal toolhead. Putting $+1\,\text{N}$ on `cog_idx` artificially excites portal fore-aft bending in Y-receptance and inflates Y compliance relative to unit-force scaling.

#### Signed Rayleigh Carriage-to-Nozzle Compliance Ratio & Series Drive Coupling (`modal.py:206–208, 937–996`)
Carriage effective structural frequency is computed via a compliance-weighted harmonic mean (`modal.py:948–959`):
$$w_k = \frac{R_k}{f_k^2}, \qquad f_{\text{car},a} = \left(\frac{\sum_{k \in \mathcal{S}} w_k / f_k^2}{\sum_{k \in \mathcal{S}} w_k}\right)^{-1/2}$$
where $\mathcal{S} = \{k : w_k \ge 0.01 \max_j w_j\}$. Because $R_k \propto 1/f_k^2$, $w_k \propto 1/f_k^4$ (an effective $1/f_k^6$ weighting on modal residue $|(\mathbf{c}^T\boldsymbol{\phi}_k)(\boldsymbol{\phi}_k^T\hat{\mathbf{f}})|/m_{\text{gen},k}$), which heavily prioritizes the lowest significant mode. Nozzle overhang compliance is then folded in via the truncated signed modal compliance sum ratio (`modal.py:990–994`):
$$\rho_a = \max\!\left(1.0,\; \frac{\left|\sum_{k=1}^{k_{\text{scan}}} C_{k,a}^{\text{noz}}\right|}{\max\!\left(\left|\sum_{k=1}^{k_{\text{scan}}} C_{k,a}^{\text{car}}\right|,\, 10^{-18}\right)}\right), \qquad f_{\text{struct},a} = \frac{f_{\text{car},a}}{\sqrt{\rho_a}}$$
Finally, structural compliance is combined in series (Dunkerley's formula) with belt, motor, and bracket drive resonances (`modal.py:167–208`):
$$\frac{1}{f_{\text{eff},a}^2} = \frac{1}{f_{\text{struct},a}^2} + \frac{1}{f_{\text{belt},a}^2} + \frac{1}{f_{\text{motor},a}^2} + \frac{1}{f_{\text{bracket},a}^2}, \qquad s_i = \frac{1/f_i^2}{\sum_j 1/f_j^2}$$

**Numerical Truncation Check:**
- Paneled Voron 2.4 (`k_scan = 56`): $\sum C_{k,X}^{\text{noz}} = 1.8336\times 10^{-6}\,\text{m/N}$ vs exact $\mathbf{c}_X^T K^{-1}\hat{\mathbf{f}}_X = 1.8428\times 10^{-6}\,\text{m/N}$ ($-0.50\%$ error); $\rho_X = 1.5614$ vs exact $1.5721$ ($-0.68\%$).
- Open-frame CoreXY (`k_scan = 16`): nozzle sum error $+0.73\%$, carriage error $+0.06\%$, $\rho_X = 1.2754$ vs exact $1.2669$ ($+0.67\%$).

#### Subsystem Kinetic Energy Shares (`modal.py:576–577, 614–618, 746–759`)
Panel KE fraction uses the block quadratic form:
$$T_{\text{panel}} = \frac{\boldsymbol{\phi}_p^T M_{ff} \boldsymbol{\phi}_p}{m_{\text{gen}}}$$
which is exact because panel shell nodes only attach to the frame via massless CBUSH springs ($M_{p,\neg p} = 0$). However, the four structural subsystem shares (`frame`, `gantry`, `toolhead`, `bed`) use the row-partitioned form:
$$\tilde{T}_\alpha = \frac{\max\!\left(0,\; \boldsymbol{\phi}_{S_\alpha}^T (M_{ff}\boldsymbol{\phi})_{S_\alpha} / m_{\text{gen}}\right)}{\max(1 - T_{\text{panel}}, 10^{-6})}$$
Because `beam3d.py` uses a **consistent** 12×12 beam mass matrix (containing negative off-diagonal translation-rotation coupling entries $-13L$, $-3L^2$), any beam bridging two different node roles (`frame`–`gantry` Y-rails, `gantry`–`toolhead` X-gantry, `frame`–`bed` arms) introduces cross-terms $\boldsymbol{\phi}_{S_\alpha}^T M_{S_\alpha, S_\beta}\boldsymbol{\phi}_{S_\beta}$ that are **not guaranteed non-negative**. Although all four audited YAML presets had 0 negative hits in the scanned low modes (due to dominant lumped nodal masses), out-of-phase higher bending modes can go negative and clip to `0.0`. Furthermore, `_classify_mode_diagnosis` (`modal.py:781–795`) consumes un-renormalized $\tilde{T}_\alpha$, whereas `ModeShape.subsystem_share_pct` (`modal.py:756–759`) renormalizes them to $100\%$.

#### Mode Labels: Panel Drum & Nozzle Pitch-Twist (`_panel_drum_frequency_hz`, `_toolhead_tilt_frequency_hz`)
`panel_drum_freq_hz` and `nozzle_pitch_twist_freq_hz` each name one resonance out of the scanned modes. Both used to be the first mode in frequency order that passed a set of mode-shape thresholds (nozzle amplitude, whip ratio, panel kinetic share). That fails in two ways. Where two modes sit closer than their damping bandwidth the eigensolver returns mixtures of them, so neither passes and the label lands on the next candidate (the drum label read 321 Hz instead of 126 Hz at 5.05–5.15 mm aluminium on the Monolith AWD). And a threshold on a shape ratio switches modes when a stiffness or mass change moves the ratio across it (the pitch-twist label read 223 / 215 / 130 / 125 / 174 Hz for a 30 / 45 / 60 / 90 / 120 g hotend). Both labels are now defined by a physical share, computed from the modes already solved (about 1 ms, no extra solve).

**Unresolved band.** Two resonances closer than the half-power bandwidth $2\zeta f$ form one peak in any damped response. For a centre mode $c$ the band is $W_c = \{k : |f_k - f_c| \le 2\zeta f_c\}$ with $\zeta$ the frame modal damping ratio. A label is always read from a band as a whole.

**Panel drum.** With mass-normalised modes the time-averaged mechanical energy of mode $k$ is split equally between kinetic and strain energy. The share of it that sits in the panel shells is
$$e_k = \tfrac{1}{2}\left(\boldsymbol{\phi}_{k,p}^T (M\boldsymbol{\phi}_k)_p + \frac{1}{\lambda_k}\sum_{e \in \text{shells}} \boldsymbol{\phi}_{k,e}^T K_e \boldsymbol{\phi}_{k,e}\right).$$
Both terms are needed. Panels riding on a frame-sway mode carry kinetic energy with almost no shell strain ($e \approx 0.2$), panels bouncing as rigid masses on the extrusions likewise ($e \approx 0.45$ for the 321 Hz mode above), and a true drum mode has $e \approx 0.85$–$0.99$ (the rest is in the fasteners and the extrusion edges). Inside a band the same quantity is an operator $D_{jk} = \tfrac12\left(T_{jk} + U_{jk}/\sqrt{\lambda_j\lambda_k}\right)$. Its eigenvectors with eigenvalue above $\tfrac12$ are the combinations of the band's modes that hold most of their energy in the panels; the Rayleigh–Ritz values of $\Lambda_W$ on that subspace are their frequencies. A band's answer is accepted only if it lies within $\zeta f_c$ of the band centre, so that every mode it could be mixed with was inside the band. The label is the lowest accepted frequency, and 0 when the scan holds no panel-dominated resonance. For two modes tuned to the same frequency and weakly coupled the result is the uncoupled panel frequency (`tests/test_modal_mode_labels.py`).

**Nozzle pitch-twist.** The nozzle swings relative to the carriage when the toolhead assembly rotates about a horizontal axis: pitch about X (the beam axis on a gantry printer), roll about Y. For each axis $\mathbf{r}$ is the rigid rotation of all toolhead nodes (carriage, body, hotend, nozzle) about their centre of mass, obtained by projecting the three rigid translations out of a rotation about any point in the $M$ inner product. A mode in which the toolhead only translates with the gantry therefore scores exactly zero. Mode $k$ carries the share
$$g_k = \frac{(\boldsymbol{\phi}_k^T M \mathbf{r})^2}{\mathbf{r}^T M \mathbf{r}}, \qquad \sum_k g_k = 1$$
of the toolhead's tilt inertia (its modal effective inertia) and contributes $g_k/\lambda_k$ to the static tilt compliance, which is also its peak height in the tilt receptance at equal damping. The pitch-twist mode is the tallest of those peaks, $k^\ast = \arg\max_k g_k/\lambda_k$, and the reported frequency is the Rayleigh quotient of the projection of $\mathbf{r}$ onto its band,
$$\lambda^\ast = \frac{\sum_{k \in W_{k^\ast}} g_k \lambda_k}{\sum_{k \in W_{k^\ast}} g_k}.$$
An axis is used only if the scan proves the peak: the modes above the scanned band hold $1 - \sum g_k$ of the inertia at eigenvalues above $\lambda_{\max}$, so none of them can exceed $(1-\sum g_k)/\lambda_{\max}$, and a peak below that bound is discarded (a stiff mount moves the roll resonance above the scan). Mount modes (more than half their strain energy in the feet or suspension lines) rotate the toolhead with the whole printer and are not candidates. The label is the lower of the pitch and roll answers; if neither axis is resolved it falls back to the lower structural shaper frequency, as before.

Checks: a rigid body on six springs returns $\sqrt{k_{\theta}/I}$; a body pinned at an offset returns $\sqrt{k_\theta/(I_{cm} + m d^2)}$; a tilt mode tuned onto another mode returns the uncoupled frequency; the drum label rises in equal steps through the 126 Hz crossing; the pitch-twist label falls with hotend mass in 15 g steps and rises with mount and body stiffness (`tests/test_modal_mode_labels.py`, `tests/test_shell_mitc4.py`, `tests/test_z_axis_and_toolhead_stiffness.py`, `tests/test_dreadnaught_toolhead.py`).

What is still a classification: a mode whose panel energy share drifts across one half as a parameter changes stops (or starts) counting as a drum mode at that point, and the pitch-twist label moves to another resonance when that one takes over the larger tilt compliance. Both are changes in the physics the label describes. On `voron_trident_300` with bolted aluminium panels a coupled panel-and-frame mode holds 67 % of its energy in the panels at 4 mm and 49 % at 5.5 mm. It is the lowest panel-dominated mode from 4.2 mm, the label follows it (107 Hz to 119 Hz) until it drops below half just above 5.3 mm, and then moves up 14 Hz to the next panel's drum mode, still rising with thickness (`tests/test_shell_mitc4.py` benchmark 6 checks the rise at every step). 

**Reported mode list at a crossing** (`_resonance_pooled_residues`). A Z-dominant mode is left out of `modes` when its X and Y nozzle residues are both under 5 % of the largest. If a panel mode $\mathbf{d}$ with no nozzle motion is tuned onto a structural mode $\mathbf{g}$, the eigenvectors are $\sin\theta\,\mathbf{g} + \cos\theta\,\mathbf{d}$ and $\cos\theta\,\mathbf{g} - \sin\theta\,\mathbf{d}$, with residues $R_g\sin^2\theta$ and $R_g\cos^2\theta$. Their sum $R_g$ is the residue of the one structural resonance. On the Monolith AWD the 125.7 Hz gantry mode has $R_{g,Y} = 7.6\,\%$ of the largest; at 5.05 mm aluminium the hybrids held 2.6 % and 4.9 %, both were cut, and `fundamental_freq_hz` jumped to 130.0 Hz (147.8 Hz at the 3.25 mm crossing). Modes in one unresolved band whose translations over the gantry, toolhead and bed nodes have $\text{MAC} \ge 0.9$ are now one resonance, and its whole residue is counted at the member that holds the largest share; the other members keep their own, so the resonance is listed once. Where a partner falls below the MAC limit it holds almost none of $\mathbf{g}$, so nothing material is lost at that edge. Over 294 cases (22 examples at three toolhead positions, three panel materials swept 1.5–6 mm on four printers) the mode list changes in three and no shaper output or label changes. The sensitivity solver applies the same rule to its own cut.

The per-mode flag that removes isolated panel modes from the mode list and from the shaper receptance (`_eval_panel_drum_status`) keeps its amplitude conditions on purpose. They require the nozzle to be nearly still, which is what the receptance needs: a hybrid that is mostly panel by energy still carries part of $R_g$. Replacing the flag with the energy share was tried; it removed that part from the receptance and moved the Y structural frequency from 197 to 221 Hz at the crossing. `fundamental_freq_hz` remains the lowest mode that survives the reporting filters, so it follows a coupled panel-and-structure mode where one sits below the gantry mode (116.5 Hz at 3.5 mm aluminium on the Monolith AWD, back to 125 Hz by 4.25 mm).

#### Print-Impact Score (`modal.py:815, 900–924`)
For each retained mode $m \in \{1,\dots,k_{\text{ret}}\}$:
$$c_m = \frac{R_{m,X} + R_{m,Y}}{\max(f_m^2, 1)}, \qquad c_{\text{norm},m} = \frac{c_m}{\max_{j \le k_{\text{ret}}} c_j}$$
$$\text{Score}_m = \operatorname{clip}_{[0,100]}\!\left(100\sqrt{c_{\text{norm},m}}\,(0.15 + 0.85\min(1, A_{\text{noz},m}/0.30))\,\min\!\left(1, (140/f_m)^{0.6}\right) \cdot B_{\text{whip},m}\right)$$
Because $c_{\text{norm},m}$ is purely relative to the worst mode in the retained set (and $A_{\text{noz},m}$ is normalized to $\max_i \|\mathbf{u}_i\| = 1$), **every** printer with any mode $\le 140\,\text{Hz}$ and $A_{\text{noz}} \ge 0.30$ receives `100.0` ("critical") regardless of its absolute dynamic stiffness (e.g., Delta Racer modes 1–2 at $88$–$90\,\text{Hz}$ both score `100.0`; Bedslinger mode 3 at $138.4\,\text{Hz}$ scores `100.0`).

---

### 1.2 Modal Damping From the Parts (`src/printsim/fea/modal_damping.py`)

Damping is computed from the parts by the modal strain energy method (Ungar & Kerwin 1962; Johnson & Kienholz 1982). Material loss factors are cited; the joints and belt cords, which have no element-level source, are calibrated to measured printers (below). For a shape $u$ of the assembled FE model every block of the shared `GlobalSystem` (beams, MITC4 shells, fastener springs by bay, Craig–Bampton superelements) stores $U_e = \tfrac12 u_e^T K_e u_e$, and

$$
\eta = \frac{\sum_e \eta_e U_e}{\sum_e U_e}, \qquad \zeta = \frac{\eta}{2}.
$$

It is the first-order perturbation of the complex eigenvalue of $K^* = \sum_e K_e (1 + i\eta_e)$; a uniform $\eta$ gives $\zeta = \eta/2$ on every mode, and the element energies sum exactly to $\tfrac12 u^T K u$ (`tests/test_modal_damping.py`).

- **Structure** (`psd_zeta`, `modal_frame_zeta`): the shape is the deflection under the X and Y inertial load patterns (`fx_exc`, `fy_exc`), because the structure's own modes lie above the drive mode. When compliant feet or overhead suspension lines are present, each axis load blends `(1 - d_bar) F + d_bar F_ir` with exact d'Alembert inertia relief (`d_bar` = inertance-weighted mount decoupling from `solve_mount_coupled_axis`), preventing static reaction artifacts through soft bottom pads or top suspension lines. Isolators are excluded from this elastic-frame sum; their exact viscoelastic loss factor (`FastenerSpring.loss_factor_override` from `FRAME_FEET_CATALOG`, `SUSPENSION_LINE_CATALOG`, or `model_overrides.frame_feet.loss_factor`) enters every FE eigenmode's MSE damping (`_candidate_mode_zeta`, `exclude=()`), and couples into each drive axis via `compute_mount_coupled_damping`. The legacy flat catalog `feet_dd` is no longer added to `frame_damping_ratio` (only explicit user `frame_feet.damping_delta` overrides relative to baseline apply, matching `gantry_bracket.damping_delta`). Each axis's drive mode takes its own load's value (`structural_damping_by_load`, since 2026-11-30): on a CoreXY the Y load runs through corner joints, panel fasteners and bolts (64–74 % of the strain energy on the Vorons and the Siboor) far more than the X load (27–49 %).
- **Belt**: cord stretch, tooth/elastomer mesh shear and idler shafts are springs in series, so their compliance shares are their energy shares.
- **Per-mode MSE damping & provenance breakdown (2026-12-05):** `solve_modal_fea` now computes exact per-mode MSE damping $\zeta_k$ (`ModeShape.damping_ratio`) at each mode's eigenfrequency $f_k$ (evaluating Zener thermoelastic panel loss at $f_k$), eliminating the single-scalar collapse across modes. Per-mode $\zeta_k$ propagates into `synthesize_axis_psd` secondary peaks (3-tuple `(f, p, mode_zeta)`), `axis_mode_amplitudes`, `gantry_racking.py` position scans, and `signoff.py` workspace tuning residuals (with `feet_dd` stripped via `structural_psd_damping_ratio`). `ModalResult` exposes `structural_damping_{x,y}_ratio` and `damping_breakdown` (`x`/`y` component budgets, `[low, high]` bounds, `calibrated_share`, `assumed_share`), which `signoff.py` consumes directly to report `damping_uncertainty` (per-axis $\zeta$ band, 90% ring-decay distance `ring_decay_90_mm`, and `zv_boundary_crossed`), while `VirtualPrintReport` reports `ring_decay_90_mm` and `adxl_calibration.py` reports de-windowed `measured_damping_ratio_true` / `simulated_damping_ratio_true`.
- **Bracket & CoreXY FE belt-path damping (2026-12-05):** `_drive_structure_damping_breakdown` evaluates exact FE strain-energy damping along the self-equilibrated CoreXY belt-path load vector `corexy_belt_path_load_vector` when `k_bracket_n_m` comes from `fe_belt_path`, blended by series compliance share with `bracket_assembly_damping_ratio(material, chamber_temp_c, joint_compliance_share=f_j)` where metal brackets carry bolted-flange microslip $f_j = 0.10 + \max(0, 1 - f_{\text{bolt}})$ (`CNC Al 0.015 < SLM Al 0.027 < printed ABS 0.030`, eliminating bare-metal `0.00005` collapse on metal CAD superelements and lumped brackets). A user `model_overrides.gantry_bracket.damping_delta` still adds $2\,(\delta_{\text{override}} - \delta_{\text{catalog}})$ so pinning at baseline changes nothing (`gantry_bracket_catalog_damping_delta`).
- **Flush bolted panels vs. soft gaskets (2026-12-05):** `LOSS_FACTOR_TABLE["panel_bolted_flush"] = 0.13` separates preloaded flush metal/structural bolted panels from `panel_fastener = 0.30` (`clip_enclosure` closed-cell EPDM foam tape + ABS twist-clips); `continuous_strip` and `bolt_standoffs` compute compliance-weighted series MSE `loss_factor_override` strictly below `silicone_gasket (0.22)`, preserving monotonic ordering `flush bolted (0.13) < silicone (0.22) < cork (0.26) < EPDM / clip_enclosure (0.30) < PU foam (0.34)`.
- **Rail carriages:** Coulomb friction $F = S + \mu(W + F_{\text{pre}})$ per block, $\mu = 0.004$ (HIWIN GW-11-7-EN-2401-K §2.6.1), $S$ = THK RSR Table 5 maximum seal resistance (RSR7/9/12/15: 0.08 / 0.1 / 0.4 / 0.8 N). Peak-amplitude describing-function equivalence (`width_mode="peak"`) gives $\zeta_f = \zeta_{\text{other}}\,\beta/(1-\beta)$, $\beta = 4F/(\pi m a_1)$ (matching resonant carriage stroke in `NonlinearBeltDriveSpec.zeta_car` and the `LOSS_FACTOR_TABLE` calibration), while `coulomb_half_power_damping_ratio` (`width_mode="half_power"`) provides the exact cancellation-free Den Hartog harmonic-balance `-3 dB` bandwidth $\zeta_{f,\text{hp}} = \zeta_0 \frac{(4 - 2\sqrt{2})\beta/(1-\beta)}{\sqrt{1 + (4 - 2\sqrt{2})\beta/(1-\beta)} + 1}$ for dry-Coulomb FWHM diagnostics. Klipper master's slow sweep is an option, off by default (same excitation as the belt solver).
- **Calibrated** (2026-11-30, `basis: "calibrated"`): bolted joints and panel fasteners $\eta = 0.30$ (was 0.078, the old frame base $\zeta = 0.039$); belt cords $\times 1.4$ of their previous assumed values (fibreglass 0.088 → 0.123, aramid 0.104 → 0.146, steel 0.072 → 0.101) and TPU tooth elastomer 0.072 → 0.101. Fitted to the true drive-mode damping of 18 axes on 11 benchmark machines, Trident R2 held out. True damping is the printed reading corrected through Klipper's Welch window (Kaiser $\beta = 6$, 2048 samples at 3200 Hz, 1.5625 Hz bins), the 135 Hz end of its test and the reader (PrintDB `references/dynamics/drive-peak-damping-measured-vs-read`): the window widens a low-frequency peak, so a Shake&Tune reading of a true 0.05 is 1.52× the window-free $0.644\,\zeta$ at 30 Hz and 1.06× at 120 Hz. No benchmark machine runs aramid, steel cord or TPU, so those carry the fibreglass factor over. The fit is flat along a valley from (cords ×1.0, joints 0.70) to (×1.6, 0.08), mean $|\ln(\text{model}/\text{true})|$ 0.26–0.28: the data fix the total dissipation, not the joint/belt split. Joint-heavy points fit the Shake&Tune legends worse (§4.6), so the cord-heavier (×1.4, 0.30) is used. Breakdowns report this share as `calibrated_energy_share_pct`.
- **Still assumed** (kept at their previous values and flagged): round-rod bushings ($\eta = 0.078$), polycarbonate, PPA/PPS-CF, titanium, motor/driver electromagnetic damping (0.05 / 0.08), corner-joint and bed-mount increments. Cited loss factors and sources are in `LOSS_FACTOR_TABLE` and PrintDB `references/dynamics/component-loss-factors-modal-strain-energy`. Breakdowns report the extrapolated energy share, the share of the loss factor from assumed values, and a low/high range where sources disagree.
- **Result** (42-machine shaper benchmark): structural $\zeta$ 0.003–0.024 (was 0.037–0.046), primary-peak $\zeta$ median 0.049; MAPE 8.57 % → 8.66 %, 19/19 sweeps. Held out: Trident R2 measured 0.12 / 0.10–0.11, predicted 0.056 / 0.050 — the drive train still lacks dissipation (cord-level and motor/driver damping). Intrinsic single-fibre cord values (glass 0.0011, aramid 0.015; Pelisson et al. 2025) make the belt go slack in the shaker model and raise MAPE to 10.76 %; not used. A frequency-proportional (Kelvin-Voigt) cord loss factor $\eta = 0.085\,f/100\ \text{Hz}$ (Čepon, Manin & Boltežar 2011 poly-V belt, $c_A/EA$; evaluated at the linear drive-mode frequency, `FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS`, off by default) was tested on 2026-11-30 against the 46-machine benchmark, against the old 0.088 constant (before the calibration above; when on, it replaces the calibrated 0.123 and has not been re-tested against it). MAPE went from 8.24 % to 8.43 % (+0.19 pp; CoreXY 7.21 % → 7.41 %; fit MAPE 7.04 % → 7.34 %). That is inside the 0.3 pp regression gate but worse, shaper-type agreement stayed at 59 of 81 axes, and only the sweep ratio MAPE improved (3.10 % → 2.77 %). The 36–45 Hz Y drive modes of Voron 2.4 / Trident drop to belt $\zeta$ 0.015–0.018, the shaker model goes slack (duty 0.44–0.55) and predicted Y falls 4–7 Hz, so the option was not adopted (before the upper-mode change of PR #45 it was 8.37 % → 8.89 %).
- **Against measured machines** (`printsim shaper-benchmark`, `summary.damping`, gated separately): each row's damping is compared with PrintSim's predicted PSD put through the same measurement and read the same way (`damping_estimator`). The predicted PSD goes through Klipper's Welch window and the end of the pulse test first (`fea/psd_damping_reading.py`, §4.6). Shake&Tune's legend zeta is read at $P_{\max}/\sqrt2$ and converted as if that were the half-power band, so for one clean peak it prints $\sqrt{\sqrt2-1}\,\zeta = 0.644\,\zeta$ before the window (`estimate_shaketune_damping_ratio`); raw-CSV rows use the half-power band. Over 12 machines (21 axes; 3 near an unrecorded end of the test are shown, not compared), before the calibration: MAPE 28.9 %, bias −24.6 %, 18/21 axes low; measured 0.031–0.175 against predicted 0.027–0.061 (without the window: MAPE 37.6 %, bias −35.5 %). After it: MAPE 26.6 %, bias −2.5 %, 11/21 axes low, predicted 0.036–0.080. Mapped back to the resonance (20 axes) the measured mean is 0.077 and PrintSim's 0.049 → 0.068; against the corrected values of the fit (18 axes) bias −29 % → −1 %, mean $|\ln|$ 0.39 → 0.27; below 60 Hz −12 %, at or above 60 Hz +14 %. The over-damped machines run high belt tension (Tridentbert 17.8 N recorded, Nef 56.7 N; their Y axes read 1.45–1.54× the measured value mapped back): every same-machine tension sweep narrows its peak with tension, and the model's damping is flat in tension (audit B-25). The stock ~9 N builds are still wider on 8 of 13 axes, by up to 1.9× (bsmt Y 0.136 against 0.072; was 2.8×). Held-out Trident R2 (true 0.118 / 0.122): 45 % / 39 % → 60 % / 55 % of measured. Still missing: the tension dependence, the spread between machines, and HVFDesigns' Carbonara swap (measured +21 % / +43 % on X / Y as read, +25 % / +54 % mapped back; predicted +5 % / +1 %). Frequency benchmark 8.23 → 8.24 % (Tier-1 7.15 → 7.14 %, 21/21 sweeps at 2.99 %); recorded recommended shapers 22/36 → 23/36. The Shake&Tune legend comparison of §4.6 moves from RMS 1.63 to 2.11 points (guard raised to 2.15), and ZV's leftover on richardjm X / turtdev X reads 11.3 / 10.2 % against the legends' 7.5 / 4.1 % (guard raised 10 → 12 %, still under the old 0.85 cap's 12–13 %): the legends come from windowed PSDs, and the model's shaper graphs are not windowed (the window model reads damping only). Follow-up: re-fit the upper-mode height (0.15) together with the damping once the legend comparison reads the graphs through the window.

### 1.3 Carriage losses during the shaker sweep

Cable motion and pulley slip dissipate energy while the rail friction acts.
The shaker uses the same sum of direct losses (guideway and idler viscous drag,
umbilical whip and any configured pulley slip) to calculate both the resonant
stroke and the PSD width. Earlier versions included whip and slip only in the
final width, which overestimated the stroke and understated the friction loss.

With the same force, moving mass and stiffness, adding a direct damping ratio
$d$ increases the stroke-equivalent damping ratio by $d/(1-\beta)$ and the
half-power damping ratio by $d\sqrt{1+(4-2\sqrt{2})\beta/(1-\beta)}$.
Here $\beta=4F/(\pi m a_1)$ uses the excitation fundamental and the same
sliding regime as §1.2. The two increments coincide at zero friction. The
nonlinear belt solver returns only the additional broadening over its own
linear reference. The direct losses enter the final component budget once.

The paired Kalico firmware lab integrates the rail force in the time domain.
For that plant, `PlantParams.from_printer_spec(explicit_rail_friction=True)`
uses the axis damping calculated without the equivalent Coulomb width, before
applying the damping limits. It preserves viscous drag and the nonlinear
belt response at the original shaker stroke. The full width remains the
quantity used for input shaping and the default for callers that model
friction through modal damping.

[Analytical integration test](../../tests/test_shaker_dissipation.py) ·
[X-axis and damping review](../SHAPER_PHYSICS_REVIEW.md)

## 2. Analytical Adjoint Static & Fox–Kapoor Modal Sensitivities (`src/printsim/fea/sensitivity.py`)

### 2.1 Governing Equations & Derivations

#### Static Adjoint Sensitivity (`sensitivity.py:415–466, 688–693`)
Given inertial static load $\mathbf{F}_a$ ($K\mathbf{u}_a = \mathbf{F}_a$, with $\partial \mathbf{F}_a / \partial \ln E_e = \mathbf{0}$) and relative nozzle-to-bed probe $u_{\text{rel},a} = \mathbf{c}_a^T \mathbf{u}_a$, differentiating $K\mathbf{u}_a = \mathbf{F}_a$ and solving the symmetric adjoint system $K\boldsymbol{\lambda}_a = \mathbf{c}_a$ (reusing the single sparse/dense factorization of $K_{ff}$) yields:
$$\frac{\partial u_{\text{rel},a}}{\partial \ln E_e} = -\boldsymbol{\lambda}_{a,e}^T \left(E_e \frac{\partial K_e}{\partial E_e}\right)\mathbf{u}_{a,e} = -\boldsymbol{\lambda}_{a,e}^T K_e \mathbf{u}_{a,e}$$
provided $K_e$ is homogeneous of degree 1 in the stiffness scale parameter (exact for isotropic beams, homogeneous MITC4 shells, and linear CBUSH springs). By Euler's homogeneous function theorem:
$$\sum_{\text{all } e} \frac{\partial u_{\text{rel},a}}{\partial \ln E_e} = -\boldsymbol{\lambda}_a^T K \mathbf{u}_a = -\mathbf{c}_a^T \mathbf{u}_a = -u_{\text{rel},a}$$

#### Fox–Kapoor (1968) Modal Frequency Sensitivities (`sensitivity.py:649–651, 700–705, 787–792, 821–823, 904–918`)
For a distinct eigenvalue $\lambda_k = 4\pi^2 f_k^2$ with $M$-orthonormal eigenvector $\boldsymbol{\phi}_k^T M \boldsymbol{\phi}_k = 1$, differentiating $K\boldsymbol{\phi}_k = \lambda_k M\boldsymbol{\phi}_k$ and premultiplying by $\boldsymbol{\phi}_k^T$ gives Fox & Kapoor (1968):
$$\frac{\partial \lambda_k}{\partial p} = \boldsymbol{\phi}_k^T\!\left(\frac{\partial K}{\partial p} - \lambda_k \frac{\partial M}{\partial p}\right)\!\boldsymbol{\phi}_k \quad\Longrightarrow\quad \frac{\partial f_k}{\partial p} = \frac{1}{8\pi^2 f_k}\,\boldsymbol{\phi}_k^T\!\left(\frac{\partial K}{\partial p} - \lambda_k \frac{\partial M}{\partial p}\right)\!\boldsymbol{\phi}_k$$
Setting $p = \ln E_e$ ($\partial K/\partial p = K_e$) and $p = \ln m_e$ ($\partial M/\partial p = M_e$):
$$\frac{\partial f_k}{\partial \ln E_e} = \frac{\boldsymbol{\phi}_{k,e}^T K_e \boldsymbol{\phi}_{k,e}}{8\pi^2 f_k}, \qquad \frac{\partial f_k}{\partial \ln m_e} = -\frac{\lambda_k\,\boldsymbol{\phi}_{k,e}^T M_e \boldsymbol{\phi}_{k,e}}{8\pi^2 f_k} = -\frac{f_k}{2}\,\boldsymbol{\phi}_{k,e}^T M_e \boldsymbol{\phi}_{k,e}$$
with exact global Euler sum identities $\sum_e \frac{\partial f_k}{\partial \ln E_e} = +\frac{f_k}{2}$ and $\sum_e \frac{\partial f_k}{\partial \ln m_e} = -\frac{f_k}{2}$. For lumped nodal masses (`sensitivity.py:908–918`), $M_i^{\text{lump}} = \operatorname{diag}(m_i, m_i, m_i, m_i r_g^2, m_i r_g^2, m_i r_g^2)$ with $r_g = 0.025\,\text{m}$, matching `beam3d.py:242–250` identically.

#### Critique of Repeated-Root Guard (`sensitivity.py:125–149`)
`_dailey_subspace_vector` collects all modes within relative tolerance `rel_tol = 1e-4` of $f_k$ into $\Phi_R \in \mathbb{R}^{n\times r}$ and projects onto the excitation vector $\mathbf{f}_{\text{exc}}$:
$$\tilde{\boldsymbol{\phi}} = \Phi_R\,\frac{\Phi_R^T\mathbf{f}_{\text{exc}}}{\|\Phi_R^T\mathbf{f}_{\text{exc}}\|_2}$$
While $\tilde{\boldsymbol{\phi}}$ is $M$-normalized ($\tilde{\boldsymbol{\phi}}^T M \tilde{\boldsymbol{\phi}} = 1$) and eliminates arbitrary eigensolver rotation inside a degenerate subspace, **this is not Dailey (1989) repeated-root sensitivity**. True repeated-root perturbation theory (Dailey 1989; Seyranian, Lund & Olhoff 1994) forms the $r\times r$ interaction matrix per design variable $p$:
$$D_p = \Phi_R^T\!\left(\frac{\partial K}{\partial p} - \lambda_0 \frac{\partial M}{\partial p}\right)\!\Phi_R$$
whose eigenvalues $\{\mu_1,\dots,\mu_r\}$ are the exact split directional derivatives. For `phi_fund` (`sensitivity.py:645`, using $\mathbf{f}_{\text{exc}} = \hat{\mathbf{f}}_x + \hat{\mathbf{f}}_y$), on a symmetric square CoreXY ($f_X = f_Y$), $\tilde{\boldsymbol{\phi}}_{\text{fund}} = \frac{1}{\sqrt{2}}(\boldsymbol{\phi}_X + \boldsymbol{\phi}_Y)$ predicts positive $\partial f_{\text{fund}}/\partial \ln E$ for an X-only member even though the true lower branch $f_{\min} = \min(f_X, f_Y)$ has $\partial f_{\min}/\partial \ln E = \min\operatorname{eig}(D_p)/(8\pi^2 f_0) = 0$.

#### Critique of Panel Bay Conflation & Thickness Scaling (`sensitivity.py:825–834, 1039–1042`)
1. **CBUSH Fastener Spring Folding:** Lines `825–834` add the stiffness sensitivities of all panel-to-frame CBUSH springs (`bay_prefix in ("left","right","rear","top")`) directly into `bay_acc[bay_prefix]["stiffness_sens_hz"]` and `du_rel_*_dlnE_m`. Consequently, `panel_bay_sensitivities` reports the combined derivative w.r.t. simultaneous scaling of shell modulus **and** fastener stiffness (which is ~3× larger than the panel sheet alone).
2. **Thickness Scaling Error in `hz_per_100g`:** Line `1039` computes `net_b = b["stiffness_sens_hz"] + b["mass_sens_hz"]` and divides by `b["mass_kg"]`. For a monolithic plate of thickness $t$, membrane and shear stiffnesses scale as $t^1$, mass scales as $t^1$, **but bending rigidity scales as $D_b = Et^3/(12(1-\nu^2)) \propto t^3$**, so $\frac{\partial K_{\text{bend}}}{\partial \ln t} = 3 K_{\text{bend}}$ while fastener stiffness does not scale linearly with $t$.

#### 4-Lens Heat Score Equations (`sensitivity.py:931–1087`)
Using axis compliance weights $w_a = f_a^{-2} / (f_x^{-2} + f_y^{-2})$, each element has:
- **Compliance lens** ($[0,1]$): $h_{\text{comp}} = \operatorname{clip}_{[0,1]}(c_{\%}/c_{\%,\max})$ (`0` for lumped masses).
- **Mass lens** ($[-1,0]$): $h_{\text{mass}} = \max(-1, \min(0, \Delta f_{m,XY}) / M_{\text{pen},\max})$, where $M_{\text{pen},\max}$ spans members, active bays, and lumped masses.
- **Modal lens** ($[-1,+1]$): For members/bays, positive $\Delta f_{\text{net},XY}$ is normalized by `max_pos_xy_net` and negative by `max_neg_xy_net` (**computed over structural elements only**, `sensitivity.py:952–954`). For lumped masses (`sensitivity.py:1080–1085`), `heat_score_modal` is instead normalized by `max_mass_pen`. This scale mismatch lets a structural member with a tiny negative net sensitivity saturate at `-1.0` alongside a much heavier lumped mass.
- **Impact lens** (`heat_score`, $[-1,+1]$): $p = 0.65 h_{\text{comp}} + 0.35(\Delta f_{K,XY}/\Delta f_{K,\max})$; $n = |h_{\text{mass}}|$ if $(\text{is\_moving} \lor \Delta f_{\text{net},XY} < 0) \land h_{\text{comp}} < 0.30$ else $0$; reports $+p/p_{\max}$ when $p \ge 0.45 n$ and $p > 0.02$, else $-n$ when $n > 0.02$, else $0$. Note `sensitivity.py:1002` flags `role == "bed"` as moving even for fixed-bed CoreXY/Trident architectures.

### 2.2 Central Finite-Difference Verification ($\epsilon = \pm 0.1\%$)

Tested via $\frac{g(p(1+\epsilon)) - g(p(1-\epsilon))}{2\epsilon}$ ($\epsilon = 10^{-3}$) on paneled `corexy_voron_style.yaml` ($n_f = 372$), `voron_trident_300.yaml` ($n_f = 396$), and `cartesian_bedslinger.yaml`:

| Element / Parameter | Metric | Analytical | Central FD ($\pm 0.1\%$) | Rel. Error | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Beam `brace_rear_1` ($E, G$, Voron 2.4) | $\partial u_{\text{rel},X}/\partial\ln E$ | $-2.325870\times 10^{-7}$ | $-2.325871\times 10^{-7}$ | **0.0000%** | VERIFIED |
| Beam `brace_rear_1` ($E, G$, Voron 2.4) | $\partial u_{\text{rel},Y}/\partial\ln E$ | $-1.274258\times 10^{-10}$ | $-1.274259\times 10^{-10}$ | **0.0000%** | VERIFIED |
| Beam `brace_rear_1` ($\rho$, Voron 2.4, `eigsh`) | $\partial f_{\text{fund}}/\partial\ln m$ | $-2.953859\times 10^{-2}$ | $-2.953860\times 10^{-2}$ | **0.0000%** | VERIFIED (vs 34.3% w/ `eigh`!) |
| Beam `col_fr_bot` ($E, G$, Trident, `eigsh`) | $\partial f_{\text{fund}}/\partial\ln E$ | $+2.427750$ | $+2.427746$ | **0.0002%** | VERIFIED |
| Beam `col_fr_bot` ($\rho$, Trident, `eigsh`) | $\partial f_{\text{fund}}/\partial\ln m$ | $-3.750304\times 10^{-2}$ | $-3.750322\times 10^{-2}$ | **0.0005%** | VERIFIED |
| MITC4 `left` bay (**shell $E$ + bay CBUSH**) | $\partial u_{\text{rel},X}/\partial\ln K$ | $-2.221623\times 10^{-7}$ | $-2.221625\times 10^{-7}$ | **0.0001%** | VERIFIED (combined) |
| MITC4 `left` bay (**shell $E$ + bay CBUSH**) | $\partial f_Y/\partial\ln K$ | $+21.26948$ | $+21.27079$ | **0.0062%** | VERIFIED (combined) |
| MITC4 `left` bay (**shell $E$ ONLY**) | $\partial u_{\text{rel},X}/\partial\ln E$ | $-2.221623\times 10^{-7}$ | $-7.567580\times 10^{-8}$ | **193.57%** | MODERATE ISSUE (CBUSH folded) |
| MITC4 `left` bay (**shell $E$ ONLY**) | $\partial f_{\text{fund}}/\partial\ln E$ | $+7.635348$ | $+2.808017$ | **171.91%** | MODERATE ISSUE (CBUSH folded) |
| MITC4 `left` bay (thickness $t$, $D_b\propto t^3$) | `net_b` vs $\partial f_{\text{fund}}/\partial\ln t$ | $+5.521631$ | $+1.306719$ | **322.56%** | MODERATE ISSUE ($t^1$ vs $t^3$ + CBUSH) |
| MITC4 `left` bay (areal mass $\rho t$) | $\partial f_Y/\partial\ln m$ | $-2.163686$ | $-2.171546$ | **0.3620%** | VERIFIED |
| Spring `bed_mount_spring` ($K$, Trident) | $\partial f_{\text{fund}}/\partial\ln K$ | $+6.886072\times 10^{-3}$ | $+6.886072\times 10^{-3}$ | **0.0000%** | VERIFIED |
| Spring `bed_mount_spring` ($K$, Bedslinger) | $\partial u_{\text{rel},Y}/\partial\ln K$ | $-8.437500\times 10^{-8}$ | $-8.437508\times 10^{-8}$ | **0.0001%** | VERIFIED |
| Lumped mass `toolhead_cog` (Voron 2.4) | $\partial f_{\text{fund}}/\partial\ln m$ | $-4.932095$ | $-4.932607$ | **0.0104%** | VERIFIED |
| Lumped mass `toolhead_cog` (Voron 2.4) | $\partial f_Y/\partial\ln m$ | $-18.10962$ | $-18.10465$ | **0.0274%** | VERIFIED |
| **Euler Sum Identity** (Voron 2.4) | $\sum \partial u_{\text{rel},X}/\partial\ln E_e$ vs $-u_{\text{rel},X}$ | $-6.191897\times 10^{-6}$ | $-6.191897\times 10^{-6}$ | **0.0000%** | VERIFIED |
| **Euler Sum Identity** (Voron 2.4) | $\sum \partial f/\partial\ln K_e$ vs $+f/2$ | $+46.414720$ | $+46.414702$ | **0.0000%** | VERIFIED |
| **Euler Sum Identity** (Voron 2.4) | $\sum \partial f/\partial\ln M_e$ vs $-f/2$ | $-46.414702$ | $-46.414702$ | **0.0000%** | VERIFIED |

---

## 3. RCSA / LM-FBS Toolhead–Hotend–Nozzle Dynamics (`src/printsim/fea/rcsa.py`)

### 3.1 Exact 4×4 Free–Free Timoshenko Beam Receptance (`rcsa.py:57–146`)

Under harmonic $e^{+j\omega t}$ convention with hysteretic complex moduli $E^* = E(1 + j\eta)$, $G^* = G(1 + j\eta)$, $\eta = 2\zeta$, the Timoshenko beam state vector $\mathbf{z}(x) = [u(x), \theta(x), M(x), V(x)]^T$ satisfies the exact first-order ODE (`rcsa.py:70–76`):
$$\frac{d}{dx}\begin{bmatrix} u \\ \theta \\ M \\ V \end{bmatrix} = \underbrace{\begin{bmatrix} 0 & 1 & 0 & (\kappa G^* A)^{-1} \\ 0 & 0 & (E^* I)^{-1} & 0 \\ 0 & -\rho I \omega^2 & 0 & -1 \\ -\rho A \omega^2 & 0 & 0 & 0 \end{bmatrix}}_{A(\omega)} \begin{bmatrix} u \\ \theta \\ M \\ V \end{bmatrix}$$
With transfer matrix $U = \exp(A(\omega)L) = \begin{bmatrix} U_{11} & U_{12} \\ U_{21} & U_{22} \end{bmatrix}$ and external end-force sign relations $\mathbf{s}(0) = [M(0), V(0)]^T = -J[F_1, M_1]^T$, $\mathbf{s}(L) = +J[F_2, M_2]^T$ where $J = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$, eliminating internal forces yields (`rcsa.py:86–97`):
$$\begin{bmatrix} U_{11} & -I_2 \\ U_{21} & 0 \end{bmatrix} H(\omega) = \begin{bmatrix} U_{12} J & 0 \\ U_{22} J & J \end{bmatrix}$$
When $\beta L = (\rho A \omega^2 / |E^*|I)^{1/4} L > 14$, `rcsa.py:105–115` subdivides the beam into $n_{\text{seg}} = \lceil \beta L / 10 \rceil$ segments and couples them recursively in receptance space via LM-FBS to prevent `expm` overflow.

**Numerical Verification:**
- Static cantilever Schur complement $c_{\text{cant}} = H_{22} - H_{2,0:2} H_{0:2,0:2}^{-1} H_{0:2,2}$ at $f=0.1\,\text{Hz}$ ($\zeta=0$, $L=0.05\,\text{m}$, $E=70\,\text{GPa}$, $I=10^{-9}\,\text{m}^4$, $G=26\,\text{GPa}$, $A=10^{-4}\,\text{m}^2$, $\kappa=5/6$): $6.183153\times 10^{-7}\,\text{m/N}$ vs analytical Timoshenko $\frac{L^3}{3EI} + \frac{L}{\kappa GA} = 6.183150\times 10^{-7}\,\text{m/N}$ (**0.00005% error**).
- Complex reciprocity $\|H - H^T\|_F / \|H\|_F = 0.00$ for both direct ($\beta L \le 14$) and subdivided ($\beta L > 14$) branches.

### 3.2 Dual LM-FBS Coupling (`rcsa.py:148–215`)

Following de Klerk, Rixen & Voormeeren (2008, *AIAA J.* 46(5):1169–1181), assembling block-diagonal uncoupled receptances $Y = \operatorname{blkdiag}(Y^{(1)},\dots,Y^{(m)})$ with signed Boolean compatibility $B\mathbf{u} = Y_{\text{joint}}\mathbf{g}$ (where $Y_{\text{joint}} = Z_{\text{joint}}^{-1}$ is interface joint compliance) yields:
$$Y_{\text{coupled}}(\omega) = Y - Y B^T \left(B Y B^T + Y_{\text{joint}}\right)^{-1} B Y$$
Symmetrization uses transpose `0.5 * (Yc + Yc.T)` (not Hermitian conjugate), which is exact for complex-symmetric mechanical receptances ($Y = Y^T$).

### 3.3 Damping Convention & Resolved Carriage Rotational Damping (`rcsa.py`)

All substructures consistently adopt $e^{+j\omega t}$ (positive imaginary dynamic stiffness $+j\omega C$ or $+j\eta K$):
- Beams: $E^* = E(1 + j 2\zeta)$ (`rcsa.py:141–143`), with substructure damping hydrated from `modal_damping.LOSS_FACTOR_TABLE` via `rcsa_substructure_damping_ratio()` (`0.005` floor for threaded metal heatbreak/block stacks instead of hardcoded `0.025`).
- Bolted joints J1, J2: $Y_{\text{joint},ii} = (k_i + j\omega c_i)^{-1}$, with joint damping hydrated via `rcsa_bolted_joint_damping_ratio()` (`0.018` CNC aluminum vs `0.048` printed ABS instead of flat `0.04`).
- Carriage translation: $Y_{\text{car},00} = (k_{\text{modal}} - \omega^2 m_{\text{bare}} + j 2\zeta_f \omega_0 \omega m_{\text{modal}})^{-1}$ (exact SI units $\text{N/m}$).
- Carriage rotation (**resolved**): previously `Y_car[:, 1, 1]` divided by $\omega_0$, suppressing rotational damping by $1/\omega_0$; it now uses exact dimensionally consistent viscous damping $+j \cdot 2\zeta_f \sqrt{k_{\text{rot,car}} J_{\text{car}}}\,\omega$ ($\text{N}\cdot\text{m}$).

### 3.4 Whip Ratio & Quasi-Static Cantilever Stiffness (`rcsa.py:426–469`)
- Sensor FRF $|Y_{\text{coupled}, 0,0}(\omega)|$ and nozzle-tip transfer FRF $|Y_{\text{coupled}, 12,0}(\omega)|$ both excite carriage translation (DOF 0, belt drive force). `whip_ratio = max(1.0, max_f |H_{12,0}| / max_f |H_{0,0}|)` compares independent global peak magnitudes and flags `whip_risk` above `1.35`.
- Quasi-static hotend bending stiffness (`rcsa.py:439–468`) clamps the mount root via exact Schur complement at $f = 0.5\,\text{Hz}$ and adds series J1 translational and moment compliance $1/k_{u1} + L_{\text{tot}}^2 / k_{t1}$, converting correctly via $k_{\text{N/mm}} = 10^{-3} / c_{\text{m/N}}$.

---

## 4. Klipper Input-Shaper Physics & Calibration (`src/printsim/fea/klipper_shaper.py`)

### 4.1 Governing Equations vs. Singer & Seering (1990) & Klipper `shaper_defs.py`

Let $d_f = \sqrt{1-\zeta^2}$, $T_d = (f_s d_f)^{-1}$, $K = \exp(-\zeta\pi/d_f)$, $K_{\text{mzv}} = \exp(-0.75\zeta\pi/d_f)$, and $v = v_{\text{tol}} = 0.05$:

| Shaper | Impulses $A_i$ (`klipper_shaper.py:105–162`) | Timings $T_i$ | Matches Klipper / Literature? |
| :--- | :--- | :--- | :--- |
| `ZV` | $[1,\; K]$ | $[0,\; 0.5 T_d]$ | Exact `shaper_defs.py` (unnormalized) |
| `MZV` | $[1-\tfrac{1}{\sqrt{2}},\; (\sqrt{2}-1)K_{\text{mzv}},\; (1-\tfrac{1}{\sqrt{2}})K_{\text{mzv}}^2]$ | $[0,\; 0.375 T_d,\; 0.75 T_d]$ | Exact Klipper Butyugin MZV (unnormalized) |
| `EI` | $[\tfrac{1+v}{4},\; \tfrac{1-v}{2}K,\; \tfrac{1+v}{4}K^2]$ | $[0,\; 0.5 T_d,\; T_d]$ | Exact `shaper_defs.py` (unnormalized) |
| `2HUMP_EI` | $x=(v^2(\sqrt{1-v^2}+1))^{1/3}$, $a_1=\frac{3x^2+2x+3v^2}{16x}$, $[a_1, (\tfrac{1}{2}-a_1)K, (\tfrac{1}{2}-a_1)K^2, a_1 K^3]$ | $[0,\; 0.5 T_d,\; T_d,\; 1.5 T_d]$ | Exact `shaper_defs.py` (unnormalized) |
| `3HUMP_EI` | $a_1=\tfrac{1}{16}(1+3v+2\sqrt{2(v+1)v})$, $a_2=\tfrac{1-v}{4}K$, $a_3=(\tfrac{1+v}{2}-2a_1)K^2$, $[a_1, a_2, a_3, a_2 K^2, a_1 K^4]$ | $[0,\; 0.5 T_d,\; T_d,\; 1.5 T_d,\; 2 T_d]$ | Exact `shaper_defs.py` (unnormalized) |
| `ZVDD` | $[1,\; 3K,\; 3K^2,\; K^3]/(1+K)^3$ | $[0,\; 0.5 T_d,\; T_d,\; 1.5 T_d]$ | Exact Singhose (1994) (normalized) |
| `SMOOTH_ZV` / `SMOOTH_EI` | Discrete convolution of `ZV`/`EI` with normalized $\sin^2(\pi u)$ Hann kernel ($\tau = 0.75 T_d$, $32\text{ steps}/T_d$) | Uniform grid $\Delta t = T_d / 32$ | PrintSim approximation, **not** Kalico's smoothers (those are `KALICO_SMOOTH_*` below) |
| `SMOOTH_FLATNESS` / `SMOOTH_FLATNESS_ZVD` / `SMOOTH_FLATNESS_EI` | Kalico inverse-model kernels $L(D)\,w_0(\tau)$ sampled at 65 Simpson nodes (§4.3) | $[0,\; 0.70/f]$ or $[0,\; 1.18/f]$ | Exact Kalico `shaper_defs.py` polynomials (never auto-selected) |
| `KALICO_SMOOTH_*` (6) | Polynomial kernel $w(\tau) = \tfrac{1}{t_{sm}}\sum_k c_k (\tau/t_{sm})^k \ge 0$ on $[-t_{sm}/2,\ t_{sm}/2]$, unit area, $w = 0$ at both ends; 65 Simpson taps where code needs a pulse train | $t_{sm} = c/f_s$: $c$ = 0.8025 (`smooth_zv`), 0.95625 (`mzv`), 1.06625 (`ei`), 1.14875 (`2hump_ei`), 1.475 (`zvd_ei`), 1.245 (`si`) | Exact Kalico main `shaper_defs.INPUT_SMOOTHERS` (b24155fd) |

**Kalico's polynomial smoothers (`KALICO_SMOOTHER_NAMES`).** Kalico convolves the commanded trajectory with $w$: $x_{sm}(T) = \int x(T-\tau)\,w(\tau)\,d\tau$. Kalico fitted the coefficients $c_k$ (`kalico_smoother`, `init_smoother`) so that $w \ge 0$, $\int w = 1$, $w(\pm t_{sm}/2) = 0$, and the residual stays under 5 % over a band. `damping_ratio` does not enter. Kalico writes them `smooth_zv` … `smooth_si` (`kalico_config_shaper_name`). The `KALICO_` prefix keeps them apart from PrintSim's own `SMOOTH_ZV` / `SMOOTH_EI`. As a pulse train (`kalico_smoother_pulses`, used by the trajectory, step-response and G-code code) the kernel is sampled on 65 Simpson nodes over $[0, t_{sm}]$, so the pulse at delay $\tau + t_{sm}/2$ weighs $w(\tau)$. That stays within $4\times10^{-4}$ of the continuous kernel's residual up to $12 f_s$. The kernels are asymmetric, and the orientation matters under damping. As ported, every one leaves its least residual at the tuned frequency near $\zeta = 0.1$, which is Kalico's design damping (0.98 % for `smooth_zv`, 0 for `smooth_si`). The time-reversed kernel leaves 4–23 % there.

#### Residual Vibration $V(f)$, Smoothing $S$, and Max Accel (`klipper_shaper.py:295–370`)
With $D = \sum_i A_i$, $\omega = 2\pi f$, $\omega_d = \omega\sqrt{1-\zeta^2}$, $t_{\text{last}} = T_n$, and shaper centroid $t_s = \frac{1}{D}\sum_i A_i T_i$:
$$V(f) = \frac{1}{D}\sqrt{\left(\sum_i A_i e^{-\zeta\omega(t_{\text{last}}-T_i)}\sin(\omega_d T_i)\right)^2 + \left(\sum_i A_i e^{-\zeta\omega(t_{\text{last}}-T_i)}\cos(\omega_d T_i)\right)^2}$$
$$S_{90} = \frac{\sqrt{2}}{D}\sum_{T_i \ge t_s} A_i\!\left(v_{\text{scv}} + \tfrac{1}{2}a(T_i - t_s)\right)(T_i - t_s), \qquad S_{180} = \frac{a}{2D}\sum_{\text{all } i} A_i(T_i - t_s)^2, \qquad S = \max(S_{90}, S_{180})$$
- Both $S_{90}$ and $S_{180}$ (summing over **all** $i$ for $180^\circ$ reversal, as physically required by convolving $x(t) = -\frac{1}{2}at^2$ at $t=t_s$) and bisection `find_shaper_max_accel` targeting $S \le 0.12\,\text{mm}$ (rounded to nearest $100\,\text{mm/s}^2$) match Klipper `shaper_calibrate.py` exactly.
- Synthetic PSD uses normalized velocity-mobility $|H_v(j\omega)|^2 = \frac{4\zeta^2 r^2}{(1-r^2)^2 + (2\zeta r)^2}$ (`klipper_shaper.py:373–378`), and `estimate_psd_damping_ratio` (`klipper_shaper.py:417–483`) recovers $\zeta = 0.05541$ vs true $0.055$ at off-grid $63.3\,\text{Hz}$ (**0.75% error**).

### 4.2 Numerical Shaper Verification Table ($f_n = 50\,\text{Hz}$, `scv = 5 mm/s`)

| Shaper | $\sum A_i$ ($\zeta=0.1$) | $\sum A_i$ ($\zeta=0$) | $T_{\text{last}}/T_d$ | $V(f_n,\zeta=0.1)$ | $V(f_n,\zeta=0)$ | $S(5000)$ (mm) | $a_{\max}$ ($\text{mm/s}^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NONE` | 1.00000 | 1.00000 | 0.0000 | 1.000000 | 1.000000 | 0.00000 | 0 |
| `ZV` | **1.72925** | **2.00000** | 0.5000 | **0.000000** | **0.000000** | 0.06770 | 9700 |
| `MZV` | **0.80217** | 1.00000 | 0.7500 | **0.000000** | **0.000000** | 0.08147 | 7400 |
| `EI` | **0.74849** | 1.00000 | 1.0000 | 0.035525 | **0.050000** | 0.12885 | 4700 |
| `2HUMP_EI` | **0.65078** | 1.00000 | 1.5000 | **0.000000** | **0.000000** | 0.21585 | 2800 |
| `3HUMP_EI` | **0.56913** | 1.00000 | 2.0000 | 0.024846 | **0.050000** | 0.32781 | 1700 |
| `ZVDD` | 1.00000 | 1.00000 | 1.5000 | **0.000000** | **0.000000** | 0.18475 | 3200 |
| `SMOOTH_ZV` | 1.00000 | 1.00000 | 1.1875 | **0.000000** | **0.000000** | 0.08015 | 7500 |
| `SMOOTH_EI` | 1.00000 | 1.00000 | 1.6875 | 0.019705 | 0.034298 | 0.14741 | 4100 |
| `KALICO_SMOOTH_ZV` | 1.00000 | 1.00000 | 0.7985 | 0.009829 | 0.152508 | 0.07118 | 9000 |
| `KALICO_SMOOTH_MZV` | 1.00000 | 1.00000 | 0.9515 | 0.003358 | 0.096849 | 0.08442 | 7100 |
| `KALICO_SMOOTH_EI` | 1.00000 | 1.00000 | 1.0609 | 0.002321 | 0.071345 | 0.09543 | 6300 |
| `KALICO_SMOOTH_2HUMP_EI` | 1.00000 | 1.00000 | 1.1430 | 0.002121 | 0.067330 | 0.09986 | 6000 |
| `KALICO_SMOOTH_ZVD_EI` | 1.00000 | 1.00000 | 1.4676 | 0.000040 | 0.014231 | 0.14713 | 4100 |
| `KALICO_SMOOTH_SI` | 1.00000 | 1.00000 | 1.2388 | 0.000003 | 0.064166 | 0.10053 | 6000 |

The `KALICO_SMOOTH_*` rows score the 65-tap pulse train with Klipper's formulas, as for every other row. The kalico rule scores the polynomial itself with Kalico's (§4.4). At 50 Hz that gives smoothing 0.06693 / 0.08426 / 0.09523 / 0.09950 / 0.14659 / 0.10034 mm, the same max accel to the nearest 100 mm/s², and Kalico vibration estimates at the tuned frequency of 1.49 / 0.54 / 0.35 / 0.26 / 0.00 / 0.00 %.

### 4.3 Kalico Inverse-Model Smoothers and FOC Features (recalibrated 2026-11-30, simulation only)

Everything in this section is calibrated against Kalico's own simulation results: its shaper
calibrator (`klippy/extras/shaper_calibrate.py`), its firmware-in-the-loop simulator
(`scripts/sim_awd_corexy.py --machines` and `--damping`) and an ideal-motor check. **Nothing here is
hardware-verified.** Constants and the built / not-built labels live in `src/printsim/fea/kalico_features.py`.

**Kernels** (`klipper_shaper.py`, mirroring Kalico `shaper_defs.py`). With the belt's inverse operator
$L_i(D) = 1 + \tfrac{2\zeta}{\omega_i}D + \tfrac{1}{\omega_i^2}D^2$:

| Shaper | Kernel sent to the motor | Window | Zeros | Motor accel overhead ($L_1$ norm) | Residual over the bed |
| :--- | :--- | :---: | :--- | :---: | :--- |
| `SMOOTH_FLATNESS` | $L(D)\,\tfrac{35}{16}(1-4\tau^2)^3$ | $0.70/f$ | one pair at $f$ | 1.169 | about 15% at $\pm12.3\%$ |
| `SMOOTH_FLATNESS_ZVD` | $L(D)^2\,\tfrac{693}{256}(1-4\tau^2)^5$ | $1.18/f$ | double pair at $f$ | 1.127 | under 3% over $\pm12.3\%$ |
| `SMOOTH_FLATNESS_EI` | $L_1(D)L_2(D)\,\tfrac{693}{256}(1-4\tau^2)^5$ | $1.18/f$ | pairs at $f/1.16$ and $1.16f$ | 1.087 | under 4.5% over $\pm20\%$ |

**Scoring: every kernel on the motor side.** Until 2026-11-30 `SMOOTH_FLATNESS` smoothing and
$a_{\max}$ were scored on the bell the toolhead follows, while every other shaper was scored on the
kernel sent to the motor. That is not like-for-like. Passing any kernel through the belt plant
$1/L(s)$ takes the same amount off its second moment,

$$\sigma^2_{\text{toolhead}} = \sigma^2_{\text{motor}} - \frac{2}{\omega_b^2}\,(1 - 2\zeta^2),$$

for a conventional shaper as much as for an inverse-model one, so the bell favoured the flatness
smoother by exactly that amount (a 3.8x higher recommended acceleration). On the motor side
PrintSim reproduces Kalico's calibrator, relative to Kalico's `smooth_mzv` at one frequency:

| Kernel | `smooth_zv` | `smooth_ei` | `smooth_zvd_ei` | `SMOOTH_FLATNESS` | `SMOOTH_FLATNESS_ZVD` | `SMOOTH_FLATNESS_EI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Kalico calibrator | 1.26 | 0.88 | 0.57 | 1.32 | 0.66 | 0.64 |
| PrintSim (`find_shaper_max_accel`, 60 / 100 / 140 Hz) | 1.26 | 0.88-0.89 | 0.57 | 1.32 | 0.66-0.67 | 0.64 |

`get_flatness_toolhead_bell` is kept as the kernel the nozzle follows (extruder synchronisation); it
is not used for scoring anywhere.

**Robustness.** An exact zero is only as good as the frequency it sits at. As in Kalico's
calibrator, the three inverse-model smoothers are fitted on their worst-case remaining vibration over
a belt-frequency spread across the bed of $\pm5\%$ (`INVERSE_MODEL_FREQ_SPREAD`, five points; Kalico's
`DEFAULT_INVERSE_MODEL_FREQ_SPREAD` since 710e9bb6, 2026-11-30, and PrintSim's since 2026-12-02). 5% is a
round figure above PrintSim's belt-branch model for a 300 mm CoreXY with the motors and the frame in
series: about $\pm3.5\%$ AWD on open-loop steppers, $\pm4.4\%$ AWD with the rotor held by FOC, $\pm2\%$
2WD, $\pm5.5\%$ if the belt were the only compliance. Both used $\pm12.3\%$ before, from a belt-only
estimate with shorter fixed runs; no measured bed map backs either figure. Every other shaper is fitted at the measured peak alone,
so stock results are unchanged. The recommended acceleration is then derated to ringing parity with
Klipper's 5% tolerance: ringing after a move scales with residual times acceleration, so

$$a_{\text{rec}} = a_{\text{smoothing}} \cdot \min\!\left(1,\; \frac{0.05}{V_{\text{worst}}}\right),$$

where $V_{\text{worst}}$ is the kernel's residual at the worst point of $f(1 \pm \text{spread})$
(`modal.inverse_model_robustness_derate`). The robust kernels stay under 5% and are not derated; the
single-zero kernel reaches about 15% and keeps about a third. Kalico's own calibrator goes further
and rejects it (it retreats to its minimum frequency). The previous derate was
`max(0.60, 1 - 0.02 (V% - 5))` on a narrower spread.

**What the smoothers buy** (Kalico ideal-motor check: one belt mode at 100 Hz, $\zeta = 0.05$,
25,000 mm/s², 300 mm/s reversal; turnaround miss / ring left over $\pm12.3\%$): `smooth_mzv`
30 / 9-11 µm, `smooth_ei` 42 / 9-12, `smooth_zvd_ei` 100 / 9-17, `smooth_flatness` 15 / 3-10,
`smooth_flatness_zvd` 91 / 2-6, `smooth_flatness_ei` 96 / 4-8. The double-zero kernel is a robust
low-ringing smoother, on a par with `smooth_zvd_ei` for rounding with roughly half the ringing. It
does not raise acceleration at a given corner accuracy. The single-zero kernel's stretch term does,
once the belt frequency is mapped: see §4.3.1.

**Feature by feature**

| Feature (`kinematics.*`) | In the firmware? | Effect on recommended acceleration | Why |
| :--- | :---: | :--- | :--- |
| `input_shaper: smooth_flatness` | built | about four fifths of its ZV-class smoothing limit unmapped over the default +/-5% (about a third over +/-12.3%); scales up with `belt_freq_map` residual (full at <= +/-2%) | single zero rings about 6% over +/-5% (15% over +/-12.3%) against the 5% tolerance; built `[belt_frequency_map]` scales its stretch term across the bed |
| `input_shaper: smooth_flatness_zvd` / `_ei` | built | about 0.76 / 0.81 of MZV fitted over +/-5% (0.64 / 0.69 over +/-12.3%) | motor-side scoring; robust fixed kernels (cannot follow `[belt_frequency_map]`), so no derate |
| `notch_filter_hz` (TMC4671 `BIQUAD_T`) | built | none | A loop-stability device inside the velocity loop. In Kalico's simulator it gave no corner-error benefit, roughly halved belt-mode damping (0.13 to 0.07) and lowered the coupled mode about 7%. It used to be carved out of the resonance PSD (+35% to +79%) and cascaded on the position command in `mechatronics.py`. Since 2026-11-30 the coupled servo model carries it on the torque command inside the closed loop, so the workspace map and ballbar show its damping and frequency cost (finding M8 in [03](03_kinematics_mechatronics_components.md), audit B-29); the recommended acceleration is unchanged. |
| `awd_sync_mode` | built (four motors) | unchanged model (motor stiffness x1.06 / x1.12, small damping) | not part of this recalibration |
| velocity / acceleration feedforward, built into the MCU (`ff_source: internal`) | built for a leader/follower pair only, so not on 2WD | none on the stock figure; FOC results assume the tracking set by `servo_pos_bw_hz` | with it the servo does not follow a stretch-compensating kernel (0.8x penalty on the usable figure, §4.3.1) |
| `foc_ff_source: host_table` (host-computed feedforward table) | built, AWD and 2WD (`sync_mode: feedforward`); never run on a board | none on the stock figure | lets an FOC drive follow a stretch-compensating kernel (§4.3.1) |
| `belt_freq_map`, `smoother_window_belt_periods` | built (`[belt_frequency_map]`, `smoother_window_x/_y`); tested as a library, not in a live Klipper | removes unmapped spread derate on `input_shaper: smooth_flatness`; unchanged on `auto` / stock shapers | scales `smooth_flatness`'s stretch term to the map residual (default +/-3%) and drives the usable-acceleration figures (§4.3.1) |
| `lpv_workspace_scheduling` | **not built** | restores single-zero `smooth_flatness` to its tuned score (about ZV level); about +25% on the robust kernels, still below MZV | spread x0.15 (`LPV_RESIDUAL_SPREAD_FRACTION`); bounded by the kernel's own at-peak score |
| `pin_rotor_ff` (rotor recoil cancellation) | built (`host_table` `ff_table_recoil_gain` + zero-SPI in-ISR `tmc4671_sync_config_recoil`; never run on a board) | about +10% (motor stiffness x2.0, was x3.5) | Hard ceiling is removing the motor's compliance share: about 19% of Y compliance on a Monolith-class CoreXY, so at most about +11% frequency, +23% acceleration. Half of it is credited. Closed-loop DOB was rejected on 1,000-line encoders due to idle quantization buzz; planned two-mass pinning in `host_table` cuts rotor recoil 9.8× and zero-SPI in-ISR 2-mass recoil cuts `internal` load error 12.7–20.2% in 25 kHz simulation. |
| `mode_space_torque_ff` | built (`[belt_frequency_map]` `corexy_cross_coupling_gain` + `kin_shaper.c` `input_shaper_set_cross_map` + `[tmc4671_sync]` `mode_space_ff`; never run on a board) | none (cross-coupling and ballbar figures only) | Full $K_{cc}(x,y)^{-1}$ decoupled `phi_ref` + FF eliminates >80% of Corner FL pure-Y parasitic X crosstalk (15.6 → 0.7 µm) and cuts high-accel corner ballbar circularity by >35% (7.0 → 3.3 µm) in nonlinear per-span belt SIL. |
| `toolhead_imu_active_damping` | **not built** | none (was +27% to +46%) | No printer precedent; needs a 4 kHz loop with under about 0.78 ms end-to-end delay. The recommended acceleration is a corner-smoothing budget, which damping does not change, and doubling belt-mode damping in Kalico's damping study changed the error after a move by a fraction of a micrometre. The damping ($+0.07\,\zeta$) is still drawn on the PSD graph and step response. |

**Servo bandwidth matters more than the smoother.** Kalico's `--machines` suite, four-motor
Monolith with feedforward, usable acceleration at a 100 µm corner-error limit:

| FOC position loop (`servo_pos_bw_hz`) | `smooth_mzv` | `smooth_flatness_zvd` |
| :---: | :---: | :---: |
| 25 Hz (PrintSim default) | 21,000 | 62,500 |
| 50 Hz | 42,500 | 42,500 |
| 100 Hz | 70,000 | 24,500 |

PrintSim's recommended acceleration is the shaper smoothing budget (0.12 mm on the motor-side
kernel). It does **not** include servo tracking error, so for `foc_servo` it is neither an upper nor
a lower bound on what the Kalico simulator calls usable acceleration; every FOC evaluation says so in
`diagnostics`, and the `shaper_and_solver` confidence entry drops from 96% to 70% (60% with an
inverse-model smoother, 40% with a feature that is not built).

**Before / after** on the build the recalibration was done on (`examples/voron_monolith_awd.yaml`
with `gantry.drive_mode: 2wd`, `kinematics.drive_type: foc_servo`; Y axis 70.8 Hz limits),
recommended max accel in mm/s². Rows without their own `input_shaper` use the automatic pick under
`shaper_firmware: klipper_legacy`, which the recalibration used and which picks ZV here. Under
the default current-Klipper rule (§4.4) the baseline is MZV at 16,000, and under `kalico` it is
`smooth_mzv` at 14,000 (EI at 12,700 before Kalico's own smoothers were modelled):

| Build | Before | After |
| :--- | ---: | ---: |
| baseline, features off (auto: ZV) | 19,700 | 19,700 |
| `input_shaper: mzv` | 16,000 | 16,000 |
| `input_shaper: smooth_flatness` | 74,600 | 6,100 |
| + `lpv_workspace_scheduling` | 88,800 | 19,100 |
| `input_shaper: smooth_flatness_zvd` | n/a | 10,300 |
| `input_shaper: smooth_flatness_ei` | n/a | 11,100 |
| `pin_rotor_ff` only | 22,300 | 21,600 |
| `mode_space_torque_ff` only | 19,700 | 19,700 |
| `notch_filter_hz: 80` only | 26,600 | 19,700 |
| `toolhead_imu_active_damping` only | 25,000 | 19,700 |
| old stack (`smooth_flatness` + LPV + pin-rotor + mode-space) | 101,200 | 20,800 |
| `smooth_flatness_zvd` + pin-rotor + mode-space | n/a | 11,400 |

For reference, Kalico's firmware-in-the-loop simulator on the same 2WD build (25 Hz position loop,
100 µm corner-error limit): open-loop steppers 32,000 with `smooth_mzv` and 17,000 with
`smooth_flatness_zvd`; FOC without feedforward under 10,000; FOC with a per-motor feedforward run
inside the simulator, 11,000 / 19,000 / 25,000 (`smooth_mzv` / `_flatness_zvd` / `_flatness_ei`).
On 2WD the firmware now has that feedforward only as the host table (`sync_mode: feedforward`).

#### 4.3.1 Usable Acceleration with Belt-Stretch Compensation (`fea/kalico_usable_accel.py`, `fea/kalico_fine_detail.py`, `fea/kalico_second_mode.py`, `fea/gantry_racking.py`)

The stock recommendation above scores every kernel on what is sent to the motor and is unchanged.
Beside it, every evaluation with the advanced analysis reports per axis the acceleration Kalico's
belt-stretch compensation could reach in theory (`kalico_usable_accel`), and the modes that decide
whether that figure applies (`axis_modes_by_position`). The rule is Kalico's toolhead-side
recommendation (`klippy/extras/usable_accel.py`, `recommend()`; `README_AWD.md`, "Usable
acceleration on the toolhead side"), reimplemented in PrintSim. **Simulated, not hardware-verified**,
and labelled so in the output.

**Anchor.** `smooth_mzv` at the frequency Kalico's calibrator fits it to on the axis PSD
(`fit_smooth_mzv_freq_hz`: test frequencies 20-150 Hz in 0.2 Hz steps, Kalico's remaining-vibration
score and selection), at PrintSim's true **stock auto** baseline acceleration for the axis
(`stock_shaper` / `stock_max_accel_mm_s2`, kept distinct from the user's `selected_shaper` /
`selected_max_accel_mm_s2`), on a bed whose belt frequency is not mapped. When `input_shaper` is
set manually (e.g. `smooth_flatness` or `smooth_flatness_zvd`), the anchor replays the firmware's
`auto` selection on the same PSD (`refit_axis_shapers(..., shaper_choice="auto")`) so selecting an
inverse-model smoother or `foc_ff_source: internal` never shrinks or double-penalizes the
usable-acceleration figures. The anchor scores exactly the stock auto figure; every other figure is
a ratio to it.

**Scenario ladder & plain-English guidance.** Each axis also reports `gain_ladder` (an apples-to-apples
ordered ladder on the axis's own bed spread: `stock_baseline` -> `current_config` -> unlock steps
such as `with_host_table` and/or `with_belt_freq_map` / `with_host_table_and_map`, each tagged
`simulated, not hardware-verified`), `potential_accel_mm_s2` / `potential_gain` / `potential_unlocked`,
and plain-English `limiting_reason` and `next_unlock` (naming FOC internal feedforward, unmapped bed
spread, a strong second mode at the nozzle, fixed-window motor-accel overrun, or rounding/ringing limits).

**Rule.** With $w$ the belt resonance (`shaper_{x,y}.effective_freq_hz`, rad/s), a kernel's usable
acceleration is the highest at which it

- rounds a corner no more than the anchor: toolhead-side second moment
  $\sigma^2_{\text{toolhead}} = |\sigma^2_{\text{motor}} - 2/w'^2|$, worst over $w' = w(1 \pm e)$;
- rings no more, in µm, than the anchor: residual vibration $\times\, a / w^2$, worst over the same
  error and $\zeta \pm 0.02$ (Kalico's step-response residual estimate on the same time grid, batched
  as one FFT convolution; it agrees with Kalico to 2e-13). The anchor is granted at least 5% residual.

$$a_{\text{usable}} = a_{\text{stock}} \min\!\left(\frac{\sigma^2_{\text{anchor}}}{\sigma^2_{\text{kernel}}},\;
\frac{\max(V_{\text{anchor}}, 0.05)}{V_{\text{kernel}}}\right),$$

and the output names which of the two binds (`limiting_factor`: `rounding` or `ringing`).

**Which error $e$.** A fixed kernel (the anchor, `smooth_flatness_zvd`, ...) sees the whole bed.
`kinematics.belt_freq_bed_spread` picks `workspace` (the default: PrintSim's 5x5 workspace frequency
map for the axis, $(f_{\max}-f_{\min})/(f_{\max}+f_{\min})$ as Kalico computes a map's spread),
`fixed` (`belt_freq_bed_spread_pct`, default ±5%, Kalico's default; ±12.3% until 2026-12-02) or
`larger`. The same figures at Kalico's default ±5% are always reported beside them
(`kalico_default_spread`). `smooth_flatness` with
`belt_freq_map: true` sees the map's residual (`belt_freq_map_residual_spread_pct`, default ±3%) plus
the large-deflection shift below, because its stretch term follows the map; never more than the bed's
own spread (a map worse than the bed would not be used). Without a map it sees the whole bed. Kalico's
calibrator instead raises the bed spread to the map's residual, because there the bed spread is the
map's own measurement; here it is modelled. On the Monolith the workspace map gives about ±2-4% per
axis, so a ±3-5% map adds little there. At Kalico's ±5% the unmapped kernel already gains (about
1.25x on fine detail) and a map adds to it; at the earlier ±12.3% the map is what buys acceleration.

**Large deflection** (`large_deflection_shift`). The belt's small-signal stiffness depends on its
tension (cord crimp, pulley-wrap bending, catenary sag: `compute_drive_stiffness_details_n_per_m` with
the belt at another pretension). Under acceleration $a$ the branches pulling the toolhead gain and the
others lose $\Delta T = m a / n$ ($n$ = 4 branches on CoreXY, 2 on a Cartesian belt); the belt's share
$s_b$ of the axis compliance scales with the mean branch stiffness and the axis mode with the square
root. The reference is the tension swing of Klipper's own test (75 mm/s² per Hz):

$$\frac{\Delta f}{f} = \sqrt{\frac{C(a_{\text{test}})}{C(a)}} - 1,\qquad
C(a) = (1 - s_b) + s_b\,\frac{k(T_0)}{\tfrac12\,[k(T_0+\Delta T) + k(T_0-\Delta T)]}.$$

The shift depends on the usable acceleration it changes, so the mapped figure is iterated to a
consistent pair (at most five passes). A branch whose tension reaches zero goes slack (flag).

**Window.** `smoother_window_belt_periods: auto` scans 0.35-1.30 belt periods in 0.05 steps and keeps
the window with the highest usable acceleration whose motor acceleration factor (kernel $L_1$ norm)
is at most `smoother_max_motor_accel_factor` (default 2.0) and which beats the anchor (if none does,
the figure is the stock one, `limiting_factor: anchor`). A fixed window is used as given and flagged if
it exceeds the motor limit.

**Drive.** Open-loop steppers follow the command. FOC (`foc_servo`, `closed_loop_stepper`) follows it
only with `foc_ff_source: host_table` on CoreXY or Cartesian; with the feedforward built into the MCU
the compensating kernels came out at 0.7-0.9x of `smooth_mzv` in Kalico's simulator, so the figure is
a 0.8x penalty (`FOC_INTERNAL_FF_GAIN`), `limiting_factor: drive`. 2WD is not gated: the host table
runs there (`sync_mode: feedforward`).

**Second mode at the nozzle, by bed position** (`fea/kalico_second_mode.py`;
`axis_modes_by_position.positions[*].{x,y}.second_mode_nozzle`). One stretch term cancels one mode.
Kalico's two-mode form (`ring_analysis.py`) puts a second oscillator behind the belt mode,

$$\text{nozzle} = \text{command}\cdot G_1(s)\,\big((1 - c) + c\,G_2(s)\big),\qquad G = \frac{w^2}{s^2 + 2\zeta w s + w^2},$$

where the share $c$ is the part of the nozzle's motion that goes through the second mode. For an FE
mode $k$ under a base acceleration of the toolhead the same form holds with
$c_k = \phi_k(\text{nozzle} - \text{bed})\;\phi_k^\top M r / m_{\text{gen},k}$
(`ModeShape.nozzle_participation_xy`; $M r$ is the toolhead's inertial load, cog and nozzle lumped
masses; signed, negative on the far side of the rocking axis). The belt model's racking mode gives
$c = -q\,(r^2 - 1)/(1 + q)$ from its residue ratio $q$ to the axis mode at frequency ratio $r$
(`share_from_residue_ratio`: the partial fractions of the two-mode form). Per axis and position the
second mode is the nearest one above the belt mode, within 2.2x it, that carries at least 1% of the
nozzle's motion; its share is read the way Kalico reads a resonance graph, from the two peak heights
of $|G_1\,(1 + \sum_k c_k (G_k - 1))|^2$ built from every candidate (`second_mode_share`,
`psd_power = 0`), or, where that response shows only a shoulder, is the mode's own $c_k$
(`read_from`). Reported beside it: the predicted second-peak height in a resonance graph for an
accelerometer at nozzle height, divided by frequency (as `SHAPER_CALIBRATE` saves it) and not
(`TEST_RESONANCES OUTPUT=resonances`), the dip Kalico's model predicts at $f_2/\sqrt{1-c}$, and a
stronger mode further up when there is one. The fine-detail figure takes the largest share over bed
centre and both X edges (`second_mode_fine_detail`). Kalico's tables: little lost at a 15% share,
about 1.5-1.9x whatever the map at 30%, no more than 1.1x at 50%; a second peak a tenth as tall as the
main one already means a 30% share. Limits: FE modes only as far up as the solve reaches
(`fe_modes_up_to_hz`, `covers_window`); the inertial load is the toolhead's, not the beam's; the
drive's rotor-belt mode and the A/B-mismatch cross mode carry no sign and are not candidates.

**Earlier amplitude rule (reported, no longer applied).** Kalico's first test
(`ring_analysis.judge_modes`: another mode within 35% of the axis mode ringing above 15% of its
amplitude) is still reported per position (`second_mode`, the verdict pills of #41) but no longer
caps the axis: Kalico found its thresholds too lax. The amplitude there is the mode's **peak
toolhead acceleration in the axis direction relative to the axis mode's**, not its compliance share
(`modal.axis_mode_amplitudes`): a structural mode with accelerance residue
$A_k = |c_{\text{th}}\!\cdot\!\phi_k|\,|\phi_k^\top F|/m_{\text{gen},k}$ under the axis' unit inertial
load $F$ peaks at $A_k / (2\zeta_k)$, the axis mode at $1/(2\zeta_{\text{axis}} m_{\text{eff}})$, so

$$\text{share}_k = m_{\text{eff}}\,A_k\,\frac{\zeta_{\text{axis}}}{\zeta_k}$$

(the nozzle row gives `nozzle_share`). The drive's rotor-belt antiphase mode
($m_{\text{gen},1}/m_{\text{gen},2}$) and the A/B-mismatch cross mode (accelerance ratio) are on the
same basis. `gantry_racking.scan_axis_modes_by_position` evaluates both at bed centre and both X
edges: the FE mode list there (`solve_modal_fea(..., modes_only=True)` on the assembly rebuilt with the
toolhead at that position, same panel mesh, at most 32 eigenpairs), with the axis mode's frequency
from the workspace map. A full evaluation costs about 80 ms more than before on a fresh spec.

**Gantry racking** (`gantry_racking.corexy_gantry_modes`). The FE holds each Y carriage to its rail
in Y with a 1e9 N/m lock standing in for the drive, so it has no beam-yaw mode. A rigid-gantry model
supplies it: coordinates toolhead X, gantry Y, beam yaw and one belt-feed coordinate per motor; one
spring per belt branch (clamp to drive, `branch_k_by_id_n_m`, with the FE belt-path structure in
series), whose stretch is read off its route in `build_corexy_belt_routing_graph_3d` (which XY joint
it turns at, front or rear). On 2WD both branches of a belt end on one motor, which cannot relieve a
yaw that stretches both; on AWD each branch has its own motor. The Y carriages' yaw stiffness and the
FE's own beam / XY-joint yaw flexibility (a unit couple at the beam ends, condensed in series) act on
the yaw; the gantry's yaw inertia comes from the FE mass matrix, and an off-centre toolhead couples Y
acceleration into yaw ($M_{y\theta} = m_{\text{th}} d$). The model is evaluated over the 5x5 workspace
grid (`racking_grid`); `racking_notes` says whether racking grows toward the X edges and why it does
not appear within 50% of the axis mode when it does not. Its X and Y rigid-body motions stretch no
branch, which `tests/test_kalico_usable_accel.py` checks.

**Belt A/B tension mismatch** (`gantry.belt.tension_mismatch_pct`). Each belt at the stiffness of its
own tension (`gantry_racking.mismatch_branch_scales`: belt A at $T(1 + p/200)$, belt B at
$T(1 - p/200)$) in the workspace map's branch stiffness (`mechatronics._corexy_branch_details`, so its
X/Y cross-coupling and frequencies), in the gantry racking model, and, as before, in the modal solve's
2-DOF X/Y coupling. A mismatch of 0 reproduces the earlier numbers exactly
(`tests/fixtures/monolith_awd_belt_mismatch_zero_baseline.json`). On the Monolith AWD, 30% gives
belt A 529 and belt B 515 N/mm: X/Y cross-coupling 1.8-2.1% along mid-Y (was 0), maximum 22.7% (was
21.4%), Y frequency grid down about 0.1 Hz. The effect is small because the belt's stiffness changes
little with tension above its crimp toe.

**Corner, whole chain, fine detail, expected.** "Predicted" is the calibrator's corner rule, an
upper estimate. Kalico's whole-chain simulation (a belt whose frequency changes along the axis, the
mapped smoother, map-following feedforward, the servo) held about 75-100% of its gain on corners and
reversals with a ±12.3% bed and the predicted gain or a little more with its default ±5% (a third test
machine held only half on its worst axis), so "whole chain" stays $a_{\text{stock}}\,(1 + 0.85\,(g_{\text{predicted}} - 1))$
(`WHOLE_CHAIN_GAIN_SHARE`); a penalty or a loss is not derated. Both test corners whose acceleration
phases are at least as long as the kernel.

**Fine detail** (`fea/kalico_fine_detail.py`) is Kalico's `sim_awd_corexy.py --paths` check,
reimplemented (its path errors agree with Kalico's to 1e-12 µm on every path, with and without a
second mode): a 20 mm square (the plain corner), a 45° corner, a 2 mm square, a 1 mm zigzag, a
staircase of 0.5 mm steps, a 1 mm notch in a wall, a 3 mm circle and a walk of random 0.3-2 mm
segments, planned as `klippy/toolhead.py` plans them (`square_corner_velocity` 5 mm/s, look-ahead,
`minimum_cruise_ratio` 0.5) at 300 mm/s; both axes go through the kernel and the belt mode (and the
second mode behind it at its share, its frequency known to ±3%) with an ideal motor. A path's error is
the larger of how far the toolhead strays from it and how far any part of it is from where the
toolhead went; "holds" is the highest multiple of the anchor's acceleration, in steps of an eighth,
before that error first exceeds the anchor's on the same path by more than 2% + 1 µm, the anchor at
±bed spread and the candidate at ± its error. The fine-detail gain is the worst path's other than the
plain corner. The default evaluation does not run it: it interpolates Kalico's published tables
(`interpolate_fine_detail_gain`; no map piecewise log-linear in the bed spread through ±3% (1.45x),
±5% (1.19x) and ±12.3% (0.88x); a map adds what a map of the same improvement
$\ln(\text{bed}/\text{error})$ adds on the ±5% and ±12.3% beds, blended log-linearly between them and
the ±5% bed's alone on narrower beds; a second mode scales that by each bed's share table's ratio
(to the same runs' no-second-mode row) and caps it at the share's best entry, blended the same way;
every table entry is reproduced at its own bed; inputs outside the tables are held at the nearest
entry and listed in `held`) and says so
(`fine_detail.method: interpolated`). `printsim evaluate --fine-detail` and the MCP tool
`check_kalico_fine_detail` run the check on the machine (2-5 s per kernel, about half a minute per
spec). **Expected** is the smaller of whole chain and fine detail (`expected_set_by`). Below 1.0x the
kernel does worse than `smooth_mzv` at the stock figure, which stays the better choice.

**Reproduced fine-detail reference** (the path check on Kalico's two Monolith presets as PrintSim gives
them, Y, 300 mm/s, `tests/test_kalico_fine_detail.py`; Kalico `README_AWD.md` "Checked on fine detail"):

| Bed | Map | AWD preset (98.7 Hz) | 2WD stand-in (74.5 Hz) | Kalico |
| :--- | :--- | :---: | :---: | :---: |
| ±5% (default) | none | 1.25 | 1.25 | 1.12-1.25 / 1.25 |
| ±5% | ±3% | 1.50 | 1.625 | 1.50-1.62 / 1.38-1.50 |
| ±5% | ±2% | 1.875 | 2.00 | 1.88-2.00 / 1.88 |
| ±12.3% | none | 0.875 | 0.875 | 0.88 |
| ±12.3% | ±5% | 1.375 | 1.50 | 1.38-1.50 |
| ±12.3% | ±3% | 2.125 | 2.125 | 2.12 |
| ±12.3% | ±2% | 2.50 | 2.50 | 2.50-3.00 |
| ±3% | none | 1.375 | 1.50 | 1.40-1.50 |
| ±3% | ±2% | 1.75 | 1.75 | 1.60-1.75 |

The ±5% rows (Kalico's rerun at its new default, 71ba412a) give AWD preset / 2WD stand-in separately;
Kalico's ranges span 150-500 mm/s, PrintSim's figures are at 300 mm/s. With a second mode at 1.4x
(±5% bed, AWD preset; none / ±3% / ±2%): a 15% share 1.125 / 1.50 / 1.875 (Kalico 1.12-1.25 / 1.50 /
1.88), 30% 1.125 / 1.25 / 1.25 (1.12 / 1.25-1.38 / 1.25-1.75), 50% 0.875 / 1.00 / 1.00 (0.88-1.00 /
1.00-1.12 / 1.00-1.12). With a second mode at 1.4x (±12.3% bed, AWD preset; none / ±5% / ±3% / ±2%): a 15% share 0.875 /
1.375 / 2.00 / 2.375 (Kalico 0.75-0.88 / 1.38 / 1.88-2.00 / 2.38), 30% 0.875 / 1.375 / 1.625 / 1.50
(0.75-0.88 / 1.38 / 1.62-1.75 / 1.50-1.88), 50% 0.625 / 1.125 / 1.125 / 1.125 (0.62-0.88 / 1.12). The
2WD stand-in agrees too except at a 50% share without a map, 1.0 against 0.62-0.88. Kalico's
second-peak height table (share 0.15-1.0, damping 0.03-0.08, divided / not divided) is reproduced to a
point.

**Heat** (`belt_heat_check`, `kalico_usable_accel.{x,y}.belt_heat`). A belt tensioned on a 22 °C frame
and run at 60 °C and 85 °C, two ways: the tension from PrintSim's thermal model
(`components.belt_thermal_tension_delta_n`, frame CTE against cord CTE) and the tension ratios of a
community pluck measurement on one machine (198 Hz cold, 237 Hz at 65 °C, 259 Hz at 85 °C, so 1.43x
and 1.71x the cold tension; belt, span and frame unknown; Monolith Discord). The axis frequency follows
the belt's tension-dependent stiffness through its share of the axis compliance,
$\Delta f/f = \big((1 - s_b) + s_b\,k(T_{\text{cold}})/k(T)\big)^{-1/2} - 1$, also reported at a
quarter to one and a half times the cold tension, with whether a map taken cold stays within its
residual error hot. The drive model does not soften the belt teeth with temperature, so only the
tension moves it.

**Reproduced reference** (clean 100 Hz axis, $\zeta = 0.05$, Kalico's synthetic PSD and calibrator
path, `tests/test_kalico_usable_accel.py`). On Kalico's default ±5% bed:

| Belt frequency known to | Window (periods) | Gain | Limited by | Kalico |
| :--- | :---: | :---: | :--- | :--- |
| ±5% (no map) | 0.75 | 1.52x | ringing | 0.75, 1.5x, ringing |
| ±3% | 0.65 | 1.96x | ringing | 0.65, 2.0x, ringing |
| ±2% | 0.60 | 2.42x | ringing | 0.60, 2.4x, ringing |
| ±1% | 0.60 | 2.90x | rounding (window held by the motor limit) | 0.60, 2.9x, rounding |

On a ±12.3% bed (Kalico's default until 2026-11-30, passed explicitly):

| Belt frequency known to | Window (periods) | Gain | Limited by | Kalico |
| :--- | :---: | :---: | :--- | :--- |
| ±12.3% (no map) | 0.85 | 1.13x | ringing | 0.85, 1.1x, ringing |
| ±5% | 0.65 | 2.09x | ringing | 0.65, 2.1x, ringing |
| ±3% | 0.60 | 2.95x | rounding | 0.60, 2.9x, rounding |
| ±2% | 0.60 | 3.18x | rounding (window held by the motor limit) | 0.60, 3.2x, rounding |

**Monolith** (`examples/voron_monolith_awd.yaml`, `printsim evaluate --fine-detail`, 300 mm/s;
usable mm/s² as corner / whole chain / fine detail → expected; map error includes the large-deflection
shift). Y axis:

| Build | Drive | Stock | PrintSim spread, map adds nothing | ±12.3%, no map | ±12.3%, map ±5% | ±12.3%, map ±3% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| AWD | open-loop steppers | 30,100 | ±3.07%: 41,300 / 39,600 / 41,400 → 39,600 | 30,100 | 52,500 / 49,100 / 45,200 → 45,200 | 68,200 / 62,500 / 52,700 → 52,700 |
| AWD | FOC + host table | 29,800 | ±4.22%: 33,700 / 33,100 / 33,500 → 33,100 | 29,800 | 51,500 / 48,200 / 41,000 → 41,000 | 66,800 / 61,200 / 59,600 → 59,600 |
| 2WD | open-loop steppers | 15,800 | ±1.93%: 23,300 / 22,100 / 23,700 → 22,100 | 15,800 | 27,200 / 25,500 / 23,700 → 23,700 | 35,600 / 32,600 / 31,600 → 31,600 |
| 2WD | FOC + host table | 15,700 | ±2.31%: 21,400 / 20,500 / 21,600 → 20,500 | 15,700 | 26,000 / 24,400 / 23,600 → 23,600 | 33,800 / 31,100 / 31,400 → 31,100 |

At Kalico's default ±5% bed (`kalico_default_spread`, rerun 2026-12-02 with the fine detail checked):

| Build | Drive | Stock | ±5%, no map | ±5%, map ±3% | ±5%, map ±2% |
| :--- | :--- | ---: | ---: | ---: | ---: |
| AWD | open-loop steppers | 30,100 | 34,900 / 34,200 / 33,900 → 33,900 | 44,400 / 42,300 / 45,200 → 42,300 | 52,600 / 49,200 / 52,700 → 49,200 |
| AWD | FOC + host table | 29,800 | 32,800 / 32,400 / 33,500 → 32,400 | 41,000 / 39,300 / 37,300 → 37,300 | 48,200 / 45,400 / 48,400 → 45,400 |
| 2WD | open-loop steppers | 15,900 | 17,200 / 17,000 / 17,900 → 17,000 | 21,800 / 21,000 / 21,900 → 21,000 | 25,800 / 24,300 / 25,800 → 24,300 |
| 2WD | FOC + host table | 15,700 | 16,300 / 16,200 / 15,700 → 15,700 | 21,000 / 20,200 / 21,600 → 20,200 | 25,100 / 23,700 / 25,500 → 23,700 |

Kalico's own ±5% figures on its presets (README_AWD.md, 71ba412a), Y: AWD 28,000 → about 35,000 (no
map), 42,000 (±3%) and 53,000 (±2%); 2WD 16,000 → about 20,000, 24,000 and 30,000. PrintSim's AWD rows
sit close (1.12x / 1.41x / 1.64x on steppers against 1.25x / 1.5x / 1.9x); its 2WD rows sit lower
(1.07x / 1.32x / 1.53x) because PrintSim damps the 2WD Y mode more (ζ 0.073, AWD 0.064, against
Kalico's 0.05; at 0.05 the rule gives the 2WD axis 1.27x without a map and 1.65x at ±3%, Kalico's
1.26-1.30x and 1.70-1.72x). Map errors include the large-deflection shift (±3.03-3.13% and
±2.04-2.19%).

At ±12.3%, Kalico's own figures on its presets: AWD 28,000 → about 40,000 (±5%) and 59,000 (±3%), 2WD 16,000 →
about 23,000 and 30,000-34,000. PrintSim's AWD ±3% figure (1.75x) is below Kalico's 2.12x because its
map error includes the large-deflection shift, ±3.35% (at exactly ±3% the check gives 2.125x, Kalico's
figure). All four rows were re-run after the damping calibration (#54) and the servo-loop fix (audit
B-29). The FOC rows had rested on an over-damped servo model (velocity loop 120 Hz, belt mode ζ 0.40):
the workspace map spread AWD FOC Y ±13.72% (B-28's followed belt mode; 2WD ±2.69%), so no window beat
`smooth_mzv` at PrintSim's spread. At the driver's 450 Hz the spread is ±4.22% (2WD ±2.31%), close to
Kalico's rotor-held estimate of ±4.4%: AWD FOC now gains without a map (29,800 → 33,100), a ±3% map
takes it to 37,200 checked (38,700 interpolated) and a ±5% map adds nothing; 2WD 19,100 → 20,500. The
±12.3% columns are unchanged by B-29. Without a map at ±12.3% no window beats `smooth_mzv` (the
interpolated fine-detail figure is below stock): `smooth_mzv` stays the better choice. The second mode at the nozzle on Y is small: AWD 8% at centre (toolhead pitch at 206 Hz,
2.13x; predicted second peak 0.8% of the main one divided by frequency, 1.6% not divided), 4% at the
left edge (214 Hz) and 3% at the right (gantry racking, 166 Hz, 1.63x; shoulder only); the 126 Hz pitch
mode carries 0.5% (below the 1% floor). 2WD finds none within 2.2x of its 74.5 Hz axis mode. Racking
sits at 1.62-1.92x the Y mode on AWD (2.2-2.5x on 2WD) and grows toward the X edges (AWD 0.06% at
centre, 0.24% and 1.83% of the peak toolhead acceleration at the edges). The earlier 35% / 15% test
passes at every position.

X axis (the second mode is stronger): AWD toolhead pitch at 206 Hz (1.41-1.44x) carries 18-19% of the
nozzle's motion (predicted peak 13-15% divided, 18-21% not), and a nozzle-whip mode at 256 Hz (1.74x)
carries 52-58% at the X edges; the FE mode list ends at 249-256 Hz, below 2.2x (315 Hz). Open-loop
AWD, stock 54,900: PrintSim spread ±3.29% 84,000 / 79,700 / 82,300 → 79,700 (whole chain); ±12.3% no
map 48,000 (fine detail); ±5% 103,100 / 95,900 / 82,300 → 82,300; ±3% 136,100 / 123,900 / 96,100 →
96,100. 2WD X (stock 32,900): ±5% 49,400, ±3% 69,900 expected at ±12.3%, a 210 Hz mode at 20-22%.

**Heat** on the Monolith (65 N cold, belt 66% of the Y compliance on AWD): PrintSim's thermal model
gives 82.5 N at 60 °C and 93.9 N at 85 °C (1.30x at 65 °C and 1.45x at 85 °C, against the pluck
measurement's 1.43x and 1.71x on another machine: the model's rise is 30-37% smaller). Y moves +0.49%
at 60 °C and +0.65% at 85 °C (pluck ratios +0.60% and +0.76%), X +0.34% / +0.44% (+0.41% / +0.52%),
2WD Y +0.54% / +0.70% (+0.65% / +0.83%). A map taken cold stays within ±3% either way. Above the cold
tension the frequency barely moves ($f \propto T^{0.03}$ on Y); below it it falls fast: −1.1% at 0.75x,
−3.8% at 0.5x, −10.7% at 0.25x, the regime of a 2WD Trident measured 11-16% lower with slack belts the
next morning (not a controlled test).

`tests/test_kalico_usable_accel.py::test_cross_check_against_kalico_usable_accel` checks the
kernels, the residual estimate, the moments, the anchor fit and every window of `recommend()`
against a Kalico checkout (`$KALICO_DIR`, default `~/Projects/kalico`) and skips without one.

**Contract with Kalico's simulator.** `scripts/sim_awd_corexy.py --machines` reads
`geometry.mass_summary.{x,y}_moving_mass_g`, `modal_fea.shaper_{x,y}.{belt,bracket,structural,effective}_freq_hz`,
`max_accel_mm_s2`, `recommended_shaper`, `modal_fea.shaper_graphs.{x,y}.damping_ratio` and
`kinematics.{drive_mode,xy_motor_count,pulley_circumference_mm}` from `printsim evaluate --json`.
`tests/test_kalico_recalibration.py::test_evaluate_json_keeps_the_keys_kalico_simulator_reads` pins them.

### 4.4 Automatic Selection per Firmware (`SHAPER_FIRMWARE_RULES`, `kinematics.shaper_firmware`)

`input_shaper: auto` reproduces one firmware's `SHAPER_CALIBRATE` pick. The three rules differ in how a frequency is scored and how shapers are compared. ZV, MZV and ZVD have one definition. EI, 2HUMP_EI and 3HUMP_EI have three, and the firmware changed them on its own dates (`kinematics.shaper_ei_defs`, below).

**Klipper before c339bb0c (`klipper_legacy`).** With $P$ the fitted PSD, $\tau = P_{\max}/20$ and test damping ratios $\zeta_t \in \{0.075, 0.1, 0.15\}$:
$$v_s = \max_{\zeta_t} \frac{\sum_f \max\big(V_s(f;\zeta_t)\,P(f) - \tau,\ 0\big)}{\sum_f \max\big(P(f) - \tau,\ 0\big)}, \qquad \text{score}_s = \sigma_s\,(v_s^{1.5} + 0.2\,v_s + 0.01)$$
Each shaper takes the lowest-score frequency with $v < 1.1\,v_{\min}$. Shapers are then walked in the order ZV, MZV, EI, 2HUMP_EI, 3HUMP_EI, and a later one replaces the leader when $\text{score} \cdot 1.2 < \text{score}_{\text{best}}$, or $\text{score} \cdot 1.05 < \text{score}_{\text{best}}$ with $\sigma \cdot 1.1 < \sigma_{\text{best}}$.

**Klipper since c339bb0c (`klipper`, default; "Reworked best shaper recommendations"; authored 2025-10-19, on master 2025-11-21).** The frequency choice allows $v < 1.1\,v_{\min} + 0.0005$. Two steps are added to the walk:
1. After each shaper, its frequencies are walked upward. One with both less vibration and less smoothing than the leader takes the lead, and later ones must beat it in turn.
2. If ZV still leads, the first other shaper with $1.1\,v < v_{\text{ZV}}$ replaces it.

ZV's notch is exact only at the design damping 0.1, so pessimised over $\zeta_t$ a clean single peak leaves $v_{\text{ZV}} \approx 0.3$–$0.9\,\%$ and $v_{\text{MZV}} \approx 0$. Step 2 therefore fires on almost every graph: on the 74 benchmark axes PrintSim's synthesized graphs give ZV under this rule on none.

Step 1 makes the MZV frequency a step function of the design. When MZV beats ZV on score, it stays at its own optimum. When it does not, the walk stops at the first MZV frequency whose smoothing just beats ZV's, which can sit below that optimum. On the dderg VT 300 X axis the ZV/MZV score ratio is 1.198, and MZV lands at 176.2 Hz instead of 185.5 Hz. PrintSim searches that crossing on Klipper's 0.2 Hz step (`refine` in `_walk_shaper_selection`); its own rows are 1.25 Hz apart there. The rule was implemented from the c339bb0c source (`find_best_shaper`, `fit_shaper`) and checked against Klipper baf188bd62's own `find_best_shaper` on 2026-11-30 (EI-family check below). Picks agree on 11 of 13 PSDs. The two misses are this step: on a clean 126 Hz peak and dderg's Y PSD, Klipper's walk moves MZV to 134.2 Hz, whose smoothing beats ZV's by less than $10^{-5}$ mm. PrintSim's ZV fit sits 0.07 Hz above Klipper's 0.2 Hz grid point, so its smoothing is that much lower and MZV stays at 131.6 Hz.

**Kalico main (`kalico`).** This is upstream Kalico (bleeding-edge-v2) from 2026-11-02 on (94d2a103 .. 7ffe179f). Its tip fb4e09bc differs from b24155fd only by a speed-up of the smoother smoothing, a SAVE_CONFIG fix and a 3HUMP_EI coefficient fix. Before that, Kalico's `shaper_calibrate.py` was Klipper's legacy code line for line (fb200af0, 2026-10-05: the five classic shapers, Klipper's score, 1.2 / 1.05 / 1.1), so the benchmark evaluates an earlier Kalico run under `klipper_legacy` (pick rule `kalico_pre_2026_11`). The vibration estimate is the shaped step response's worst backward velocity relative to the unshaped one: 1000 samples over the shaper plus two periods, pessimised over $\zeta_t$ before the sum and interpolated from a 1 Hz shaper over $f/f_s \in [0, 10)$. The threshold rises with frequency, and sums are weighted by $f^2$:
$$\tau(f) = \max_f\!\big(P/f\big)\,\frac{f + 5}{33.3}, \qquad v_s = \frac{\sum_f \max\big(V_s P - \tau,\ 0\big) f^2}{\sum_f P f^2}, \qquad \text{score} = \sigma(2v^{1.5} + 0.2v + 0.001 + 0.002\,\sigma)$$
- **Smoothing:** $S_{90} = \tfrac{1}{D}\sqrt{X^2 + Y^2}$, summing both sides of the centroid.
- **Frequency choice:** the lowest score with $v < 1.2\,v_{\min}$ or $v < v_{\min} + 0.0075$.
- **Replacement:** by 20 % score, or 3 % score with 1 % less smoothing.
- **Automatic list** (`KALICO_AUTOTUNE_SHAPERS`): the six smoothers first, in Kalico's order, then `mzv`, `ei`, `2hump_ei`. There is no plain `zv`. An explicit `shaper_names` list is Kalico's whole pool, as `SHAPER_CALIBRATE SHAPERS=…` is. Without one the rule also fits ZV and 3HUMP_EI, and reports them without considering them.
- **EI, 2HUMP_EI and 3HUMP_EI** are the damping polynomials (`kalico_shaper_pulses`, `shaper_ei_defs` below), which Kalico took from Klipper on 2026-11-02. Until 2026-11-30 PrintSim's Kalico 3HUMP_EI was the closed form, 6–48 Hz off Kalico's own fit; Kalico reports it but does not consider it.

Each smoother is scored as the polynomial itself, as Kalico does:
- **Vibration** (`kalico_estimate_smoother`): the step response is convolved with $w$ on the grid from $-t_{sm}$ to $t_{sm}/2 + \max(1.5/f,\ 2t_{sm})$. Kalico sums over strided windows. PrintSim does the same sums as one FFT convolution per row, which agrees with Kalico's function to $3\times10^{-13}$ and is about 7x faster.
- **Smoothing** (`kalico_smoother_smoothing`): Kalico's trapezoid integrals of $w(-t)$ over 100 points, centred on its centroid. Tuning only rescales time, so each fit computes five moments once and scales them by $1/f$ and $1/f^2$ (`kalico_smoother_smoothing_at`, $10^{-15}$ relative).
- **Test frequencies** (`kalico_test_freqs`, `firmware_test_freqs`): Kalico's own grid, from each smoother's `min_freq` (18–26 Hz) to 215 Hz at 0.2 Hz. A smoother is a low-pass filter, so a low frequency that filters the whole peak away can leave the least vibration. On a clean 120 Hz peak Kalico fits `smooth_zv` at 20.2 Hz, and only the full grid reproduces that.
- **`smooth_zv` on stiff machines.** On a clean $\zeta = 0.05$ peak, `smooth_zv`'s fit stays on the peak up to about 92 Hz (90.6 Hz on a 90 Hz peak, 1.27 % residual). From about 96 Hz it drops to the grid floor: 18 Hz leaves no vibration, its best frequency near the peak leaves 1.3–1.9 %, outside Kalico's $+0.75$ pp window, and the lowest score inside the window is near 20 Hz. On a $\zeta = 0.1$ peak it is low already at 80 Hz. This is Kalico's own behaviour, not a port fault. Kalico main b24155fd's `find_best_shaper`, run on the same PSDs, gives `smooth_zv` 20.8 Hz on a 125 Hz peak and 27.0 Hz on a 178 Hz peak (`KALICO_REFERENCE` `clean125`, `clean178`). Every other smoother, the pick and its max accel agree to the printed digit. With `square_corner_velocity` 50 (dderg's VT 300 row) `smooth_zv`'s max accel there is 0, in Kalico too: the scv term alone exceeds the 0.12 mm target smoothing, and `find_max_accel` returns 0 when even 0.01 mm/s² fails. The low fit never wins the pick (its smoothing is 0.2–0.7 mm). It matters only when a benchmark row records a `smooth_zv` frequency. Kalico's `max_smoothing` (`[resonance_tester]` or `SHAPER_CALIBRATE MAX_SMOOTHING=`, `kinematics.shaper_max_smoothing_mm`, below) stops its high-to-low sweep before the floor and returns its least-vibration frequency so far: 127.0 Hz on dderg's Y PSD at any value from 0.08 to 0.3 mm.

The per-process cost is the 18 ratio tables (six smoothers × three test damping ratios, about 0.4 s, cached), then about 0.1 s per axis.

**`max_smoothing` (all three rules; `kinematics.shaper_max_smoothing_mm`, `calibrate_axis_shapers(max_smoothing_mm=…)`).** Klipper and Kalico read `[resonance_tester] max_smoothing` or `SHAPER_CALIBRATE MAX_SMOOTHING=` (at least 0.05 mm; no limit by default). `fit_shaper` walks its test frequencies from the top down. At the first one whose smoothing $\sigma$ exceeds the limit, it returns the least-vibration frequency walked so far and skips its score-based choice: `if max_smoothing and shaper_smoothing > max_smoothing and best_res: return best_res`. The line is the same in Klipper before and after c339bb0c and in Kalico main. Klipper since c339bb0c also returns the frequencies it walked, so its hand-over (step 1 above) only sees frequencies within the limit. Smoothing grows as the frequency falls, so any limit below a shaper's smoothing at its `min_freq` binds. A set limit therefore always swaps the score-based choice for the least vibration above the limit, even a loose one: on a clean 60 Hz peak Klipper's ZV moves from 60.2 to 60.0 Hz at every limit from 0.05 to 0.3 mm.

When a limit is set, PrintSim walks the firmware's own grid for every shaper (`firmware_test_freqs`: `min_freq` to 215 Hz at 0.2 Hz, 1 Hz with `fast_diagnostic`), top down, 64 frequencies at a time, and `fit_rows` keeps only the frequencies walked. A limit that never binds leaves the usual fit, coarse-plus-fine grid included. ZV readiness ignores the limit, because it judges the graph. The graph reports the limit as `max_smoothing_mm` (absent when unset). A set limit adds about 0.6 s to an evaluation under the Klipper rules and 0.25 s under Kalico. A benchmark row records a run's value as `firmware.max_smoothing_mm`, and only when the source shows it. No row does yet, so the benchmark is unchanged.

Check against each firmware's own `find_best_shaper` on 2026-11-30 (`tests/test_shaper_firmware_rules.py::MAX_SMOOTHING_REFERENCE`): eight PSDs (clean peaks at 40–126 Hz, a wide peak, a 2× harmonic, dderg VT 300's X and Y) × limits 0.05, 0.08, 0.1, 0.15, 0.2 and 0.3 mm, at scv 50 on dderg's two PSDs and the clean 126 Hz peak, 5 on the others:
- **Kalico main b24155fd:** picks 48/48, and every limited fit lands on Kalico's frequency, classic shapers included, because both walk the same 0.2 Hz grid. On dderg's Y PSD (126 Hz, scv 50) `smooth_zv` moves from 22.0 Hz (max accel 0) to 128.6 Hz (2.32 %, 37,100 mm/s²) at a limit of 0.1–0.3 mm, near his 122 Hz (20.4 → 127.0 Hz, 1.53 %, 35,700 mm/s² before the graph carried the unresolved upper mode, §4.6; Kalico's own `find_best_shaper` re-run on the new PSD gives the same). Kalico's pick stays `smooth_mzv` (125.2 Hz, then 125.0 Hz). dderg's row is still compared without a limit until his run's settings are known.
- **Klipper 16b4b6b302** (the last `shaper_calibrate.py` before c339bb0c, `klipper_legacy`): picks 48/48, every fit on Klipper's frequency.
- **Klipper baf188bd62** (master on 2025-11-21, `klipper`): ZV and MZV fits agree on every case and picks on 46/48. EI, 2HUMP_EI and 3HUMP_EI were then up to 12 Hz apart, with or without a limit. Klipper redefined them in 5da026a337 (2025-09-22, "Updated definitions of *EI input shapers") as damping-polynomial fits, and PrintSim's Klipper rules fitted the earlier closed forms until the EI-family change below (`shaper_ei_defs`). Run with the earlier `shaper_defs.py`, baf188bd62's `shaper_calibrate.py` reproduces every limited fit of all five shapers and 48/48 picks, so the walk and hand-over are ported exactly. With the polynomial definitions, every limited fit of all five shapers lands on Klipper's own frequency, with `shaper_defs.py` at baf188bd62 and at 0d1445a723 (42/42 picks on seven PSDs × six limits, scv 5; `MAX_SMOOTHING_REFERENCE` `klipper/*` pins four). Klipper master (e6c3e65f) gives the same picks and ZV to 2HUMP_EI fits as baf188bd62. Only its 3HUMP_EI differs, after 0d1445a723 (2026-03-31) fixed a missing comma in that shaper's table (`polynomial` against `polynomial_missing_comma`). Master's `max_vibrations` option (added 2026-04-28) is not modelled.

Check against Kalico's own `find_best_shaper` (Kalico main b24155fd, run from the local checkout; `tests/test_shaper_firmware_rules.py::KALICO_REFERENCE`) on ten synthesized PSDs: clean peaks at 30–160 Hz, wide peaks ($\zeta$ 0.10–0.11), a 2× harmonic, and two close peaks:
- **Kalico's default list:** picks agree 10/10. Kalico recommends `smooth_mzv` on six, `smooth_ei` on the two wide peaks, and `smooth_zv` at 30 and 40 Hz. At 40 Hz `smooth_mzv` scores 0.4 % lower, short of the 3 % needed to switch. Smoother frequencies and vibrations agree to $10^{-12}$, and max accel to Kalico's printed rounding.
- **The classic list** (zv, mzv, ei, 2hump_ei): picks agree 10/10, including ZV at 40 Hz once it is asked for. Frequencies agree within 0.18 Hz and vibrations within 0.01 percentage points, because PrintSim fits these shapers on its 0.25 Hz steps. Until Kalico's EI and 2HUMP_EI were ported, the EI fits were up to 5 Hz off Kalico's and the 2HUMP_EI fits up to 46 Hz off (on the 160 Hz peak, where PrintSim's fit ran to its 215 Hz ceiling), and the classic-list pick at 40 Hz was MZV where Kalico picks ZV.

**EI, 2HUMP_EI and 3HUMP_EI definitions (`kinematics.shaper_ei_defs`, `SHAPER_EI_DEFS`).** Klipper 5da026a337 ("input_shaper: Updated definitions of *EI input shapers", 2025-09-22) replaced the closed forms with fits over the damping ratio $\zeta$. With $v = 1/20$ and $t_d = 1 / (f_s\sqrt{1-\zeta^2})$, EI is
$$a_1 = (0.24968 + 0.24961v) + \big[(0.80008 + 1.23328v) + (0.49599 + 3.17316v)\zeta\big]\zeta, \qquad a_3 = (0.25149 + 0.21474v) + \big[(-0.83249 + 1.41498v) + (0.85181 - 4.90094v)\zeta\big]\zeta,$$
$a_2 = 1 - a_1 - a_3$, and pulse times $0,\ t_2 t_d,\ t_d$ with $t_2 = 0.4999 + \big[(0.46159 + 8.57843v)v + ((4.26169 - 108.644v)v + (1.75601 + 336.989v)v\,\zeta)\zeta\big]\zeta$. 2HUMP_EI (four pulses) and 3HUMP_EI (five) are tables of cubics in $\zeta$: pulse $i$ is at $T_i = \sum_j t_{ij}\zeta^j / f_s$, with no damped-period factor, and has amplitude $A_i = \sum_j a_{ij}\zeta^j$ (`_shaper_from_expansion_coeffs`, Horner's rule as in Klipper). At $\zeta = 0$ they agree with the closed forms to $3\times10^{-3}$ (amplitudes and times in units of $1/f_s$). At the design damping 0.1, the polynomial EI keeps its 5 % residual at the tuned frequency, where the closed form drifts to 3.6 %.

Klipper's 3HUMP_EI table had a missing comma until 0d1445a723 (2026-03-31): its first amplitude row `[0.11275, 0.76632, 3.29160 -1.44380]` has three entries. `_get_shaper_from_expansion_coeffs` takes the polynomial order from that row, so every 3HUMP_EI pulse lost its cubic term, and the first one's quadratic coefficient became 1.8478. The amplitudes then sum to 0.986 at $\zeta = 0.1$, which the firmware's division by the sum hides. Kalico took the same tables on 2026-11-02 (1bf4608f), comma included, and fixed it on 2026-11-18 (9c85e6ec). Kalico main b24155fd still has it. So:

| `shaper_ei_defs` | Klipper | Kalico |
| :--- | :--- | :--- |
| `closed_form` | before 2025-09-22; every release up to v0.13.0 | before 2026-11-02 |
| `polynomial_missing_comma` | 2025-09-22 to 2026-03-31 | 2026-11-02 to 2026-11-18 |
| `polynomial` | since 2026-03-31; v0.14.0 | since 2026-11-18 |

`auto` (the default) is each rule's own (`DEFAULT_SHAPER_EI_DEFS`): `polynomial` under `klipper` and `kalico`, and `closed_form` under `klipper_legacy`, whose code shipped with the closed forms in every tagged release. The graph reports the one used as `shaper_ei_defs`, and `refit_axis_shapers` keeps an explicit choice. The polynomial 3HUMP_EI fits at 2.0–2.1× the peak frequency, past the 2.0× top of the closed form's search window, so its window reaches 2.4× (`_POLYNOMIAL_EI_HI_MULT`). Closed-form fits keep their grid exactly.

The printer is simulated with the same definition it is fitted with. G-code junction ringing and corner smoothing (`gcode/simulator.py`), the ballbar corner and circle (`gcode/ballbar.py`), the command-side shaper attenuation of the VFA sweep (`fea/mechatronics.py` `compute_vfa_speed_sweep`) and the step response all build EI, 2HUMP_EI and 3HUMP_EI from `resolve_shaper_ei_defs(kinematics.shaper_ei_defs, kinematics.shaper_firmware)`. That holds both for the recommended shaper and for a hand-picked one. The step response redrawn with toolhead active damping keeps the graph's own `shaper_ei_defs`. Until 2026-11-30 these used the closed forms under every rule, so a machine on current Klipper was simulated with a shaper its firmware no longer runs. `get_shaper_pulses` and `compute_step_response` called without a spec still default to `closed_form`. At the same tuned frequency and design damping 0.1, the polynomial shapers leave more residual vibration and smooth more. At 50 Hz, scored at $\zeta = 0.05$:

| Shaper | Residual, `closed_form` → `polynomial` | Corner smoothing at 10,000 mm/s², scv 5 (µm) |
| :--- | :--- | :--- |
| EI | 4.70 % → 6.48 % | 258 → 264 |
| 2HUMP_EI | 1.71 % → 2.48 % | 432 → 453 |
| 3HUMP_EI | 3.77 % → 7.25 % | 656 → 723 |

The G-code model's corner ringing scales with this residual: on a 90° corner it is 101.3 µm × residual, so 3HUMP_EI goes from 3.8 to 7.3 µm. The ballbar's 90° corner on `examples/corexy_voron_style.yaml`, all three shapers hand-picked, has residual ringing peak-to-peak EI 38.6 → 39.2 µm, 2HUMP_EI 26.4 → 26.1 µm and 3HUMP_EI 25.7 → 27.0 µm. Its path smoothing goes 192 → 193, 317 → 321 and 481 → 490 µm. The tuned frequency here is the coupled mode itself, so these shifts are smaller than those of the shaper's own residual. In the VFA sweep, total ripple moves by under 2 % at every speed. Its shaped parts move more at single speeds, where the shaper's attenuation is near a zero: up to 14 % for the electrical harmonic, and up to 2× for the step harmonic (3HUMP_EI on Y). Tests: `tests/test_shaper_ei_defs_simulation.py`.

The fits move with the definition. On one clean peak each sits at a fixed ratio to MZV's fitted frequency, from Klipper's own `fit_shaper` (`test_fit_ratios_tell_the_ei_definitions_apart`):

| Fit / MZV | EI | 2HUMP_EI | 3HUMP_EI |
| :--- | :--- | :--- | :--- |
| `closed_form` | 1.19–1.20 | 1.48–1.51 | 1.78–1.82 |
| `polynomial_missing_comma` | 1.20–1.23 | 1.54–1.58 | 1.93–1.96 |
| `polynomial` | 1.20–1.23 | 1.54–1.58 | 1.97–1.99 |

The ratios on a recorded run show which definition its firmware had, whatever its run date says.

Check against each firmware's own `find_best_shaper` on 2026-11-30 (`tests/test_shaper_firmware_rules.py::KLIPPER_EI_REFERENCE`). Ten PSDs: clean peaks at 30–126 Hz, a wide 60 Hz peak, a wide 90 Hz peak with a 150 Hz mode, a 2× harmonic, and dderg VT 300's X and Y; scv 5, and 50 on three. Four Klipper builds were run:
- `shaper_calibrate.py` baf188bd62 (master on 2025-11-21, the `klipper` rule) with `shaper_defs.py` baf188bd62 (missing comma) and 0d1445a723 (fixed);
- the legacy `shaper_calibrate.py` 16b4b6b302 (`klipper_legacy`) with `shaper_defs.py` 5da026a337 (missing comma) and 16b4b6b302 (closed forms).

Every EI, 2HUMP_EI and 3HUMP_EI fit agrees within 0.21 Hz, PrintSim's 0.25 Hz grid against Klipper's 0.2 Hz. Picks agree on 13/13 under the legacy rule and on 11/13 under the current one (the MZV step above). Before this change the `klipper` rule's fits were up to 4.4 Hz off on EI, 12.1 Hz on 2HUMP_EI and 17.1 Hz on 3HUMP_EI; the legacy rule was already right for builds before 2025-09-22. With `max_smoothing` (above) every limited fit of all five shapers lands on Klipper's own frequency, and picks agree 42/42 on seven PSDs × six limits, for all four builds. The two polynomial versions are told apart: fitted with the wrong one, 3HUMP_EI is up to 3.5 Hz off. Kalico b24155fd (missing comma) and its upstream tip fb4e09bc (fixed) agree within 0.08 Hz (EI), 0.12 Hz (2HUMP_EI) and 0.22 Hz (3HUMP_EI) on eight PSDs.

**Benchmark.** Shaper-type agreement with the 74 measured axes is 36 under `klipper_legacy` and 63 under `klipper`. Matched-type frequency MAPE is unchanged (8.28 %), because the benchmark compares each shaper's own fit (`ShaperCandidate.own_fit`). A row that records which rule made its pick (`firmware`, see `docs/GOLD_STANDARD_MACHINES.md`) is evaluated under that rule (`PICK_RULE_SHAPER_FIRMWARE`). For current-Klipper rows the comparison uses the frequency Klipper's console prints, after the hand-over. Once 21 rows recorded their firmware (14 Klipper before c339bb0c, 1 Kalico, the rest by name only), matched-type MAPE moved from 8.28 % to 8.34 %. The 14 pre-change rows each move by 0.02–1.6 Hz under the legacy rule's own frequency choice. The Kalico row (dderg VT 300) moves X 185.5 → 176.1 Hz under Kalico's fitting; its real shapers are Kalico smoothers, which PrintSim does not fit. Shake&Tune rows then followed their firmware's rule too, because Shake&Tune prints the firmware's own `find_best_shaper` pick beside its own one (`measurement_tool`). Four of them (jeff.k ×2, TurtDev, richardjm) moved to the legacy rule, and MAPE went to 8.31 %. Recorded recommendations agree 7 of 10, all under the pre-change rule. Over all 74 axes with a named type (`type_agreement_all_rows`: recommendation when recorded, else the recorded shaper), each row's own rule agrees on 46. Every axis under current Klipper / legacy / Kalico agrees on 63 / 36 / 0. Kalico agrees on none: with its smoothers modelled, its automatic pick is always a smoother, and no recorded type is one. The 34 axes on pre-change Klipper agree on 15 under that rule, and the 34 with unknown firmware on 28 under the default. This is the same over-clean-PSD pattern as the ZV picks above. Reading the remaining graph legends (Klipper `Recommended shaper:` lines and Shake&Tune's firmware line) raised the recorded recommendations to 32 axes, which agree on 18: 10 of 20 under the pre-change rule and 8 of 12 where the firmware is not known. On CloakedWayne's 300 mm testbed the legacy rule picks ZV on all eight recorded axes; Klipper recommended ZV on two (ZV residual 0.7 %) and MZV on six (ZV residual 1.0–2.1 %). dderg's X is now compared as Kalico's `smooth_mzv`. His Y stays on plain ZV: the `smooth_zv` fit on that row sits at 20.4 Hz with max accel 0, which is Kalico's own default result on that PSD (see the `smooth_zv` item above), so his recorded 122 Hz came from a `max_smoothing` limit (127.0 Hz) or a hand-set value. MAPE 8.31 → 8.52 %, mostly from splitting the two-machine VzBot 2WD row (FlashSavage's hand-set ZV at 1.1 A reads −16 % / −25 %). Tridentbert's two Shake&Tune runs (Kalico fb200af0, 2026-10-11 and 2026-11-01) then joined as `kalico_pre_2026_11`. Shake&Tune v6 calls the firmware's `find_best_shaper` with `shapers=None`, and his graphs list exactly Klipper's five shapers. Their recorded picks (EI, the "For low vibrations" line) agree 0 of 4: PrintSim picks MZV, which is Shake&Tune's own "For performance" choice. Over the 81 named axes each row's own rule agrees on 49, and MAPE goes 8.52 → 8.37 %. Since the synthesized graph carries the unresolved upper mode (§4.6, 2026-11-30): pre-change rows 26 of 34, recorded recommendations 22 of 36, own rule 59 of 81, legacy / current / Kalico 57 / 59 / 1, matched-type MAPE 8.18 %. Each row then fitted EI, 2HUMP_EI and 3HUMP_EI as its build defined them (`shaper_ei_defs` from the firmware and run date, `kb/shaper_benchmarks.py` `shaper_ei_defs`). A Klipper run on the old rule dated after 2025-11-21, or a Kalico one after 2026-11-02, is on an older build and keeps the rule's own. Five rows record the definition their own fits show (`firmware.shaper_ei_defs`). zruncho's M0 2WD run (2026-05-25) has fit/MZV ratios of 1.201 / 1.502 / 1.809 on X and 1.194 / 1.485 / 1.781 on Y, and CloakedWayne's three belt-shootout runs (2026-08-05) EI/MZV 1.193–1.195. All four are closed forms, though their dates are after the change; zruncho's earlier AWD run follows from his 2WD one. yamisam's Y (2026-10-27) reads 1.228 / 1.584 / 1.982, the fixed polynomials. With the upper mode in, the change moves two rows' matched fits. yamisam's EI goes from 84.1 to 86.3 Hz on X (101.0 measured; −16.8 → −14.6 %) and from 54.0 to 55.6 Hz on Y (53.8; +0.4 → +3.4 %). The undated Ender 3 community row's Y EI goes from 54.3 to 55.6 Hz (37.5; +44.8 → +48.3 %). sphinx_nef's Y EI and 2HUMP_EI fits move (EI +1.6 → +4.4 %, 2HUMP_EI −4.9 → +1.0 %). Matched-type MAPE goes 8.18 → 8.23 % (tier 1 7.14 → 7.15 %), all-fit MAPE 6.93 → 7.04 %. Type agreement (own rule 59 of 81) and the sweeps (21/21, ratio MAPE 3.12 %) are unchanged. Both baselines were re-saved at 8.23 %. That also picks up three RatRig X rows at −0.2 Hz that main already gave and the saved baseline did not. *(Historical November 2026 progression; the current `shaper_baseline.json` spans 97 configurations / 173 axes at `7.44%` overall MAPE and `50/50` controlled sweeps — see [`../SHAPER_EVIDENCE.md`](../SHAPER_EVIDENCE.md) and [`../MODEL_CONFIDENCE_AND_REFERENCES.md`](../MODEL_CONFIDENCE_AND_REFERENCES.md).)*

**Reading a CSV (`load_shaper_fit_psd`).** This mirrors upstream Klipper's `scripts/calibrate_shaper.py`: `psd_xyz` (all three axes, so cross-axis motion and a rotated sensor count), divided by $f + 0.1$ with Klipper's $e^{1 - (10/(f+0.1))^2}$ roll-off below 10 Hz, or Kalico's $\tanh(0.1 f)$.
- TEST_RESONANCES saves `resonances_*.csv` before that step, so those files are divided.
- SHAPER_CALIBRATE saves `calibration_data_*.csv` after it, with shaper columns, so those are not. Older Klipper writes `mzv(53.8)`-style columns. Current Klipper writes a `shapers:` column (empty in every row) and then the shapers; PrintSim rejected that header before 2026-11-30.
- The fit band is $[5, 200]$ Hz. 200 Hz is Klipper's `MAX_FREQ`, and `fit_shaper` keeps bins with $f \le$ `max_freq`.
- The touchstone KB's CSV extractor (`parse_klipper_shaper_csv`, `printsim kb ingest`) finds its peaks on this PSD too. Until 2026-11-30 it used `psd_xyz` as stored, so on the Achilles Trident Y capture it reported 51.8 Hz, the X mode carried in `psd_xyz`, where Klipper's graph peaks at 37.7 Hz.

**Measured vs simulated (`calibrate-adxl`, `fit_printer_to_adxl`).** The measured side of the report is all read this way: the peak, the damping ratio, the overlay and its correlation, the recommended shaper, ZV readiness, and the `--fit` loss. One graph per axis (`measured_shaper_graph`) feeds all of them. `shaper-readiness` builds it the same way, so the two commands agree on a CSV. Each axis reports `measured_psd_column` and `measured_psd_divided_by_frequency`. Until 2026-11-30 the report fitted the axis column (`psd_x` / `psd_y`) without the division. Peak and damping are read this way too, for three reasons:
- The simulated PSD (`synthesize_axis_psd`) stands for this PSD. Its secondary-mode weights follow the $1/f$-normalised sweep, and its shaper pick is scored against picks Klipper made on this PSD (the 74-axis benchmark).
- One read gives one damping ratio per axis. Before, the report's damping ratio and ZV readiness's could disagree (Achilles Trident Y: 0.098 against 0.129).
- A rotated sensor puts the resonance in another column. On the Annex K3 captures, `psd_y` holds 99 % of the X file's main peak, and `psd_x` holds 95 % of the Y file's. The X axis column read gave a 91.5 Hz peak in cross-axis noise, and a damping ratio at the 0.02 floor.

On a clean single mode the division alone changes little: at most one 1.56 Hz bin of peak, and about 1.5 % of damping ratio (40–100 Hz, $\zeta$ 0.05–0.10). The large moves on the real captures in `data/touchstones/adxl_csvs/` come from the column and from secondary peaks:

| Capture | Before (axis column, not divided) | Now (`psd_xyz`, divided) |
| :--- | :--- | :--- |
| Achilles Trident X | 3HUMP_EI 91.5 Hz, 6,100 mm/s²; $\zeta$ 0.122 | MZV 50.2 Hz, 7,400 mm/s²; $\zeta$ 0.122 |
| Achilles Trident Y | MZV 36.6 Hz, 4,000 mm/s²; peak 36.1 Hz, $\zeta$ 0.098 | EI 45.8 Hz, 3,900 mm/s²; peak 37.7 Hz, $\zeta$ 0.129 |
| Annex K3 X | EI 114.9 Hz, 24,600 mm/s²; peak 91.5 Hz, $\zeta$ 0.020 | MZV 96.7 Hz, 27,600 mm/s²; peak 93.0 Hz, $\zeta$ 0.063 |
| Annex K3 Y | MZV 96.0 Hz, 27,200 mm/s²; peak 91.5 Hz | MZV 93.3 Hz, 25,600 mm/s²; peak 89.9 Hz |

- **Achilles Y:** `psd_xyz` carries the 50.3 Hz X mode at 89 % of the main peak. The pick moves to EI, and the correlation with the simulated Y graph drops from 0.88 to 0.69. SHAPER_CALIBRATE sees the same file this way.
- **Achilles fit:** against `voron_trident_300` with the benchmark's Tap overrides, the mean peak error falls from 5.0 % to 3.0 %, below the 3 % at which `--fit` searches the discrete knobs. The fit changes nothing before or after.
- **Annex K3 fit:** the K3 has no preset. Against `corexy_voron_style`, the fit makes the same two changes before and after.

`parse_adxl_csv` still returns the axis column as stored, for callers that want it. The report does not use it. Tests: `tests/test_adxl_calibration.py` (report against `load_shaper_fit_psd` + `calibrate_axis_shapers` under Klipper and Kalico, rotated sensor, `shapers:` header).

### 4.5 ZV Readiness (`fea/shaper_readiness.py`)

ZV's residual is $|V_{\text{ZV}}(f)| \approx |\cos(\pi f / 2 f_s)|$: zero at $f_s$ and $3f_s$, and close to 1 near $2f_s$. MZV's three impulses damp the whole band above its frequency. Energy near twice the main frequency is therefore what ZV cannot shape.

`zv_readiness` judges the graph under the legacy rule, the one under which cleaning the graph alone earns ZV:
- **Status:** `ready` when the legacy walk picks ZV; `close` when the shaper that displaced ZV did so by at most `CLOSE_CALL_MARGIN`; otherwise `not_ready`.
- **Attribution:** ZV's leftover $r(f) = \max(V_{\text{ZV}} P - \tau, 0)$ is split over the windows of the peaks above $\tau$ (valley to valley), plus a floor share.
- **What-if:** each peak holding at least 5 % is flattened to the chord between its valleys, and ZV and MZV are refitted. `zv_wins_without` is true when MZV's challenge strength drops to at most 1.
- **Width limit:** the main peak is compared with `zv_damping_limit(f)`, the damping ratio at which a clean single peak's ZV/MZV score ratio reaches 1.2. That limit is 0.087 at 35 Hz, 0.080 at 50, 0.074 at 70, 0.072 at 100, 0.070 at 140 and 0.068 at 180 Hz (re-derived in `tests/test_shaper_readiness.py`).

Under current Klipper and Kalico the note says to set `shaper_type_<axis>: zv` by hand at the reported frequency.

Measured on bare synthesized graphs (`upper_mode_height=0`) with a 60 Hz main peak, legacy rule:

| Graph feature | ZV lost when |
| :--- | :--- |
| Main peak width | damping ratio above ≈ 0.075 (half-power width ≈ 15 % of the frequency) |
| Split main peak | two equal peaks more than ≈ 3 Hz (5 %) apart |
| Peak at 1.3–2.2× the main frequency | taller than ≈ 6–10 % of the main peak |
| Peak below the main one | taller than ≈ 20–40 % |
| Flat floor | ignored below 5 % of the peak; above it the pick moves to EI / 3HUMP_EI rather than MZV |

Real captures (`data/touchstones/adxl_csvs/`, read as above):
- **Annex K3 Y:** ready. ZV 90.5 Hz at 31,900 mm/s² against current Klipper's MZV at 25,600 mm/s².
- **Annex K3 X:** close. Score ratio 1.22, all of ZV's leftover is in the main peak.
- **Achilles Trident X:** not ready. The main peak's damping ratio is 0.122 against a 0.080 limit and holds 79 % of ZV's leftover; a 75 Hz peak at 1.5× holds 23 %.
- **Achilles Trident Y:** not ready. Twin peaks at 38 and 50 Hz, the second 89 % as tall.

A simulated machine graph carries the unresolved upper mode (§4.6), 15 % tall at 1.4×, which the table above puts past ZV's limit. So a simulated machine is rarely ZV-ready under the legacy rule, as most measured ones are not. Readiness marks that peak `stand_in: true`, and its action says it stands for no particular part. When it is the only peak besides the main one, the "only the main peak" refit reuses its what-if refit.

### 4.6 What the Synthesized Graph Carries Besides the Main Peak (`synthesize_axis_psd`, calibrated 2026-11-30)

The simulated graph stands for the PSD Klipper fits: `psd_xyz` divided by frequency (§4.4). It holds the drive resonance (a mobility peak at the coupled drive frequency and the drive damping), the FE structural modes and belt side-bands as secondaries, a 0.8 % floor, and since 2026-11-30 one unresolved upper mode.

**Why.** On rows measured on Klipper before c339bb0c (labels at 38eab22), the legacy rule agreed on 15 of 34 axes. 17 of the 19 misses were ZV where the firmware recommended MZV, and every one of those 17 graphs was a single clean peak:
- no secondary above Klipper's $P_{\max}/20$ line;
- ZV leaving 0.43–0.65 %;
- a ZV/MZV score ratio of 0.94–1.19, under the 1.2 MZV needs.

Measured graphs are not that clean. In the table, "bare peak" is a single mobility peak at the graph's own peak frequency and half-power damping, fitted the same way. For the legend rows that is Shake&Tune's w0 and its damping ratio divided by 0.644: Shake&Tune measures the width at $P_{\max}/\sqrt{2}$ (`compute_mechanical_parameters`, `half_power = max_power / math.sqrt(2)`), not at the half-power level $P_{\max}/2$, so on a mobility peak it reads 0.64 of the damping ratio (checked at 0.04–0.10).

| Measured graph | ZV leaves | Bare peak leaves | Content the bare peak lacks |
| :--- | ---: | ---: | :--- |
| richardjm V2.4 Y (Shake&Tune v4.1.0 legend) | 5.9 % (MZV 0.7, EI 0) | 1.5 % | a peak at 1.30–1.35×, 18–35 % tall, fits the legend; his X mode is at 1.40× |
| richardjm V2.4 X | 7.5 % | 0.9 % | 1.4–1.6×, 25–35 % |
| TurtDev V2.4 X (Shake&Tune v2) | 4.1 % | 3.0 % | mostly the width; the best extra peak sits below it, at 0.9× |
| Achilles Trident Y (CSV) | 13.1 % | 5.7 % | +75 % at 1.37×, in `psd_z`: the toolhead pitching on its carriage |
| Achilles Trident X (CSV) | 6.3 % | 4.9 % | +6 % at 1.6×, in `psd_y` |
| Annex K3 X (CSV) | 1.06 % | 0.68 % | +14 % at 1.07×, a heavy upper skirt |
| Annex K3 Y (CSV) | 0.63 % | 0.55 % | nothing above 3 %: the one ZV-ready graph |

Six of the seven carry content the bare peak lacks; TurtDev X is mostly width, and four of the other five carry it above the main peak. The FE resolves such modes only where the structure is soft enough. On a belt-driven axis the frame and gantry residues sit far below the drive compliance: on richardjm's Y axis the 60.7 Hz FE mode has a nozzle residue of $7.6\times10^{-8}$ m/N against $1.4\times10^{-5}$ m/N for the drive (45 Hz on 0.92 kg), 1/180 of it. The parts that do ring there are not resolved at that level: the toolhead on its carriage, a Tap rail, cable chains, the sensor mount, the other CoreXY axis.

**What is drawn.** The modal solver calls `calibrate_axis_shapers(upper_mode_height=UNRESOLVED_UPPER_MODE_HEIGHT)`:
$$P(f) \propto 0.008 + M(f; f_1, \zeta_1) + h\,M(f; r f_1, \zeta_1) + \sum_k w_k\,M(f; f_k, \zeta_s), \qquad M(f; f_m, \zeta) = \frac{(2\zeta)^2 (f/f_m)^2}{\big(1 - (f/f_m)^2\big)^2 + (2\zeta f/f_m)^2}$$
- $r = 1.4$ (`UNRESOLVED_UPPER_MODE_RATIO`) and $h = 0.15$ (`UNRESOLVED_UPPER_MODE_HEIGHT`), at the main peak's damping $\zeta_1$.
- Each FE secondary is drawn with $w_k = \min\!\big(0.25,\ 0.45\,p_k^2\,(f_k/f_1) / (1 + (f_k / 1.75 f_1)^8)\big)$ at its own per-mode MSE damping $\zeta_k$ (or $\zeta_s$ when scalar). In `_receptance_structural_freq_and_psd`, $p_k = \text{resolved}_k\,\sqrt{r_k / \sum_j r_j} \cdot \min(1, \zeta_{\text{ref}} / \zeta_k)$ normalizes by total significant residue $R_{\text{tot}} = \sum_j r_j$ (so splitting one frame mode across $N$ hybridized clipped-panel modes conserves total secondary PSD energy $\sum p_k^2$ instead of inflating by $N$) and applies the exact $1/\zeta$ mobility amplitude ($1/\zeta^2$ PSD peak) attenuation to heavily damped modes ($\zeta_k > \zeta_{\text{ref}}$) so peak-normalized `_mobility_psd` does not amplify high-loss clipped polycarbonate panel modes. The cap (`SECONDARY_PEAK_CAP`) was 0.85. On the two Voron X axes with a strong FE mode at 1.55–1.67×, the old cap left ZV 12–13 % where the legends show 4.1 and 7.5 %. Inverting richardjm's X legend at its corrected width puts that content at 25–35 % of the main peak.
- The three values are read from PrintDB `references/dynamics/empirical-printer-shaper-benchmarks` (`unresolved_upper_mode_freq_ratio`, `unresolved_upper_mode_height_ratio`, `fe_secondary_peak_cap_ratio`, with the evidence table in its section 4), falling back to the same numbers.
- `synthesize_axis_psd` and `calibrate_axis_shapers` default to `upper_mode_height=0`, so a bare peak stays a bare peak (ZV readiness's damping-limit table, the Kalico reference PSDs). A measured graph (`raw_psd`) never gets the mode.

**Why 1.4 and 0.15.** ZV's residual at 1.4× its frequency is $|1 + K e^{i\pi \cdot 1.4/\sqrt{1-\zeta^2}}|/(1+K) = 0.61$ at the design damping 0.1, and MZV's is 0.18 (`tests/test_psd_upper_mode.py`). A mode $h$ tall therefore counts against ZV once $0.61\,h > 1/20$ (about $h > 0.1$ once pessimised over the test damping ratios) and never counts against MZV below $h = 0.28$. Swept over the benchmark (ratio 1.2–1.8, height 0.08–0.20, cap 0.85), agreement with pre-change rows was 28–31 of 34 anywhere in ratio 1.3–1.4 × height 0.15–0.20, with matched-type MAPE 8.24–8.33 %. Two other shapes did worse:
- A broad skirt at the main frequency itself (3–5× as wide, 6–15 % tall): 13 of 34.
- A shoulder pair at 0.75× and 1.35×: 14 of 34 at 10 % tall; 29 at 15 %, but with MAPE 8.75 %.

**Result** (`uv run printsim shaper-benchmark`, against main at bd98231: PR #42 read Klipper's recommendation off 11 more rows' graphs, PR #35 added Tridentbert's two runs):

| | main | With the upper mode |
| :--- | ---: | ---: |
| Pre-c339bb0c Klipper rows, own rule | 17 / 34 | 26 / 34 |
| Recorded recommendations | 18 / 36 | 22 / 36 |
| ...on pre-c339bb0c rows | 10 / 20 | 13 / 20 |
| All named axes, own rule | 49 / 81 | 59 / 81 |
| Unknown firmware (current rule) | 28 / 37 | 28 / 37 |
| All axes under legacy / current / Kalico | 40 / 58 / 1 | 57 / 59 / 1 |
| Shake&Tune rows | 11 / 20 | 14 / 20 |
| Matched-type MAPE (Tier 1) | 8.37 % (7.37 %) | 8.18 % (7.15 %) |
| Every-fit MAPE | 7.15 % | 6.93 % |
| Controlled sweeps: direction, ratio MAPE | 21 / 21, 3.06 % | 21 / 21, 3.10 % |
| Legend vibrations, RMS over 135 values on 27 axes (ZV alone) | 3.75 pp (7.79) | 3.24 pp (6.53) |
| ZV on richardjm X / Y, TurtDev X (measured 7.5 / 5.9 / 4.1 %) | 13.1 / 0.5 / 12.0 % | 8.5 / 2.9 / 8.3 % |

Measured against the labels at 38eab22, before PR #42, the same change took pre-change rows from 15 to 30 of 34, recorded recommendations from 7 to 8 of 10, and MAPE from 8.31 to 8.18 %. The calibration was re-checked on the #42 labels. Height 0.18 gains one axis on each count (27 / 34, 23 / 32, MAPE 8.30 % then); 0.15 is kept. Tridentbert's four axes were not in the calibration. His legends show ZV leaving 5.8–6.8 %, and PrintSim's ZV moves from 0.7–1.8 % to 3.0–3.6 %. His recorded EI picks stay missed: PrintSim picks MZV, Shake&Tune's own performance choice.

Recorded recommendations the change moves:
- **Gained, 8:** CloakedWayne's testbed (AWD X, 2WD X and Y, 1.0 A Y, SLM Y), richardjm Y, heschlie Y, and Nef Y (current Klipper; it read EI before).
- **Lost, 4, all ZV recommended on clean graphs:** CloakedWayne AWD Y and 2.8 A Y, onewayne Y, heschlie X. One height serves every machine, and these graphs had less upper content than most.

On CloakedWayne's testbed the legends show ZV leaving 0.7 % where Klipper kept ZV and 1.0–2.1 % where it picked MZV. PrintSim now gives 1.8–2.4 % on his Y axes, against 0.4–0.5 % before, so six of his eight recorded axes match instead of two.

The eight pre-change axes that still miss:
- the four ZV losses above;
- **Alex3DLabs Trident 350 Y:** 2HUMP_EI recorded, MZV predicted (unchanged);
- **VzBot 330 AWD X (Travis90x):** a hand-written ZV, MZV predicted (unchanged);
- **onewayne X:** ZV recommended at 0.4 %, where an FE mode at 1.8× leaves PrintSim's ZV 10 %;
- **CloakedWayne SLM MGN12H X:** the main peak is at 162 Hz, so the mode would sit at 227 Hz, past the 220 Hz grid. The graph stays a bare peak and keeps ZV.

**Limits & 2026-12-05 Hardware-Derived Refinement (`unresolved_upper_mode_height` + 3-axis `psd_xyz` FE pitch):**
- Replacing the flat 15 % stand-in with `unresolved_upper_mode_height(assembly)` in `fea/modal.py` combines five independent unmodeled sub-assembly chatter sources in quadrature, capped at `UNRESOLVED_UPPER_MODE_HEIGHT` (0.15):
  1. **Toolhead shroud/seam compliance** (`0.0` for metal/CF `cnc_monoblock` with $k_{\text{th}} \ge 1500$ N/mm; continuous taper for `plate_sandwich_cf`/`extruder_as_chassis`/`compact_cage`; `0.13` for `multi_piece_clamshell`).
  2. **Sliding-rail Z-probe chatter** (`0.0` for bolted static eddy/inductive; `0.04` `klicky_inductive`; `0.08` `cnc_tap`; `0.12` `printed_tap`).
  3. **Gantry brackets & idler pins** (`0.0` for metal/CF double-shear; `0.045` metal single-shear; `0.055` printed double-shear; `0.09` printed single-shear).
  4. **Flying-gantry Z-belt suspension** (`0.135` for CoreXY `belted_quad_z`; `0.0` for fixed gantries).
  5. **Asymmetric 2WD drive loops** (`0.135` for 2WD CoreXY & bedslingers; `0.0` for symmetric AWD CoreXY, crossed-gantry, box-Cartesian, and delta).
- Each subsystem term respects `spec.subsystem_isolation`, and `effective_unresolved_upper_mode_height()` deducts FE-resolved secondary modes in $[1.15, 1.85]\times f_1$ in quadrature. On rigid metal CNC/SLM monoblock fixed-gantry AWD builds with static eddy probes (e.g. `cw_fixed_gantry_300`, `monolith_awd_servo_48v_300`, SLM Siboor CNC AWD), `upper_mode_height = 0.0`, eliminating the unphysical 1.4× phantom spike and restoring ZV-ready single-peak graphs.
- In parallel, `solve_modal_fea` now extracts exact 3-axis sensor/nozzle displacement rows (`cx_*`, `cy_*`, `cz_*`) so out-of-plane Z toolhead pitch/whip modes (`whip_ratio >= 1.35`, $|u_z|/\|\mathbf{u}_{3D}\| \ge 0.25$, $|u_a|/\|\mathbf{u}_{3D}\| \ge 0.15$) surface directly from FE in `psd_xyz` (e.g. Achilles Trident + Tap Y 54.1 Hz pitch mode) without inflating pure vertical X-beam Z-bounce modes.
- Across the 65-machine (118-axis) shaper benchmark (`uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json`): overall MAPE is **6.84 %** (Tier 1 **6.32 %**, CoreXY **6.38 %**, $+0.01$ pp vs baseline), controlled sweeps **35 / 35** (ratio MAPE **4.85 %**), shaper-type agreement improves from **71 → 73 / 116** (`klipper_pre_2025_10` **29 → 31 / 44**, 70.5 %; like-for-like **22 → 23 / 36**), recovering ZV on CloakedWayne AWD Y (`0.7 %`), CloakedWayne 2.8 A Y (`0.7 %`), DoomCube OneWayne X/Y (`0.4 / 0.6 %`), and VzBot Travis90x X, while preserving Shake&Tune legend RMS on `richardjm` + `turtdev` at **1.27 pp** ($< 1.5$ pp).
- Above a main frequency of about 157 Hz any residual 1.4× mode still leaves the 220 Hz grid, as real content above 200 Hz leaves Klipper's fit.
- On simulated graphs MZV and the EIs still leave almost nothing on smooth peaks; broadband content on heavily damped builds remains unmodeled.
- Measured peaks are also wider than PrintSim's on low-tension machines (below). Widening PrintSim's primary instead of adding the mode did worse: 22 of 34 at 1.3× the damping, 28 at 1.6× with MAPE 8.43 %. The drive damping model (`fea/modal_damping.py`) is not changed.
- ZV fits move up 1.3–1.8 % when an upper mode is active (ZV slides toward the mode to leave less of it). On CloakedWayne's run-current sweep the 1.0 A / 2.5 A ratio moves from 0.863 to 0.857 against a measured 0.882 (`tests/test_belt_identification.py`).
- Cost: about 3 ms more per calibrated axis on machines with active upper modes, because readiness runs its what-if refits on graphs that are not ZV-ready.

This closes the flat-stand-in limitation of audit B-18. The secondary weights themselves ($0.45\,p^2$, the 1.75× roll-off) remain the heuristic B-18 describes.

**Drive-peak damping against measured peaks** (`fea/psd_damping_reading.py`, 2026-11-30; audit B-25). A damping ratio printed by Shake&Tune or read off a CSV is a reading of Klipper's PSD, not the damping ratio of the resonance. Three things sit between them:
- Klipper's Welch window: Kaiser β 6 over 2048 samples at 3200 Hz, which is 0.64 s and 1.5625 Hz bins (`shaper_calibrate.calc_freq_response`). It widens a low-frequency peak.
- The end of the pulse test: `[resonance_tester] max_freq`, 135 Hz. It was 10000/75 = 133.3 Hz in Klipper before 16b4b6b3 (2024-12-06). Kalico main uses 135 Hz, and Shake&Tune's `FREQ_END` defaults to it. The upper half of a peak near the end is not excited.
- The reader. Shake&Tune's `compute_mechanical_parameters` takes the width at $P_{\max}/\sqrt{2}$ and converts it as if it were the half-power width, which is $\sqrt{\sqrt2 - 1} = 0.644$ of the damping ratio on an ideal peak (upstream `Frix-x/klippain-shaketune#147`). `estimate_psd_damping_ratio` (a CSV graph's `damping_ratio`) reads the half-power width at $P_{\max}/2$, clamped to 0.02–0.25. When `kinematics.shaketune_test_max_freq_hz` is set, PrintSim replays upstream Shake&Tune by default (`shaketune_fix_damping_bugs: false`); enabling `kinematics.shaketune_fix_damping_bugs: true` reads true $P_{\max}/2$ half-power damping and shifts Klipper's robustness test band (`-0.025, 0, +0.05`, matching `(0.075, 0.1, 0.15)` at $\zeta = 0.10$) onto the measured damping so clean lightly damped CNC/SLM AWD peaks are not artificially pushed to `EI`.

`klipper_measured_psd` turns any predicted PSD into what Klipper records of it: excitation only up to the end of the test, convolved with the window's power kernel, sampled on the bins. `read_psd_damping_ratio` reads it the way a row was read, averaged over where the peak falls on the bin grid. For one base-excited mode ($f\,|T(f)|^2$, `klipper_resonance_psd`) `damping_ratio_from_reading` inverts a reading back to the resonance. The one-mode PSD agrees to within 4 % with a time-domain run of the pulse test through Klipper's `_psd` (`tests/test_psd_damping_reading.py`).

For raw ADXL time series, `fea/adxl_calibration.py` uses a symmetric Kaiser window
with β = 6, 50% overlap and the Klipper power-of-two segment length. The
underlying damping estimate uses the same sample rate as the spectrum.
Recordings shorter than one segment still produce a spectrum and a measured
width, but the inversion returns `None`. Processed PSD exports omit timestamps,
so the inversion retains the nominal 3200 Hz acquisition model for these files.

| Peak (Hz) | Shake&Tune reads, true 0.05 / 0.08 | Half power reads, true 0.05 / 0.08 |
| ---: | :---: | :---: |
| 30 | 0.049 / 0.064 | 0.067 / 0.093 |
| 40 | 0.043 / 0.059 | 0.061 / 0.088 |
| 60 | 0.038 / 0.055 | 0.056 / 0.084 |
| 80 | 0.036 / 0.054 | 0.054 / 0.083 |
| 120 | 0.034 / 0.052 | 0.052 / 0.081 |

So dividing a Shake&Tune value by 0.644 is right only for wide, fast peaks. At 40 Hz a reading of 0.043 means 0.050, not 0.067.

`printsim shaper-benchmark` compares each row's reading with PrintSim's PSD put through the same measurement and read the same way (`predicted_damping_as_measured`: the synthesized graph PSD with every mode and the upper mode, through `read_psd_damping_ratio` up to the row's test end, then the row's `damping_estimator`). Per axis it also gives both sides mapped back to the resonance: `measured_<axis>_damping_ratio_true` (the reading inverted) and `predicted_<axis>_damping_ratio_true` (the drive peak's `psd_damping_ratio`). Over 12 machines and 21 axes: MAPE 28.9 %, bias −24.6 %, 18 of 21 low. Without the window the same comparison read 37.6 % and −35.5 %, so about a third of the apparent gap was the measurement. After the joint and belt-cord calibration of §1.2 (2026-11-30): MAPE 26.6 %, bias −2.5 %, 11 of 21 low.

The test's end comes from `firmware.test_max_freq_hz` when recorded, else the firmware's default on the run date. A peak within 10 % of an end the row does not record is shown but not compared (`<axis>_damping_skipped`): Nef X at 127 Hz, and Tridentbert X at 134–141 Hz, whose graphs need a test past 135 Hz but whose rows record no `FREQ_END`. Mapped back, the Shake&Tune rows and Achilles X give these 14 axes (main 540b1df), all at their row's recorded tension:

| Row | Axis | Peak (Hz) | Pretension (N) | Reading | Measured ζ | PrintSim ζ |
| :--- | :---: | ---: | ---: | :--- | ---: | ---: |
| bsmt V2.4 350, StealthBurner + cable chains | Y | 36.0 | 8.6 | S&T 0.093 | 0.136 | 0.049 |
| bsmt V2.4 350, XOL + umbilical | Y | 37.9 | 8.6 | S&T 0.061 | 0.081 | 0.049 |
| TurtDev V2.4 300 | Y | 39.0 | 9 | S&T 0.048 | 0.058 | 0.048 |
| yami_sam V2.4 300 | Y | 43.8 | 9.8 | S&T 0.074 | 0.107 | 0.050 |
| richardjm V2.4 250 | Y | 46.4 | 9 | S&T 0.051 | 0.069 | 0.049 |
| bsmt V2.4 350, StealthBurner + cable chains | X | 50.1 | 8.6 | S&T 0.050 | 0.068 | 0.054 |
| Achilles Trident R2 300 (CSV) | X | 50.3 | 9 | half power 0.122 | 0.118 | 0.053 |
| TurtDev V2.4 300 | X | 52.2 | 9 | S&T 0.069 | 0.102 | 0.053 |
| bsmt V2.4 350, XOL + umbilical | X | 55.3 | 8.6 | S&T 0.046 | 0.063 | 0.058 |
| richardjm V2.4 250 | X | 64.9 | 9 | S&T 0.044 | 0.062 | 0.056 |
| yami_sam V2.4 300 | X | 81.0 | 9.8 | S&T 0.036 | 0.051 | 0.058 |
| Tridentbert Trident 300 AWD, Nov | Y | 81.6 | 17.8 | S&T 0.033 | 0.046 | 0.053 |
| Nef Trident 250 AWD | Y | 85.3 | 56.7 | S&T 0.031 | 0.043 | 0.041 |
| Tridentbert Trident 300 AWD, Oct | Y | 86.4 | 17.8 | S&T 0.032 | 0.044 | 0.052 |

Over those 14 axes the measured mean is 0.075 and PrintSim's 0.052. Adding the HVFDesigns Siboor pair (0.048–0.094 against 0.035–0.040), jeff.k's cold run (X 0.101 against 0.059; Y reads 0.175, past what one resonance can give) and Achilles Y, the 20 invertible axes average 0.077 against 0.049. The gap is not uniform. The stock Voron 2.4 and Trident builds at about 9 N on 6 mm belts are wider than PrintSim on 10 of 11 axes, by up to 2.8×, worst on Y. The higher-tension machines match or sit below PrintSim: Nef at 56.7 N, and Tridentbert, whose 17.8 N is one reading on a Monolith kit whose owners typically run 35–70 N. Achilles Y's graph also carries the X mode near 51 Hz, almost as tall, which fills in its upper half-power crossing: its reading maps back to 0.122, where a two-mode fit through the window puts its own peak at 0.081.

PrintSim's drive damping barely moves with tension. On richardjm's Y it is 0.057 / 0.049 / 0.047 / 0.046 / 0.045 at 5 / 9 / 18 / 36 / 72 N. Every same-machine tension sweep in the evidence falls with tension:
- LH (Klipper `#input-shaper`, X axis): ZV leaves 5.1 → 4.5 → 3.5 % from "much looser" to "tight", and the peak sharpens.
- CloakedWayne's 12 mm GT3, 89 → 200 N: ZV leaves 1.3 → 0.9 %.
- Eddie the Engineer's 250 mm CoreXY: ζ about 0.30 → 0.15 over seven tensioner steps (a video summary).

bsmt's own A/B, on the same belts, moved Y 0.136 → 0.081 and X 0.068 → 0.063 when cable chains and a StealthBurner gave way to an umbilical and an XOL.

Checked and ruled out:
- **Motor term** (assumed 0.05). It correlates negatively with the excess (−0.50 over the 14 axes), and it is 7.5–11 % of the drive compliance on the wide axes.
- **Rail Coulomb friction.** The exact describing-function response of a viscous plus Coulomb mode is narrower than its resonance linearization $\zeta_v/(1-\beta)$: 0.67× at β = 0.6. So `coulomb_friction_damping_ratio` already overstates width.
- **Belt slack and the transverse span.** The full time-domain belt ODE (`simulate_swept_sine_time_domain`, 1 Hz/s) on bsmt's Y reads 0.068 at half power on Klipper's PSD, and 0.065 without the transverse span. Its lowest span tension is 1.4 N: no slack. The model's own belt nonlinearity does not make a 0.14 peak.
- **The test's excitation.** Klipper 16b4b6b3 moved `accel_per_hz` 75 → 60 and added a 400 mm/s², 1.2 s sweep, while `coulomb_friction_damping_ratio` still assumes 75 without a sweep. The two changes nearly cancel (±0.003 in ζ) and change no score, so they are left as is.
- **The cited belt-span damping.** The only measured longitudinal damping of a belt span is on automotive belts at 185–309 N and 28–34 Hz:
  - Manin, Michon, Comble & Dufour (2003) Fig. 6: glass cord, 8 mm pitch, 309 N, 34 Hz, ζ ≈ 0.016 read from the plotted decay (the paper prints no value);
  - Ferreira da Silva (INSA Lyon thesis, 2018) Table 6.1: PET/EPDM poly-V, 185 N, 27.9 Hz, ζ 0.0142.

  That is a third of the assumed cord value (η 0.088, ζ 0.044). Putting it in narrows every belt peak: pre-c339bb0c rows 26 → 23 of 34, recorded recommendations 22 → 20 of 36, sweeps 20 of 21. At ζ 0.03 it is 25 of 34 and 21 of 36.
- **Uniform widening.** 1.3× on every axis gives 27 of 34, 23 of 36 and MAPE 8.25 %. All of that gain comes from axes at or above 60 Hz (1.3× there alone gives the same), where the measured peaks are not wider. Widening only the axes below 60 Hz changes no agreement count (MAPE 8.19 % at 1.3×, 8.27 % at 1.6×), because widening lowers each fitted MZV by about 2 %. Fit residuals cannot separate width from upper content: on CloakedWayne's Y the upper mode gives ZV 2.0 % and leaving it out gives 0.44 %, against a measured 0.7 %.

So no tension law was added; the joint and belt-cord loss factors were then calibrated to the overall level (§1.2, 2026-11-30), which leaves the tension trend: the bsmt Y gap above narrows to 0.136 against 0.072, and Nef and Tridentbert Y read 1.45–1.54× the measured value. The evidence points to a belt loss that falls with pretension, which fits Fujino et al. (1955): inter-fibre friction in twisted cords is a low-preload effect. It is high at about 1.5 % of breaking load (9 N on a 6 mm belt) and low at the 185–309 N of the cited spans, but no source measures it in between.

The test that settles it is a free decay of a mass hung on a 6 mm and a 9 mm GT2 strand at 5–90 N, read by log decrement, with the span length chosen so the decay runs at 30–150 Hz. The evidence is in PrintDB `references/dynamics/drive-peak-damping-measured-vs-read`.

**2026-12-06 update (90-axis damping corpus with Komikaze Testbed Trident):** With the expanded 90-axis damping corpus spanning 9–90 N pretensions and 75–200 mm/s²/Hz sweeps, three first-principles damping refinements were added in `fea/modal_damping.py`, `fea/modal.py`, and `schema/printer.py`: (1) adding a taut-share Kelvin-Voigt viscoelastic rate term (`TAUT_KELVIN_VOIGT_BELT_LOSS`, $\eta_{\text{taut,eff}}(f) = \eta_{\text{taut}} + \eta_{\text{kv,taut}} (f / 100\text{ Hz})$ with $\eta_{\text{kv,taut}} = 0.030$ for fiberglass, blended with Costello crimp hysteresis via `belt_cord_tension_loss_factor` and mirrored in `fea/mechatronics.py`), capturing high-frequency EPDM/cord shear without starving 40 Hz Y modes; (2) adding amplitude-independent lubricated guideway and belt-loop idler-bearing viscous grease drag (`axis_viscous_drag_n_s_per_m` / `viscous_drag_damping_ratio`: $\zeta_{\text{visc}} = c_v / (4\pi m f)$ with $0.50\text{ N}\cdot\text{s/m}$ per block and $0.15\text{ N}\cdot\text{s/m}$ per idler pulley, surfaced in `damping_breakdown["components"]["viscous_drag"]`), preventing damping collapse at `ApH = 125–200 mm/s²/Hz`; and (3) separating resonant stroke Coulomb equivalence (`width_mode="peak"` for `NonlinearBeltDriveSpec.zeta_car`) from exact Den Hartog harmonic-balance `-3 dB` spectral width (`coulomb_half_power_damping_ratio` for `zeta_lin` / PSD synthesis), plus adding the `water_cooled` conduit preset and preserving whip damping (`0.012`) on migrated `cable_chain` specs. Together with gantry-kit routing sync (`_apply_switched_gantry_kit`), 90-axis damping MAPE improved from `23.69%` to `22.26%` (bias `−16.0% → −7.6%`), overall frequency MAPE improved to `6.80%` (Gold 148 fits `6.14%`), and own-rule shaper type agreement rose from `91/160` to `98/160`.

---

## 5. Structured Audit Findings Table

The shaper regression gate scores paired measurements. It uses configuration ID, axis, measured frequency and both requested and matched shaper to identify the comparable cohort and lists added, removed and changed targets. The all-machine summary describes the current corpus. [Paired benchmark verification](../CODE_AND_MATH_REVIEW_2026-12-05.md#repair-verification)

| Severity | File : Line | Finding & Quantitative Evidence | Concrete Recommended Fix |
| :--- | :--- | :--- | :--- |
| **RESOLVED** | `src/printsim/fea/rcsa.py:439` | **Carriage rotational damping & material-derived RCSA loss factors:** Dimensional $1/\omega_0$ bug previously suppressed carriage rotational damping by $1/\omega_0$; fixed to `* w`, and hardcoded metal (`0.025`) / bolted-joint (`0.04`) damping ratios replaced by `LOSS_FACTOR_TABLE`-backed `rcsa_substructure_damping_ratio` and `rcsa_bolted_joint_damping_ratio` (2026-12-05). | Resolved (`tests/test_per_mode_and_uncertainty_damping.py`). |
| **MODERATE ISSUE** | `src/printsim/fea/sensitivity.py:92, 114`<br>`src/printsim/fea/modal.py:438, 461` | **Ill-conditioned dense `eigh(K_ff, M_ff)` Cholesky on $M_{ff}$:** `m_floor = 1e-12` produces $\kappa(M_{ff}) = 7.14\times 10^{11}$ vs $\kappa(K_{ff}) = 7.50\times 10^6$. Because `sensitivity.py` only uses shift-invert `eigsh` for $n_f > 500$, all paneled presets ($n_f \approx 372\text{--}396$) and all open-frame presets ($n_f < 250$) run `eigh(K_ff, M_ff)`, introducing $10^{-4}\text{--}10^{-3}\,\text{Hz}$ jitter (e.g., 34.3% FD error on `brace_rear_1` mass sensitivity with `eigh` vs **0.0000%** with shift-invert `eigsh`, and non-monotonic negative $\Delta f_Y$ when stiffening `bed_mount_spring` on Bedslinger). | For dense solves, call inverted `mu, V = eigh(M_ff, K_ff)` (Cholesky on well-conditioned $K_{ff}$) and take largest `k_scan` eigenvalues $\lambda = 1/\mu$; or lower the `eigsh` threshold in `sensitivity.py` to match `modal.py` and still invert the dense fallback. |
| **MODERATE ISSUE** | `src/printsim/fea/sensitivity.py:825-834, 1039-1042` | **Panel bay sensitivity folds CBUSH springs into shell $E$ & uses $t^1$ instead of $t^3$ for bending ROI:** Adding bay CBUSH springs into `bay_acc` inflates reported panel `du_rel_x_dlnE_m` by **+193.6%** and `stiffness_sens_hz` by **+171.9%** relative to shell-only $E$-FD. Computing `net_b = stiff + mass` for `hz_per_100g` ignores cubic bending $D_b \propto t^3$ and scales springs with thickness (**+322.6%** error vs true thickness FD `+1.307 Hz` vs `+5.522 Hz`). | Separate bay fastener spring sensitivities into a distinct `fastener_sens_hz` (or spring member entries) rather than adding into `stiffness_sens_hz`; compute panel thickness derivative explicitly as $\frac{\partial f}{\partial \ln t} = \frac{\boldsymbol{\phi}^T(K_{\text{mem}} + K_{\text{shear}} + 3K_{\text{bend}})\boldsymbol{\phi}}{8\pi^2 f} + \frac{\partial f}{\partial \ln m}$ (for monolithic shells). |
| **MODERATE ISSUE** | `src/printsim/fea/sensitivity.py:125-149, 645` | **Repeated-root guard is excitation projection, not Dailey (1989) eigenvalue splitting:** `_dailey_subspace_vector` projects $\Phi_R$ onto a single fixed vector (`fx_exc + fy_exc` for `phi_fund`) instead of solving the $r\times r$ reduced eigenproblem $D_p = \Phi_R^T(\partial K/\partial p - \lambda_0 \partial M/\partial p)\Phi_R$ per parameter $p$. On symmetric square frames ($f_X = f_Y$), this overpredicts $\partial f_{\text{fund}}/\partial\ln E$ on X-only members where the true lower branch derivative is $\min\operatorname{eig}(D_p)/(8\pi^2 f_0) = 0$. | When `len(cluster) > 1`, compute the $r\times r$ matrix $D_p = \Phi_R^T K_e \Phi_R$ (or $-\lambda_0 \Phi_R^T M_e \Phi_R$) per element and use $\min\operatorname{eig}(D_p)$ for `f_fund` directional sensitivity (or document explicitly as excitation-aligned subspace projection). |
| **MODERATE ISSUE** | `src/printsim/fea/modal.py:485-488`<br>`src/printsim/fea/sensitivity.py:487-490` | **Bedslinger `fy_exc` applies unphysical $2\,\text{N}$ dipole:** Setting `fy_exc[cog_y] = +1.0` and `fy_exc[bed_y] = -1.0` applies $+1\,\text{N}$ to the stationary toolhead and $-1\,\text{N}$ to the bed ($\|\hat{\mathbf{f}}_y\|_1 = 2$), exciting portal fore-aft modes that a Y-bed acceleration does not directly load and doubling Y compliance scale relative to X. | For `cartesian_bedslinger`, set only `fy_exc[6 * bed_idx + 1] = -1.0` (unit bed inertial excitation; remove the $+1.0$ on `cog_idx` for Y). |
| **MODERATE ISSUE** | `src/printsim/fea/modal.py:576-577, 614-618, 781-795` | **Subsystem KE shares vulnerable to consistent-mass cross-term negativity & mismatch with `ke_panel`:** $\boldsymbol{\phi}_{S_\alpha}^T(M_{ff}\boldsymbol{\phi})_{S_\alpha}$ can be negative when consistent beam off-diagonals bridge two roles out of phase, causing silent clipping to `0.0`; `_classify_mode_diagnosis` uses un-renormalized shares while `subsystem_share_pct` renormalizes them. | Accumulate element-level kinetic energies $T_e = \boldsymbol{\phi}_e^T M_e \boldsymbol{\phi}_e \ge 0$ by member/shell role plus $T_i^{\text{lump}} = \boldsymbol{\phi}_i^T M_i^{\text{lump}}\boldsymbol{\phi}_i \ge 0$ by node role; pass normalized shares to `_classify_mode_diagnosis`. |
| **MODERATE ISSUE** | `src/printsim/fea/modal.py:900-924` | **Relative-only `print_impact_score` normalization:** Dividing `c_k / c_max` over only the top `k_ret` modes guarantees `score = 100.0` ("critical") for any printer with a mode $\le 140\,\text{Hz}$ and $A_{\text{noz}} \ge 0.30$ regardless of absolute compliance (confirmed on Delta Racer and Bedslinger). | Anchor `c_norm` against a physical absolute compliance reference (e.g., $c_{\text{ref}} = \frac{10\,\mu\text{m}}{10\,\text{N}} / (60\,\text{Hz})^2$ or target dynamic compliance at rated acceleration) rather than purely `c_max` of 6 modes. |
| **MODERATE ISSUE** | `src/printsim/fea/sensitivity.py:952-954, 978, 1080-1085` | **Mismatched negative normalization on `"modal"` heat-score lens:** Structural members/bays normalize negative `heat_score_modal` by `max_neg_xy_net` (excluding lumped masses), whereas lumped masses normalize by `max_mass_pen` (including lumped masses), skewing visual comparison on the modal lens. | Compute `max_neg_modal = max(max_neg_xy_net, max_mass_pen)` and use that single shared denominator for negative `heat_score_modal` across members, bays, and lumped masses. |
| **MODERATE ISSUE** | `src/printsim/fea/klipper_shaper.py:105-158` | **Inconsistent impulse normalization in `get_shaper_pulses`:** `ZV` ($\sum A=1.729$), `MZV` ($0.802$), `EI` ($0.748$), `2HUMP_EI` ($0.651$), and `3HUMP_EI` ($0.569$) return unnormalized amplitudes at $\zeta=0.1$, whereas `NONE`, `ZVDD`, `SMOOTH_ZV`, and `SMOOTH_EI` return $\sum A = 1.0$. Internal callers divide by `sum(A)`, but external callers assuming unit DC gain get wrong scaling. | Divide `amps /= float(np.sum(amps))` before returning in `get_shaper_pulses` (this leaves `estimate_shaper`, `get_shaper_smoothing`, and `apply_shaper_to_trajectory` bit-for-bit unchanged). |
| **MODERATE ISSUE** | `src/printsim/fea/klipper_shaper.py:508, 589-591` | **Single damping evaluation & narrow frequency window vs Klipper `shaper_calibrate.py`:** `_fit_single_shaper` tests only `test_damping_ratio = 0.10` instead of Klipper's worst-case envelope $\max_{\zeta \in \{0.075,0.10,0.15\}} V(f;\zeta)$ (over-favoring `ZV`), and restricts candidate $f_s$ to $[0.7 f_{\text{pk}}, 1.35 f_{\text{pk}}]$ (blocking `EI`/`2HUMP_EI` from straddling widely separated bimodal peaks). | Take `np.maximum.reduce([estimate_shaper(shaper, freqs_hz, z) for z in (0.075, 0.10, 0.15)])` and expand `[lo_f, hi_f]` to cover all modes above `vibr_threshold`. |
| **MINOR / LIMITATION** | `src/printsim/fea/modal.py:699-702, 990-994` | **Modal truncation residual in Rayleigh ratio $\rho_a$ & $1/f^6$ residue weighting:** Truncating $\sum C_k$ at `k_scan` introduces $0.5\text{--}0.7\%$ error vs exact static compliance (potentially larger if local nozzle modes exceed mode `k_scan`); `w_k = R_k/f_k^2` applies an extra $1/f_k^2$ on top of $R_k \propto 1/f_k^2$. | Optionally compute exact static `sum_comp = c^T K^{-1} f_exc` via the already-built `splu(K_ff)` factorization to eliminate modal truncation error in $\rho_a$. |
| **MINOR / LIMITATION** | `src/printsim/fea/sensitivity.py:691-693, 775-777, 815-817` | **Sign assumption in `comp_raw`:** Uses `max(0.0, -du / abs(u_rel))` instead of `max(0.0, -du / u_rel)`, which would invert sign if a configuration ever produced $u_{\text{rel}} < 0$. | Replace `-du / max(abs(u_rel), 1e-12)` with `-(math.copysign(1.0, u_rel) * du) / max(abs(u_rel), 1e-12)`. |
| **MINOR / LIMITATION** | `src/printsim/fea/sensitivity.py:179-193, 860, 1002` | **Virtual massless links vs springs & fixed-bed moving flag:** Virtual massless beams (`toolhead_mount`, `nozzle_stem`) divide pure stiffness sensitivity by arbitrary `m_ref` to report nonzero `hz_per_100g`, whereas massless springs report `0.0`; `role == "bed"` is tagged `is_moving_mem = True` even for fixed-bed CoreXY/Trident; anisotropic beams with independent `shear_modulus_pa` compute $\partial/\partial\ln(E,G)$ rather than $\partial/\partial\ln E$. | Gate `is_moving_mem` for `role == "bed"` on `spec.architecture == "cartesian_bedslinger"`, and document `m_ref` / uniform stiffness scaling conventions. |
| **MINOR / LIMITATION** | `src/printsim/fea/rcsa.py:290-326, 354, 436` | **RCSA geometric & single-plane simplifications:** Evaluates only a single dominant axis plane (`dom_mode.dominant_axis`), uses only Z drop (ignoring Y overhang `cog_offset_mm[1]`, `nozzle_offset_mm[1]`), uses hardcoded cross-sections (`I_mount=4.5e-9`, `d_blk=0.011`) and empirical J1/J2 joint stiffness laws, and clamps `whip_ratio = max(1.0, peak_noz / peak_sen)` across potentially different peak frequencies. | Extend `analyze_toolhead_rcsa` to evaluate X and Y planes independently using effective lever arm $\sqrt{\Delta y^2 + \Delta z^2}$ and report both peak-ratio and same-frequency transfer ratio $|H_{12,0}(f_{\text{sen}})/H_{0,0}(f_{\text{sen}})|$. |
| **MINOR / LIMITATION** | `src/printsim/fea/klipper_shaper.py:168-198` | **`SMOOTH_ZV`/`SMOOTH_EI` duration vs Kalico smooth shapers:** Hann-window convolution ($\tau = 0.75 T_d$) yields total durations $1.1875 T_d$ (`SMOOTH_ZV`) and $1.6875 T_d$ (`SMOOTH_EI`), longer than Kalico's compact-support smoothers ($T_s \approx 1.0 T_d$). Also `estimate_shaper` line 310 assumes `times_arr` is sorted (`times_arr[-1]`). | Use `float(np.max(times_arr))` in `estimate_shaper` and document `_build_smooth_shaper` as a Hann-convolved approximation. **2026-11-30:** Kalico's exact polynomials are now ported as `KALICO_SMOOTH_*` (§4.1, §4.4); `SMOOTH_ZV` / `SMOOTH_EI` stay as the documented approximations. |
| **VERIFIED** | `src/printsim/fea/modal.py:661-703`<br>`src/printsim/fea/sensitivity.py:649-929` | **Exact Static Adjoint, Fox–Kapoor, & Modal Receptance:** Modal compliance units exact ($\text{m/N}$); static adjoint & Fox–Kapoor derivatives match $\pm 0.1\%$ central FD to **0.0000%–0.03%** across beams, combined shell bays, `bed_mount_spring`, and lumped masses; all 3 Euler sum identities hold to **0.0000%**. | — |
| **VERIFIED** | `src/printsim/fea/rcsa.py:57-215, 439-468`<br>`src/printsim/fea/klipper_shaper.py:87-484` | **Exact Timoshenko Receptance, LM-FBS, & Klipper Math:** Timoshenko static cantilever limit matches analytical $\frac{L^3}{3EI} + \frac{L}{\kappa GA}$ to **0.00005%** with $0.00$ reciprocity error; LM-FBS exact; all Klipper shaper formulas, $V(f_n)=0$ (`ZV, MZV, 2HUMP_EI, ZVDD, SMOOTH_ZV`), $S_{90}/S_{180}$, `find_shaper_max_accel`, and Lorentzian PSD damping estimator (**0.75%** error) verified. | — |
