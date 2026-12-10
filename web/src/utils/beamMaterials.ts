/**
 * X-beam material that matches a beam profile, shared by the Design panel, the Guided wizard and
 * the Guided quick fixes. Returns null when the current material already suits the profile.
 * Material ids must exist in the engine catalog (there is no bare "carbon_fiber" material).
 */

export function isCarbonTubeMaterial(matId: string): boolean {
  return matId.startsWith("carbon_fiber_") && matId !== "carbon_fiber_plate";
}

export function inferAutoXBeamMaterial(profileId: string, currentMaterial: string): string | null {
  if (profileId.startsWith("cf_tube_20x20_carbonara")) {
    if (
      currentMaterial !== "carbon_fiber_torsional_45" &&
      currentMaterial !== "carbon_fiber_m40j_hm"
    ) {
      return "carbon_fiber_torsional_45";
    }
    return null;
  }
  if (profileId.startsWith("cf_tube_")) {
    return isCarbonTubeMaterial(currentMaterial) ? null : "carbon_fiber_torsional_45";
  }
  if (profileId.startsWith("unibody_")) {
    return currentMaterial === "slm_aluminum" || currentMaterial === "slm_ti6al4v"
      ? null
      : "slm_aluminum";
  }
  if (profileId.startsWith("ti_tube_")) return "titanium_grade5";
  if (
    profileId === "unsupported_rail" ||
    profileId.startsWith("steel_tube_") ||
    profileId.startsWith("steel_rod_")
  ) {
    return "steel_4140";
  }
  if (profileId === "cnc_al_monocoque_20x20") {
    return currentMaterial === "aluminum_6061_t6" || currentMaterial === "aluminum_7075_t6"
      ? null
      : "aluminum_7075_t6";
  }
  if (profileId === "cnc_al_truss_voron24_lw" || profileId === "cnc_al_fysetc_v0_15x15") {
    return currentMaterial === "aluminum_6061_t6" || currentMaterial === "aluminum_7075_t6"
      ? null
      : "aluminum_6061_t6";
  }
  if (
    (profileId.startsWith("extrusion_") ||
      profileId.startsWith("al_tube_") ||
      profileId.startsWith("cnc_al_")) &&
    (isCarbonTubeMaterial(currentMaterial) ||
      currentMaterial === "titanium_grade5" ||
      currentMaterial === "steel_4140")
  ) {
    return "aluminum_6063_t5";
  }
  return null;
}
