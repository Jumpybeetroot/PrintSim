import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  loadViewportCameraPose,
  loadViewportUiState,
  saveViewportCameraPose,
  saveViewportUiState,
} from "../utils/studioStorage";
import { publishSceneState } from "../viewport/sceneState";
import { shaperDisplayName } from "../constants/printerLabels";
import {
  boltedFaceGap,
  computeStaticCarriagePose,
  staticRotationToThree,
} from "../viewport/staticToolheadPose";
import {
  ADJOINT_LENS_OPTIONS,
  CAD_M_TO_THREE,
  CAUSE_CATEGORY_COLORS,
  FEA_LOAD_META,
  MODAL_COMPLIANCE_SOURCES,
  PUNCHIN_FLEX_SOURCE_LABELS,
  SCALE,
  SUBSYSTEM_META,
  SUBSYSTEM_ORDER,
  cadGlbBoundsCache,
  cadGlbResolvedCache,
  cloneCachedCadGlb,
  loadCadGlbCached,
} from "../viewport/cadGlbCache";
import {
  InspectedPartInfo,
  applyInspectHighlight,
  disposeGroupChildren,
  getModalVisualSeverity,
  getToolheadMaterialAppearance,
  orientBeamBoxMesh,
  orientBeamMesh,
  toThree,
} from "../viewport/geometryHelpers";
import {
  ElasticDeformMesh,
  HOTEND_LUT_N,
  ModalShellMesh,
  deformBackplateMesh,
  deformBodyMesh,
  deformHotendMesh,
  extractRotVecFromQuat,
  getHotendProfileLUT,
  sampleProfileLUT,
} from "../viewport/modalKinematics";
import {
  ModalCadGantryItem,
  buildAssemblyHardwareMeshes,
  buildCadGantryStationMeshes,
} from "../viewport/proceduralHardware";
import { buildSolidPartFeaScene, buildTopologyOptScene } from "../viewport/solidPartScene";
import {
  BeltPathMeshes,
  BeltPlaybackMover,
  applyBeltPlaybackMovers,
  beltWidthFromType,
  collectBeltPlaybackMovers,
  restoreBeltPlaybackMovers,
} from "../viewport/beltPaths";
import { BeltFrameSample, BeltPlaybackStore, sampleBeltFrame } from "../viewport/beltPlayback";
import { BeltPlaybackHud } from "./BeltSimPanel";
import {
  ModalBedMountItem,
  ModalGe5cJointItem,
  buildBedMountsGroup,
  isThreePointBedMount,
} from "../viewport/bedMounts";
import {
  bedWarpColorInto,
  sensitivityColorInto,
  stressColor,
  stressColorInto,
} from "../viewport/colormaps";
import {
  applyCadSubmeshExplode,
  classifyToolheadSubmeshStage,
  createIntraPartVertexColorFn,
  prepareIntraPartField,
  resolveIntraPartField,
  resolveToolheadPartVisual,
} from "../viewport/toolheadParts";
import {
  IsolatedCadPartOption,
  PartFeaInspector,
  PartFeaInspectorState,
} from "./PartFeaInspector";
import {
  ContinuousBeamChain,
  ModalCadBeam,
  ModalContinuousBeam,
  applyRodGradientColors,
  createContinuousBeamGeometry,
  groupContinuousBeams,
  prepareCadBeamDeformation,
  updateCadBeamDeformation,
  updateContinuousBeamGeometry,
} from "../viewport/continuousBeams";
import {
  classifyPartGroup,
  formatBackendLabel,
  formatElementLabel,
  formatHzGain,
  getLensScore,
  impactLevelMeta,
} from "../viewport/partClassifier";
import {
  FlexIsolationStyle,
  FlexIsolationTarget,
  NO_FLEX_ISOLATION,
  applyFlexIsolationToGroup,
  buildRankedFlexParts,
  describeFlexIsolation,
  findFlexTargetBoundsAndMesh,
  isFlexIsolationActive,
  isSameFlexIsolation,
  subsystemLabel,
} from "../viewport/flexIsolation";
import {
  AdjointLens,
  BedMountType,
  BeltPathsData,
  BeltSimRun,
  FeaLoadCase,
  FrameFeetType,
  GeometryMember,
  ModalColorMode,
  ModalScaleMode,
  ModeShapeData,
  ShellPanelGeometryData,
  SimulationResponse,
  SolidFeaEngine,
  SolidFEAResponse,
  SubsystemKey,
  TetFEAResponse,
  ToolheadFlexBreakdownData,
  TopologyOptResponse,
  ViewMode,
  XRailMountType,
  YRailMountType,
} from "../types";

interface Props {
  sim: SimulationResponse | null;
  solidFea: SolidFEAResponse | null;
  tetFea: TetFEAResponse | null;
  activeSolidEngine: SolidFeaEngine;
  topoResult: TopologyOptResponse | null;
  viewMode: ViewMode;
  onViewModeChange: (m: ViewMode) => void;
  selectedModeIdx: number;
  onSelectModeIdx: (idx: number) => void;
  feaScale: number;
  onFeaScaleChange: (s: number) => void;
  feaLoadCase: FeaLoadCase;
  onFeaLoadCaseChange: (lc: FeaLoadCase) => void;
  layerLimit: number;
  onLayerLimitChange: (l: number) => void;
  showBedWarp?: boolean;
  onToggleBedWarp?: (show: boolean) => void;
  toolheadPunchIn?: boolean;
  onToggleToolheadPunchIn?: (active: boolean) => void;
  sensitivityLens?: AdjointLens;
  onSensitivityLensChange?: (lens: AdjointLens) => void;
  modalColorMode?: ModalColorMode;
  onModalColorModeChange?: (mode: ModalColorMode) => void;
  modalScaleMode?: ModalScaleMode;
  onModalScaleModeChange?: (mode: ModalScaleMode) => void;
  onInspectedPartChange?: (partId: string | null) => void;
  flexIsolation?: FlexIsolationTarget;
  onFlexIsolationChange?: (target: FlexIsolationTarget) => void;
  focusFlexRequest?: { target: FlexIsolationTarget; nonce: number } | null;
  onRegisterCapture?: (fn: (frames?: number, delayMs?: number) => Promise<string[]>) => void;
  /** Belt drive run to play back in the Assembly view (null when none, or out of date) */
  beltSim?: BeltSimRun | null;
  beltPlayback?: BeltPlaybackStore;
}

type FeaVisLayer = "panels" | "frame" | "gantry" | "toolhead" | "bed";

const FEA_VIS_LAYERS: Array<{ id: FeaVisLayer; label: string; title: string }> = [
  {
    id: "panels",
    label: "Panels",
    title: "Hide enclosure panels (MITC4 shells) to select parts inside the printer",
  },
  {
    id: "frame",
    label: "Frame",
    title: "Hide frame extrusions, braces, corner gussets, and feet",
  },
  {
    id: "gantry",
    label: "Gantry",
    title: "Hide X-beam, Y-rails, gantry brackets, and belts",
  },
  {
    id: "toolhead",
    label: "Toolhead",
    title: "Hide carriage, toolhead body, hotend, and nozzle",
  },
  {
    id: "bed",
    label: "Bed & Z",
    title: "Hide heated bed, Z-axis mounts, and build volume wireframe",
  },
];

function isObjectEffectivelyVisible(obj: THREE.Object3D): boolean {
  let cur: THREE.Object3D | null = obj;
  while (cur) {
    if (!cur.visible) return false;
    cur = cur.parent;
  }
  return true;
}

const _shellCol = new THREE.Color();

export const PrinterViewport: React.FC<Props> = ({
  sim,
  solidFea,
  tetFea,
  activeSolidEngine,
  topoResult,
  viewMode,
  onViewModeChange,
  selectedModeIdx,
  onSelectModeIdx,
  feaScale,
  onFeaScaleChange,
  feaLoadCase,
  onFeaLoadCaseChange,
  layerLimit,
  onLayerLimitChange,
  showBedWarp: showBedWarpProp,
  onToggleBedWarp,
  toolheadPunchIn: toolheadPunchInProp,
  onToggleToolheadPunchIn,
  sensitivityLens: sensitivityLensProp,
  onSensitivityLensChange,
  modalColorMode: modalColorModeProp,
  onModalColorModeChange,
  modalScaleMode: modalScaleModeProp,
  onModalScaleModeChange,
  onInspectedPartChange,
  flexIsolation: flexIsolationProp,
  onFlexIsolationChange,
  focusFlexRequest,
  onRegisterCapture,
  beltSim = null,
  beltPlayback,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const beltSimRef = useRef<BeltSimRun | null>(beltSim);
  beltSimRef.current = beltSim;
  const beltPlaybackRef = useRef<BeltPlaybackStore | undefined>(beltPlayback);
  beltPlaybackRef.current = beltPlayback;
  const viewModeRef = useRef<ViewMode>(viewMode);
  viewModeRef.current = viewMode;
  const beltFrameRef = useRef<BeltFrameSample | undefined>(undefined);
  const beltDeltaRef = useRef({ toolhead: new THREE.Vector3(), gantry: new THREE.Vector3() });
  const initialUiState = useMemo(() => loadViewportUiState(), []);
  const hadSavedCameraOnMountRef = useRef<boolean>(loadViewportCameraPose() !== null);
  const hadSimForPunchInRef = useRef<boolean>(false);
  const [showCarvedGhost, setShowCarvedGhost] = useState<boolean>(initialUiState.showCarvedGhost);
  const [internalAdjointLens, setInternalAdjointLens] = useState<AdjointLens>("print_impact");
  const [internalModalColorMode, setInternalModalColorMode] = useState<ModalColorMode>("relative");
  const [internalModalScaleMode, setInternalModalScaleMode] = useState<ModalScaleMode>("impact");
  const [internalShowBedWarp, setInternalShowBedWarp] = useState<boolean>(false);
  const [internalToolheadPunchIn, setInternalToolheadPunchIn] = useState<boolean>(false);
  const [isolateToolheadModal, setIsolateToolheadModal] = useState<boolean>(
    initialUiState.isolateToolheadModal
  );
  const [modalAmpScale, setModalAmpScale] = useState<number>(initialUiState.modalAmpScale);
  const [ecoDpr, setEcoDpr] = useState<boolean>(initialUiState.ecoDpr);
  const [modalPaused, setModalPaused] = useState<boolean>(initialUiState.modalPaused);
  const [showHudDetails, setShowHudDetails] = useState<boolean>(initialUiState.showHudDetails);
  const [toolsMenuOpen, setToolsMenuOpen] = useState<boolean>(false);
  const toolsMenuRef = useRef<HTMLDivElement | null>(null);
  const [displayMenuOpen, setDisplayMenuOpen] = useState<boolean>(false);
  const displayMenuRef = useRef<HTMLDivElement | null>(null);
  const [hoveredPart, setHoveredPart] = useState<InspectedPartInfo | null>(null);
  const [pinnedPart, setPinnedPart] = useState<InspectedPartInfo | null>(null);
  const [partFeaInspector, setPartFeaInspector] = useState<PartFeaInspectorState | null>(null);
  const [isolatedPartBoundsMm, setIsolatedPartBoundsMm] = useState<{
    min: [number, number, number];
    max: [number, number, number];
  } | null>(null);
  const savedSinglePartCamRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);
  const lastIsolatedPartIdRef = useRef<string | null>(null);
  const [toolheadExplode, setToolheadExplode] = useState<boolean>(initialUiState.toolheadExplode);
  const [hiddenFeaLayers, setHiddenFeaLayers] = useState<Set<FeaVisLayer>>(
    () => new Set(initialUiState.hiddenFeaLayers)
  );
  const [hiddenFeaParts, setHiddenFeaParts] = useState<Set<string>>(
    () => new Set(initialUiState.hiddenFeaParts)
  );
  const [hiddenPartNames, setHiddenPartNames] = useState<Record<string, string>>(
    () => ({ ...(initialUiState.hiddenFeaPartNames ?? {}) })
  );
  const [internalFlexIsolation, setInternalFlexIsolation] =
    useState<FlexIsolationTarget>(NO_FLEX_ISOLATION);
  const flexIsolation = flexIsolationProp ?? internalFlexIsolation;
  const setFlexIsolation = useCallback(
    (next: FlexIsolationTarget) => {
      if (onFlexIsolationChange) onFlexIsolationChange(next);
      else setInternalFlexIsolation(next);
    },
    [onFlexIsolationChange]
  );
  const [flexIsolationStyle, setFlexIsolationStyle] = useState<FlexIsolationStyle>("xray");
  const [flexFinderOpen, setFlexFinderOpen] = useState<boolean>(false);
  const flexFinderRef = useRef<HTMLDivElement | null>(null);
  const hiddenFeaLayersRef = useRef<Set<FeaVisLayer>>(hiddenFeaLayers);
  const hiddenFeaPartsRef = useRef<Set<string>>(hiddenFeaParts);
  const flexIsolationRef = useRef<FlexIsolationTarget>(flexIsolation);
  const flexIsolationStyleRef = useRef<FlexIsolationStyle>(flexIsolationStyle);
  const simRef = useRef<SimulationResponse | null>(sim);
  simRef.current = sim;
  const savedIsoCameraRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);

  // Persist viewport visibility toggles, modal controls, and HUD preferences across reloads
  useEffect(() => {
    saveViewportUiState({
      hiddenFeaLayers: Array.from(hiddenFeaLayers),
      hiddenFeaParts: Array.from(hiddenFeaParts),
      hiddenFeaPartNames: hiddenPartNames,
      isolateToolheadModal,
      toolheadExplode,
      modalAmpScale,
      modalPaused,
      ecoDpr,
      showHudDetails,
      showCarvedGhost,
    });
  }, [
    hiddenFeaLayers,
    hiddenFeaParts,
    hiddenPartNames,
    isolateToolheadModal,
    toolheadExplode,
    modalAmpScale,
    modalPaused,
    ecoDpr,
    showHudDetails,
    showCarvedGhost,
  ]);
  const [cadGlbVersion, setCadGlbVersion] = useState<number>(0);
  const [webglError, setWebglError] = useState<string | null>(null);

  const hotendVisualGlbUrl = sim?.geometry?.toolhead_structure?.hotend_visual_glb_url ?? null;
  const toolheadVisualGlbUrl = sim?.geometry?.toolhead_structure?.toolhead_visual_glb_url ?? null;
  const carriageMountVisualGlbUrl =
    sim?.geometry?.toolhead_structure?.carriage_mount_visual_glb_url ?? null;
  const xBeamVisualGlbUrl = sim?.geometry?.x_beam_visual?.visual_glb_url ?? null;
  const xRailVisualGlbUrl = sim?.geometry?.x_rail_visual?.visual_glb_url ?? null;
  const yRailVisualGlbUrl = sim?.geometry?.y_rail_visual?.visual_glb_url ?? null;
  const zRailVisualGlbUrl = sim?.geometry?.z_rail_visual?.visual_glb_url ?? null;
  const xCarriageVisualGlbUrl = sim?.geometry?.carriage_visuals?.x?.visual_glb_url ?? null;
  const yCarriageVisualGlbUrl = sim?.geometry?.carriage_visuals?.y?.visual_glb_url ?? null;
  const zCarriageVisualGlbUrl = sim?.geometry?.carriage_visuals?.z?.visual_glb_url ?? null;
  const gantryCadAssets = sim?.geometry?.gantry_brackets?.cad_assets;
  const frameBraceVisuals = sim?.geometry?.frame_bracing?.visuals;

  const cadGlbUrlsToLoad = useMemo(() => {
    const urls = new Set<string>();
    if (hotendVisualGlbUrl) urls.add(hotendVisualGlbUrl);
    if (toolheadVisualGlbUrl) urls.add(toolheadVisualGlbUrl);
    if (carriageMountVisualGlbUrl) urls.add(carriageMountVisualGlbUrl);
    if (xBeamVisualGlbUrl) urls.add(xBeamVisualGlbUrl);
    if (xRailVisualGlbUrl) urls.add(xRailVisualGlbUrl);
    if (yRailVisualGlbUrl) urls.add(yRailVisualGlbUrl);
    if (zRailVisualGlbUrl) urls.add(zRailVisualGlbUrl);
    if (xCarriageVisualGlbUrl) urls.add(xCarriageVisualGlbUrl);
    if (yCarriageVisualGlbUrl) urls.add(yCarriageVisualGlbUrl);
    if (zCarriageVisualGlbUrl) urls.add(zCarriageVisualGlbUrl);
    if (gantryCadAssets) {
      for (const asset of Object.values(gantryCadAssets)) {
        if (asset?.visual_glb_url) urls.add(asset.visual_glb_url);
      }
    }
    if (frameBraceVisuals) {
      for (const item of frameBraceVisuals) {
        if (item?.visual_glb_url) urls.add(item.visual_glb_url);
      }
    }
    return Array.from(urls).sort();
  }, [hotendVisualGlbUrl, toolheadVisualGlbUrl, carriageMountVisualGlbUrl, xBeamVisualGlbUrl, gantryCadAssets, frameBraceVisuals]);

  const cadGlbUrlsKey = cadGlbUrlsToLoad.join("|");

  useEffect(() => {
    const urlsToFetch = cadGlbUrlsToLoad.filter(
      (url) => typeof url === "string" && url.length > 0 && !cadGlbResolvedCache.has(url)
    );
    if (urlsToFetch.length === 0) return;
    let cancelled = false;
    void Promise.allSettled(urlsToFetch.map((url) => loadCadGlbCached(url))).then((results) => {
      if (cancelled) return;
      const anyLoaded = results.some((r) => r.status === "fulfilled" && r.value != null);
      if (anyLoaded) {
        setCadGlbVersion((v) => v + 1);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [cadGlbUrlsKey, cadGlbUrlsToLoad]);

  useEffect(() => {
    if (!toolsMenuOpen && !displayMenuOpen && !flexFinderOpen) return;
    const handleMouseDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (toolsMenuOpen && (!target || !toolsMenuRef.current?.contains(target))) {
        setToolsMenuOpen(false);
      }
      if (displayMenuOpen && (!target || !displayMenuRef.current?.contains(target))) {
        setDisplayMenuOpen(false);
      }
      if (flexFinderOpen && (!target || !flexFinderRef.current?.contains(target))) {
        setFlexFinderOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setToolsMenuOpen(false);
        setDisplayMenuOpen(false);
        setFlexFinderOpen(false);
      }
    };
    document.addEventListener("mousedown", handleMouseDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleMouseDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [toolsMenuOpen, displayMenuOpen, flexFinderOpen]);

  const adjointLens = sensitivityLensProp ?? internalAdjointLens;
  const setAdjointLens = (next: AdjointLens) => {
    if (onSensitivityLensChange) {
      onSensitivityLensChange(next);
    } else {
      setInternalAdjointLens(next);
    }
  };

  const modalColorMode = modalColorModeProp ?? internalModalColorMode;
  const setModalColorMode = (next: ModalColorMode) => {
    if (onModalColorModeChange) {
      onModalColorModeChange(next);
    } else {
      setInternalModalColorMode(next);
    }
  };

  const modalScaleMode = modalScaleModeProp ?? internalModalScaleMode;
  const setModalScaleMode = (next: ModalScaleMode) => {
    if (onModalScaleModeChange) {
      onModalScaleModeChange(next);
    } else {
      setInternalModalScaleMode(next);
    }
  };

  const showBedWarp = showBedWarpProp ?? internalShowBedWarp;
  const setShowBedWarp = (next: boolean) => {
    if (onToggleBedWarp) {
      onToggleBedWarp(next);
    } else {
      setInternalShowBedWarp(next);
    }
  };

  const canPunchIn =
    Boolean(sim) &&
    (viewMode === "assembly" ||
      viewMode === "fea_stress" ||
      viewMode === "modal" ||
      viewMode === "sensitivity");
  const rawPunchIn = toolheadPunchInProp ?? internalToolheadPunchIn;
  const toolheadPunchIn = canPunchIn && rawPunchIn;
  const isToolheadIsolated = toolheadPunchIn && viewMode === "modal" && isolateToolheadModal;
  const setToolheadPunchIn = (next: boolean) => {
    if (onToggleToolheadPunchIn) {
      onToggleToolheadPunchIn(next);
    } else {
      setInternalToolheadPunchIn(next);
    }
  };

  const savedCameraRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);
  const cameraAnimRef = useRef<{
    targetPos: THREE.Vector3;
    targetLook: THREE.Vector3;
    active: boolean;
  }>({
    targetPos: new THREE.Vector3(),
    targetLook: new THREE.Vector3(),
    active: false,
  });
  const prevPunchInRef = useRef<boolean>(false);
  const lastPunchTargetRef = useRef<THREE.Vector3 | null>(null);

  const onRegisterCaptureRef = useRef(onRegisterCapture);
  onRegisterCaptureRef.current = onRegisterCapture;
  const captureFnRef = useRef<((frames?: number, delayMs?: number) => Promise<string[]>) | null>(null);
  const requestRenderRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (onRegisterCapture && captureFnRef.current) {
      onRegisterCapture(captureFnRef.current);
    }
  }, [onRegisterCapture]);

  useEffect(() => {
    onInspectedPartChange?.(pinnedPart ? pinnedPart.partGroupId || pinnedPart.key : null);
  }, [pinnedPart, onInspectedPartChange]);

  const applyFeaVisibility = useCallback(
    (
      layers: Set<FeaVisLayer>,
      partKeys: Set<string>,
      activeMode: ViewMode,
      isolation: FlexIsolationTarget = flexIsolationRef.current,
      isoStyle: FlexIsolationStyle = flexIsolationStyleRef.current
    ) => {
      const grp = stateRef.current.dynamicGroup;
      if (!grp) return;
      const isPrinterView =
        activeMode === "assembly" ||
        activeMode === "fea_stress" ||
        activeMode === "modal" ||
        activeMode === "sensitivity" ||
        activeMode === "toolpath";
      const enforceManualHide = isPrinterView && (layers.size > 0 || partKeys.size > 0);
      grp.traverse((obj) => {
        if (obj === grp) return;
        if (obj.userData.baseVisible === undefined) {
          obj.userData.baseVisible = obj.visible;
        }
        if (!enforceManualHide) {
          obj.visible = Boolean(obj.userData.baseVisible);
          return;
        }
        const visLayer = obj.userData.visLayer as FeaVisLayer | undefined;
        const info = obj.userData.inspectInfo as InspectedPartInfo | undefined;
        const partKey = (obj.userData.partKey as string | undefined) ?? info?.key;
        const thPartKey = info?.toolheadPartKey;
        const hiddenByLayer = Boolean(visLayer && layers.has(visLayer));
        const hiddenByPart = Boolean(
          (partKey && partKeys.has(partKey)) || (thPartKey && partKeys.has(thPartKey))
        );
        obj.visible = Boolean(obj.userData.baseVisible) && !hiddenByLayer && !hiddenByPart;
      });

      // Apply X-Ray / Solo flex isolation on top of manual layer/part visibility
      applyFlexIsolationToGroup(grp, isolation, isoStyle, activeMode, simRef.current);

      if (
        stateRef.current.hoveredMesh &&
        (!isObjectEffectivelyVisible(stateRef.current.hoveredMesh) ||
          Boolean(stateRef.current.hoveredMesh.userData?.isFlexGhosted))
      ) {
        const oldHover = stateRef.current.hoveredMesh;
        stateRef.current.hoveredMesh = null;
        stateRef.current.hoveredKey = null;
        if (oldHover !== stateRef.current.pinnedMesh) {
          applyInspectHighlight(oldHover, "none");
        }
        setHoveredPart(null);
      }
      if (
        stateRef.current.pinnedMesh &&
        !isObjectEffectivelyVisible(stateRef.current.pinnedMesh)
      ) {
        applyInspectHighlight(stateRef.current.pinnedMesh, "none");
        stateRef.current.pinnedMesh = null;
        stateRef.current.pinnedKey = null;
        setPinnedPart(null);
      }
      requestRenderRef.current?.();
    },
    []
  );

  useEffect(() => {
    hiddenFeaLayersRef.current = hiddenFeaLayers;
    hiddenFeaPartsRef.current = hiddenFeaParts;
    flexIsolationRef.current = flexIsolation;
    flexIsolationStyleRef.current = flexIsolationStyle;
    applyFeaVisibility(hiddenFeaLayers, hiddenFeaParts, viewMode, flexIsolation, flexIsolationStyle);
  }, [hiddenFeaLayers, hiddenFeaParts, viewMode, flexIsolation, flexIsolationStyle, applyFeaVisibility]);

  const focusCameraOnTarget = useCallback(
    (target: FlexIsolationTarget, pinRepresentative = true) => {
      const grp = stateRef.current.dynamicGroup;
      const cam = stateRef.current.camera;
      const ctrl = stateRef.current.controls;
      if (!grp || !cam || !ctrl || target.kind === "none") return;

      const { box, bestMesh } = findFlexTargetBoundsAndMesh(
        grp,
        stateRef.current.inspectableMeshes,
        target,
        simRef.current
      );

      if (!box.isEmpty()) {
        if (!savedIsoCameraRef.current) {
          savedIsoCameraRef.current = {
            pos: cam.position.clone(),
            target: ctrl.target.clone(),
          };
        }
        const sphere = box.getBoundingSphere(new THREE.Sphere());
        const halfFovRad = THREE.MathUtils.degToRad(cam.fov * 0.5);
        const radius = Math.max(sphere.radius, 0.25);
        const dist = Math.min(Math.max((radius / Math.sin(halfFovRad)) * 1.45, 1.85), 11.0);
        const viewDir = cam.position.clone().sub(ctrl.target);
        if (viewDir.lengthSq() < 1e-4) {
          viewDir.set(0.62, 0.42, 0.66);
        }
        viewDir.normalize();
        cameraAnimRef.current.targetLook.copy(sphere.center);
        cameraAnimRef.current.targetPos.copy(sphere.center).addScaledVector(viewDir, dist);
        cameraAnimRef.current.active = true;
      }

      if (pinRepresentative && bestMesh && bestMesh.userData?.inspectInfo) {
        const prevPinned = stateRef.current.pinnedMesh;
        if (prevPinned && prevPinned !== bestMesh) {
          applyInspectHighlight(prevPinned, "none");
        }
        stateRef.current.pinnedMesh = bestMesh;
        stateRef.current.pinnedKey = (bestMesh.userData.inspectInfo as InspectedPartInfo).key;
        applyInspectHighlight(bestMesh, "pin", 0.65);
        setPinnedPart(bestMesh.userData.inspectInfo as InspectedPartInfo);
      }
      requestRenderRef.current?.();
    },
    []
  );

  const clearFlexIsolation = useCallback(
    (restoreCamera = false) => {
      setFlexIsolation(NO_FLEX_ISOLATION);
      if (restoreCamera && savedIsoCameraRef.current) {
        cameraAnimRef.current.targetPos.copy(savedIsoCameraRef.current.pos);
        cameraAnimRef.current.targetLook.copy(savedIsoCameraRef.current.target);
        cameraAnimRef.current.active = true;
        savedIsoCameraRef.current = null;
        requestRenderRef.current?.();
      } else if (!restoreCamera) {
        savedIsoCameraRef.current = null;
      }
    },
    [setFlexIsolation]
  );

  const resetPrinterCameraView = useCallback(() => {
    if (savedIsoCameraRef.current) {
      cameraAnimRef.current.targetPos.copy(savedIsoCameraRef.current.pos);
      cameraAnimRef.current.targetLook.copy(savedIsoCameraRef.current.target);
      savedIsoCameraRef.current = null;
    } else {
      cameraAnimRef.current.targetPos.set(7.5, 6.2, 8.2);
      cameraAnimRef.current.targetLook.set(0, 2.3, 0);
    }
    cameraAnimRef.current.active = true;
    requestRenderRef.current?.();
  }, []);

  const ensureIsolationTargetVisible = useCallback((target: FlexIsolationTarget) => {
    if (target.kind === "part_key") {
      setHiddenFeaParts((prev) => {
        if (!prev.has(target.partKey) && !(target.toolheadPartKey && prev.has(target.toolheadPartKey))) {
          return prev;
        }
        const next = new Set(prev);
        next.delete(target.partKey);
        if (target.toolheadPartKey) next.delete(target.toolheadPartKey);
        return next;
      });
    } else if (target.kind === "subsystem") {
      const layer = target.subsystem as FeaVisLayer;
      setHiddenFeaLayers((prev) => {
        if (!prev.has(layer)) return prev;
        const next = new Set(prev);
        next.delete(layer);
        return next;
      });
    }
  }, []);

  const selectOrToggleFlexIsolation = useCallback(
    (target: FlexIsolationTarget, options?: { focusCamera?: boolean; pinPart?: boolean }) => {
      const focusCam = options?.focusCamera ?? true;
      const pinPart = options?.pinPart ?? true;
      if (isSameFlexIsolation(flexIsolationRef.current, target)) {
        clearFlexIsolation(false);
        return;
      }
      ensureIsolationTargetVisible(target);
      setFlexIsolation(target);
      if (target.kind !== "none" && (focusCam || pinPart)) {
        // Wait one microtask/frame so visibility updates before computing bounds
        requestAnimationFrame(() => {
          focusCameraOnTarget(target, pinPart);
        });
      }
    },
    [clearFlexIsolation, ensureIsolationTargetVisible, focusCameraOnTarget, setFlexIsolation]
  );

  // Handle external focus requests (e.g., clicking a hotspot in MetricsPanel)
  const lastFocusNonceRef = useRef<number>(0);
  useEffect(() => {
    if (!focusFlexRequest || focusFlexRequest.nonce === lastFocusNonceRef.current) return;
    lastFocusNonceRef.current = focusFlexRequest.nonce;
    const target = focusFlexRequest.target;
    ensureIsolationTargetVisible(target);
    setFlexIsolation(target);
    if (target.kind !== "none") {
      // Delay slightly so if viewMode also switched, dynamicGroup has rebuilt its meshes
      const id = window.setTimeout(() => {
        focusCameraOnTarget(target, target.kind !== "subsystem" && target.kind !== "top_flexers");
      }, 60);
      return () => window.clearTimeout(id);
    }
  }, [focusFlexRequest, ensureIsolationTargetVisible, focusCameraOnTarget, setFlexIsolation]);

  const toggleFeaLayer = useCallback((layer: FeaVisLayer) => {
    setHiddenFeaLayers((prev) => {
      const next = new Set(prev);
      if (next.has(layer)) next.delete(layer);
      else next.add(layer);
      return next;
    });
  }, []);

  const toggleFeaPart = useCallback((partKey: string, partLabel?: string) => {
    setHiddenFeaParts((prev) => {
      const next = new Set(prev);
      if (next.has(partKey)) {
        next.delete(partKey);
      } else {
        next.add(partKey);
      }
      return next;
    });
    if (partLabel) {
      setHiddenPartNames((prev) => ({ ...prev, [partKey]: partLabel }));
    }
  }, []);

  const hideFeaPart = useCallback(
    (partKey: string, partLabel?: string) => {
      setHiddenFeaParts((prev) => {
        if (prev.has(partKey)) return prev;
        const next = new Set(prev);
        next.add(partKey);
        return next;
      });
      if (partLabel) {
        setHiddenPartNames((prev) => ({ ...prev, [partKey]: partLabel }));
      }
      const curIso = flexIsolationRef.current;
      if (
        curIso.kind === "part_key" &&
        (curIso.partKey === partKey || curIso.toolheadPartKey === partKey)
      ) {
        setFlexIsolation(NO_FLEX_ISOLATION);
      }
    },
    [setFlexIsolation]
  );

  const unhideFeaPart = useCallback((partKey: string) => {
    setHiddenFeaParts((prev) => {
      if (!prev.has(partKey)) return prev;
      const next = new Set(prev);
      next.delete(partKey);
      return next;
    });
    setHiddenPartNames((prev) => {
      if (!(partKey in prev)) return prev;
      const next = { ...prev };
      delete next[partKey];
      return next;
    });
  }, []);

  const showAllFea = useCallback(() => {
    setHiddenFeaLayers(new Set());
    setHiddenFeaParts(new Set());
    setHiddenPartNames({});
  }, []);

  const resolveHiddenPartLabel = useCallback(
    (partKey: string): string => {
      if (hiddenPartNames[partKey]) return hiddenPartNames[partKey];
      const mesh = stateRef.current.inspectableMeshes.find((m) => {
        const info = m.userData?.inspectInfo as InspectedPartInfo | undefined;
        return info?.key === partKey || info?.toolheadPartKey === partKey;
      });
      const meshInfo = mesh?.userData?.inspectInfo as InspectedPartInfo | undefined;
      if (meshInfo?.name) return meshInfo.name;
      if (partKey.startsWith("th_part_")) {
        const rawId = partKey.slice("th_part_".length);
        const thPart = simRef.current?.static_fea?.toolhead_parts?.find((p) => p.id === rawId);
        if (thPart?.name) return thPart.name;
      }
      return partKey
        .replace(/^th_part_/, "")
        .replace(/[_-]+/g, " ")
        .replace(/\b\w/g, (c) => c.toUpperCase());
    },
    [hiddenPartNames]
  );

  const stateRef = useRef<{
    renderer?: THREE.WebGLRenderer;
    scene?: THREE.Scene;
    camera?: THREE.PerspectiveCamera;
    controls?: OrbitControls;
    dynamicGroup?: THREE.Group;
    isolatedPartGroup?: THREE.Group;
    animFrame?: number;
    lastFramedKey?: string;
    inspectableMeshes: THREE.Mesh[];
    hoveredMesh: THREE.Mesh | null;
    pinnedMesh: THREE.Mesh | null;
    pinnedKey: string | null;
    hoveredKey: string | null;
    modalMeshes: Array<{
      mesh: THREE.Mesh;
      startId: string;
      endId: string;
    }>;
    modalContinuousBeams: ModalContinuousBeam[];
    modalCadBeams: ModalCadBeam[];
    modalShellMeshes: ModalShellMesh[];
    modalToolhead?: THREE.Group;
    modalRailShoe?: THREE.Group;
    modalToolheadNodeId?: string;
    modalBackplateGroup?: THREE.Group;
    modalCogMarker?: THREE.Group;
    modalCogNodeId?: string;
    modalCogParentNodeId?: string;
    modalCogOffset: THREE.Vector3;
    modalNozzleMarker?: THREE.Group;
    modalNozzleNodeId?: string;
    modalNozzleRefNodeId?: string;
    modalNozzleOffset: THREE.Vector3;
    modalNozzleBaseDir: THREE.Vector3;
    modalNozzleDispLine?: THREE.Line;
    modalElasticMeshes: ElasticDeformMesh[];
    modalRailFlexFrac: number;
    modalPlateFlexFrac: number;
    modalBodyFlexFrac: number;
    modalCollarBpW: number;
    modalHotendStyle: string;
    modalHotendBraced: boolean;
    modalBackplatePivotLocal: THREE.Vector3;
    modalRailPivotLocal: THREE.Vector3;
    modalBodyRootLocal: THREE.Vector3;
    modalCollarRelToTh: THREE.Vector3;
    modalBodyDepthRef: number;
    modalBedMesh?: THREE.Mesh;
    modalBedNodeId?: string;
    modalBedOffset: THREE.Vector3;
    modalBedSubframe?: THREE.Group;
    modalBedSubframeBasePos: THREE.Vector3;
    modalBedSubframeOffset: THREE.Vector3;
    modalBedFrameNodeId?: string;
    modalBedMountItems: ModalBedMountItem[];
    modalGe5cItems: ModalGe5cJointItem[];
    modalCadGantryItems: ModalCadGantryItem[];
    basePositions: Record<string, THREE.Vector3>;
    modalVectors: Record<string, THREE.Vector3>;
    modalRotations: Record<string, THREE.Vector3>;
    modalHotendLen: number;
    isModal: boolean;
    isolateToolheadModal: boolean;
    modalAmpScale: number;
    modalMotionScale: number;
    isToolheadPunchIn: boolean;
    isToolheadExplode: boolean;
    ecoDpr: boolean;
    modalPaused: boolean;
    /** XY belts of the current Assembly scene (`geometry.belt_paths`) and their playback state */
    beltMeshes?: BeltPathMeshes;
    beltPaths?: BeltPathsData;
    beltCy: number;
    beltMovers: BeltPlaybackMover[] | null;
    beltPlaybackOn: boolean;
  }>({
    beltCy: 0,
    beltMovers: null,
    beltPlaybackOn: false,
    inspectableMeshes: [],
    hoveredMesh: null,
    pinnedMesh: null,
    pinnedKey: null,
    hoveredKey: null,
    modalMeshes: [],
    modalContinuousBeams: [],
    modalCadBeams: [],
    modalShellMeshes: [],
    modalCogOffset: new THREE.Vector3(),
    modalNozzleOffset: new THREE.Vector3(),
    modalNozzleBaseDir: new THREE.Vector3(0, 1, 0),
    modalElasticMeshes: [],
    modalRailFlexFrac: 0,
    modalPlateFlexFrac: 0.5,
    modalBodyFlexFrac: 0.5,
    modalCollarBpW: 1.0,
    modalHotendStyle: "dragon_4bolt_m25",
    modalHotendBraced: false,
    modalBackplatePivotLocal: new THREE.Vector3(),
    modalRailPivotLocal: new THREE.Vector3(),
    modalBodyRootLocal: new THREE.Vector3(),
    modalCollarRelToTh: new THREE.Vector3(),
    modalBodyDepthRef: 0.22,
    modalBedOffset: new THREE.Vector3(0, -0.04, 0),
    modalBedSubframeBasePos: new THREE.Vector3(),
    modalBedSubframeOffset: new THREE.Vector3(),
    modalBedMountItems: [],
    modalGe5cItems: [],
    modalCadGantryItems: [],
    basePositions: {},
    modalVectors: {},
    modalRotations: {},
    modalHotendLen: 0.45,
    isModal: false,
    isolateToolheadModal: false,
    modalAmpScale: 1.0,
    modalMotionScale: 1.0,
    isToolheadPunchIn: false,
    isToolheadExplode: false,
    ecoDpr: false,
    modalPaused: false,
  });

  // Belt drive playback: draw the loaded run's frame at the playback time (Assembly view only).
  // Runs from the playback store's subscription, so the time can change every animation frame
  // without re-rendering this component. The toolhead layer moves by the run's XY offset and
  // the gantry hardware around the XY joints by its Y part (see `collectBeltPlaybackMovers`).
  const applyBeltPlayback = useCallback(() => {
    const st = stateRef.current;
    const meshes = st.beltMeshes;
    const paths = st.beltPaths;
    const result = beltSimRef.current?.result;
    const pb = beltPlaybackRef.current?.getState();
    const active =
      meshes &&
      paths &&
      result &&
      result.frames &&
      pb &&
      pb.showInViewport &&
      pb.durationMs > 0 &&
      viewModeRef.current === "assembly" &&
      result.spans.length === meshes.totalSpans &&
      meshes.matches(result.layout);
    if (!active) {
      if (st.beltPlaybackOn) {
        meshes?.setStatic();
        if (st.beltMovers) restoreBeltPlaybackMovers(st.beltMovers);
        st.beltPlaybackOn = false;
        requestRenderRef.current?.();
      }
      return;
    }
    const frame = sampleBeltFrame(result, pb.timeMs, beltFrameRef.current);
    if (!frame) return;
    beltFrameRef.current = frame;
    meshes.setFrame(result.layout, frame, result.belt.pretension_n, pb.exaggeration);
    if (!st.beltMovers && st.dynamicGroup) {
      st.beltMovers = collectBeltPlaybackMovers(st.dynamicGroup, paths, st.beltCy);
    }
    // The run's toolhead sits at its layout's reference + offset; the drawing has it at the
    // geometry's reference (the two differ when the Studio's toolhead position is not centred).
    const runRef = result.layout.ref_toolhead_xy_mm;
    const geoRef = paths.ref_toolhead_xy_mm;
    const dxMm = runRef[0] + frame.offsetMm[0] - geoRef[0];
    const dyMm = runRef[1] + frame.offsetMm[1] - geoRef[1];
    const delta = beltDeltaRef.current;
    delta.toolhead.set(dxMm * SCALE, 0, -dyMm * SCALE);
    delta.gantry.set(0, 0, -dyMm * SCALE);
    applyBeltPlaybackMovers(st.beltMovers ?? [], delta.toolhead, delta.gantry);
    st.beltPlaybackOn = true;
    requestRenderRef.current?.();
  }, []);

  useEffect(() => {
    if (!beltPlayback) return;
    return beltPlayback.subscribe(applyBeltPlayback);
  }, [beltPlayback, applyBeltPlayback]);

  useEffect(() => {
    applyBeltPlayback();
  }, [beltSim, viewMode, applyBeltPlayback]);

  useEffect(() => {
    stateRef.current.isolateToolheadModal = isToolheadIsolated;
    requestRenderRef.current?.();
  }, [isToolheadIsolated]);

  useEffect(() => {
    stateRef.current.modalAmpScale = modalAmpScale;
    requestRenderRef.current?.();
  }, [modalAmpScale]);

  useEffect(() => {
    stateRef.current.isToolheadPunchIn = toolheadPunchIn;
    stateRef.current.isToolheadExplode = toolheadPunchIn && toolheadExplode;
    requestRenderRef.current?.();
  }, [toolheadPunchIn, toolheadExplode]);

  useEffect(() => {
    stateRef.current.modalPaused = modalPaused;
    requestRenderRef.current?.();
  }, [modalPaused]);

  useEffect(() => {
    stateRef.current.ecoDpr = ecoDpr;
    const renderer = stateRef.current.renderer;
    const el = containerRef.current;
    if (renderer && el) {
      const nextDpr = ecoDpr ? 1 : Math.min(window.devicePixelRatio || 1, 1.5);
      renderer.setPixelRatio(nextDpr);
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        renderer.setSize(el.clientWidth, el.clientHeight);
      }
      requestRenderRef.current?.();
    }
  }, [ecoDpr]);

  const handleCloseInspector = () => {
    if (stateRef.current.pinnedMesh) {
      const prevPinned = stateRef.current.pinnedMesh;
      stateRef.current.pinnedMesh = null;
      stateRef.current.pinnedKey = null;
      applyInspectHighlight(
        prevPinned,
        stateRef.current.hoveredMesh === prevPinned ? "hover" : "none"
      );
      requestRenderRef.current?.();
    } else {
      stateRef.current.pinnedKey = null;
    }
    setPinnedPart(null);
  };

  const showTetPart = Boolean(tetFea) && (activeSolidEngine === "tet10" || !solidFea);
  const showHexPart = !showTetPart && Boolean(solidFea);

  // Initialize Three.js scene once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const scene = new THREE.Scene();
    const viewportBgColor = new THREE.Color("#0d1422");
    scene.background = viewportBgColor;

    const initW = Math.max(el.clientWidth, 1);
    const initH = Math.max(el.clientHeight, 1);
    const savedCameraPose = loadViewportCameraPose();
    const camera = new THREE.PerspectiveCamera(42, initW / initH, 0.05, 200);
    if (savedCameraPose) {
      camera.position.set(
        savedCameraPose.position[0],
        savedCameraPose.position[1],
        savedCameraPose.position[2]
      );
    } else {
      camera.position.set(7.5, 6.2, 8.2);
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: "low-power",
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Could not initialize WebGL context.";
      setWebglError(msg);
      return;
    }
    setWebglError(null);
    renderer.setClearColor(viewportBgColor, 1);
    renderer.localClippingEnabled = true;
    renderer.setPixelRatio(
      stateRef.current.ecoDpr ? 1 : Math.min(window.devicePixelRatio || 1, 1.5)
    );
    renderer.setSize(initW, initH);
    el.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    if (savedCameraPose) {
      controls.target.set(
        savedCameraPose.target[0],
        savedCameraPose.target[1],
        savedCameraPose.target[2]
      );
    } else {
      controls.target.set(0, 2.3, 0);
    }
    controls.update();

    // Studio CAD Lighting (key + hemisphere + warm front-lower fill + cool rim for crisp metallic speculars)
    scene.add(new THREE.AmbientLight(0xffffff, 0.48));
    scene.add(new THREE.HemisphereLight(0xf1f5f9, 0x1e293b, 0.52));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(8, 14, 10);
    scene.add(keyLight);
    const frontFillLight = new THREE.DirectionalLight(0xfff5e8, 0.55);
    frontFillLight.position.set(-5, 2.5, 12);
    scene.add(frontFillLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.5);
    rimLight.position.set(-10, 8, -8);
    scene.add(rimLight);

    // Floor grid
    const grid = new THREE.GridHelper(14, 28, 0x334155, 0x1e293b);
    scene.add(grid);

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);

    const isolatedPartGroup = new THREE.Group();
    isolatedPartGroup.name = "isolated_part_fea";
    isolatedPartGroup.visible = false;
    scene.add(isolatedPartGroup);

    stateRef.current.renderer = renderer;
    stateRef.current.scene = scene;
    stateRef.current.camera = camera;
    stateRef.current.controls = controls;
    stateRef.current.dynamicGroup = dynamicGroup;
    stateRef.current.isolatedPartGroup = isolatedPartGroup;

    let disposed = false;
    let rafId: number | null = null;
    let modalTimerId: number | null = null;
    let userOrbiting = false;
    let needsDamping = false;
    let inInternalControlsUpdate = false;
    let settledFrames = 0;
    let dampFrames = 0;
    let modalPhaseSec = 0;
    let lastModalAdvanceMs: number | null = null;
    let prevCamAnimMs: number | null = null;
    const MODAL_FRAME_INTERVAL_MS = 33; // ~30 FPS modal animation cadence
    const prevCamPos = new THREE.Vector3();
    const prevCtrlTarget = new THREE.Vector3();

    let camPersistTimerId: number | null = null;
    const persistCameraPoseNow = () => {
      if (camPersistTimerId !== null) {
        window.clearTimeout(camPersistTimerId);
        camPersistTimerId = null;
      }
      // Do not overwrite the saved printer camera while viewing an auto-framed solid part
      const framedKey = stateRef.current.lastFramedKey;
      if (framedKey && framedKey !== "printer") return;
      saveViewportCameraPose({
        position: [camera.position.x, camera.position.y, camera.position.z],
        target: [controls.target.x, controls.target.y, controls.target.z],
      });
    };
    const schedulePersistCameraPose = () => {
      if (camPersistTimerId !== null) return;
      camPersistTimerId = window.setTimeout(() => {
        camPersistTimerId = null;
        persistCameraPoseNow();
      }, 180);
    };

    const captureBgColor = new THREE.Color("#0e1522");
    const tmpPosA = new THREE.Vector3();
    const tmpPosB = new THREE.Vector3();
    const tmpNozV1 = new THREE.Vector3();
    const tmpCogV0 = new THREE.Vector3();
    const tmpCogV1 = new THREE.Vector3();
    const tmpStage1Quat = new THREE.Quaternion();
    const tmpIdentQuat = new THREE.Quaternion();
    const tmpRotCogVec = new THREE.Vector3();
    const tmpRelRotVec = new THREE.Vector3();
    const tmpTotalRotVec = new THREE.Vector3();
    const tmpRotAxis = new THREE.Vector3();
    const tmpHotendQuat = new THREE.Quaternion();
    const tmpHotendTopVec = new THREE.Vector3();
    const tmpIsoRelCogV = new THREE.Vector3();
    const tmpIsoRelNozV = new THREE.Vector3();
    const tmpIsoBaseRot = new THREE.Vector3();
    const tmpIsoRelCogRot = new THREE.Vector3();
    const tmpIsoRelNozRot = new THREE.Vector3();
    const tmpIsoLever = new THREE.Vector3();
    const tmpIsoRigidDisp = new THREE.Vector3();
    const tmpCurTh = new THREE.Vector3();
    const tmpBeamRotVec = new THREE.Vector3();
    const tmpRelCogRotVec = new THREE.Vector3();
    const tmpBeamQuat = new THREE.Quaternion();
    const tmpRailBearQuat = new THREE.Quaternion();
    const tmpRailOrigin = new THREE.Vector3();
    const tmpPivotBeam = new THREE.Vector3();
    const tmpPivotRail = new THREE.Vector3();
    const tmpUStage12 = new THREE.Vector3();
    const tmpThetaRail = new THREE.Vector3();
    const tmpThetaBp = new THREE.Vector3();
    const tmpThetaBpCollar = new THREE.Vector3();
    const tmpThetaBody = new THREE.Vector3();
    const tmpRailQuat = new THREE.Quaternion();
    const tmpInvRailQuat = new THREE.Quaternion();
    const tmpBpQuat = new THREE.Quaternion();
    const tmpBpCollarQuat = new THREE.Quaternion();
    const tmpBodyQuat = new THREE.Quaternion();
    const tmpCollarWorldQuat = new THREE.Quaternion();
    const tmpCollarWorldPos = new THREE.Vector3();
    const tmpInvCollarQuat = new THREE.Quaternion();
    const tmpThetaBendLocal = new THREE.Vector3();
    const tmpUFromRot = new THREE.Vector3();
    const tmpUShearTotal = new THREE.Vector3();
    const tmpUShearLocal = new THREE.Vector3();
    const tmpUBpShear = new THREE.Vector3();
    const tmpUBodyShear = new THREE.Vector3();
    const tmpCollarS2 = new THREE.Vector3();
    const tmpNozTipWorld = new THREE.Vector3();
    const tmpRelQuat = new THREE.Quaternion();
    const tmpBedRotVec = new THREE.Vector3();
    const tmpBedFrameRotVec = new THREE.Vector3();
    const tmpMountTopPos = new THREE.Vector3();
    const tmpMountBotPos = new THREE.Vector3();
    const tmpFlexTopPos = new THREE.Vector3();
    const tmpFlexBotPos = new THREE.Vector3();
    const tmpFlexDir = new THREE.Vector3();
    const tmpUpAxis = new THREE.Vector3(0, 1, 0);
    const tmpXAxis = new THREE.Vector3(1, 0, 0);
    const tmpBedUp = new THREE.Vector3();
    const tmpFrameUp = new THREE.Vector3();
    const tmpYawQuat = new THREE.Quaternion();
    const tmpAlignQuat = new THREE.Quaternion();
    const tmpGe5cPos = new THREE.Vector3();
    const tmpAnchorNodePos = new THREE.Vector3();
    const tmpAnchorRotVec = new THREE.Vector3();
    const tmpAnchorQuat = new THREE.Quaternion();
    const tmpCadPort1Pos = new THREE.Vector3();
    const tmpCadDeltaWrapper = new THREE.Vector3();
    const tmpCadDeltaMesh = new THREE.Vector3();
    const tmpCadInvQuat = new THREE.Quaternion();

    const hasActiveModalMeshes = (): boolean =>
      stateRef.current.isModal &&
      (stateRef.current.modalContinuousBeams.length > 0 ||
        stateRef.current.modalCadBeams.length > 0 ||
        stateRef.current.modalMeshes.length > 0 ||
        stateRef.current.modalShellMeshes.length > 0);

    const isModalAnimating = (): boolean =>
      hasActiveModalMeshes() && !stateRef.current.modalPaused && !document.hidden;

    const clearModalTimer = () => {
      if (modalTimerId !== null) {
        window.clearTimeout(modalTimerId);
        modalTimerId = null;
      }
    };

    const clearScheduledRaf = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      stateRef.current.animFrame = undefined;
    };

    const renderFrame = (t: number, stepCamera: boolean) => {
      if (disposed) return;

      if (stepCamera) {
        prevCamPos.copy(camera.position);
        prevCtrlTarget.copy(controls.target);

        if (cameraAnimRef.current.active) {
          const nowMs = performance.now();
          const dt =
            prevCamAnimMs !== null
              ? Math.min(Math.max((nowMs - prevCamAnimMs) / 1000, 0.001), 0.1)
              : 0.016;
          prevCamAnimMs = nowMs;
          const alpha = 1 - Math.exp(-10 * dt);
          camera.position.lerp(cameraAnimRef.current.targetPos, alpha);
          controls.target.lerp(cameraAnimRef.current.targetLook, alpha);
          if (
            camera.position.distanceToSquared(cameraAnimRef.current.targetPos) < 1e-4 &&
            controls.target.distanceToSquared(cameraAnimRef.current.targetLook) < 1e-4
          ) {
            camera.position.copy(cameraAnimRef.current.targetPos);
            controls.target.copy(cameraAnimRef.current.targetLook);
            cameraAnimRef.current.active = false;
            prevCamAnimMs = null;
            persistCameraPoseNow();
          }
        }

        let controlsUpdated = false;
        inInternalControlsUpdate = true;
        try {
          controlsUpdated = controls.update();
        } finally {
          inInternalControlsUpdate = false;
        }

        if (needsDamping) {
          if (userOrbiting) {
            settledFrames = 0;
            dampFrames = 0;
          } else {
            dampFrames += 1;
            const camDeltaSq =
              prevCamPos.distanceToSquared(camera.position) +
              prevCtrlTarget.distanceToSquared(controls.target);
            const stillMoving = controlsUpdated && camDeltaSq >= 1e-8;
            if (stillMoving && dampFrames < 240) {
              settledFrames = 0;
            } else {
              settledFrames += 1;
              if (settledFrames >= 2 || dampFrames >= 240) {
                needsDamping = false;
                settledFrames = 0;
                dampFrames = 0;
                persistCameraPoseNow();
              }
            }
          }
        }
      }

      if (
        stateRef.current.isModal &&
        (stateRef.current.modalContinuousBeams.length > 0 ||
          stateRef.current.modalCadBeams.length > 0 ||
          stateRef.current.modalMeshes.length > 0 ||
          stateRef.current.modalShellMeshes.length > 0)
      ) {
        const {
          basePositions,
          modalVectors,
          modalRotations,
          modalHotendLen,
          modalContinuousBeams,
          modalCadBeams,
          modalShellMeshes,
          modalMeshes,
          modalToolhead,
          modalRailShoe,
          modalToolheadNodeId,
          modalBackplateGroup,
          modalCogMarker,
          modalCogNodeId,
          modalCogParentNodeId,
          modalCogOffset,
          modalNozzleMarker,
          modalNozzleNodeId,
          modalNozzleRefNodeId,
          modalNozzleOffset,
          modalNozzleBaseDir,
          modalNozzleDispLine,
          modalElasticMeshes,
          modalRailFlexFrac,
          modalPlateFlexFrac,
          modalBodyFlexFrac,
          modalCollarBpW,
          modalHotendStyle,
          modalHotendBraced,
          modalBackplatePivotLocal,
          modalRailPivotLocal,
          modalBodyRootLocal,
          modalCollarRelToTh,
          modalBedMesh,
          modalBedNodeId,
          modalBedOffset,
          modalBedSubframe,
          modalBedSubframeBasePos,
          modalBedSubframeOffset,
          modalBedFrameNodeId,
          modalBedMountItems,
          modalGe5cItems,
          modalCadGantryItems,
          isolateToolheadModal: isIsoToolhead,
          modalAmpScale: ampScale,
          modalMotionScale: motionScale,
          isToolheadPunchIn: isPunchIn,
        } = stateRef.current;

        // Auto-calibrated modal stroke: 28 mm full view / 14 mm macro punch-in at 1.0x,
        // weighted by active print-impact severity when Visual = Impact
        const effAmpScale = ampScale * motionScale;
        const baseStroke = (isPunchIn ? 0.14 : 0.28) * effAmpScale;
        const phase = Math.sin(t * 7.5) * baseStroke;
        const maxStageAngle = 0.22 * Math.min(ampScale, 1.5) * motionScale;

        const thId = modalToolheadNodeId || "toolhead";
        const thModalVec = isIsoToolhead ? modalVectors[thId] : undefined;
        const thModalRot = isIsoToolhead ? modalRotations[thId] : undefined;

        // When Toolhead Isolation is enabled, freeze the frame, gantry & MGN rail stationary
        // and subtract carriage translation/rotation so ONLY rail-roll + backplate + body + hotend flex animates.
        let isoGain = 1.0;
        tmpIsoBaseRot.set(0, 0, 0);
        if (isIsoToolhead) {
          if (thModalRot) tmpIsoBaseRot.copy(thModalRot);
          const baseThPosIso = basePositions[thId];
          tmpIsoRelCogV.set(0, 0, 0);
          tmpIsoRelNozV.set(0, 0, 0);
          if (modalCogNodeId && modalVectors[modalCogNodeId]) {
            tmpIsoRelCogV.copy(modalVectors[modalCogNodeId]);
            if (thModalVec) tmpIsoRelCogV.sub(thModalVec);
            if (thModalRot && baseThPosIso && basePositions[modalCogNodeId]) {
              tmpIsoLever.subVectors(basePositions[modalCogNodeId], baseThPosIso);
              tmpIsoRigidDisp.crossVectors(tmpIsoBaseRot, tmpIsoLever).multiplyScalar(0.1);
              tmpIsoRelCogV.sub(tmpIsoRigidDisp);
            }
          }
          if (modalNozzleNodeId && modalVectors[modalNozzleNodeId]) {
            tmpIsoRelNozV.copy(modalVectors[modalNozzleNodeId]);
            if (thModalVec) tmpIsoRelNozV.sub(thModalVec);
            if (thModalRot && baseThPosIso && basePositions[modalNozzleNodeId]) {
              tmpIsoLever.subVectors(basePositions[modalNozzleNodeId], baseThPosIso);
              tmpIsoRigidDisp.crossVectors(tmpIsoBaseRot, tmpIsoLever).multiplyScalar(0.1);
              tmpIsoRelNozV.sub(tmpIsoRigidDisp);
            }
          }
          tmpIsoRelCogRot.set(0, 0, 0);
          if (modalCogNodeId && modalRotations[modalCogNodeId]) {
            tmpIsoRelCogRot.copy(modalRotations[modalCogNodeId]).sub(tmpIsoBaseRot);
          }
          tmpIsoRelNozRot.set(0, 0, 0);
          if (modalNozzleNodeId && modalRotations[modalNozzleNodeId]) {
            tmpIsoRelNozRot.copy(modalRotations[modalNozzleNodeId]).sub(tmpIsoBaseRot);
          }
          const relDispMag = Math.max(tmpIsoRelCogV.length(), tmpIsoRelNozV.length());
          const relRotMag = Math.max(tmpIsoRelCogRot.length(), tmpIsoRelNozRot.length());
          const effectiveRel = Math.max(relDispMag, relRotMag * 0.04);
          // Keep near-zero toolhead flex modes (pure frame sway) visibly rock-solid;
          // gently scale moderate mixed modes to a crisp, restrained local stroke.
          if (effectiveRel > 0.05) {
            isoGain = Math.min(0.55 / Math.max(effectiveRel, 0.25), 1.8);
          }
        }
        const toolPhase = isIsoToolhead ? phase * isoGain : phase;
        const toolPhaseMeters = toolPhase * 0.1;

        const getPosInto = (id: string, out: THREE.Vector3): THREE.Vector3 => {
          const b = basePositions[id];
          const v = modalVectors[id];
          if (!b) return out.set(0, 0, 0);
          out.copy(b);
          if (isIsoToolhead) {
            if (id === modalCogNodeId || id === modalNozzleNodeId) {
              if (v) out.addScaledVector(v, toolPhase);
              if (thModalVec) out.addScaledVector(thModalVec, -toolPhase);
              const baseThPosIso = basePositions[thId];
              if (thModalRot && baseThPosIso) {
                tmpIsoLever.subVectors(b, baseThPosIso);
                tmpIsoRigidDisp.crossVectors(tmpIsoBaseRot, tmpIsoLever).multiplyScalar(0.1);
                out.addScaledVector(tmpIsoRigidDisp, -toolPhase);
              }
            }
            return out;
          }
          if (v) out.addScaledVector(v, phase);
          return out;
        };

        const setQuatFromClampedRotVec = (
          vec: THREE.Vector3,
          maxAngleRad: number,
          outQuat: THREE.Quaternion
        ): void => {
          const mag = vec.length();
          if (mag > maxAngleRad) {
            vec.multiplyScalar(maxAngleRad / mag);
          }
          const clampedMag = Math.min(mag, maxAngleRad);
          if (clampedMag > 1e-5) {
            tmpRotAxis.copy(vec).divideScalar(clampedMag);
            outQuat.setFromAxisAngle(tmpRotAxis, clampedMag);
          } else {
            outQuat.identity();
          }
        };

        for (const beam of modalContinuousBeams) {
          for (let i = 0; i < beam.nodeIds.length; i++) {
            getPosInto(beam.nodeIds[i], beam.controlPts[i]);
          }
          if (beam.endExtension && beam.controlPts.length >= 2) {
            beam.controlPts[0].addScaledVector(beam.undeformedAxis, -beam.endExtension);
            beam.controlPts[beam.controlPts.length - 1].addScaledVector(
              beam.undeformedAxis,
              beam.endExtension
            );
          }
          updateContinuousBeamGeometry(
            beam.geometry,
            beam.controlPts,
            beam.controlValues,
            beam.width,
            beam.height,
            beam.segmentsPerSpan,
            true,
            beam.undeformedAxis,
            beam.fixedStart,
            beam.fixedEnd,
            false
          );
        }

        for (const cadBeam of modalCadBeams) {
          for (let i = 0; i < cadBeam.nodeIds.length; i++) {
            getPosInto(cadBeam.nodeIds[i], cadBeam.controlPts[i]);
          }
          if (cadBeam.endExtension && cadBeam.controlPts.length >= 2) {
            cadBeam.controlPts[0].addScaledVector(cadBeam.undeformedAxis, -cadBeam.endExtension);
            cadBeam.controlPts[cadBeam.controlPts.length - 1].addScaledVector(
              cadBeam.undeformedAxis,
              cadBeam.endExtension
            );
          }
          updateCadBeamDeformation(cadBeam);
        }

        for (const shell of modalShellMeshes) {
          const posAttr = shell.geometry.getAttribute("position") as THREE.BufferAttribute;
          const posArr = posAttr.array as Float32Array;
          const ids = shell.vertNodeIds;
          for (let i = 0; i < ids.length; i++) {
            getPosInto(ids[i], tmpPosA);
            const o = i * 3;
            posArr[o] = tmpPosA.x;
            posArr[o + 1] = tmpPosA.y;
            posArr[o + 2] = tmpPosA.z;
          }
          posAttr.needsUpdate = true;
          shell.geometry.computeVertexNormals();

          const wirePosAttr = shell.wireGeometry.getAttribute("position") as THREE.BufferAttribute;
          (wirePosAttr.array as Float32Array).set(posArr);
          wirePosAttr.needsUpdate = true;
        }

        for (const item of modalMeshes) {
          orientBeamMesh(
            item.mesh,
            getPosInto(item.startId, tmpPosA),
            getPosInto(item.endId, tmpPosB)
          );
        }
        const curTh = getPosInto(thId, tmpCurTh);
        const rawThRot = isIsoToolhead ? undefined : modalRotations[thId];
        tmpBeamRotVec.set(0, 0, 0);
        tmpBeamQuat.identity();
        if (rawThRot && rawThRot.lengthSq() > 1e-8) {
          tmpBeamRotVec.copy(rawThRot).multiplyScalar(toolPhaseMeters);
          setQuatFromClampedRotVec(tmpBeamRotVec, maxStageAngle, tmpBeamQuat);
        }
        if (modalRailShoe) {
          modalRailShoe.position.copy(curTh);
          modalRailShoe.quaternion.copy(tmpBeamQuat);
        }
        if (modalToolhead) {
          modalToolhead.position.copy(curTh);
          modalToolhead.quaternion.copy(tmpBeamQuat);
        }

        // True decoupled 4-stage toolhead deformation:
        //   Stage 0: Rigid X-beam twist (modalRailShoe) + MGN rail-carriage bearing roll around ball-track pivot
        //   Stage 1: X-carriage backplate elastic bending (only plateFrac in rail-local frame)
        //   Stage 2: Toolhead body elastic flexing (bodyFrac in front of backplate)
        //   Stage 3: Hotend Euler-Bernoulli cantilever bending
        tmpStage1Quat.identity();
        tmpRotCogVec.set(0, 0, 0);
        tmpRelCogRotVec.set(0, 0, 0);
        tmpUStage12.set(0, 0, 0);
        tmpRailQuat.copy(tmpBeamQuat);
        tmpRailBearQuat.identity();
        tmpRailOrigin.copy(curTh);
        tmpInvRailQuat.copy(tmpBeamQuat).invert();
        tmpBpQuat.identity();
        tmpBpCollarQuat.identity();
        tmpBodyQuat.identity();
        tmpCollarWorldQuat.copy(tmpBeamQuat);
        tmpCollarWorldPos.copy(curTh).add(modalCollarRelToTh);
        tmpUBpShear.set(0, 0, 0);
        tmpUBodyShear.set(0, 0, 0);

        const rawCogRot = modalCogNodeId ? modalRotations[modalCogNodeId] : undefined;
        const effCogRot = isIsoToolhead
          ? rawCogRot
            ? tmpIsoRelCogRot
            : undefined
          : rawCogRot;

        if (modalCogNodeId) {
          const curCog = getPosInto(modalCogNodeId, tmpPosA);
          const baseThPos = basePositions[thId];
          const baseCogPos = basePositions[modalCogNodeId];
          if (baseThPos && baseCogPos) {
            tmpUStage12
              .copy(curCog)
              .sub(baseCogPos)
              .sub(curTh)
              .add(baseThPos);
          }

          if (effCogRot && effCogRot.lengthSq() > 1e-8) {
            tmpRotCogVec.copy(effCogRot).multiplyScalar(toolPhaseMeters);
            setQuatFromClampedRotVec(tmpRotCogVec, maxStageAngle, tmpStage1Quat);
          } else if (
            modalCogParentNodeId &&
            basePositions[modalCogParentNodeId] &&
            basePositions[modalCogNodeId]
          ) {
            tmpCogV0.subVectors(basePositions[modalCogNodeId], basePositions[modalCogParentNodeId]);
            const curParent = getPosInto(modalCogParentNodeId, tmpPosB);
            tmpCogV1.subVectors(curCog, curParent);
            if (tmpCogV0.lengthSq() > 1e-6 && tmpCogV1.lengthSq() > 1e-6) {
              tmpStage1Quat.setFromUnitVectors(tmpCogV0.normalize(), tmpCogV1.normalize());
              const qAngle = 2 * Math.acos(Math.min(1, Math.abs(tmpStage1Quat.w)));
              if (qAngle > maxStageAngle) {
                tmpStage1Quat.slerp(tmpIdentQuat, 1 - maxStageAngle / qAngle);
              }
              extractRotVecFromQuat(tmpStage1Quat, maxStageAngle, tmpRotCogVec);
            }
          }

          // Relative rotation across the MGN carriage + toolhead body (excluding X-beam's own twist)
          tmpRelCogRotVec.copy(tmpRotCogVec).sub(tmpBeamRotVec);

          if (modalElasticMeshes.length > 0) {
            // Split relative carriage-to-body compliance into:
            //   1) Rail bearing roll around the actual MGN ball-raceway contact line (zero rail detachment!)
            //   2) Backplate elastic bending (plateFrac; 0% on self-contained CAD toolheads)
            //   3) Toolhead body elastic flexing (bodyFrac)
            const railFrac = modalRailFlexFrac;
            const plateFrac = modalPlateFlexFrac;
            const bodyFrac = modalBodyFlexFrac;
            const maxRailBearAngle = Math.min(maxStageAngle, 0.08 * Math.min(ampScale, 1.5) * motionScale);

            tmpThetaRail.copy(tmpRelCogRotVec).multiplyScalar(railFrac);
            setQuatFromClampedRotVec(tmpThetaRail, maxRailBearAngle, tmpRailBearQuat);
            tmpRailQuat.copy(tmpBeamQuat).multiply(tmpRailBearQuat);
            tmpInvRailQuat.copy(tmpRailQuat).invert();

            // Pivot carriage block strictly around MGN ball-raceway center so rail & block never separate
            tmpPivotBeam.copy(modalRailPivotLocal).applyQuaternion(tmpBeamQuat);
            tmpPivotRail.copy(modalRailPivotLocal).applyQuaternion(tmpRailQuat);
            tmpRailOrigin.copy(curTh).add(tmpPivotBeam).sub(tmpPivotRail);

            // Express backplate & body bending vectors in rail-rotated local frame
            tmpThetaBp.copy(tmpRelCogRotVec).multiplyScalar(plateFrac).applyQuaternion(tmpInvRailQuat);
            tmpThetaBody.copy(tmpRelCogRotVec).multiplyScalar(bodyFrac).applyQuaternion(tmpInvRailQuat);
            setQuatFromClampedRotVec(tmpThetaBp, maxStageAngle, tmpBpQuat);
            setQuatFromClampedRotVec(tmpThetaBody, maxStageAngle, tmpBodyQuat);

            // Exact backplate bending evaluated at collar mount point (bit-for-bit seam lock!)
            tmpThetaBpCollar.copy(tmpThetaBp).multiplyScalar(modalCollarBpW);
            setQuatFromClampedRotVec(tmpThetaBpCollar, maxStageAngle, tmpBpCollarQuat);

            tmpCollarWorldQuat.copy(tmpRailQuat).multiply(tmpBpCollarQuat).multiply(tmpBodyQuat);

            // Compute collar displacement already produced by pure rotations (beam + rail + backplate + body)
            tmpCollarS2
              .copy(modalBodyRootLocal)
              .negate()
              .applyQuaternion(tmpBodyQuat)
              .add(modalBodyRootLocal);
            tmpUFromRot
              .copy(tmpCollarS2)
              .add(modalCollarRelToTh)
              .sub(modalBackplatePivotLocal)
              .applyQuaternion(tmpBpCollarQuat)
              .add(modalBackplatePivotLocal)
              .applyQuaternion(tmpRailQuat)
              .add(tmpRailOrigin)
              .sub(curTh)
              .sub(modalCollarRelToTh);

            // Residual translational shear (clamped so it never opposes bending or bulges backwards)
            tmpUShearTotal.copy(tmpUStage12).sub(tmpUFromRot);
            const rotLenSq = tmpUFromRot.lengthSq();
            if (rotLenSq > 1e-8) {
              const dot = tmpUShearTotal.dot(tmpUFromRot);
              if (dot < 0) {
                tmpUShearTotal.addScaledVector(tmpUFromRot, -dot / rotLenSq);
              }
            }
            const maxShear = Math.max(0.03 * motionScale, baseStroke * 0.42);
            const shearMag = tmpUShearTotal.length();
            if (shearMag > maxShear) {
              tmpUShearTotal.multiplyScalar(maxShear / shearMag);
            }
            tmpUShearLocal.copy(tmpUShearTotal).applyQuaternion(tmpInvRailQuat);
            tmpUBpShear.copy(tmpUShearLocal).multiplyScalar(plateFrac);
            // Self-contained CAD toolheads (plateFrac === 0) are bolted directly to the MGN carriage
            // with 4x M3 screws: disallow unphysical translational sliding across the bolted face;
            // show pure clamped elastic flexure (tmpThetaBody) emerging smoothly beyond the 4-bolt pad!
            if (plateFrac <= 1e-6) {
              tmpUBodyShear.set(0, 0, 0);
            } else {
              tmpUBodyShear.copy(tmpUShearLocal).multiplyScalar(bodyFrac);
            }

            // Exact deformed world collar center (bit-for-bit identical to deformBodyMesh at local (0,0,0))
            tmpCollarS2.add(tmpUBodyShear);
            tmpCollarWorldPos
              .copy(tmpCollarS2)
              .add(modalCollarRelToTh)
              .sub(modalBackplatePivotLocal)
              .applyQuaternion(tmpBpCollarQuat)
              .add(modalBackplatePivotLocal)
              .addScaledVector(tmpUBpShear, modalCollarBpW)
              .applyQuaternion(tmpRailQuat)
              .add(tmpRailOrigin);

            // Rigid rail-carriage bearing roll applied identically to MGN block, backplate base, and body base
            if (modalToolhead) {
              modalToolhead.position.copy(tmpRailOrigin);
              modalToolhead.quaternion.copy(tmpRailQuat);
            }
            if (modalBackplateGroup) {
              modalBackplateGroup.position.copy(tmpRailOrigin);
              modalBackplateGroup.quaternion.copy(tmpRailQuat);
            }
            if (modalCogMarker) {
              modalCogMarker.position
                .copy(modalCollarRelToTh)
                .applyQuaternion(tmpRailQuat)
                .add(tmpRailOrigin);
              if (stateRef.current.isToolheadExplode) {
                modalCogMarker.position.z += 0.34;
              }
              modalCogMarker.quaternion.copy(tmpRailQuat);
            }

            const pvx = modalBackplatePivotLocal.x;
            const pvy = modalBackplatePivotLocal.y;
            const pvz = modalBackplatePivotLocal.z;
            const brx = modalBodyRootLocal.x;
            const bry = modalBodyRootLocal.y;
            const brz = modalBodyRootLocal.z;
            const crx = modalCollarRelToTh.x;
            const cry = modalCollarRelToTh.y;
            const crz = modalCollarRelToTh.z;

            for (let mi = 0; mi < modalElasticMeshes.length; mi++) {
              const em = modalElasticMeshes[mi];
              if (em.stage === "backplate") {
                deformBackplateMesh(
                  em,
                  pvx,
                  pvy,
                  pvz,
                  tmpThetaBp.x,
                  tmpThetaBp.y,
                  tmpThetaBp.z,
                  tmpUBpShear.x,
                  tmpUBpShear.y,
                  tmpUBpShear.z
                );
              } else if (em.stage === "body") {
                deformBodyMesh(
                  em,
                  pvx,
                  pvy,
                  pvz,
                  brx,
                  bry,
                  brz,
                  crx,
                  cry,
                  crz,
                  tmpThetaBp.x,
                  tmpThetaBp.y,
                  tmpThetaBp.z,
                  tmpUBpShear.x,
                  tmpUBpShear.y,
                  tmpUBpShear.z,
                  tmpThetaBody.x,
                  tmpThetaBody.y,
                  tmpThetaBody.z,
                  tmpUBodyShear.x,
                  tmpUBodyShear.y,
                  tmpUBodyShear.z
                );
              }
            }
          } else {
            const maxRailBearAngle = Math.min(
              maxStageAngle,
              0.08 * Math.min(ampScale, 1.5) * motionScale
            );
            tmpThetaRail.copy(tmpRelCogRotVec).multiplyScalar(modalRailFlexFrac);
            setQuatFromClampedRotVec(tmpThetaRail, maxRailBearAngle, tmpRailBearQuat);
            tmpRailQuat.copy(tmpBeamQuat).multiply(tmpRailBearQuat);
            tmpPivotBeam.copy(modalRailPivotLocal).applyQuaternion(tmpBeamQuat);
            tmpPivotRail.copy(modalRailPivotLocal).applyQuaternion(tmpRailQuat);
            tmpRailOrigin.copy(curTh).add(tmpPivotBeam).sub(tmpPivotRail);
            if (modalToolhead) {
              modalToolhead.position.copy(tmpRailOrigin);
              modalToolhead.quaternion.copy(tmpRailQuat);
            }
            if (modalBackplateGroup) {
              modalBackplateGroup.position.copy(tmpRailOrigin);
              tmpThetaBp.copy(tmpRelCogRotVec).multiplyScalar(modalPlateFlexFrac);
              setQuatFromClampedRotVec(tmpThetaBp, maxStageAngle, tmpBpQuat);
              modalBackplateGroup.quaternion.copy(tmpRailQuat).multiply(tmpBpQuat);
            }
            if (modalCogMarker) {
              modalCogMarker.position.copy(curCog).add(modalCogOffset);
              if (stateRef.current.isToolheadExplode) {
                modalCogMarker.position.z += 0.34;
              }
              modalCogMarker.quaternion.copy(tmpStage1Quat);
            }
          }
        }

        // Stage 3: True Euler-Bernoulli Elastic Hotend Cantilever — clamped 100% square inside collar!
        if (modalNozzleMarker && modalNozzleNodeId) {
          const rawNozRot = modalRotations[modalNozzleNodeId];
          const effNozRot = isIsoToolhead
            ? rawNozRot
              ? tmpIsoRelNozRot
              : undefined
            : rawNozRot;

          if (modalElasticMeshes.length > 0 && modalCogMarker) {
            // Pin hotend top flange (local 0, modalHotendLen, 0) flush & square inside deformed collar
            modalNozzleMarker.quaternion.copy(tmpCollarWorldQuat);
            tmpHotendTopVec.set(0, modalHotendLen, 0).applyQuaternion(tmpCollarWorldQuat);
            modalNozzleMarker.position.copy(tmpCollarWorldPos).sub(tmpHotendTopVec);
            if (stateRef.current.isToolheadExplode) {
              modalNozzleMarker.position.z += 0.34;
              modalNozzleMarker.position.y -= 0.38;
            }

            // Compute relative hotend bend in collar-local frame (scaled proportionally to maxStageAngle)
            tmpThetaBendLocal.set(0, 0, 0);
            tmpInvCollarQuat.copy(tmpCollarWorldQuat).invert();
            if (effNozRot && effCogRot) {
              tmpRelRotVec.copy(effNozRot).sub(effCogRot).multiplyScalar(toolPhaseMeters);
              const relMag = tmpRelRotVec.length();
              if (relMag > maxStageAngle) tmpRelRotVec.multiplyScalar(maxStageAngle / relMag);
              tmpThetaBendLocal.copy(tmpRelRotVec).applyQuaternion(tmpInvCollarQuat);
            } else if (
              modalNozzleRefNodeId &&
              basePositions[modalNozzleRefNodeId] &&
              basePositions[modalNozzleNodeId]
            ) {
              const curNoz = getPosInto(modalNozzleNodeId, tmpPosA);
              const curRef = getPosInto(modalNozzleRefNodeId, tmpPosB);
              tmpNozV1.subVectors(curRef, curNoz);
              if (tmpNozV1.lengthSq() > 1e-6 && modalNozzleBaseDir.lengthSq() > 1e-6) {
                tmpHotendQuat.setFromUnitVectors(modalNozzleBaseDir, tmpNozV1.normalize());
                tmpRelQuat.copy(tmpInvCollarQuat).multiply(tmpHotendQuat);
                extractRotVecFromQuat(tmpRelQuat, maxStageAngle, tmpThetaBendLocal);
              }
            }
            if (modalHotendBraced) {
              // Lower Ti Hotend_Brace locks Tricorn heatsink coherently to the toolhead body
              tmpThetaBendLocal.multiplyScalar(0.22);
            }

            for (let mi = 0; mi < modalElasticMeshes.length; mi++) {
              const em = modalElasticMeshes[mi];
              if (em.stage === "hotend") {
                deformHotendMesh(
                  em,
                  modalHotendLen,
                  tmpThetaBendLocal.x,
                  tmpThetaBendLocal.y,
                  tmpThetaBendLocal.z
                );
              }
            }

            if (modalNozzleDispLine) {
              const dispAttr = modalNozzleDispLine.geometry.getAttribute(
                "position"
              ) as THREE.BufferAttribute;
              if (dispAttr && dispAttr.count >= 2) {
                const hotendLut = getHotendProfileLUT(modalHotendStyle);
                const tipDispFrac = hotendLut.disp[HOTEND_LUT_N];
                const tipDx = tmpThetaBendLocal.z * modalHotendLen * tipDispFrac;
                const tipDz = -tmpThetaBendLocal.x * modalHotendLen * tipDispFrac;
                const tipDy =
                  (0.5 * (tipDx * tipDx + tipDz * tipDz)) / Math.max(modalHotendLen, 0.1);
                tmpNozTipWorld
                  .set(tipDx, tipDy, tipDz)
                  .applyQuaternion(tmpCollarWorldQuat)
                  .add(modalNozzleMarker.position);
                dispAttr.setXYZ(1, tmpNozTipWorld.x, tmpNozTipWorld.y, tmpNozTipWorld.z);
                dispAttr.needsUpdate = true;
              }
            }
          } else {
            tmpHotendQuat.identity();
            if (effNozRot && effCogRot) {
              tmpRotCogVec.copy(effCogRot).multiplyScalar(toolPhaseMeters);
              const cogMag = tmpRotCogVec.length();
              if (cogMag > maxStageAngle) tmpRotCogVec.multiplyScalar(maxStageAngle / cogMag);

              tmpRelRotVec.copy(effNozRot).sub(effCogRot).multiplyScalar(toolPhaseMeters);
              const relMag = tmpRelRotVec.length();
              if (relMag > maxStageAngle) tmpRelRotVec.multiplyScalar(maxStageAngle / relMag);
              if (modalHotendBraced) {
                tmpRelRotVec.multiplyScalar(0.15);
              }

              tmpTotalRotVec.copy(tmpRotCogVec).add(tmpRelRotVec);
              setQuatFromClampedRotVec(tmpTotalRotVec, maxStageAngle * 1.25, tmpHotendQuat);
            } else if (
              modalNozzleRefNodeId &&
              basePositions[modalNozzleRefNodeId] &&
              basePositions[modalNozzleNodeId]
            ) {
              const curNoz = getPosInto(modalNozzleNodeId, tmpPosA);
              const curRef = getPosInto(modalNozzleRefNodeId, tmpPosB);
              tmpNozV1.subVectors(curRef, curNoz);
              if (tmpNozV1.lengthSq() > 1e-6 && modalNozzleBaseDir.lengthSq() > 1e-6) {
                tmpHotendQuat.setFromUnitVectors(modalNozzleBaseDir, tmpNozV1.normalize());
                const qAngle = 2 * Math.acos(Math.min(1, Math.abs(tmpHotendQuat.w)));
                const maxFallbackAngle = maxStageAngle * 1.15;
                if (qAngle > maxFallbackAngle) {
                  tmpHotendQuat.slerp(tmpIdentQuat, 1 - maxFallbackAngle / qAngle);
                }
              }
            }

            modalNozzleMarker.quaternion.copy(tmpHotendQuat);
            if (modalCogMarker) {
              tmpHotendTopVec.set(0, modalHotendLen, 0).applyQuaternion(tmpHotendQuat);
              modalNozzleMarker.position.copy(modalCogMarker.position).sub(tmpHotendTopVec);
            } else {
              const curNoz = getPosInto(modalNozzleNodeId, tmpPosA);
              modalNozzleMarker.position.copy(curNoz).add(modalNozzleOffset);
            }

            if (modalNozzleDispLine) {
              const dispAttr = modalNozzleDispLine.geometry.getAttribute(
                "position"
              ) as THREE.BufferAttribute;
              if (dispAttr && dispAttr.count >= 2) {
                dispAttr.setXYZ(
                  1,
                  modalNozzleMarker.position.x,
                  modalNozzleMarker.position.y,
                  modalNozzleMarker.position.z
                );
                dispAttr.needsUpdate = true;
              }
            }
          }
        }
        if (modalBedMesh && modalBedNodeId) {
          getPosInto(modalBedNodeId, modalBedMesh.position).add(modalBedOffset);
          const bedRot = !isIsoToolhead ? modalRotations[modalBedNodeId] : undefined;
          if (bedRot && bedRot.lengthSq() > 1e-8) {
            tmpBedRotVec.copy(bedRot).multiplyScalar(phase * 0.1);
            setQuatFromClampedRotVec(tmpBedRotVec, maxStageAngle, modalBedMesh.quaternion);
          } else {
            modalBedMesh.quaternion.identity();
          }
        }

        const effBedFrameNodeId =
          modalBedFrameNodeId && basePositions[modalBedFrameNodeId]
            ? modalBedFrameNodeId
            : modalBedNodeId;
        if (modalBedSubframe && effBedFrameNodeId) {
          getPosInto(effBedFrameNodeId, modalBedSubframe.position).add(modalBedSubframeOffset);
          const frameRot = !isIsoToolhead ? modalRotations[effBedFrameNodeId] : undefined;
          if (frameRot && frameRot.lengthSq() > 1e-8) {
            tmpBedFrameRotVec.copy(frameRot).multiplyScalar(phase * 0.1);
            setQuatFromClampedRotVec(tmpBedFrameRotVec, maxStageAngle, modalBedSubframe.quaternion);
          } else {
            modalBedSubframe.quaternion.identity();
          }
        }

        if (modalBedMesh && modalBedMountItems.length > 0) {
          const bedPos = modalBedMesh.position;
          const bedQuat = modalBedMesh.quaternion;
          const fallbackFramePos = modalBedSubframe
            ? modalBedSubframe.position
            : modalBedSubframeBasePos;
          const fallbackFrameQuat = modalBedSubframe ? modalBedSubframe.quaternion : tmpIdentQuat;
          const hasDecorativeSubframe = Boolean(
            modalBedSubframe && modalBedSubframe.children.length > 0
          );

          tmpBedUp.set(0, 1, 0).applyQuaternion(bedQuat);

          for (let mi = 0; mi < modalBedMountItems.length; mi++) {
            const item = modalBedMountItems[mi];
            tmpYawQuat.setFromAxisAngle(tmpUpAxis, item.radialYaw);

            // Top bed-side hardware locked flush to heated bed plate underside
            tmpMountTopPos.copy(item.mountOffsetFromBed).applyQuaternion(bedQuat).add(bedPos);
            item.topGroup.position.copy(tmpMountTopPos);
            item.topGroup.quaternion.copy(bedQuat).multiply(tmpYawQuat);

            // Bottom subframe-side hardware locked directly to its real FEA anchor node
            // (or decorative subframe top face when no FEA subframe node exists)
            let botQuat = fallbackFrameQuat;
            const useRealFeaAnchor =
              Boolean(item.bottomNodeId && basePositions[item.bottomNodeId]) &&
              (!hasDecorativeSubframe || item.bottomNodeId !== effBedFrameNodeId);

            if (useRealFeaAnchor) {
              getPosInto(item.bottomNodeId, tmpAnchorNodePos);
              const anchorRot = !isIsoToolhead
                ? (modalRotations[item.bottomNodeId] ??
                  modalRotations["bed_frame"] ??
                  (effBedFrameNodeId ? modalRotations[effBedFrameNodeId] : undefined))
                : undefined;
              if (anchorRot && anchorRot.lengthSq() > 1e-8) {
                tmpAnchorRotVec.copy(anchorRot).multiplyScalar(phase * 0.1);
                setQuatFromClampedRotVec(tmpAnchorRotVec, maxStageAngle, tmpAnchorQuat);
                botQuat = tmpAnchorQuat;
              } else {
                tmpAnchorQuat.identity();
                botQuat = tmpAnchorQuat;
              }
              tmpMountBotPos
                .copy(item.bottomOffsetFromNode)
                .applyQuaternion(botQuat)
                .add(tmpAnchorNodePos);
            } else {
              tmpMountBotPos
                .copy(item.mountOffsetFromFrame)
                .applyQuaternion(fallbackFrameQuat)
                .add(fallbackFramePos);
            }

            item.bottomGroup.position.copy(tmpMountBotPos);
            item.bottomGroup.quaternion.copy(botQuat).multiply(tmpYawQuat);

            tmpFrameUp.set(0, 1, 0).applyQuaternion(botQuat);

            // Compliant middle body stretched/compressed/sheared cleanly between bottom & top anchors
            tmpFlexBotPos.copy(tmpMountBotPos).addScaledVector(tmpFrameUp, item.flexBotInsetY);
            tmpFlexTopPos.copy(tmpMountTopPos).addScaledVector(tmpBedUp, -item.flexTopInsetY);
            tmpFlexDir.subVectors(tmpFlexTopPos, tmpFlexBotPos);
            const dist = tmpFlexDir.length();

            item.flexGroup.position.copy(tmpFlexBotPos);
            if (dist > 1e-5) {
              tmpFlexDir.divideScalar(dist);
              if (tmpFlexDir.y < -0.9999) {
                tmpAlignQuat.setFromAxisAngle(tmpXAxis, Math.PI);
              } else {
                tmpAlignQuat.setFromUnitVectors(tmpUpAxis, tmpFlexDir);
              }
              item.flexGroup.quaternion.copy(tmpAlignQuat).multiply(tmpYawQuat);
              const yScale = Math.min(2.2, Math.max(0.35, dist / Math.max(item.restFlexLen, 1e-5)));
              item.flexGroup.scale.set(1, yScale, 1);
            } else {
              item.flexGroup.quaternion.copy(botQuat).multiply(tmpYawQuat);
              item.flexGroup.scale.set(1, 0.35, 1);
            }
          }
        }

        if (modalGe5cItems.length > 0) {
          for (let gi = 0; gi < modalGe5cItems.length; gi++) {
            const item = modalGe5cItems[gi];
            if (basePositions[item.nodeId]) {
              getPosInto(item.nodeId, tmpGe5cPos);
              item.group.position.copy(tmpGe5cPos);
              if (item.offset.lengthSq() > 1e-10) {
                item.group.position.add(item.offset);
              }
            }
          }
        }

        if (modalCadGantryItems.length > 0) {
          for (let ci = 0; ci < modalCadGantryItems.length; ci++) {
            const item = modalCadGantryItems[ci];
            if (!basePositions[item.anchorNodeId]) continue;
            getPosInto(item.anchorNodeId, item.wrapper.position);
            const anchorRot = !isIsoToolhead ? modalRotations[item.anchorNodeId] : undefined;
            if (anchorRot && anchorRot.lengthSq() > 1e-8) {
              tmpAnchorRotVec.copy(anchorRot).multiplyScalar(phase * 0.1);
              setQuatFromClampedRotVec(tmpAnchorRotVec, maxStageAngle, tmpAnchorQuat);
            } else {
              tmpAnchorQuat.identity();
            }
            if (item.baseRotY !== 0) {
              tmpYawQuat.setFromAxisAngle(tmpUpAxis, item.baseRotY);
              item.wrapper.quaternion.copy(tmpAnchorQuat).multiply(tmpYawQuat);
            } else {
              item.wrapper.quaternion.copy(tmpAnchorQuat);
            }

            if (
              item.port1NodeId &&
              item.elasticMeshes &&
              item.elasticMeshes.length > 0 &&
              item.baseSpanWrapper &&
              basePositions[item.port1NodeId]
            ) {
              getPosInto(item.port1NodeId, tmpCadPort1Pos);
              tmpCadDeltaWrapper.subVectors(tmpCadPort1Pos, item.wrapper.position);
              tmpCadInvQuat.copy(item.wrapper.quaternion).invert();
              tmpCadDeltaWrapper.applyQuaternion(tmpCadInvQuat);
              tmpCadDeltaWrapper.sub(item.baseSpanWrapper);

              for (let ei = 0; ei < item.elasticMeshes.length; ei++) {
                const em = item.elasticMeshes[ei];
                tmpCadDeltaMesh.copy(tmpCadDeltaWrapper).applyMatrix3(em.wrapperToMesh3);
                const dx = tmpCadDeltaMesh.x;
                const dy = tmpCadDeltaMesh.y;
                const dz = tmpCadDeltaMesh.z;
                const posAttr = em.geometry.getAttribute("position") as THREE.BufferAttribute;
                const arr = posAttr.array as Float32Array;
                const rest = em.restPos;
                const blend = em.blendS;
                const count = blend.length;
                for (let vi = 0; vi < count; vi++) {
                  const s = blend[vi];
                  if (s === 0) continue;
                  const o = vi * 3;
                  arr[o] = rest[o] + s * dx;
                  arr[o + 1] = rest[o + 1] + s * dy;
                  arr[o + 2] = rest[o + 2] + s * dz;
                }
                posAttr.needsUpdate = true;
              }
            }
          }
        }
      }

      renderer.render(scene, camera);
    };

    function scheduleModalTick(): void {
      if (disposed || modalTimerId !== null || rafId !== null) return;
      if (!isModalAnimating()) return;
      modalTimerId = window.setTimeout(() => {
        modalTimerId = null;
        if (disposed || !isModalAnimating()) return;
        scheduleRaf();
      }, MODAL_FRAME_INTERVAL_MS);
    }

    function scheduleRaf(): void {
      if (disposed || document.hidden) return;
      clearModalTimer();
      if (rafId !== null) return;
      rafId = requestAnimationFrame(runRafTick);
      stateRef.current.animFrame = rafId;
    }

    function runRafTick(): void {
      rafId = null;
      stateRef.current.animFrame = undefined;
      if (disposed || document.hidden) {
        lastModalAdvanceMs = null;
        prevCamAnimMs = null;
        return;
      }

      if (isModalAnimating()) {
        const nowMs = performance.now();
        const dtModal =
          lastModalAdvanceMs !== null
            ? Math.min(Math.max((nowMs - lastModalAdvanceMs) / 1000, 0), 0.1)
            : 0;
        lastModalAdvanceMs = nowMs;
        modalPhaseSec += dtModal;
      } else {
        lastModalAdvanceMs = null;
      }

      renderFrame(modalPhaseSec, true);

      const needsInteractiveRaf =
        userOrbiting || needsDamping || cameraAnimRef.current.active;
      if (needsInteractiveRaf) {
        scheduleRaf();
      } else if (isModalAnimating()) {
        scheduleModalTick();
      }
    }

    const requestRender = () => {
      if (disposed) return;
      if (document.hidden) {
        clearModalTimer();
        clearScheduledRaf();
        lastModalAdvanceMs = null;
        prevCamAnimMs = null;
        return;
      }
      if (!isModalAnimating()) {
        clearModalTimer();
        lastModalAdvanceMs = null;
      }
      if (cameraAnimRef.current.active) {
        needsDamping = false;
        prevCamAnimMs = null;
      }
      scheduleRaf();
    };

    requestRenderRef.current = requestRender;

    const onControlsStart = () => {
      cameraAnimRef.current.active = false;
      prevCamAnimMs = null;
      userOrbiting = true;
      needsDamping = true;
      settledFrames = 0;
      dampFrames = 0;
      scheduleRaf();
    };

    const onControlsChange = () => {
      if (inInternalControlsUpdate) return;
      needsDamping = true;
      settledFrames = 0;
      dampFrames = 0;
      schedulePersistCameraPose();
      scheduleRaf();
    };

    const onControlsEnd = () => {
      userOrbiting = false;
      needsDamping = true;
      settledFrames = 0;
      dampFrames = 0;
      persistCameraPoseNow();
      scheduleRaf();
    };

    controls.addEventListener("start", onControlsStart);
    controls.addEventListener("change", onControlsChange);
    controls.addEventListener("end", onControlsEnd);

    // Interactive 3D raycasting for Part Inspector (click vs orbit-drag safe)
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    let pointerDownPos: { x: number; y: number; button: number } | null = null;
    let lastMoveTs = 0;

    const pickInspectableMesh = (clientX: number, clientY: number): THREE.Mesh | null => {
      const targets = stateRef.current.inspectableMeshes.filter(
        (m) => isObjectEffectivelyVisible(m) && !m.userData?.isFlexGhosted
      );
      if (!targets.length) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(targets, false);
      for (const hit of hits) {
        const obj = hit.object as THREE.Mesh;
        if (
          obj.userData?.inspectInfo &&
          isObjectEffectivelyVisible(obj) &&
          !obj.userData?.isFlexGhosted
        ) {
          return obj;
        }
      }
      return null;
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.button === 0) {
        pointerDownPos = { x: e.clientX, y: e.clientY, button: e.button };
      } else {
        pointerDownPos = null;
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastMoveTs < 30) return;
      lastMoveTs = now;
      if (e.buttons !== 0) {
        // User is actively orbiting/panning — clear hover indicator cleanly
        if (stateRef.current.hoveredMesh) {
          const oldHover = stateRef.current.hoveredMesh;
          stateRef.current.hoveredMesh = null;
          if (oldHover !== stateRef.current.pinnedMesh) {
            applyInspectHighlight(oldHover, "none");
            requestRender();
          }
        }
        if (stateRef.current.hoveredKey !== null) {
          stateRef.current.hoveredKey = null;
          setHoveredPart(null);
        }
        renderer.domElement.style.cursor = "";
        return;
      }

      const hitMesh = pickInspectableMesh(e.clientX, e.clientY);
      const info = (hitMesh?.userData?.inspectInfo as InspectedPartInfo | undefined) ?? null;
      renderer.domElement.style.cursor = info ? "pointer" : "";

      if (hitMesh !== stateRef.current.hoveredMesh) {
        const prevHover = stateRef.current.hoveredMesh;
        stateRef.current.hoveredMesh = hitMesh;
        if (prevHover && prevHover !== stateRef.current.pinnedMesh) {
          applyInspectHighlight(prevHover, "none");
        }
        if (hitMesh && hitMesh !== stateRef.current.pinnedMesh) {
          applyInspectHighlight(hitMesh, "hover");
        }
        requestRender();
      }

      const nextKey = info?.key ?? null;
      if (nextKey !== stateRef.current.hoveredKey) {
        stateRef.current.hoveredKey = nextKey;
        setHoveredPart(info);
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!pointerDownPos || e.button !== 0) return;
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      pointerDownPos = null;
      if (dist >= 5) return; // orbit drag, not a part click

      const hitMesh = pickInspectableMesh(e.clientX, e.clientY);
      const info = (hitMesh?.userData?.inspectInfo as InspectedPartInfo | undefined) ?? null;
      const prevPinned = stateRef.current.pinnedMesh;

      if (prevPinned && prevPinned !== hitMesh) {
        applyInspectHighlight(
          prevPinned,
          stateRef.current.hoveredMesh === prevPinned ? "hover" : "none"
        );
      }

      if (hitMesh && info) {
        stateRef.current.pinnedMesh = hitMesh;
        stateRef.current.pinnedKey = info.key;
        applyInspectHighlight(hitMesh, "pin", 0.65);
        setPinnedPart(info);
        if (prevPinned !== hitMesh) {
          requestRender();
        }
      } else {
        stateRef.current.pinnedMesh = null;
        stateRef.current.pinnedKey = null;
        setPinnedPart(null);
        if (prevPinned) {
          requestRender();
        }
      }
    };

    const onPointerLeave = () => {
      pointerDownPos = null;
      renderer.domElement.style.cursor = "";
      const prevHover = stateRef.current.hoveredMesh;
      stateRef.current.hoveredMesh = null;
      if (prevHover && prevHover !== stateRef.current.pinnedMesh) {
        applyInspectHighlight(prevHover, "none");
        requestRender();
      }
      if (stateRef.current.hoveredKey !== null) {
        stateRef.current.hoveredKey = null;
        setHoveredPart(null);
      }
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("pointerup", onPointerUp);
    renderer.domElement.addEventListener("pointerleave", onPointerLeave);

    const onResize = () => {
      if (disposed || !el) return;
      const w = el.clientWidth;
      const h = el.clientHeight;
      if (w <= 0 || h <= 0) return;
      renderer.setPixelRatio(
        stateRef.current.ecoDpr ? 1 : Math.min(window.devicePixelRatio || 1, 1.5)
      );
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      requestRender();
    };
    window.addEventListener("resize", onResize);

    let resizeObserver: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver(() => {
        onResize();
      });
      resizeObserver.observe(el);
    }

    const onVisibilityChange = () => {
      if (disposed) return;
      if (document.hidden) {
        clearModalTimer();
        clearScheduledRaf();
        lastModalAdvanceMs = null;
        prevCamAnimMs = null;
      } else {
        lastModalAdvanceMs = null;
        prevCamAnimMs = null;
        requestRender();
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("pagehide", persistCameraPoseNow);
    window.addEventListener("beforeunload", persistCameraPoseNow);

    // Render initial frame on demand
    requestRender();

    const captureViewport = async (frames = 2, delayMs = 420): Promise<string[]> => {
      if (disposed) return [];
      const count = Math.max(1, Math.min(4, Math.round(Number.isFinite(frames) ? frames : 2)));
      const waitMs = Math.max(0, Math.min(2000, Math.round(Number.isFinite(delayMs) ? delayMs : 420)));
      const results: string[] = [];

      const isModal = stateRef.current.isModal;
      let t0 = modalPhaseSec;
      // In modal mode, guarantee crisp peak deformation (avoid zero-crossings) and
      // deterministic opposite-extreme half-cycle phase stepping even when paused or in background tabs.
      if (isModal && Math.abs(Math.sin(t0 * 7.5)) < 0.65) {
        const halfCycles = Math.round((t0 * 7.5) / Math.PI - 0.5);
        t0 = ((halfCycles + 0.5) * Math.PI) / 7.5;
      }
      const stepSec = isModal ? Math.PI / 7.5 : waitMs / 1000;

      for (let i = 0; i < count; i++) {
        if (disposed) break;
        const tFrame = t0 + i * stepSec;
        const prevBg = scene.background;
        scene.background = captureBgColor;
        renderFrame(tFrame, false);
        try {
          const dataUrl = renderer.domElement.toDataURL("image/png");
          if (dataUrl && dataUrl.startsWith("data:image/png")) {
            results.push(dataUrl);
          }
        } catch {
          // Ignore transient WebGL context errors
        } finally {
          scene.background = prevBg;
        }
        // Restore current/paused pose immediately so foreground rendering stays seamless
        renderFrame(modalPhaseSec, false);

        if (i < count - 1 && waitMs > 0) {
          await new Promise<void>((resolve) => {
            window.setTimeout(resolve, waitMs);
          });
        }
      }
      return results;
    };

    captureFnRef.current = captureViewport;
    onRegisterCaptureRef.current?.(captureViewport);

    return () => {
      disposed = true;
      requestRenderRef.current = null;
      captureFnRef.current = null;
      clearModalTimer();
      clearScheduledRaf();
      persistCameraPoseNow();
      window.removeEventListener("pagehide", persistCameraPoseNow);
      window.removeEventListener("beforeunload", persistCameraPoseNow);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      window.removeEventListener("resize", onResize);
      resizeObserver?.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      renderer.domElement.removeEventListener("pointerleave", onPointerLeave);
      disposeGroupChildren(dynamicGroup);
      grid.geometry.dispose();
      if (Array.isArray(grid.material)) grid.material.forEach((m) => m.dispose());
      else grid.material.dispose();
      controls.removeEventListener("start", onControlsStart);
      controls.removeEventListener("change", onControlsChange);
      controls.removeEventListener("end", onControlsEnd);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, []);

  // Rebuild 3D geometry when simulation results or visualization mode changes
  useEffect(() => {
    const group = stateRef.current.dynamicGroup;
    if (!group) return;

    try {
    // Dispose and clear previous meshes cleanly
    disposeGroupChildren(group);

    stateRef.current.inspectableMeshes = [];
    stateRef.current.hoveredMesh = null;
    stateRef.current.pinnedMesh = null;
    stateRef.current.hoveredKey = null;
    setHoveredPart(null);
    if (viewMode === "solid_part" || viewMode === "topology") {
      stateRef.current.pinnedKey = null;
      setPinnedPart(null);
    }

    stateRef.current.modalMeshes = [];
    stateRef.current.modalContinuousBeams = [];
    stateRef.current.modalCadBeams = [];
    stateRef.current.modalShellMeshes = [];
    stateRef.current.modalToolhead = undefined;
    stateRef.current.modalRailShoe = undefined;
    stateRef.current.modalToolheadNodeId = undefined;
    stateRef.current.modalBackplateGroup = undefined;
    stateRef.current.modalCogMarker = undefined;
    stateRef.current.modalCogNodeId = undefined;
    stateRef.current.modalCogParentNodeId = undefined;
    stateRef.current.modalCogOffset.set(0, 0, 0);
    stateRef.current.modalNozzleMarker = undefined;
    stateRef.current.modalNozzleNodeId = undefined;
    stateRef.current.modalNozzleRefNodeId = undefined;
    stateRef.current.modalNozzleOffset.set(0, 0, 0);
    stateRef.current.modalNozzleBaseDir.set(0, 1, 0);
    stateRef.current.modalNozzleDispLine = undefined;
    stateRef.current.modalElasticMeshes = [];
    stateRef.current.modalRailFlexFrac = 0;
    stateRef.current.modalPlateFlexFrac = 0.5;
    stateRef.current.modalBodyFlexFrac = 0.5;
    stateRef.current.modalCollarBpW = 1.0;
    stateRef.current.modalHotendStyle = "dragon_4bolt_m25";
    stateRef.current.modalBackplatePivotLocal.set(0, 0, 0);
    stateRef.current.modalBodyRootLocal.set(0, 0, 0);
    stateRef.current.modalCollarRelToTh.set(0, 0, 0);
    stateRef.current.modalBodyDepthRef = 0.22;
    stateRef.current.modalBedMesh = undefined;
    stateRef.current.modalBedNodeId = undefined;
    stateRef.current.modalBedSubframe = undefined;
    stateRef.current.modalBedSubframeBasePos.set(0, 0, 0);
    stateRef.current.modalBedSubframeOffset.set(0, 0, 0);
    stateRef.current.modalBedFrameNodeId = undefined;
    stateRef.current.modalBedMountItems = [];
    stateRef.current.modalGe5cItems = [];
    stateRef.current.modalCadGantryItems = [];
    stateRef.current.modalRotations = {};
    stateRef.current.modalHotendLen = 0.45;
    stateRef.current.isModal = viewMode === "modal";
    // The new scene starts at rest; belt playback re-applies itself once the belts exist.
    stateRef.current.beltMeshes = undefined;
    stateRef.current.beltPaths = undefined;
    stateRef.current.beltMovers = null;
    stateRef.current.beltPlaybackOn = false;

    // Render 3D Solid Part FEA mode (Curved Tet10 Gmsh+scikit-fem OR Voxel Hex8)
    if (viewMode === "solid_part") {
      buildSolidPartFeaScene({
        group,
        showTetPart,
        tetFea,
        solidFea,
        feaScale,
        cameraState: stateRef.current,
      });
      return;
    }

    // Render 3D SIMP Topology Optimization mode
    if (viewMode === "topology") {
      buildTopologyOptScene({
        group,
        topoResult,
        feaScale,
        showCarvedGhost,
      });
      return;
    }

    if (!sim) return;

    // Restore full-printer camera framing when returning from a solid part view
    if (stateRef.current.lastFramedKey && stateRef.current.lastFramedKey !== "printer") {
      const cam = stateRef.current.camera;
      const ctrl = stateRef.current.controls;
      if (cam && ctrl) {
        const savedPose = loadViewportCameraPose();
        if (savedPose) {
          cam.position.set(savedPose.position[0], savedPose.position[1], savedPose.position[2]);
          ctrl.target.set(savedPose.target[0], savedPose.target[1], savedPose.target[2]);
        } else {
          cam.position.set(7.5, 6.2, 8.2);
          ctrl.target.set(0, 2.3, 0);
        }
        ctrl.update();
      }
      stateRef.current.lastFramedKey = "printer";
    }

    const geom = sim.geometry;
    const cx = geom.frame_dims_mm[0] * 0.5;
    const cy = geom.frame_dims_mm[1] * 0.5;

    const basePos: Record<string, THREE.Vector3> = {};
    const deformedPos: Record<string, THREE.Vector3> = {};
    const fixedNodeIds = new Set<string>();

    const activeNodalDisplacements: Record<string, [number, number, number]> =
      feaLoadCase === "x"
        ? sim.static_fea.nodal_displacements_x_mm ?? sim.static_fea.nodal_displacements_mm
        : feaLoadCase === "y"
          ? sim.static_fea.nodal_displacements_y_mm ?? sim.static_fea.nodal_displacements_mm
          : feaLoadCase === "gravity"
            ? sim.static_fea.nodal_displacements_mm
            : sim.static_fea.nodal_displacements_xy_mm ?? sim.static_fea.nodal_displacements_mm;

    // Solver node rotations for the same load case (absent on results from an older backend)
    const activeNodalRotations: Record<string, [number, number, number]> | undefined =
      feaLoadCase === "x"
        ? sim.static_fea.nodal_rotations_x_mrad
        : feaLoadCase === "y"
          ? sim.static_fea.nodal_rotations_y_mrad
          : feaLoadCase === "gravity"
            ? sim.static_fea.nodal_rotations_mrad
            : sim.static_fea.nodal_rotations_xy_mrad;

    for (const n of geom.nodes) {
      const p0 = toThree(n.position_mm, cx, cy);
      basePos[n.id] = p0;
      if (n.fixed) fixedNodeIds.add(n.id);

      const disp = activeNodalDisplacements[n.id] || [0, 0, 0];
      const dispVec = new THREE.Vector3(disp[0] * SCALE, disp[2] * SCALE, -disp[1] * SCALE);
      deformedPos[n.id] = p0.clone().addScaledVector(dispVec, feaScale);
    }
    stateRef.current.basePositions = basePos;

    // Modal displacement vectors
    const modeIdx =
      sim.modal_fea.modes.length > 0
        ? Math.min(selectedModeIdx, sim.modal_fea.modes.length - 1)
        : 0;
    const activeMode = sim.modal_fea.modes[modeIdx];
    const activeSeverity = getModalVisualSeverity(activeMode);
    const activeColorScale = modalScaleMode === "impact" ? activeSeverity.colorScale : 1.0;
    stateRef.current.modalMotionScale =
      modalScaleMode === "impact" ? activeSeverity.motionScale : 1.0;
    const mVecs: Record<string, THREE.Vector3> = {};
    let maxModalAmp = 0;
    if (activeMode) {
      for (const [nid, vec] of Object.entries(activeMode.nodal_vectors)) {
        const mv = new THREE.Vector3(vec[0], vec[2], -vec[1]);
        mVecs[nid] = mv;
        const amp = mv.length();
        if (amp > maxModalAmp) maxModalAmp = amp;
      }
    }
    const modalAmpNorm = maxModalAmp > 1e-6 ? maxModalAmp : 1.0;
    stateRef.current.modalVectors = mVecs;

    const mRots: Record<string, THREE.Vector3> = {};
    if (activeMode?.nodal_rotations) {
      for (const [nid, rot] of Object.entries(activeMode.nodal_rotations)) {
        // CAD Z-up [rx, ry, rz] (rad/m) -> Three.js Y-up [rx, rz, -ry] (right-handed, det=+1)
        mRots[nid] = new THREE.Vector3(rot[0], rot[2], -rot[1]);
      }
    }
    stateRef.current.modalRotations = mRots;

    const bedNodeIdEarly = geom.bed_node_id || "bed_surface";
    const bedModalVec = mVecs[bedNodeIdEarly] ?? new THREE.Vector3(0, 0, 0);
    let maxRelModalAmp = 0;
    for (const n of geom.nodes) {
      const mv = mVecs[n.id];
      const relAmp = mv ? mv.distanceTo(bedModalVec) : bedModalVec.length();
      if (relAmp > maxRelModalAmp) maxRelModalAmp = relAmp;
    }
    const relModalNorm = Math.max(modalAmpNorm, maxRelModalAmp, 1e-6);
    const getModalNodeScalar = (nid: string): number => {
      const mv = mVecs[nid];
      const raw =
        modalColorMode === "relative"
          ? Math.min(1, (mv ? mv.distanceTo(bedModalVec) : bedModalVec.length()) / relModalNorm)
          : Math.min(1, (mv?.length() ?? 0) / modalAmpNorm);
      return raw * activeColorScale;
    };

    // Stress lookup (member-level and smooth nodal averages for corner blending)
    const stressMap: Record<string, number> = {};
    const memberStressById: Record<string, SimulationResponse["static_fea"]["member_stresses"][number]> = {};
    const maxStress = Math.max(
      sim.static_fea.max_von_mises_mpa,
      sim.static_fea.panel_max_von_mises_mpa ?? 0,
      0.05
    );
    for (const ms of sim.static_fea.member_stresses) {
      stressMap[ms.member_id] = ms.von_mises_mpa / maxStress;
      memberStressById[ms.member_id] = ms;
    }

    const stiffenById: Record<string, NonNullable<SimulationResponse["sensitivity"]>["top_stiffen_targets"][number]> = {};
    for (const [gid, g] of Object.entries(sim.sensitivity?.part_group_sensitivities ?? {})) {
      stiffenById[gid] = g;
    }
    for (const t of sim.sensitivity?.top_stiffen_targets ?? []) {
      stiffenById[t.id] = t;
    }
    const lightenById: Record<string, NonNullable<SimulationResponse["sensitivity"]>["top_lighten_targets"][number]> = {};
    for (const t of sim.sensitivity?.top_lighten_targets ?? []) {
      lightenById[t.id] = t;
    }

    const tagInspectable = (mesh: THREE.Mesh, info: InspectedPartInfo) => {
      mesh.userData.inspectInfo = info;
      stateRef.current.inspectableMeshes.push(mesh);
    };

    const addLayered = <T extends THREE.Object3D>(
      obj: T,
      visLayer: FeaVisLayer,
      partKey?: string
    ): T => {
      obj.userData.visLayer = visLayer;
      if (partKey) obj.userData.partKey = partKey;
      group.add(obj);
      return obj;
    };

    // Include bed spider arms & Z-rail posts (role === "bed") so real 3D bed supports render cleanly,
    // while excluding toolhead lever-arm members (rendered as sleek carriage->CoG->nozzle struts)
    // and solver-internal equivalent shear-panel X-struts (panel_shear_*).
    const structuralMembers = geom.members.filter(
      (m) => m.role !== "toolhead" && !m.id.startsWith("panel_shear_")
    );

    const nodalStressSum: Record<string, number> = {};
    const nodalStressCount: Record<string, number> = {};
    for (const m of structuralMembers) {
      const s = stressMap[m.id] ?? 0;
      nodalStressSum[m.start_id] = (nodalStressSum[m.start_id] ?? 0) + s;
      nodalStressCount[m.start_id] = (nodalStressCount[m.start_id] ?? 0) + 1;
      nodalStressSum[m.end_id] = (nodalStressSum[m.end_id] ?? 0) + s;
      nodalStressCount[m.end_id] = (nodalStressCount[m.end_id] ?? 0) + 1;
    }
    const globalNodalStress: Record<string, number> = {};
    for (const nid of Object.keys(nodalStressSum)) {
      globalNodalStress[nid] = nodalStressSum[nid] / Math.max(nodalStressCount[nid], 1);
    }

    // Build continuous structural members (merges split columns, Y-rails, X-gantry, etc.)
    const useVertexColors = viewMode === "fea_stress" || viewMode === "modal";
    const frameOpacity = viewMode === "toolpath" ? 0.25 : 1.0;
    const activeFilling =
      viewMode === "assembly" && geom.extrusion_filling && geom.extrusion_filling.id !== "none"
        ? geom.extrusion_filling
        : null;
    const fillingMat = activeFilling
      ? new THREE.MeshStandardMaterial({
          color: new THREE.Color(activeFilling.color_hex),
          metalness: activeFilling.id === "lead_shot" ? 0.55 : 0.12,
          roughness: activeFilling.bonded ? 0.48 : 0.72,
        })
      : null;
    let fillingMatUsed = false;

    const ghostLineMat = useVertexColors
      ? new THREE.LineBasicMaterial({ color: 0x475569, transparent: true, opacity: 0.35 })
      : null;
    let ghostLineMatUsed = false;

    const beamChains: ContinuousBeamChain[] =
      viewMode === "sensitivity"
        ? structuralMembers.map((m) => ({
            nodeIds: [m.start_id, m.end_id],
            members: [m],
            template: m,
            isRod: m.shape === "rod",
          }))
        : groupContinuousBeams(structuralMembers, basePos, fixedNodeIds);

    const memberSensMap = sim.sensitivity?.member_sensitivities ?? {};
    const thFocusBase = basePos[geom.toolhead_node_id || "toolhead"] ?? null;

    for (const chain of beamChains) {
      const m = chain.template;
      const firstId = chain.nodeIds[0];
      const lastId = chain.nodeIds[chain.nodeIds.length - 1];
      if (!basePos[firstId] || !basePos[lastId]) continue;

      const isBedMember = m.role === "bed";
      const isBedPost =
        isBedMember &&
        (m.id.includes("z_rail") ||
          m.id.includes("z_post") ||
          m.id.includes("leadscrew") ||
          m.id.includes("z_column") ||
          m.id.startsWith("bed_rear_z_") ||
          m.id.startsWith("bed_left_z_") ||
          m.id.startsWith("bed_right_z_"));
      const isBedSubframeOrArm =
        isBedMember &&
        (m.id.startsWith("bed_subframe_") || m.id.startsWith("bed_arm_"));
      const isOpenBraceBar =
        m.id.startsWith("brace_top_open_") ||
        m.id.startsWith("brace_front_open_") ||
        m.id.startsWith("brace_flat_");
      const rawW = Math.max(
        m.width_mm * SCALE,
        isOpenBraceBar ? 0.045 : isBedMember ? 0.05 : 0.06
      );
      const rawH = Math.max(
        m.height_mm * SCALE,
        isOpenBraceBar ? 0.045 : isBedMember ? 0.05 : 0.06
      );
      const w = isBedPost
        ? rawW
        : isBedSubframeOrArm
          ? Math.min(rawW, 0.2)
          : isBedMember
            ? Math.min(rawW, 0.11)
            : rawW;
      const h = isBedPost
        ? rawH
        : isBedSubframeOrArm
          ? Math.min(rawH, 0.2)
          : isBedMember
            ? Math.min(rawH, 0.11)
            : rawH;

      // In Toolhead Punch-In mode, ghost far outer frame / brace / bed members so the X-beam & toolhead stay unobstructed
      const isToolheadContextBeam =
        m.role === "gantry" ||
        m.id.startsWith("x_gantry") ||
        m.id.startsWith("x_beam") ||
        m.id.startsWith("y_rail");
      let memberOpacity = frameOpacity;
      if (toolheadPunchIn && !isToolheadContextBeam) {
        const midPt = basePos[firstId].clone().add(basePos[lastId]).multiplyScalar(0.5);
        const distToTh = thFocusBase ? midPt.distanceTo(thFocusBase) : 99;
        if (m.role === "frame" || m.role === "brace" || m.role === "bed" || distToTh > 2.1) {
          memberOpacity = Math.min(memberOpacity, 0.16);
        }
      }

      // Compute smooth nodal scalar values for FEA stress & Modal heatmap gradients
      const controlValues: number[] = [];
      if (viewMode === "modal") {
        for (const nid of chain.nodeIds) {
          controlValues.push(getModalNodeScalar(nid));
        }
      } else if (viewMode === "fea_stress") {
        const nCount = chain.nodeIds.length;
        for (let i = 0; i < nCount; i++) {
          const nid = chain.nodeIds[i];
          if (i > 0 && i < nCount - 1) {
            const sPrev = stressMap[chain.members[i - 1].id] ?? 0;
            const sNext = stressMap[chain.members[i].id] ?? 0;
            controlValues.push(0.5 * (sPrev + sNext));
          } else if (i === 0) {
            const sFirst = stressMap[chain.members[0].id] ?? 0;
            controlValues.push(
              fixedNodeIds.has(nid)
                ? sFirst
                : 0.5 * sFirst + 0.5 * (globalNodalStress[nid] ?? sFirst)
            );
          } else {
            const sLast = stressMap[chain.members[chain.members.length - 1].id] ?? 0;
            controlValues.push(
              fixedNodeIds.has(nid)
                ? sLast
                : 0.5 * sLast + 0.5 * (globalNodalStress[nid] ?? sLast)
            );
          }
        }
      } else {
        for (let i = 0; i < chain.nodeIds.length; i++) {
          controlValues.push(0);
        }
      }

      const isCarbonBeam =
        m.material.startsWith("carbon_fiber_") || m.material.includes("carbon");

      let matColor = new THREE.Color(0xffffff);
      let sensEmissive = new THREE.Color(0x000000);
      let sensEmissiveIntensity = 0;

      if (viewMode === "sensitivity") {
        const heatScore = getLensScore(memberSensMap[m.id], adjointLens);
        sensitivityColorInto(heatScore, matColor);
        const absScore = Math.min(1, Math.abs(heatScore));
        if (absScore > 0.2) {
          sensEmissive.copy(matColor);
          sensEmissiveIntensity = absScore * 0.3;
        }
      } else if (!useVertexColors) {
        matColor = new THREE.Color(m.color_hex);
        if (isOpenBraceBar) {
          matColor = new THREE.Color("#cbd5e1");
        } else if (m.role === "brace") {
          matColor = new THREE.Color("#38bdf8");
        } else if (m.role === "gantry" && isCarbonBeam) {
          matColor = new THREE.Color(m.color_hex || "#1b2028");
        } else if (m.role === "bed") {
          matColor = isBedPost
            ? new THREE.Color(m.color_hex || "#9aa8ba")
            : m.id.startsWith("bed_subframe_")
              ? new THREE.Color("#5c6b7e")
              : m.id.includes("spring")
                ? new THREE.Color("#94a3b8")
                : new THREE.Color("#475569");
        }
      }

      const mat = new THREE.MeshStandardMaterial({
        color: matColor,
        vertexColors: useVertexColors,
        emissive: sensEmissive,
        emissiveIntensity: sensEmissiveIntensity,
        metalness:
          viewMode === "sensitivity"
            ? 0.22
            : useVertexColors
              ? 0.25
              : isOpenBraceBar
                ? 0.82
                : isCarbonBeam
                  ? 0.28
                  : 0.55,
        roughness:
          viewMode === "sensitivity"
            ? 0.42
            : useVertexColors
              ? 0.4
              : isOpenBraceBar
                ? 0.26
                : isCarbonBeam
                  ? 0.36
                  : 0.35,
        transparent: memberOpacity < 1,
        opacity: memberOpacity,
        depthWrite: memberOpacity >= 0.5,
      });

      const grp = classifyPartGroup(m.id, m.role);
      let chainMaxVm = 0;
      let chainYield: number | undefined;
      let chainCompShare = 0;
      let chainHeatScore = 0;
      let chainHzPer100g = 0;
      let hasSensEntry = false;
      for (const cm of chain.members) {
        const ms = memberStressById[cm.id];
        if (ms && ms.von_mises_mpa >= chainMaxVm) {
          chainMaxVm = ms.von_mises_mpa;
          chainYield = ms.yield_mpa;
        }
        const se = memberSensMap[cm.id];
        if (se) {
          hasSensEntry = true;
          chainCompShare += se.compliance_share_pct ?? 0;
          const sc = getLensScore(se, adjointLens);
          if (Math.abs(sc) > Math.abs(chainHeatScore)) chainHeatScore = sc;
          chainHzPer100g += se.hz_per_100g ?? 0;
        }
      }
      const stiffTarget = stiffenById[grp.id] ?? stiffenById[m.id];
      const lightTarget = lightenById[grp.id] ?? lightenById[m.id];
      const chainInspectInfo: InspectedPartInfo = {
        key: `beam:${chain.members.map((cm) => cm.id).join("+")}`,
        name: stiffTarget?.label ?? lightTarget?.label ?? grp.label,
        subsystem: grp.subsystem,
        partGroupId: grp.id,
        role: m.role,
        material: m.material,
        profile: m.profile,
        complianceSharePct:
          stiffTarget?.compliance_share_pct ?? (hasSensEntry ? chainCompShare : undefined),
        heatScore: hasSensEntry ? chainHeatScore : undefined,
        stressMpa: chainMaxVm > 0 ? chainMaxVm : undefined,
        yieldMpa: chainYield,
        estHzGain: stiffTarget?.est_hz_gain,
        hzPer100g: lightTarget?.hz_per_100g ?? (hasSensEntry ? chainHzPer100g : undefined),
        whyItHurts: stiffTarget?.why_it_hurts ?? lightTarget?.why_it_hurts,
        actionHint: stiffTarget?.action_hint ?? lightTarget?.action_hint,
      };

      const chainVisLayer: FeaVisLayer = grp.subsystem;
      if (chain.isRod) {
        const geo = new THREE.CylinderGeometry(w * 0.5, w * 0.5, 1, 10, useVertexColors ? 6 : 1);
        if (useVertexColors) {
          applyRodGradientColors(geo, controlValues[0] ?? 0, controlValues[1] ?? controlValues[0] ?? 0);
        }
        const mesh = new THREE.Mesh(geo, mat);
        const p0 = viewMode === "fea_stress" ? deformedPos[firstId] : basePos[firstId];
        const p1 = viewMode === "fea_stress" ? deformedPos[lastId] : basePos[lastId];
        orientBeamMesh(mesh, p0, p1);
        tagInspectable(mesh, chainInspectInfo);
        addLayered(mesh, chainVisLayer, chainInspectInfo.key);

        if (viewMode === "assembly" && isOpenBraceBar && !toolheadPunchIn) {
          const barEdgesGeo = new THREE.EdgesGeometry(geo, 28);
          const barEdgesMat = new THREE.LineBasicMaterial({
            color: 0x64748b,
            transparent: true,
            opacity: memberOpacity * 0.7,
          });
          addLayered(new THREE.LineSegments(barEdgesGeo, barEdgesMat), chainVisLayer, chainInspectInfo.key);
        }

        if (viewMode === "modal") {
          stateRef.current.modalMeshes.push({ mesh, startId: firstId, endId: lastId });
        }
      } else {
        const baseFirst = basePos[firstId];
        const baseLast = basePos[lastId];
        const undeformedAxis = new THREE.Vector3().subVectors(baseLast, baseFirst);
        if (undeformedAxis.lengthSq() > 1e-10) {
          undeformedAxis.normalize();
        } else {
          undeformedAxis.set(0, 1, 0);
        }

        const fixedStart = fixedNodeIds.has(firstId);
        const fixedEnd = fixedNodeIds.has(lastId);
        const segmentsPerSpan = useVertexColors ? (chain.nodeIds.length >= 3 ? 8 : 6) : 1;
        const controlPts = chain.nodeIds.map((nid) =>
          (viewMode === "fea_stress" ? deformedPos[nid] || basePos[nid] : basePos[nid]).clone()
        );

        const isPrimaryXBeamChain =
          m.role === "gantry" &&
          (m.id.startsWith("x_gantry") || m.id.startsWith("x_beam")) &&
          !m.id.includes("rail") &&
          !m.id.includes("backer");
        const xBeamVis = isPrimaryXBeamChain ? (geom.x_beam_visual ?? null) : null;
        // Extend the visual CoreXY X-beam ends from the FEA XY-joint port1 boundary nodes
        // to the full physical beam cut length (corexy_x_beam_span_m) so the tube/beam
        // seats all the way through both XY-joint double-bolt clamping pockets.
        const feaSpanThree = baseFirst.distanceTo(baseLast);
        const physicalXSpanMm = isPrimaryXBeamChain ? geom.linear_rails?.x_beam_span_mm : null;
        const xBeamEndExt =
          physicalXSpanMm != null && physicalXSpanMm * SCALE > feaSpanThree + 1e-4
            ? Math.min((physicalXSpanMm * SCALE - feaSpanThree) * 0.5, 25 * SCALE)
            : 0;
        if (xBeamEndExt > 0 && controlPts.length >= 2) {
          controlPts[0].addScaledVector(undeformedAxis, -xBeamEndExt);
          controlPts[controlPts.length - 1].addScaledVector(undeformedAxis, xBeamEndExt);
        }
        const cachedXBeamGlb =
          (viewMode === "assembly" || viewMode === "fea_stress" || viewMode === "modal") &&
          xBeamVis?.visual_glb_url
            ? (cadGlbResolvedCache.get(xBeamVis.visual_glb_url) ?? null)
            : null;

        if (cachedXBeamGlb && xBeamVis) {
          const nativeLenThree = Math.max(xBeamVis.length_mm * SCALE, 1e-4);
          const xRailMount = geom.linear_rails?.x_rail_mount ?? sim.spec.gantry.x_rail_mount ?? "front";
          // Canonical milled X-beam GLBs have their rail-mounting face on CAD -Y (front).
          // When x_rail_mount is "top" (or "dual_top_bottom"), roll -90° about +X so the rail face moves to Three.js +Y (top).
          const xBeamRollX = xRailMount === "top" || xRailMount === "dual_top_bottom" ? -Math.PI * 0.5 : 0;
          const beamClone = cloneCachedCadGlb(cachedXBeamGlb, {
            isHeatMode: false,
            heatColor: matColor,
            heatEmissive: sensEmissive,
            heatEmissiveIntensity: 0,
            inspectInfo: chainInspectInfo,
            tagInspectable,
          });
          if (viewMode === "assembly") {
            const spanThree = feaSpanThree + 2 * xBeamEndExt;
            const scaleX = (spanThree / nativeLenThree) * CAD_M_TO_THREE;
            // GLB is in PrintSim CAD coords (+X span, -Y front, +Z up); rotate -90° about X for Three.js Y-up
            beamClone.rotation.x = -Math.PI * 0.5 + xBeamRollX;
            beamClone.scale.set(scaleX, CAD_M_TO_THREE, CAD_M_TO_THREE);
            const wrapper = new THREE.Group();
            wrapper.name = `cad_x_beam_${xBeamVis.asset_id}`;
            wrapper.add(beamClone);
            const midPt = new THREE.Vector3().addVectors(baseFirst, baseLast).multiplyScalar(0.5);
            wrapper.position.copy(midPt);
            const dir = new THREE.Vector3().subVectors(baseLast, baseFirst);
            if (dir.lengthSq() > 1e-10) {
              dir.normalize();
              const qAlign = new THREE.Quaternion().setFromUnitVectors(
                new THREE.Vector3(1, 0, 0),
                dir
              );
              wrapper.quaternion.copy(qAlign);
            }
            addLayered(wrapper, chainVisLayer, chainInspectInfo.key);
          } else {
            const basePts = chain.nodeIds.map((nid) => basePos[nid].clone());
            if (xBeamEndExt > 0 && basePts.length >= 2) {
              basePts[0].addScaledVector(undeformedAxis, -xBeamEndExt);
              basePts[basePts.length - 1].addScaledVector(undeformedAxis, xBeamEndExt);
            }
            const { wrapper, cadBeam } = prepareCadBeamDeformation({
              beamClone,
              cadMToThree: CAD_M_TO_THREE,
              nativeLengthThree: nativeLenThree,
              nodeIds: chain.nodeIds,
              basePts,
              controlPts,
              controlValues,
              useVertexColors,
              undeformedAxis,
              fixedStart,
              fixedEnd,
              memberOpacity,
              isModal: viewMode === "modal",
              rollAboutXRad: xBeamRollX,
            });
            if (xBeamEndExt > 0) {
              cadBeam.endExtension = xBeamEndExt;
            }
            wrapper.name = `cad_x_beam_${xBeamVis.asset_id}`;
            addLayered(wrapper, chainVisLayer, chainInspectInfo.key);
            if (viewMode === "modal") {
              stateRef.current.modalCadBeams.push(cadBeam);
            }
          }
          mat.dispose();
        } else {
          const geo = createContinuousBeamGeometry(
            controlPts,
            controlValues,
            w,
            h,
            segmentsPerSpan,
            useVertexColors,
            undeformedAxis,
            fixedStart,
            fixedEnd
          );
          const mesh = new THREE.Mesh(geo, mat);
          if (viewMode === "modal") {
            mesh.frustumCulled = false;
            stateRef.current.modalContinuousBeams.push({
              geometry: geo,
              nodeIds: chain.nodeIds,
              controlPts,
              controlValues,
              width: w,
              height: h,
              segmentsPerSpan,
              undeformedAxis,
              fixedStart,
              fixedEnd,
              endExtension: xBeamEndExt > 0 ? xBeamEndExt : undefined,
            });
          }
          tagInspectable(mesh, chainInspectInfo);
          addLayered(mesh, chainVisLayer, chainInspectInfo.key);

          if (viewMode === "assembly" && isOpenBraceBar && !toolheadPunchIn) {
            const barEdgesGeo = new THREE.EdgesGeometry(geo, 28);
            const barEdgesMat = new THREE.LineBasicMaterial({
              color: 0x64748b,
              transparent: true,
              opacity: memberOpacity * 0.7,
            });
            addLayered(new THREE.LineSegments(barEdgesGeo, barEdgesMat), chainVisLayer, chainInspectInfo.key);
          } else if (viewMode === "assembly" && isCarbonBeam && m.role === "gantry") {
            const cfEdgesGeo = new THREE.EdgesGeometry(geo, 28);
            const cfEdgesMat = new THREE.LineBasicMaterial({
              color: 0x475569,
              transparent: true,
              opacity: memberOpacity * 0.55,
            });
            addLayered(new THREE.LineSegments(cfEdgesGeo, cfEdgesMat), chainVisLayer, chainInspectInfo.key);
          }
        }

        // Continuous T-slot core accent strip on filled stationary extrusions (Assembly mode only)
        if (
          fillingMat &&
          !toolheadPunchIn &&
          (m.role === "frame" || m.role === "rail" || m.role === "tower")
        ) {
          fillingMatUsed = true;
          const inlayGeoA = new THREE.BoxGeometry(w * 0.32, 0.96, h * 1.03);
          const inlayA = new THREE.Mesh(inlayGeoA, fillingMat);
          orientBeamBoxMesh(inlayA, baseFirst, baseLast);
          addLayered(inlayA, chainVisLayer, chainInspectInfo.key);

          const inlayGeoB = new THREE.BoxGeometry(w * 1.03, 0.96, h * 0.32);
          const inlayB = new THREE.Mesh(inlayGeoB, fillingMat);
          orientBeamBoxMesh(inlayB, baseFirst, baseLast);
          addLayered(inlayB, chainVisLayer, chainInspectInfo.key);
        }
      }

      // Single clean undeformed ghost reference line per continuous beam in FEA / Modal mode
      if (ghostLineMat) {
        ghostLineMatUsed = true;
        const lineGeo = new THREE.BufferGeometry().setFromPoints([
          basePos[firstId],
          basePos[lastId],
        ]);
        addLayered(new THREE.Line(lineGeo, ghostLineMat), chainVisLayer, chainInspectInfo.key);
      }
    }

    if (fillingMat && !fillingMatUsed) {
      fillingMat.dispose();
    }
    if (ghostLineMat && !ghostLineMatUsed) {
      ghostLineMat.dispose();
    }

    // Foot anchor markers & benchtop isolator pads (exclude bed and MITC4 shell panel nodes)
    const feetType: FrameFeetType = geom.feet_type ?? sim.spec.frame.feet_type ?? "rigid_bolted";
    const footCandidates = geom.nodes.filter(
      (n) =>
        (n.fixed || n.id.startsWith("foot_") || n.id.startsWith("ground_")) &&
        n.role !== "bed" &&
        n.role !== "panel" &&
        Boolean(basePos[n.id])
    );
    const footSeen = new Set<string>();
    const footNodes = footCandidates.filter((n) => {
      const p = basePos[n.id];
      const key = `${Math.round(p.x * 10)},${Math.round(p.z * 10)}`;
      if (footSeen.has(key)) return false;
      footSeen.add(key);
      return true;
    });
    if (footNodes.length > 0) {
      const feetStiff = stiffenById["frame_feet"];
      let feetCompShare = 0;
      let feetHeatScore = 0;
      let hasFeetSens = false;
      for (const [mid, entry] of Object.entries(memberSensMap)) {
        if (mid.startsWith("feet_")) {
          hasFeetSens = true;
          feetCompShare += entry.compliance_share_pct ?? 0;
          const sc = getLensScore(entry, adjointLens);
          if (Math.abs(sc) > Math.abs(feetHeatScore)) feetHeatScore = sc;
        }
      }
      const feetInspectInfo: InspectedPartInfo = {
        key: "frame_feet",
        name: feetStiff?.label ?? "Machine Feet & Benchtop Pads",
        subsystem: "frame",
        partGroupId: "frame_feet",
        role: "foot",
        material: feetType.replace(/_/g, " "),
        complianceSharePct:
          feetStiff?.compliance_share_pct ?? (hasFeetSens ? feetCompShare : undefined),
        heatScore: hasFeetSens ? feetHeatScore : undefined,
        estHzGain: feetStiff?.est_hz_gain,
        whyItHurts: feetStiff?.why_it_hurts,
        actionHint:
          feetStiff?.action_hint ??
          (feetType !== "rigid_bolted"
            ? "Compliant benchtop feet allow whole-frame rocking motion"
            : undefined),
      };

      if (feetType === "rubber_feet") {
        const rubberBodyGeo = new THREE.CylinderGeometry(0.15, 0.19, 0.14, 14);
        const rubberBodyMat = new THREE.MeshStandardMaterial({
          color: 0x1e293b,
          roughness: 0.86,
          metalness: 0.08,
        });
        const rubberRingGeo = new THREE.CylinderGeometry(0.17, 0.17, 0.032, 14);
        const rubberRingMat = new THREE.MeshStandardMaterial({
          color: 0xf59e0b,
          roughness: 0.55,
          metalness: 0.15,
        });
        for (const n of footNodes) {
          const p = basePos[n.id];
          const footGrp = new THREE.Group();
          const body = new THREE.Mesh(rubberBodyGeo, rubberBodyMat);
          body.position.y = -0.05;
          tagInspectable(body, feetInspectInfo);
          footGrp.add(body);
          const ring = new THREE.Mesh(rubberRingGeo, rubberRingMat);
          ring.position.y = -0.02;
          footGrp.add(ring);
          footGrp.position.copy(p);
          addLayered(footGrp, "frame", feetInspectInfo.key);
        }
      } else if (feetType === "anti_vib_pads") {
        const plateGeo = new THREE.CylinderGeometry(0.19, 0.19, 0.035, 16);
        const plateMat = new THREE.MeshStandardMaterial({
          color: 0x334155,
          metalness: 0.65,
          roughness: 0.35,
        });
        const isoCoreGeo = new THREE.CylinderGeometry(0.165, 0.165, 0.09, 16);
        const isoCoreMat = new THREE.MeshStandardMaterial({
          color: 0x06b6d4,
          emissive: 0x0891b2,
          emissiveIntensity: 0.25,
          roughness: 0.65,
          metalness: 0.1,
        });
        for (const n of footNodes) {
          const p = basePos[n.id];
          const hulaGrp = new THREE.Group();
          const topPlate = new THREE.Mesh(plateGeo, plateMat);
          topPlate.position.y = 0.0;
          hulaGrp.add(topPlate);
          const core = new THREE.Mesh(isoCoreGeo, isoCoreMat);
          core.position.y = -0.06;
          tagInspectable(core, feetInspectInfo);
          hulaGrp.add(core);
          const botPlate = new THREE.Mesh(plateGeo, plateMat);
          botPlate.position.y = -0.12;
          hulaGrp.add(botPlate);
          hulaGrp.position.copy(p);
          addLayered(hulaGrp, "frame", feetInspectInfo.key);
        }
      } else if (feetType === "suspended_lines") {
        // Overhead anchors and the lines the frame hangs from (anchor node -> top frame corner)
        const anchorGeo = new THREE.SphereGeometry(0.09, 14, 10);
        const anchorMat = new THREE.MeshStandardMaterial({
          color: 0x334155,
          metalness: 0.65,
          roughness: 0.35,
        });
        const lineMat = new THREE.MeshStandardMaterial({
          color: 0xf59e0b,
          roughness: 0.55,
          metalness: 0.15,
        });
        const lineAxis = new THREE.Vector3(0, 1, 0);
        for (const ln of geom.suspension?.lines ?? []) {
          const anchorPos = basePos[ln.anchor_node_id];
          const attachPos = basePos[ln.attach_node_id];
          if (!anchorPos || !attachPos) continue;
          const anchor = new THREE.Mesh(anchorGeo, anchorMat);
          anchor.position.copy(anchorPos);
          tagInspectable(anchor, feetInspectInfo);
          addLayered(anchor, "frame", feetInspectInfo.key);
          const span = new THREE.Vector3().subVectors(anchorPos, attachPos);
          const length = span.length();
          if (length < 1e-6) continue;
          const lineMesh = new THREE.Mesh(
            new THREE.CylinderGeometry(0.03, 0.03, length, 8),
            lineMat
          );
          lineMesh.position.copy(attachPos).addScaledVector(span, 0.5);
          lineMesh.quaternion.setFromUnitVectors(lineAxis, span.clone().normalize());
          tagInspectable(lineMesh, feetInspectInfo);
          addLayered(lineMesh, "frame", feetInspectInfo.key);
        }
      } else {
        const boltPadGeo = new THREE.CylinderGeometry(0.14, 0.17, 0.08, 12);
        const boltPadMat = new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.5 });
        for (const n of footNodes) {
          const pad = new THREE.Mesh(boltPadGeo, boltPadMat);
          pad.position.copy(basePos[n.id]);
          tagInspectable(pad, feetInspectInfo);
          addLayered(pad, "frame", feetInspectInfo.key);
        }
      }
    }

    // TRUE 2D MITC4 Shell Panel 3D Stress Heatmaps (fea_stress), Live 3D Panel Modes (modal),
    // and Adjoint Sensitivity ROI Bay Heatmaps (sensitivity)
    if (
      (viewMode === "fea_stress" || viewMode === "modal" || viewMode === "sensitivity") &&
      geom.shell_panels &&
      geom.shell_panels.length > 0
    ) {
      const validPanels = geom.shell_panels.filter(
        (p) =>
          p.node_ids.length === 4 &&
          Boolean(basePos[p.node_ids[0]]) &&
          Boolean(basePos[p.node_ids[1]]) &&
          Boolean(basePos[p.node_ids[2]]) &&
          Boolean(basePos[p.node_ids[3]])
      );

      if (validPanels.length > 0) {
        // Nodal-averaged MITC4 shell von Mises stress per bay (and global fallback)
        const panelStressSum: Record<string, number> = {};
        const panelStressCount: Record<string, number> = {};
        if (viewMode === "fea_stress" && sim.static_fea.shell_panel_stresses) {
          for (const sps of sim.static_fea.shell_panel_stresses) {
            const vm = sps.von_mises_mpa;
            for (const nid of sps.node_ids) {
              const bayKey = `${sps.bay}:${nid}`;
              panelStressSum[bayKey] = (panelStressSum[bayKey] ?? 0) + vm;
              panelStressCount[bayKey] = (panelStressCount[bayKey] ?? 0) + 1;
              panelStressSum[nid] = (panelStressSum[nid] ?? 0) + vm;
              panelStressCount[nid] = (panelStressCount[nid] ?? 0) + 1;
            }
          }
        }

        const bayMaxVmMap: Record<string, number> = {};
        if (sim.static_fea.shell_panel_stresses) {
          for (const sps of sim.static_fea.shell_panel_stresses) {
            bayMaxVmMap[sps.bay] = Math.max(bayMaxVmMap[sps.bay] ?? 0, sps.von_mises_mpa);
          }
        }

        const addShellLayer = (
          panels: ShellPanelGeometryData[],
          opacity: number,
          bayName: string
        ) => {
          if (panels.length === 0) return;

          // Key vertices by bay:nodeId so interior panel shading is smooth while 90° bay corners stay crisp
          const keyToVertIdx = new Map<string, number>();
          const vertNodeIds: string[] = [];
          const vertBays: string[] = [];

          const getVertIdx = (bay: string, nid: string): number => {
            const key = `${bay}:${nid}`;
            let idx = keyToVertIdx.get(key);
            if (idx === undefined) {
              idx = vertNodeIds.length;
              keyToVertIdx.set(key, idx);
              vertNodeIds.push(nid);
              vertBays.push(bay);
            }
            return idx;
          };

          const quadVerts: Array<[number, number, number, number]> = [];
          for (const panel of panels) {
            const i0 = getVertIdx(panel.bay, panel.node_ids[0]);
            const i1 = getVertIdx(panel.bay, panel.node_ids[1]);
            const i2 = getVertIdx(panel.bay, panel.node_ids[2]);
            const i3 = getVertIdx(panel.bay, panel.node_ids[3]);
            quadVerts.push([i0, i1, i2, i3]);
          }

          const vertCount = vertNodeIds.length;
          const positions = new Float32Array(vertCount * 3);
          const colors = new Float32Array(vertCount * 3);

          for (let i = 0; i < vertCount; i++) {
            const nid = vertNodeIds[i];
            const bay = vertBays[i];
            const pt =
              viewMode === "fea_stress"
                ? deformedPos[nid] || basePos[nid]
                : basePos[nid];
            const o = i * 3;
            positions[o] = pt.x;
            positions[o + 1] = pt.y;
            positions[o + 2] = pt.z;

            if (viewMode === "sensitivity") {
              const bayScore = getLensScore(
                sim.sensitivity?.panel_bay_sensitivities?.[bay],
                adjointLens
              );
              sensitivityColorInto(bayScore, _shellCol);
            } else {
              let scalar = 0;
              if (viewMode === "fea_stress") {
                const bayKey = `${bay}:${nid}`;
                const avgVm = panelStressCount[bayKey]
                  ? panelStressSum[bayKey] / panelStressCount[bayKey]
                  : panelStressCount[nid]
                    ? panelStressSum[nid] / panelStressCount[nid]
                    : 0;
                scalar = avgVm / maxStress;
              } else {
                scalar = getModalNodeScalar(nid);
              }
              stressColorInto(scalar, _shellCol);
            }
            colors[o] = _shellCol.r;
            colors[o + 1] = _shellCol.g;
            colors[o + 2] = _shellCol.b;
          }

          // 2 triangles per MITC4 quad: [n0, n1, n2] and [n0, n2, n3]
          const triIndices =
            vertCount <= 65535
              ? new Uint16Array(quadVerts.length * 6)
              : new Uint32Array(quadVerts.length * 6);
          const edgeSeen = new Set<number>();
          const edgeList: number[] = [];
          const pushEdge = (a: number, b: number) => {
            const lo = a < b ? a : b;
            const hi = a < b ? b : a;
            const k = lo * vertCount + hi;
            if (!edgeSeen.has(k)) {
              edgeSeen.add(k);
              edgeList.push(lo, hi);
            }
          };

          let tOff = 0;
          for (const [i0, i1, i2, i3] of quadVerts) {
            triIndices[tOff++] = i0;
            triIndices[tOff++] = i1;
            triIndices[tOff++] = i2;
            triIndices[tOff++] = i0;
            triIndices[tOff++] = i2;
            triIndices[tOff++] = i3;
            pushEdge(i0, i1);
            pushEdge(i1, i2);
            pushEdge(i2, i3);
            pushEdge(i3, i0);
          }

          const shellGeo = new THREE.BufferGeometry();
          shellGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
          shellGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
          shellGeo.setIndex(new THREE.BufferAttribute(triIndices, 1));
          shellGeo.computeVertexNormals();

          const isBackboneBay = bayName === "backbone";
          const isTopBraceBay = bayName === "top_brace";
          const isFrontBraceBay = bayName === "front_brace";
          const isPlateBraceBay = isBackboneBay || isTopBraceBay || isFrontBraceBay;
          const shellMat = new THREE.MeshStandardMaterial({
            vertexColors: true,
            transparent: true,
            opacity,
            depthWrite: false,
            roughness: isPlateBraceBay ? 0.3 : 0.36,
            metalness: isBackboneBay ? 0.42 : isTopBraceBay || isFrontBraceBay ? 0.48 : 0.14,
            side: THREE.DoubleSide,
            polygonOffset: true,
            polygonOffsetFactor: 1,
            polygonOffsetUnits: 1,
          });
          const shellMesh = new THREE.Mesh(shellGeo, shellMat);
          shellMesh.renderOrder = 1;

          const bayGrp = classifyPartGroup(`bay_${bayName}`, "panel");
          const baySens = sim.sensitivity?.panel_bay_sensitivities?.[bayName];
          const bayStiff = stiffenById[bayGrp.id] ?? stiffenById[`bay_${bayName}`];
          const topBraceThickMm = panels[0]?.thickness_mm ?? geom.top_brace?.thickness_mm ?? 5;
          const frontBraceThickMm = panels[0]?.thickness_mm ?? geom.front_brace?.thickness_mm ?? 5;
          const bayLabel = isBackboneBay
            ? "Trident Backbone (Clee, 3.18mm Mild Steel Perimeter Plate)"
            : isTopBraceBay
              ? `Top Open-Center Brace (${Math.round(topBraceThickMm)}mm Al)`
              : isFrontBraceBay
                ? `Front Open-Door Brace (${Math.round(frontBraceThickMm)}mm Al)`
                : `${bayName.charAt(0).toUpperCase()}${bayName.slice(1)} Enclosure Panel (MITC4)`;
          const panelKey = isBackboneBay
            ? "frame:trident_backbone"
            : isTopBraceBay
              ? "frame:top_brace"
              : isFrontBraceBay
                ? "frame:front_brace"
                : `panel:${bayName}`;
          const panelVisLayer: FeaVisLayer =
            isBackboneBay || isTopBraceBay || isFrontBraceBay ? "frame" : "panels";
          tagInspectable(shellMesh, {
            key: panelKey,
            name: bayLabel,
            subsystem: "frame",
            partGroupId: bayGrp.id,
            role: "panel",
            material: isBackboneBay
              ? (geom.trident_backbone?.material_name ?? "Powder-Coated Mild Steel")
              : isTopBraceBay
                ? (geom.top_brace?.material_name ?? "6061-T6 Aluminum")
                : isFrontBraceBay
                  ? (geom.front_brace?.material_name ?? "6061-T6 Aluminum")
                  : (geom.panels?.faces?.[
                      bayName.replace(/_(low|top)$/, "") as "rear" | "left" | "right" | "top"
                    ]?.material_name ??
                    geom.panels?.material_name ??
                    sim.spec.frame.panel_material),
            profile: isBackboneBay
              ? `${(panels[0]?.thickness_mm ?? geom.trident_backbone?.thickness_mm ?? 3.18).toFixed(2)}mm perimeter steel plate (MITC4)`
              : isTopBraceBay
                ? `${topBraceThickMm.toFixed(1)}mm open-center brace plate (MITC4)`
                : isFrontBraceBay
                  ? `${frontBraceThickMm.toFixed(1)}mm open-door brace plate (MITC4)`
                  : `${panels[0]?.thickness_mm ?? sim.spec.frame.panel_thickness_mm}mm MITC4 shell`,
            complianceSharePct: baySens?.compliance_share_pct ?? bayStiff?.compliance_share_pct,
            heatScore: baySens ? getLensScore(baySens, adjointLens) : undefined,
            stressMpa: bayMaxVmMap[bayName] > 0 ? bayMaxVmMap[bayName] : undefined,
            estHzGain: bayStiff?.est_hz_gain,
            hzPer100g: baySens?.hz_per_100g,
            whyItHurts: bayStiff?.why_it_hurts,
            actionHint: bayStiff?.action_hint,
          });
          addLayered(shellMesh, panelVisLayer, panelKey);

          // Subtle dark MITC4 quad wireframe grid overlay (2×2 or 6×6)
          const wirePositions = new Float32Array(positions);
          const wireIndices =
            vertCount <= 65535 ? new Uint16Array(edgeList) : new Uint32Array(edgeList);
          const wireGeo = new THREE.BufferGeometry();
          wireGeo.setAttribute("position", new THREE.BufferAttribute(wirePositions, 3));
          wireGeo.setIndex(new THREE.BufferAttribute(wireIndices, 1));
          const wireMat = new THREE.LineBasicMaterial({
            color: 0x0f172a,
            transparent: true,
            opacity: opacity >= 0.5 ? 0.5 : 0.3,
          });
          const wireLines = new THREE.LineSegments(wireGeo, wireMat);
          wireLines.renderOrder = 2;
          addLayered(wireLines, panelVisLayer, panelKey);

          if (viewMode === "modal") {
            shellMesh.frustumCulled = false;
            wireLines.frustumCulled = false;
            stateRef.current.modalShellMeshes.push({
              geometry: shellGeo,
              wireGeometry: wireGeo,
              vertNodeIds,
            });
          }
        };

        const panelsByBay = new Map<string, ShellPanelGeometryData[]>();
        for (const p of validPanels) {
          const list = panelsByBay.get(p.bay);
          if (list) list.push(p);
          else panelsByBay.set(p.bay, [p]);
        }
        panelsByBay.forEach((bayPanels, bayName) => {
          const baseBayOpacity =
            bayName === "top"
              ? 0.28
              : bayName === "backbone" || bayName === "top_brace" || bayName === "front_brace"
                ? viewMode === "sensitivity"
                  ? 0.85
                  : 0.88
                : viewMode === "sensitivity"
                  ? 0.65
                  : 0.72;
          const bayOpacity = toolheadPunchIn ? baseBayOpacity * 0.14 : baseBayOpacity;
          addShellLayer(bayPanels, bayOpacity, bayName);
        });
      }
    }

    // Assembly-only visual feedback: NEMA17 stepper motors, gantry brackets, linear rails, Z drives & 3D structural panels
    if (viewMode === "assembly") {
      buildAssemblyHardwareMeshes({
        group,
        sim,
        basePos,
        cx,
        cy,
        toolheadPunchIn,
        adjointLens,
        feaLoadCase,
        stiffenById,
        memberSensMap,
        tagInspectable,
      });
      // XY belts along the backend's exact belt path (CoreXY only), on the Gantry display layer
      if (geom.belt_paths && geom.belt_paths.chains.length > 0) {
        const beltMeshes = new BeltPathMeshes(
          geom.belt_paths,
          cx,
          cy,
          beltWidthFromType(sim.spec.gantry?.belt?.type)
        );
        addLayered(beltMeshes.group, "gantry");
        stateRef.current.beltMeshes = beltMeshes;
        stateRef.current.beltPaths = geom.belt_paths;
        stateRef.current.beltCy = cy;
        // After the rest of this scene is built (the playback moves toolhead and gantry meshes)
        queueMicrotask(applyBeltPlayback);
      }
    } else if (viewMode === "fea_stress" || viewMode === "modal" || viewMode === "sensitivity") {
      const activeModeForFields =
        viewMode === "modal"
          ? sim.modal_fea.modes[Math.min(selectedModeIdx, Math.max(0, sim.modal_fea.modes.length - 1))]
          : undefined;
      const activePrinterPartFields =
        viewMode === "modal" ? activeModeForFields?.mode_part_fields : sim.static_fea.part_fields;
      const cadGantryGroup = new THREE.Group();
      cadGantryGroup.name = "cad_gantry_stations";
      const cadGantryRes = buildCadGantryStationMeshes({
        group: cadGantryGroup,
        sim,
        basePos,
        deformedPos,
        viewMode,
        feaLoadCase,
        toolheadPunchIn,
        adjointLens,
        stiffenById,
        tagInspectable,
        getModalNodeScalar,
        globalNodalStress,
        partFields: activePrinterPartFields,
        memberSensMap,
      });
      if (cadGantryGroup.children.length > 0) {
        // Each station inside carries its own display layer (gantry, or Bed & Z for the Z stations)
        group.add(cadGantryGroup);
      }
      if (viewMode === "modal") {
        stateRef.current.modalCadGantryItems = cadGantryRes.modalItems;
      }
    }

    // Modeled 3D CAD corner brackets & CNC gusset plates (baked Craig-Bampton superelements)
    const fbMeta = geom.frame_bracing;
    const fbVisuals = fbMeta?.visuals ?? [];
    if (fbVisuals.length > 0 && !toolheadPunchIn) {
      const fbGroup = new THREE.Group();
      fbGroup.name = "cad_frame_braces";
      const isHeatMode = viewMode !== "assembly";
      const frameColStiff =
        stiffenById["frame_bracing"] ?? stiffenById["frame_columns"] ?? stiffenById["frame_top"];
      const frameColLight =
        lightenById["frame_bracing"] ?? lightenById["frame_columns"] ?? lightenById["frame_top"];

      // Index frame members incident to each corner node for per-corner stress & sensitivity
      const incidentFrameMembers = new Map<string, typeof geom.members>();
      for (const m of geom.members) {
        if (m.role !== "frame" && m.role !== "brace" && m.role !== "tower") continue;
        for (const nid of [m.start_id, m.end_id]) {
          let list = incidentFrameMembers.get(nid);
          if (!list) {
            list = [];
            incidentFrameMembers.set(nid, list);
          }
          list.push(m);
        }
      }

      const unitMassG =
        fbMeta?.unit_mass_g != null
          ? fbMeta.unit_mass_g
          : fbMeta && fbMeta.cad_count > 0 && fbMeta.cad_mass_kg > 0
            ? (fbMeta.cad_mass_kg * 1000.0) / fbMeta.cad_count
            : undefined;
      const numEls = fbMeta?.num_elements ?? 0;
      const elemType = fbMeta?.element_type ?? "Tet4";

      for (const item of fbVisuals) {
        const cached = cadGlbResolvedCache.get(item.visual_glb_url);
        if (!cached) continue;
        const anchorNodeId = item.node_a;
        const baseAnchor = basePos[anchorNodeId];

        // Aggregate per-corner structural telemetry from adjacent frame columns/beams
        const adjMembers = incidentFrameMembers.get(anchorNodeId) ?? [];
        let cornerMaxVm = 0;
        let cornerYield: number | undefined = undefined;
        let cornerCompShare = 0;
        let cornerHeatScore = 0;
        let cornerHzPer100g = 0;
        let hasCornerSens = false;
        for (const am of adjMembers) {
          const ms = memberStressById[am.id];
          if (ms && ms.von_mises_mpa >= cornerMaxVm) {
            cornerMaxVm = ms.von_mises_mpa;
            cornerYield = ms.yield_mpa;
          }
          const se = memberSensMap[am.id];
          if (se) {
            hasCornerSens = true;
            cornerCompShare += se.compliance_share_pct ?? 0;
            const sc = getLensScore(se, adjointLens);
            if (Math.abs(sc) > Math.abs(cornerHeatScore)) cornerHeatScore = sc;
            cornerHzPer100g += se.hz_per_100g ?? 0;
          }
        }
        const rawDispMm = activeNodalDisplacements[anchorNodeId];
        const nodeDispUm = rawDispMm
          ? Math.hypot(rawDispMm[0], rawDispMm[1], rawDispMm[2]) * 1000.0
          : undefined;

        const heatColor = new THREE.Color(0x475569);
        const heatEmissive = new THREE.Color(0x000000);
        let heatEmissiveIntensity = 0.0;
        if (viewMode === "modal") {
          const s = getModalNodeScalar(anchorNodeId);
          stressColorInto(s, heatColor);
          if (s > 0.35) {
            heatEmissive.copy(heatColor);
            heatEmissiveIntensity = (s - 0.25) * 0.28;
          }
        } else if (viewMode === "fea_stress") {
          const s = globalNodalStress[anchorNodeId] ?? 0;
          stressColorInto(s, heatColor);
          if (s > 0.55) {
            heatEmissive.copy(heatColor);
            heatEmissiveIntensity = (s - 0.5) * 0.24;
          }
        } else if (viewMode === "sensitivity") {
          const sc = hasCornerSens
            ? cornerHeatScore
            : frameColStiff && frameColStiff.compliance_share_pct > 1.0
              ? Math.min(1, frameColStiff.compliance_share_pct / 25.0)
              : 0;
          sensitivityColorInto(sc, heatColor);
          const absSc = Math.min(1, Math.abs(sc));
          if (absSc > 0.15) {
            heatEmissive.copy(heatColor);
            heatEmissiveIntensity = absSc * 0.32;
          }
        }

        const defaultLabel =
          item.kind === "cast_corner_bracket"
            ? "Cast Al Corner Bracket (CAD)"
            : "CNC Al 5-Hole Corner Gusset (CAD)";
        const label = fbMeta?.cad_asset_name ?? defaultLabel;
        const cornerKrIn = fbMeta?.corner_kr_inplane_nm_rad;
        const profileDesc =
          numEls > 0
            ? `${item.asset_id} · ${elemType} (${numEls.toLocaleString()} els)`
            : item.asset_id;
        const actionHint =
          cornerKrIn != null && cornerKrIn > 0
            ? `3D ${elemType} Craig-Bampton superelement in series with Huth T-slot bolt compliance (+${Math.round(
                cornerKrIn
              ).toLocaleString()} N·m/rad per corner joint).`
            : "Modeled as a 3D Tet4 Craig-Bampton superelement in series with Huth T-slot bolt compliance.";

        const isBracePerPartHeat = viewMode === "fea_stress" || viewMode === "modal";
        const braceModeObj =
          viewMode === "modal"
            ? sim.modal_fea.modes[Math.min(selectedModeIdx, Math.max(0, sim.modal_fea.modes.length - 1))]
            : undefined;
        const bracePartFields =
          viewMode === "modal" ? braceModeObj?.mode_part_fields : sim.static_fea.part_fields;
        const matchedBraceField = isBracePerPartHeat
          ? resolveIntraPartField({
              partFields: bracePartFields,
              candidateKeys: [item.id, item.asset_id, `frame_brace_${item.node_a}`, "frame_bracing"],
              assetId: item.asset_id,
            })
          : null;
        const preparedBraceField = matchedBraceField
          ? prepareIntraPartField(matchedBraceField.field, viewMode === "modal")
          : null;
        const braceScalar =
          viewMode === "modal"
            ? getModalNodeScalar(anchorNodeId)
            : viewMode === "fea_stress"
              ? (globalNodalStress[anchorNodeId] ?? 0)
              : 0.4;
        const braceVertexColorFn = isBracePerPartHeat
          ? createIntraPartVertexColorFn({
              isStructural: true,
              baseHeat01: Math.min(1, Math.max(0.25, braceScalar)),
              isModalMode: viewMode === "modal",
              defaultStage: "chassis",
              preparedField: preparedBraceField,
              port0Mm: [0, 0, 0],
              port1Mm: [20, 20, 0],
            })
          : undefined;

        const inspectInfo: InspectedPartInfo = {
          key: item.id,
          name: label,
          subsystem: "frame",
          partGroupId: "frame_bracing",
          role: "brace",
          material: "Aluminum 6061-T6 (3D CAD Superelement)",
          profile: profileDesc,
          complianceSharePct: hasCornerSens
            ? cornerCompShare
            : frameColStiff?.compliance_share_pct,
          rotStiffnessNmRad: fbMeta?.kr_inplane_nm_rad,
          torsionStiffnessNmRad: fbMeta?.kr_torsion_nm_rad,
          unitMassG,
          totalCount: fbMeta?.cad_count,
          nodeDispUm,
          localFlexUm: matchedBraceField?.field.max_flex_um,
          stressMpa:
            matchedBraceField?.field.max_stress_mpa ?? (cornerMaxVm > 0 ? cornerMaxVm : undefined),
          yieldMpa: cornerYield,
          heatScore: hasCornerSens ? cornerHeatScore : undefined,
          estHzGain: frameColStiff?.est_hz_gain,
          hzPer100g:
            hasCornerSens && Math.abs(cornerHzPer100g) >= 0.01
              ? cornerHzPer100g
              : frameColLight?.hz_per_100g,
          whyItHurts: frameColStiff?.why_it_hurts,
          actionHint,
          cadAssetId: item.asset_id,
          cadGlbUrl: item.visual_glb_url,
          partFieldKey: matchedBraceField?.key ?? item.id,
        };
        const clone = cloneCachedCadGlb(cached, {
          isHeatMode,
          heatColor,
          heatEmissive,
          heatEmissiveIntensity,
          inspectInfo,
          tagInspectable,
          resolveSubmesh: braceVertexColorFn
            ? () => ({
                vertexColorFn: braceVertexColorFn,
              })
            : undefined,
        });
        clone.scale.setScalar(CAD_M_TO_THREE);
        const exT = new THREE.Vector3(item.basis_x[0], item.basis_x[2], -item.basis_x[1]).normalize();
        const eyT = new THREE.Vector3(item.basis_y[0], item.basis_y[2], -item.basis_y[1]).normalize();
        const ezT = new THREE.Vector3(item.basis_z[0], item.basis_z[2], -item.basis_z[1]).normalize();
        const basisMat = new THREE.Matrix4().makeBasis(exT, eyT, ezT);
        clone.quaternion.setFromRotationMatrix(basisMat);

        const baseOriginThree = toThree(
          [item.origin_m[0] * 1000, item.origin_m[1] * 1000, item.origin_m[2] * 1000],
          cx,
          cy
        );
        if (baseAnchor) {
          clone.position.copy(baseOriginThree).sub(baseAnchor);
          const wrapper = new THREE.Group();
          const placedPos =
            viewMode === "fea_stress" && deformedPos[anchorNodeId]
              ? deformedPos[anchorNodeId]
              : baseAnchor;
          wrapper.position.copy(placedPos);
          wrapper.add(clone);
          fbGroup.add(wrapper);
          if (viewMode === "modal") {
            stateRef.current.modalCadGantryItems.push({
              wrapper,
              anchorNodeId,
              baseRotY: 0,
            });
          }
        } else {
          clone.position.copy(baseOriginThree);
          fbGroup.add(clone);
        }
      }
      if (fbGroup.children.length > 0) {
        addLayered(fbGroup, "frame");
      }
    }

    // Heated bed plate (deforms with bed_surface in Frame FEA, animates in Modal mode, & tints in Sensitivity)
    const [bedX, bedY] = geom.bed_size_mm;
    const bedThickScene = Math.max(Math.min((sim.spec.bed.plate_thickness_mm ?? 8) * SCALE, 0.14), 0.05);
    const bedGeo = new THREE.BoxGeometry(bedX * SCALE, bedThickScene, bedY * SCALE);

    let bedHeatScore = 0;
    if (viewMode === "sensitivity") {
      const bedSpringScore = getLensScore(memberSensMap["bed_mount_spring"], adjointLens);
      bedHeatScore = bedSpringScore;
      for (const [mid, entry] of Object.entries(memberSensMap)) {
        if (mid.startsWith("bed_arm_") || mid.startsWith("bed_")) {
          const s = getLensScore(entry, adjointLens);
          if (Math.abs(s) > Math.abs(bedHeatScore)) bedHeatScore = s;
        }
      }
    }

    const bedColor = new THREE.Color(0x2a3444);
    const bedEmissive = new THREE.Color(0x000000);
    let bedEmissiveIntensity = 0;
    if (viewMode === "sensitivity") {
      sensitivityColorInto(bedHeatScore, bedColor);
      const absBed = Math.min(1, Math.abs(bedHeatScore));
      if (absBed > 0.15) {
        bedEmissive.copy(bedColor);
        bedEmissiveIntensity = absBed * 0.32;
      }
    } else if (viewMode === "modal") {
      const bedModalScalar = getModalNodeScalar(bedNodeIdEarly);
      stressColorInto(bedModalScalar, bedColor);
      if (bedModalScalar > 0.35) {
        bedEmissive.copy(bedColor);
        bedEmissiveIntensity = (bedModalScalar - 0.25) * 0.32;
      }
    }

    const bedPlateFea = sim.bed_plate_fea ?? null;
    const isBedWarpRenderMode =
      viewMode === "assembly" ||
      viewMode === "fea_stress" ||
      viewMode === "modal" ||
      viewMode === "sensitivity";
    const activeBedWarp = Boolean(showBedWarp && bedPlateFea && isBedWarpRenderMode);

    let bedCompShare = 0;
    let bedSensHasData = false;
    const bedSpringEntry = memberSensMap["bed_mount_spring"];
    if (bedSpringEntry) {
      bedSensHasData = true;
      bedCompShare += bedSpringEntry.compliance_share_pct ?? 0;
    }
    for (const [mid, entry] of Object.entries(memberSensMap)) {
      if (mid !== "bed_mount_spring" && (mid.startsWith("bed_arm_") || mid.startsWith("bed_"))) {
        bedSensHasData = true;
        bedCompShare += entry.compliance_share_pct ?? 0;
      }
    }
    const bedStiffTarget = stiffenById["bed_support"] ?? stiffenById["bed_plate"];
    const bedInspectInfo: InspectedPartInfo = {
      key: "bed_plate",
      name: "Heated Bed Plate",
      subsystem: "bed",
      partGroupId: "bed_plate",
      role: "bed",
      material: sim.spec.bed.plate_material,
      profile: `${sim.spec.bed.plate_thickness_mm}mm plate · ${(
        sim.spec.bed.mount_type ?? "kinematic_3pt"
      ).replace(/_/g, " ")}`,
      complianceSharePct:
        bedStiffTarget?.compliance_share_pct ?? (bedSensHasData ? bedCompShare : undefined),
      heatScore: bedSensHasData ? bedHeatScore : undefined,
      estHzGain: bedStiffTarget?.est_hz_gain,
      whyItHurts: bedStiffTarget?.why_it_hurts ?? bedPlateFea?.summary,
      actionHint:
        bedStiffTarget?.action_hint ??
        (bedPlateFea &&
        (bedPlateFea.first_layer_risk === "high" || bedPlateFea.first_layer_risk === "critical")
          ? "Bed mount & Z-axis support stiffness / thermal constraint"
          : undefined),
      bedFlatnessUm: bedPlateFea?.plate_flatness_um ?? bedPlateFea?.total_flatness_error_um,
      bedTacoUm: bedPlateFea?.taco_buckling_um,
      bedModeHz: bedPlateFea?.plate_first_mode_hz,
      bedRisk: bedPlateFea?.first_layer_risk,
    };

    const bedMat = new THREE.MeshStandardMaterial({
      color: bedColor,
      emissive: bedEmissive,
      emissiveIntensity: bedEmissiveIntensity,
      metalness: viewMode === "sensitivity" ? 0.25 : 0.4,
      roughness: 0.45,
      transparent:
        toolheadPunchIn ||
        activeBedWarp ||
        viewMode === "fea_stress" ||
        viewMode === "modal" ||
        viewMode === "sensitivity",
      opacity: toolheadPunchIn
        ? 0.2
        : activeBedWarp
          ? 0.45
          : viewMode === "sensitivity"
            ? 0.52
            : viewMode === "fea_stress" || viewMode === "modal"
              ? 0.38
              : 0.95,
    });
    const bedMesh = new THREE.Mesh(bedGeo, bedMat);
    const bedBaseCenter = toThree(geom.bed_center_mm, cx, cy);
    bedBaseCenter.y -= bedThickScene * 0.5;
    const bedNodeId = geom.bed_node_id || "bed_surface";
    const bedNodeBase = basePos[bedNodeId];
    const bedVisualOffset = bedNodeBase
      ? bedBaseCenter.clone().sub(bedNodeBase)
      : new THREE.Vector3(0, -bedThickScene * 0.5, 0);

    if (viewMode === "fea_stress" && deformedPos[bedNodeId]) {
      bedMesh.position.copy(deformedPos[bedNodeId]).add(bedVisualOffset);
    } else {
      bedMesh.position.copy(bedBaseCenter);
    }
    if (viewMode === "modal" && bedNodeBase) {
      bedMesh.frustumCulled = false;
      stateRef.current.modalBedMesh = bedMesh;
      stateRef.current.modalBedNodeId = bedNodeId;
      stateRef.current.modalBedOffset.copy(bedVisualOffset);
    }
    tagInspectable(bedMesh, bedInspectInfo);
    addLayered(bedMesh, "bed");

    // Real 2D MITC4 Heated Bed Plate Surface Mesh & 3D Thermal Taco Warp Overlay
    if (bedPlateFea && isBedWarpRenderMode) {
      const nx = Math.max(2, Math.floor(bedPlateFea.grid_nx || 0));
      const ny = Math.max(2, Math.floor(bedPlateFea.grid_ny || 0));
      const totalGridVerts = nx * ny;
      const gx =
        bedPlateFea.grid_x_rel && bedPlateFea.grid_x_rel.length >= nx
          ? bedPlateFea.grid_x_rel
          : Array.from({ length: nx }, (_, i) => i / Math.max(nx - 1, 1) - 0.5);
      const gy =
        bedPlateFea.grid_y_rel && bedPlateFea.grid_y_rel.length >= ny
          ? bedPlateFea.grid_y_rel
          : Array.from({ length: ny }, (_, i) => i / Math.max(ny - 1, 1) - 0.5);
      const zVals =
        bedPlateFea.z_total_um && bedPlateFea.z_total_um.length >= totalGridVerts
          ? bedPlateFea.z_total_um
          : new Array<number>(totalGridVerts).fill(0);

      let gxMin = Infinity,
        gxMax = -Infinity;
      for (let i = 0; i < nx; i++) {
        if (gx[i] < gxMin) gxMin = gx[i];
        if (gx[i] > gxMax) gxMax = gx[i];
      }
      const gxMid = 0.5 * (gxMin + gxMax);
      const gxSpan = Math.max(gxMax - gxMin, 1e-6);

      let gyMin = Infinity,
        gyMax = -Infinity;
      for (let j = 0; j < ny; j++) {
        if (gy[j] < gyMin) gyMin = gy[j];
        if (gy[j] > gyMax) gyMax = gy[j];
      }
      const gyMid = 0.5 * (gyMin + gyMax);
      const gySpan = Math.max(gyMax - gyMin, 1e-6);

      let zMin = Infinity,
        zMax = -Infinity,
        zSum = 0;
      for (let k = 0; k < totalGridVerts; k++) {
        const zv = Number.isFinite(zVals[k]) ? zVals[k] : 0;
        if (zv < zMin) zMin = zv;
        if (zv > zMax) zMax = zv;
        zSum += zv;
      }
      const zMean = zSum / Math.max(totalGridVerts, 1);
      const zSpan = Math.max(zMax - zMin, 1e-6);
      const rawHalfSpan = Math.max(Math.abs(zMax - zMean), Math.abs(zMin - zMean), 1);
      // 100 µm -> ~0.18 scene units, smoothly clamped at 0.42 units so 400 µm stays beneath gantry
      const clampedAmp = Math.min(0.42, Math.max(zSpan > 1 ? 0.035 : 0, (rawHalfSpan / 100) * 0.18));
      const umScale = clampedAmp / rawHalfSpan;
      const baseTopY = bedThickScene * 0.5 + 0.007;
      const warpLiftY = activeBedWarp ? Math.max(0.016, (zMean - zMin) * umScale + 0.014) : 0;

      const positions = new Float32Array(totalGridVerts * 3);
      const colors = new Float32Array(totalGridVerts * 3);
      const warpCol = new THREE.Color();

      for (let iy = 0; iy < ny; iy++) {
        const vCentered = (gy[iy] - gyMid) / gySpan; // [-0.5, +0.5] CAD Y
        const localZ = -vCentered * bedY * SCALE; // CAD +Y -> Three.js -Z
        for (let ix = 0; ix < nx; ix++) {
          const uCentered = (gx[ix] - gxMid) / gxSpan; // [-0.5, +0.5] CAD X
          const localX = uCentered * bedX * SCALE;
          const idx = iy * nx + ix;
          const zv = Number.isFinite(zVals[idx]) ? zVals[idx] : 0;
          const localY = activeBedWarp ? baseTopY + warpLiftY + (zv - zMean) * umScale : baseTopY;

          const o = idx * 3;
          positions[o] = localX;
          positions[o + 1] = localY;
          positions[o + 2] = localZ;

          if (activeBedWarp) {
            const tNorm = zSpan < 3.5 ? 0.42 : (zv - zMin) / zSpan;
            bedWarpColorInto(tNorm, warpCol);
            colors[o] = warpCol.r;
            colors[o + 1] = warpCol.g;
            colors[o + 2] = warpCol.b;
          } else {
            colors[o] = 0.22;
            colors[o + 1] = 0.28;
            colors[o + 2] = 0.36;
          }
        }
      }

      const quadCount = (nx - 1) * (ny - 1);
      const triIndices = new Uint16Array(quadCount * 6);
      const edgeIndices: number[] = [];
      let tIdx = 0;
      for (let iy = 0; iy < ny - 1; iy++) {
        for (let ix = 0; ix < nx - 1; ix++) {
          const a = iy * nx + ix;
          const b = a + 1;
          const c = (iy + 1) * nx + ix + 1;
          const d = (iy + 1) * nx + ix;
          triIndices[tIdx++] = a;
          triIndices[tIdx++] = b;
          triIndices[tIdx++] = c;
          triIndices[tIdx++] = a;
          triIndices[tIdx++] = c;
          triIndices[tIdx++] = d;
        }
      }
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx - 1; ix++) {
          edgeIndices.push(iy * nx + ix, iy * nx + ix + 1);
        }
      }
      for (let iy = 0; iy < ny - 1; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          edgeIndices.push(iy * nx + ix, (iy + 1) * nx + ix);
        }
      }

      const bedSurfGeo = new THREE.BufferGeometry();
      bedSurfGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      bedSurfGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      bedSurfGeo.setIndex(new THREE.BufferAttribute(triIndices, 1));
      bedSurfGeo.computeVertexNormals();

      const bedSurfMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: activeBedWarp ? 0.32 : 0.55,
        metalness: activeBedWarp ? 0.14 : 0.35,
        side: THREE.DoubleSide,
        transparent: !activeBedWarp,
        opacity: activeBedWarp ? 0.94 : 0.28,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      });
      const bedSurfMesh = new THREE.Mesh(bedSurfGeo, bedSurfMat);
      bedSurfMesh.renderOrder = activeBedWarp ? 3 : 1;
      tagInspectable(bedSurfMesh, bedInspectInfo);
      bedMesh.add(bedSurfMesh);

      const bedWireGeo = new THREE.BufferGeometry();
      bedWireGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
      bedWireGeo.setIndex(new THREE.BufferAttribute(new Uint16Array(edgeIndices), 1));
      const bedWireMat = new THREE.LineBasicMaterial({
        color: activeBedWarp ? 0x0f172a : 0x64748b,
        transparent: true,
        opacity: activeBedWarp ? 0.65 : 0.25,
      });
      const bedWireLines = new THREE.LineSegments(bedWireGeo, bedWireMat);
      bedWireLines.renderOrder = activeBedWarp ? 4 : 2;
      bedMesh.add(bedWireLines);

      // Highlight MITC4 bed plate mount constraint pins on warped surface
      if (activeBedWarp && bedPlateFea.mount_points_rel && bedPlateFea.mount_points_rel.length > 0) {
        const pinGeo = new THREE.RingGeometry(0.05, 0.085, 16);
        const pinMat = new THREE.MeshBasicMaterial({
          color: 0xf8fafc,
          side: THREE.DoubleSide,
        });
        for (const [mx, my] of bedPlateFea.mount_points_rel) {
          const uM = (mx - gxMid) / gxSpan;
          const vM = (my - gyMid) / gySpan;
          const pin = new THREE.Mesh(pinGeo, pinMat);
          pin.rotation.x = -Math.PI * 0.5;
          pin.position.set(uM * bedX * SCALE, baseTopY + warpLiftY + 0.015, -vM * bedY * SCALE);
          pin.renderOrder = 5;
          bedMesh.add(pin);
        }
      }
    }

    // 3D Bed Mount CAD Assemblies (all 11 BedMountType variants via dedicated viewport/bedMounts.ts)
    if (
      viewMode === "assembly" ||
      viewMode === "sensitivity" ||
      viewMode === "fea_stress" ||
      viewMode === "modal"
    ) {
      const bedMountType: BedMountType =
        geom.bed_mount_type ?? sim.spec.bed.mount_type ?? "kinematic_3pt";
      const supportPtsThree: THREE.Vector3[] = [];

      if (geom.bed_mount_points_mm && geom.bed_mount_points_mm.length > 0) {
        for (const ptMm of geom.bed_mount_points_mm) {
          supportPtsThree.push(toThree(ptMm, cx, cy));
        }
      } else {
        const [bcx, bcy, bcz] = geom.bed_center_mm;
        const insetX = bedX * 0.375;
        const insetY = bedY * 0.375;
        const mountZ = bcz - (sim.spec.bed.plate_thickness_mm ?? 8) - 8;
        if (isThreePointBedMount(bedMountType)) {
          supportPtsThree.push(
            toThree([bcx - insetX, bcy - insetY, mountZ], cx, cy),
            toThree([bcx + insetX, bcy - insetY, mountZ], cx, cy),
            toThree([bcx, bcy + insetY, mountZ], cx, cy)
          );
        } else {
          supportPtsThree.push(
            toThree([bcx - insetX, bcy - insetY, mountZ], cx, cy),
            toThree([bcx + insetX, bcy - insetY, mountZ], cx, cy),
            toThree([bcx - insetX, bcy + insetY, mountZ], cx, cy),
            toThree([bcx + insetX, bcy + insetY, mountZ], cx, cy)
          );
        }
      }

      if (supportPtsThree.length > 0) {
        const zDriveMode = geom.bed_z_drive ?? sim.spec.bed.z_drive;
        const zArmNodes: Array<{ nodeId: string; pos: THREE.Vector3 }> = [];
        const zArmDispDeltas: Record<string, THREE.Vector3> = {};
        if (sim.spec.architecture === "corexy" && zDriveMode === "leadscrew_triple") {
          for (const nid of ["z_bed_fl", "z_bed_fr", "z_bed_r"]) {
            if (basePos[nid]) {
              zArmNodes.push({ nodeId: nid, pos: basePos[nid].clone() });
              if (viewMode === "fea_stress" && deformedPos[nid]) {
                zArmDispDeltas[nid] = deformedPos[nid].clone().sub(basePos[nid]);
              }
            }
          }
        }

        const bedFrameNodeId =
          (geom.bed_frame_node_id && basePos[geom.bed_frame_node_id]
            ? geom.bed_frame_node_id
            : undefined) ?? (basePos["bed_frame"] ? "bed_frame" : bedNodeId);
        const bedFrameNodeBase = basePos[bedFrameNodeId];

        const bedDispDelta =
          viewMode === "fea_stress" && deformedPos[bedNodeId] && bedNodeBase
            ? deformedPos[bedNodeId].clone().sub(bedNodeBase)
            : new THREE.Vector3(0, 0, 0);
        const frameDispDelta =
          viewMode === "fea_stress" && deformedPos[bedFrameNodeId] && bedFrameNodeBase
            ? deformedPos[bedFrameNodeId].clone().sub(bedFrameNodeBase)
            : bedDispDelta.clone();

        const hasFeaTSubframe = geom.members.some((m) => m.id.startsWith("bed_subframe_"));
        const subframeCenterY =
          typeof geom.bed_subframe_z_mm === "number"
            ? toThree([0, 0, geom.bed_subframe_z_mm], cx, cy).y
            : hasFeaTSubframe
              ? basePos["bed_frame"]?.y
              : undefined;

        const cadGantryAssetsForBed =
          geom.gantry_brackets?.hardware_kit !== "procedural"
            ? (geom.gantry_brackets?.cad_assets ?? null)
            : null;
        const hideProceduralTridentGe5c = Boolean(
          cadGantryAssetsForBed &&
            [
              "trident_bed_arm_left",
              "trident_bed_arm_right",
              "trident_bed_arm_rear",
              "trident_bed_arm",
            ].some((k) => {
              const url = cadGantryAssetsForBed[k]?.visual_glb_url;
              return Boolean(url && cadGlbResolvedCache.has(url));
            })
        );

        const bedMountsResult = buildBedMountsGroup({
          bedMountType,
          zDriveMode,
          architecture: sim.spec.architecture,
          hasFeaTSubframe,
          bedMountAnchorNodes: geom.bed_mount_anchor_nodes,
          subframeCenterY,
          bedFrameNodeId,
          basePositions: basePos,
          deformedPositions: deformedPos,
          supportPtsThree,
          zArmNodes,
          bedBaseCenter,
          bedThickScene,
          bedBottomY: bedBaseCenter.y - bedThickScene * 0.5,
          bedDispDelta,
          frameDispDelta,
          zArmDispDeltas,
          scale: SCALE,
          viewMode,
          toolheadPunchIn,
          useSensBedTint: viewMode === "sensitivity" && Math.abs(bedHeatScore) > 0.15,
          bedColor,
          bedEmissive,
          bedEmissiveIntensity,
          onTagMesh: (mesh) => tagInspectable(mesh, bedInspectInfo),
          hideProceduralTridentGe5c,
        });
        addLayered(bedMountsResult.root, "bed");

        if (viewMode === "modal" && bedNodeBase) {
          stateRef.current.modalBedSubframe = bedMountsResult.subframeGroup;
          stateRef.current.modalBedSubframeBasePos.copy(bedMountsResult.subframeBasePos);
          stateRef.current.modalBedFrameNodeId = bedFrameNodeId;
          if (bedFrameNodeBase) {
            stateRef.current.modalBedSubframeOffset
              .copy(bedMountsResult.subframeBasePos)
              .sub(bedFrameNodeBase);
          } else {
            stateRef.current.modalBedSubframeOffset.set(0, 0, 0);
          }
          stateRef.current.modalBedMountItems = bedMountsResult.mountItems;
          stateRef.current.modalGe5cItems = bedMountsResult.ge5cItems;
        }
      }
    }

    // Subtle undeformed bed plate ghost reference in FEA & Modal modes to visualize bed sway/motion
    if ((viewMode === "fea_stress" || viewMode === "modal") && bedNodeBase) {
      const bedGhostEdges = new THREE.EdgesGeometry(bedGeo);
      const bedGhostMat = new THREE.LineBasicMaterial({
        color: 0x475569,
        transparent: true,
        opacity: 0.35,
      });
      const bedGhost = new THREE.LineSegments(bedGhostEdges, bedGhostMat);
      bedGhost.position.copy(bedBaseCenter);
      addLayered(bedGhost, "bed");
    }

    // Build volume wireframe
    const [bx, by, bz] = geom.build_volume_mm;
    const bvBox = new THREE.BoxGeometry(bx * SCALE, bz * SCALE, by * SCALE);
    const bvEdges = new THREE.EdgesGeometry(bvBox);
    bvBox.dispose();
    const bvLine = new THREE.LineSegments(
      bvEdges,
      new THREE.LineBasicMaterial({
        color: sim.collision.has_collision ? 0xef4444 : 0x38bdf8,
        transparent: true,
        opacity: toolheadPunchIn ? 0.06 : viewMode === "toolpath" ? 0.45 : 0.25,
      })
    );
    const orig = geom.build_origin_mm;
    bvLine.position.copy(toThree([orig[0] + bx * 0.5, orig[1] + by * 0.5, orig[2] + bz * 0.5], cx, cy));
    addLayered(bvLine, "bed");

    // Toolhead carriage, CoG marker sphere, and Nozzle-tip lever-arm assembly
    const thNodeId = geom.toolhead_node_id || "toolhead";
    const cogNodeId = geom.toolhead_cog_node_id || "toolhead_cog";
    const nozNodeId = geom.nozzle_node_id || "nozzle_tip";

    // Ensure CoG and Nozzle Tip positions exist even on legacy/fallback specs
    const thBase = basePos[thNodeId];
    if (thBase) {
      const cogOff = geom.cog_offset_mm ?? sim.spec.toolhead.cog_offset_mm ?? [0, -18, -25];
      const nozOff = geom.nozzle_offset_mm ?? sim.spec.toolhead.nozzle_offset_mm ?? [0, -22, -62];
      const cogDelta = new THREE.Vector3(cogOff[0] * SCALE, cogOff[2] * SCALE, -cogOff[1] * SCALE);
      const nozDelta = new THREE.Vector3(nozOff[0] * SCALE, nozOff[2] * SCALE, -nozOff[1] * SCALE);

      if (!basePos[cogNodeId]) {
        basePos[cogNodeId] = thBase.clone().add(cogDelta);
        deformedPos[cogNodeId] = (deformedPos[thNodeId] ?? thBase).clone().add(cogDelta);
        if (mVecs[thNodeId] && !mVecs[cogNodeId]) {
          mVecs[cogNodeId] = mVecs[thNodeId].clone();
        }
      }
      if (!basePos[nozNodeId]) {
        basePos[nozNodeId] = thBase.clone().add(nozDelta);
        deformedPos[nozNodeId] = (deformedPos[thNodeId] ?? thBase).clone().add(nozDelta);
        if (mVecs[thNodeId] && !mVecs[nozNodeId]) {
          mVecs[nozNodeId] = mVecs[thNodeId].clone();
        }
      }
    }

    const thAnchor = viewMode === "fea_stress" ? deformedPos[thNodeId] : basePos[thNodeId];
    const cogAnchor = viewMode === "fea_stress" ? deformedPos[cogNodeId] : basePos[cogNodeId];
    const nozAnchor = viewMode === "fea_stress" ? deformedPos[nozNodeId] : basePos[nozNodeId];

    const isCogNozMode =
      viewMode === "assembly" ||
      viewMode === "fea_stress" ||
      viewMode === "modal" ||
      viewMode === "sensitivity";

    if (isCogNozMode && thAnchor && cogAnchor && nozAnchor) {
      const thStruct = geom.toolhead_structure;
      const fallbackMountMatId = geom.mount_material ?? sim.spec.toolhead.mount_material ?? "abs_printed";
      const carriageMountMatId =
        thStruct?.carriage_mount_material ??
        sim.spec.toolhead.carriage_mount_material ??
        fallbackMountMatId;
      const bodyMatId =
        thStruct?.body_material ?? sim.spec.toolhead.body_material ?? fallbackMountMatId;
      const hotendMountMatId =
        thStruct?.hotend_mount_material ??
        sim.spec.toolhead.hotend_mount_material ??
        bodyMatId;
      const hotendMountStyle =
        thStruct?.hotend_mount_style ?? sim.spec.toolhead.hotend.mount_style ?? "rigid_4bolt_m3";
      const hotendPresetId =
        thStruct?.hotend_preset_id ?? sim.spec.toolhead.hotend.preset_id ?? null;
      const presetLow = (hotendPresetId || "").toLowerCase();
      const isChubeCompact = presetLow.includes("chube_compact");
      const isChubeHotend =
        hotendMountStyle === "chube_6bolt_m3_18pcd" || presetLow.startsWith("chube_");
      const hotendStiffness =
        thStruct?.hotend_stiffness_n_per_mm ??
        sim.spec.toolhead.hotend.structural_stiffness_n_per_mm ??
        450;

      // Per-part structural thicknesses (clamped to engineering UI ranges)
      const carPlateMm = Math.max(
        2.0,
        Math.min(
          15.0,
          thStruct?.carriage_plate_thickness_mm ??
            sim.spec.toolhead.carriage_plate_thickness_mm ??
            5.0
        )
      );
      const bodyWallMm = Math.max(
        2.0,
        Math.min(
          12.0,
          thStruct?.body_wall_thickness_mm ?? sim.spec.toolhead.body_wall_thickness_mm ?? 4.0
        )
      );
      const hotendClampMm = Math.max(
        3.0,
        Math.min(
          20.0,
          thStruct?.hotend_mount_thickness_mm ??
            sim.spec.toolhead.hotend_mount_thickness_mm ??
            8.0
        )
      );

      const backplateApp = getToolheadMaterialAppearance(carriageMountMatId);
      const bodyApp = getToolheadMaterialAppearance(bodyMatId);
      const clampApp = getToolheadMaterialAppearance(hotendMountMatId);

      // Mode-aware colors & emissive glows for all 3 articulated structural stages
      const mgnBlockColorObj = new THREE.Color(0xa3b1c2);
      const mgnBlockEmissive = new THREE.Color(0x000000);
      let mgnBlockEmissiveInt = 0;

      const backplateColorObj = new THREE.Color(backplateApp.hex);
      const backplateEmissive = new THREE.Color(0x000000);
      let backplateEmissiveInt = 0;

      const bodyColorObj = new THREE.Color(bodyApp.hex);
      const bodyEmissive = new THREE.Color(0x000000);
      let bodyEmissiveInt = 0;

      const clampColorObj = new THREE.Color(clampApp.hex);
      const clampEmissive = new THREE.Color(0x000000);
      let clampEmissiveInt = 0;

      const hotendShellColorObj = new THREE.Color(
        isChubeHotend
          ? 0xb4bfcc
          : hotendMountStyle === "rigid_4bolt_m3"
            ? 0xb91c1c
            : 0xc8d2de
      );
      const hotendShellEmissive = new THREE.Color(0x000000);
      let hotendShellEmissiveInt = 0;

      const heaterBlockColorObj = new THREE.Color(
        sim.spec.toolhead.hotend.block_material.includes("copper") ? 0xd97742 : 0xc4cfdc
      );
      const isHardenedNozzle = sim.spec.toolhead.hotend.nozzle_material === "hardened_steel";
      const nozzleColorObj = new THREE.Color(isHardenedNozzle ? 0x4b5563 : 0xf59e0b);
      const nozzleEmissive = new THREE.Color(isHardenedNozzle ? 0x000000 : 0x92400e);
      let nozzleEmissiveInt = isHardenedNozzle ? 0 : 0.08;

      const isHeatMode = viewMode === "modal" || viewMode === "fea_stress" || viewMode === "sensitivity";

      // 3-way physical compliance split: MGN rail bearings vs Backplate elastic bending vs Body elastic flex
      const stageStiffnesses = thStruct?.stage_stiffnesses_n_per_mm;
      const kRailStage = stageStiffnesses?.rail_carriage_n_per_mm;
      const kPlateStage = stageStiffnesses?.backplate_only_n_per_mm;
      const kCarStage = stageStiffnesses?.carriage_mount_n_per_mm ?? 400;
      const kBodyStage = stageStiffnesses?.body_n_per_mm ?? 400;
      let stageRailFrac = 0;
      let stagePlateFrac = 0.5;
      let stageBodyFrac = 0.5;
      if (
        kRailStage != null &&
        Number.isFinite(kRailStage) &&
        kRailStage > 0 &&
        kPlateStage != null &&
        Number.isFinite(kPlateStage) &&
        kPlateStage > 0
      ) {
        const cRail = 1 / Math.max(kRailStage, 1);
        const cPlate = 1 / Math.max(kPlateStage, 1);
        const cBody = 1 / Math.max(kBodyStage, 1);
        const cTot = cRail + cPlate + cBody;
        stageRailFrac = cRail / cTot;
        stagePlateFrac = cPlate / cTot; // No artificial floor: stiff 5mm Al drops to ~2% and stays visibly flat!
        stageBodyFrac = cBody / cTot;
      } else if (
        kRailStage != null &&
        Number.isFinite(kRailStage) &&
        kRailStage > 0 &&
        (kPlateStage == null || kPlateStage <= 0)
      ) {
        // Self-contained CAD toolheads bolt directly to the MGN carriage (no separate backplate):
        // split compliance strictly between MGN rail carriage bearing pitch and SLM/CAD body flex!
        const cRail = 1 / Math.max(kRailStage, 1);
        const cBody = 1 / Math.max(kBodyStage, 1);
        const cTot = cRail + cBody;
        stageRailFrac = cRail / cTot;
        stagePlateFrac = 0;
        stageBodyFrac = cBody / cTot;
      } else {
        const cCar = 1 / Math.max(kCarStage, 1);
        const cBody = 1 / Math.max(kBodyStage, 1);
        stageRailFrac = 0;
        stagePlateFrac = cCar / (cCar + cBody);
        stageBodyFrac = 1 - stagePlateFrac;
      }

      if (viewMode === "sensitivity") {
        const thMountEntry =
          memberSensMap["toolhead_mount"] ?? memberSensMap["toolhead_cog_spring"];
        const nozStemEntry =
          memberSensMap["nozzle_stem"] ?? memberSensMap["nozzle_stem_spring"];
        const lumpedMap = sim.sensitivity?.lumped_mass_sensitivities;
        const thMassEntry =
          lumpedMap?.["toolhead_cog"] ?? lumpedMap?.[cogNodeId] ?? lumpedMap?.[thNodeId];

        const mountScore = getLensScore(thMountEntry, adjointLens);
        const stemScore = getLensScore(nozStemEntry, adjointLens);
        const cogMassScore = thMassEntry
          ? getLensScore(thMassEntry, adjointLens)
          : adjointLens === "mass"
            ? getLensScore(thMountEntry, "mass")
            : 0;

        sensitivityColorInto(mountScore, mgnBlockColorObj);
        sensitivityColorInto(mountScore, backplateColorObj);
        const absMount = Math.min(1, Math.abs(mountScore));
        if (absMount > 0.15) {
          backplateEmissive.copy(backplateColorObj);
          backplateEmissiveInt = absMount * 0.45;
          mgnBlockEmissive.copy(mgnBlockColorObj);
          mgnBlockEmissiveInt = absMount * 0.35;
        }

        sensitivityColorInto(cogMassScore, bodyColorObj);
        const absCog = Math.min(1, Math.abs(cogMassScore));
        if (absCog > 0.12) {
          bodyEmissive.copy(bodyColorObj);
          bodyEmissiveInt = absCog * 0.42;
        }

        sensitivityColorInto(stemScore, clampColorObj);
        sensitivityColorInto(stemScore, hotendShellColorObj);
        sensitivityColorInto(stemScore, heaterBlockColorObj);
        const absStem = Math.min(1, Math.abs(stemScore));
        if (absStem > 0.15) {
          clampEmissive.copy(clampColorObj);
          clampEmissiveInt = absStem * 0.45;
          hotendShellEmissive.copy(hotendShellColorObj);
          hotendShellEmissiveInt = absStem * 0.48;
          sensitivityColorInto(stemScore, nozzleColorObj);
          nozzleEmissive.copy(nozzleColorObj);
          nozzleEmissiveInt = absStem * 0.48;
        } else {
          nozzleColorObj.set(0x64748b);
          nozzleEmissive.set(0x000000);
          nozzleEmissiveInt = 0;
        }
      } else if (viewMode === "modal") {
        const thScalar = getModalNodeScalar(thNodeId);
        const cogScalar = getModalNodeScalar(cogNodeId);
        const nozScalar = getModalNodeScalar(nozNodeId);
        // Weight backplate modal color by its true elastic bending share (+ subtle rail-roll cue)
        // so a rock-solid Aluminum backplate stays cool while a soft ABS body glows warm!
        const plateColorWeight = Math.min(1, stagePlateFrac + stageRailFrac * 0.25);
        const plateColorScalar = thScalar + (cogScalar - thScalar) * plateColorWeight;
        const s2 = 0.5 * (cogScalar + nozScalar);

        stressColorInto(thScalar, mgnBlockColorObj);
        if (thScalar > 0.35) {
          mgnBlockEmissive.copy(mgnBlockColorObj);
          mgnBlockEmissiveInt = (thScalar - 0.25) * 0.38;
        }

        stressColorInto(plateColorScalar, backplateColorObj);
        if (plateColorScalar > 0.35) {
          backplateEmissive.copy(backplateColorObj);
          backplateEmissiveInt = (plateColorScalar - 0.25) * 0.42;
        }

        stressColorInto(cogScalar, bodyColorObj);
        if (cogScalar > 0.3) {
          bodyEmissive.copy(bodyColorObj);
          bodyEmissiveInt = (cogScalar - 0.2) * 0.4;
        }

        stressColorInto(s2, clampColorObj);
        stressColorInto(s2, hotendShellColorObj);
        stressColorInto(nozScalar, heaterBlockColorObj);
        if (s2 > 0.35) {
          clampEmissive.copy(clampColorObj);
          clampEmissiveInt = (s2 - 0.25) * 0.42;
          hotendShellEmissive.copy(hotendShellColorObj);
          hotendShellEmissiveInt = (s2 - 0.25) * 0.48;
        }

        stressColorInto(nozScalar, nozzleColorObj);
        nozzleEmissive.copy(nozzleColorObj);
        nozzleEmissiveInt = 0.22 * activeColorScale + nozScalar * 0.52;
      } else if (viewMode === "fea_stress") {
        const mountStress =
          stressMap["toolhead_mount"] ?? stressMap["toolhead_cog_spring"] ?? 0.35;
        const stemStress =
          stressMap["nozzle_stem"] ?? stressMap["nozzle_stem_spring"] ?? mountStress * 0.8;
        stressColorInto(mountStress * 0.7, mgnBlockColorObj);
        stressColorInto(mountStress, backplateColorObj);
        stressColorInto(0.5 * (mountStress + stemStress), bodyColorObj);
        stressColorInto(stemStress, clampColorObj);
        stressColorInto(stemStress, hotendShellColorObj);
        stressColorInto(stemStress, heaterBlockColorObj);
      }

      // Pre-compute toolhead inspection metadata
      const thMountEntry =
        memberSensMap["toolhead_mount"] ?? memberSensMap["toolhead_cog_spring"];
      const nozStemEntry =
        memberSensMap["nozzle_stem"] ?? memberSensMap["nozzle_stem_spring"];
      const lumpedMapInspect = sim.sensitivity?.lumped_mass_sensitivities;
      const thMassEntryInspect =
        lumpedMapInspect?.["toolhead_cog"] ??
        lumpedMapInspect?.[cogNodeId] ??
        lumpedMapInspect?.[thNodeId];
      const thMountStress =
        memberStressById["toolhead_mount"] ?? memberStressById["toolhead_cog_spring"];
      const nozStemStress =
        memberStressById["nozzle_stem"] ?? memberStressById["nozzle_stem_spring"];
      const thMountStiff = stiffenById["toolhead_mount"] ?? stiffenById["toolhead"];
      const thMassLight =
        lightenById["toolhead_assembly"] ?? lightenById["toolhead_cog"] ?? lightenById["toolhead"];
      const thSubShare = sim.sensitivity?.subsystem_breakdown?.toolhead?.compliance_share_pct;

      const liveBodyMassG = thStruct?.toolhead_body_mass_g ?? sim.spec.toolhead.total_mass_g;
      const liveAssembledMassG =
        thStruct?.assembled_toolhead_mass_g ??
        liveBodyMassG + (thStruct?.hotend_mass_g ?? sim.spec.toolhead.hotend.mass_g ?? 45);
      const liveCogOffsetMm = thStruct?.effective_cog_offset_mm ?? sim.spec.toolhead.cog_offset_mm;
      const liveRailCarriageK =
        stageStiffnesses?.rail_carriage_n_per_mm ??
        stageStiffnesses?.carriage_mount_n_per_mm ??
        sim.spec.toolhead.internal_stiffness_n_per_mm ??
        450;
      const liveCarriageK =
        stageStiffnesses?.carriage_mount_n_per_mm ??
        stageStiffnesses?.rail_carriage_n_per_mm ??
        sim.spec.toolhead.internal_stiffness_n_per_mm ??
        450;
      const liveBodyK = stageStiffnesses?.body_n_per_mm;
      const liveHotendK = stageStiffnesses?.hotend_total_n_per_mm ?? hotendStiffness;
      const isSelfContainedCadInspect = Boolean(thStruct?.cad_toolhead_self_contained);

      const thStaticParts = sim.static_fea.toolhead_parts ?? [];
      const railCarPart = thStaticParts.find((p) => p.id === "rail_carriage");
      const backplatePart = thStaticParts.find((p) => p.id === "carriage_backplate");
      const activeThModalParts =
        viewMode === "modal"
          ? (sim.modal_fea.modes[
              Math.min(selectedModeIdx, Math.max(0, sim.modal_fea.modes.length - 1))
            ]?.toolhead_part_flex ?? [])
          : [];
      const railCarModalPart = activeThModalParts.find((p) => p.id === "rail_carriage");
      const backplateModalPart = activeThModalParts.find((p) => p.id === "carriage_backplate");

      const carriageInspectInfo: InspectedPartInfo = {
        key: "toolhead_carriage",
        toolheadPartKey: "th_part_rail_carriage",
        name: isSelfContainedCadInspect
          ? "X-Carriage MGN Block (Direct CAD Mount)"
          : "X-Carriage MGN Block & Backplate",
        subsystem: "toolhead",
        partGroupId: "toolhead_mount",
        role: "toolhead",
        material: isSelfContainedCadInspect
          ? (railCarPart?.material ?? "MGN Linear Carriage")
          : `${carriageMountMatId} (${carPlateMm.toFixed(1)}mm)`,
        profile: isSelfContainedCadInspect
          ? `MGN Carriage · ${Math.round(liveRailCarriageK).toLocaleString()} N/mm · Direct CAD Bolt-On`
          : `${backplateApp.shortLabel} · ${carPlateMm.toFixed(1)}mm plate · ${Math.round(liveCarriageK).toLocaleString()} N/mm`,
        complianceSharePct:
          railCarPart?.compliance_share_pct ??
          thMountStiff?.compliance_share_pct ??
          thMountEntry?.compliance_share_pct ??
          thSubShare,
        localFlexUm: railCarPart?.local_flex_um,
        nodeDispUm: railCarPart?.total_disp_um,
        bracketTwistMrad:
          railCarPart && railCarPart.twist_mrad > 0 ? railCarPart.twist_mrad : undefined,
        partStiffnessNPerMm: railCarPart?.stiffness_n_per_mm ?? liveRailCarriageK,
        unitMassG: railCarPart && railCarPart.mass_g > 0 ? railCarPart.mass_g : undefined,
        modalFlexPct: railCarModalPart?.modal_flex_pct,
        kineticSharePct: railCarModalPart?.kinetic_share_pct,
        partSource: railCarPart?.source,
        isStructural: true,
        heatScore: !railCarPart && thMountEntry ? getLensScore(thMountEntry, adjointLens) : undefined,
        stressMpa: railCarPart?.stress_mpa ?? thMountStress?.von_mises_mpa,
        yieldMpa: railCarPart?.yield_mpa ?? thMountStress?.yield_mpa,
        estHzGain: !railCarPart ? thMountStiff?.est_hz_gain : undefined,
        hzPer100g: thMassEntryInspect?.hz_per_100g,
        whyItHurts: railCarPart?.why_it_hurts ?? thMountStiff?.why_it_hurts,
        actionHint: railCarPart?.action_hint ?? thMountStiff?.action_hint,
      };
      const mountStrutInspectInfo: InspectedPartInfo = {
        ...carriageInspectInfo,
        key: "toolhead_mount",
        toolheadPartKey: "th_part_carriage_backplate",
        name: `X-Carriage Backplate (${backplateApp.shortLabel} · ${carPlateMm.toFixed(1)}mm)`,
        material: backplatePart?.material ?? carriageInspectInfo.material,
        complianceSharePct:
          backplatePart?.compliance_share_pct ?? carriageInspectInfo.complianceSharePct,
        localFlexUm: backplatePart?.local_flex_um ?? carriageInspectInfo.localFlexUm,
        nodeDispUm: backplatePart?.total_disp_um ?? carriageInspectInfo.nodeDispUm,
        bracketTwistMrad:
          backplatePart && backplatePart.twist_mrad > 0
            ? backplatePart.twist_mrad
            : carriageInspectInfo.bracketTwistMrad,
        partStiffnessNPerMm:
          backplatePart?.stiffness_n_per_mm ?? liveCarriageK,
        unitMassG:
          backplatePart && backplatePart.mass_g > 0
            ? backplatePart.mass_g
            : carriageInspectInfo.unitMassG,
        modalFlexPct: backplateModalPart?.modal_flex_pct ?? carriageInspectInfo.modalFlexPct,
        kineticSharePct:
          backplateModalPart?.kinetic_share_pct ?? carriageInspectInfo.kineticSharePct,
        partSource: backplatePart?.source ?? carriageInspectInfo.partSource,
        stressMpa: backplatePart?.stress_mpa ?? thMountStress?.von_mises_mpa,
        yieldMpa: backplatePart?.yield_mpa ?? thMountStress?.yield_mpa,
        whyItHurts: backplatePart?.why_it_hurts ?? carriageInspectInfo.whyItHurts,
        actionHint: backplatePart?.action_hint ?? carriageInspectInfo.actionHint,
      };
      const hotendStyleShort =
        isChubeCompact
          ? "Chube 4× M3 Ti Shell (16PCD)"
          : isChubeHotend
            ? "Chube 6× M3 Ti Shell (18PCD)"
            : hotendMountStyle === "dragon_4bolt_m25"
              ? "Dragon 4× M2.5 Standoffs"
              : hotendMountStyle === "groove_mount"
                ? "V6 Groove Mount"
                : "4× M3 Rigid Flange";
      const nozStemInspectInfo: InspectedPartInfo = {
        key: "nozzle_stem",
        toolheadPartKey: "th_part_hotend_neck",
        name: `${sim.spec.toolhead.hotend.name || "Hotend Assembly"} (${
          thStruct?.cad_hotend_braced ? "Braced CAD" : hotendStyleShort
        })`,
        subsystem: "toolhead",
        partGroupId: "toolhead_mount",
        role: "toolhead",
        material: isSelfContainedCadInspect
          ? `${thStruct?.cad_hotend_braced ? "Braced Ti CAD · " : "CAD Mount · "}${sim.spec.toolhead.hotend.heatbreak_material}`
          : `${clampApp.shortLabel} ${hotendClampMm.toFixed(1)}mm clamp · ${sim.spec.toolhead.hotend.heatbreak_material}`,
        profile: `${Math.round(liveHotendK).toLocaleString()} N/mm · ${
          isSelfContainedCadInspect
            ? thStruct?.cad_hotend_braced
              ? "Bottom Ti Brace"
              : "Direct CAD Mount"
            : `Clamp ${hotendClampMm.toFixed(1)}mm`
        } · Drop Z ${Math.round(Math.abs(sim.spec.toolhead.nozzle_offset_mm?.[2] ?? 62))} mm`,
        complianceSharePct: nozStemEntry?.compliance_share_pct ?? thMountStiff?.compliance_share_pct,
        heatScore: nozStemEntry ? getLensScore(nozStemEntry, adjointLens) : undefined,
        stressMpa: nozStemStress?.von_mises_mpa ?? thMountStress?.von_mises_mpa,
        yieldMpa: nozStemStress?.yield_mpa ?? thMountStress?.yield_mpa,
        estHzGain: thMountStiff?.est_hz_gain,
        whyItHurts: thMountStiff?.why_it_hurts,
        actionHint: thMountStiff?.action_hint,
      };
      const cogInspectInfo: InspectedPartInfo = {
        key: "toolhead_cog",
        toolheadPartKey: "th_part_toolhead_chassis",
        name:
          thMassLight?.label ??
          (isSelfContainedCadInspect
            ? `${sim.spec.toolhead.name || "Toolhead Body"} (CAD Monoblock)`
            : `Toolhead Body / Extruder (${bodyApp.shortLabel} · ${bodyWallMm.toFixed(1)}mm)`),
        subsystem: "toolhead",
        partGroupId: "toolhead_assembly",
        role: "toolhead",
        material: isSelfContainedCadInspect
          ? `${bodyApp.shortLabel} CAD Monoblock · ${Math.round(liveBodyMassG)} g body (${Math.round(liveAssembledMassG)} g total)`
          : `${bodyApp.shortLabel} · ${bodyWallMm.toFixed(1)}mm wall · ${Math.round(liveBodyMassG)} g`,
        profile: `${
          liveBodyK && liveBodyK > 0
            ? `${Math.round(liveBodyK).toLocaleString()} N/mm · `
            : !isSelfContainedCadInspect
              ? `Wall ${bodyWallMm.toFixed(1)}mm · `
              : ""
        }CoG Y/Z: ${Math.round(Math.abs(liveCogOffsetMm?.[1] ?? 18))}/${Math.round(Math.abs(liveCogOffsetMm?.[2] ?? 25))} mm`,
        complianceSharePct: thSubShare,
        heatScore: thMassEntryInspect ? getLensScore(thMassEntryInspect, adjointLens) : undefined,
        hzPer100g: thMassLight?.hz_per_100g ?? thMassEntryInspect?.hz_per_100g,
        whyItHurts: thMassLight?.why_it_hurts,
        actionHint:
          thMassLight?.action_hint ??
          (liveAssembledMassG > 235
            ? "Moving toolhead inertia limits XY acceleration and input-shaper frequency"
            : undefined),
      };
      const nozzleInspectInfo: InspectedPartInfo = {
        ...nozStemInspectInfo,
        key: "nozzle_tip",
        toolheadPartKey: "th_part_heater_nozzle",
        name: `Hotend Nozzle (${sim.spec.toolhead.hotend.nozzle_diameter_mm}mm · ${Math.round(liveHotendK).toLocaleString()} N/mm)`,
      };

      // =====================================================================
      // EXACT MECHANICAL REFERENCE DIMENSIONS (CAD Z-up -> Three.js Y-up, -Y_cad -> +Z_three)
      // =====================================================================
      const isDeltaArch = geom.architecture === "delta";
      const xGantryBeam = geom.members.find((m) => m.id === "x_gantry_l" || m.id === "x_gantry_r");
      const beamDepthMm = xGantryBeam ? Math.max(xGantryBeam.width_mm, 6) : 20;
      const beamHeightMm = xGantryBeam ? Math.max(xGantryBeam.height_mm, 6) : 20;
      const beamHalfZ = 0.5 * beamDepthMm * SCALE; // half depth in CAD Y (Three.js Z)
      const beamHalfY = 0.5 * beamHeightMm * SCALE; // half height in CAD Z (Three.js Y)

      const lrTool = geom.linear_rails;
      const xRailMountTool: XRailMountType =
        lrTool?.x_rail_mount ??
        sim.spec.gantry.x_rail_mount ??
        (sim.spec.gantry.dual_x_rails ? "dual_top_bottom" : "front");
      const xRailProfTool = lrTool?.x_rail_profile ?? sim.spec.gantry.x_rail_profile ?? "mgn12_rail";
      const isMgn9Tool = xRailProfTool.includes("mgn9");
      const isMgn15Tool = xRailProfTool.includes("mgn15");
      const railWidthTool =
        (lrTool?.x_rail_width_mm ?? (isMgn9Tool ? 9.0 : isMgn15Tool ? 15.0 : 12.0)) * SCALE;
      const railThickTool =
        (lrTool?.x_rail_height_mm ?? (isMgn9Tool ? 6.5 : isMgn15Tool ? 10.0 : 8.0)) * SCALE;

      // HIWIN MGN12H / MGN9H / MGN15H authentic datasheet carriage dimensions (ZERO beam clipping!)
      const carLenX = (isMgn9Tool ? 39.9 : isMgn15Tool ? 58.8 : 45.4) * SCALE;
      const carWidth = (isMgn9Tool ? 20.0 : isMgn15Tool ? 32.0 : 27.0) * SCALE;
      const carClear = (isMgn9Tool ? 2.0 : isMgn15Tool ? 4.0 : 3.0) * SCALE;
      const carThick = (isMgn9Tool ? 8.0 : isMgn15Tool ? 12.0 : 10.0) * SCALE;
      const carTotalH = carClear + carThick; // 13.0 mm MGN12H, 10.0 mm MGN9H, 16.0 mm MGN15H
      const carCenterOff = carClear + carThick * 0.5; // 8.0 mm MGN12H, 6.0 mm MGN9H, 10.0 mm MGN15H
      const wiperLen = (isMgn9Tool ? 4.4 : isMgn15Tool ? 6.4 : 5.2) * SCALE;
      const steelBodyLen = carLenX - 2 * wiperLen;
      const boltSpanX = (isMgn9Tool ? 16.0 : isMgn15Tool ? 25.0 : 20.0) * SCALE;
      const boltSpanW = (isMgn9Tool ? 15.0 : isMgn15Tool ? 25.0 : 20.0) * SCALE;

      const baseTh = basePos[thNodeId] ?? thAnchor;
      const baseCog = basePos[cogNodeId] ?? cogAnchor;
      const baseNoz = basePos[nozNodeId] ?? nozAnchor;
      const nozRelY = baseNoz.y - baseTh.y; // negative (mm below X-beam)

      const cachedHotendGlb = hotendVisualGlbUrl
        ? (cadGlbResolvedCache.get(hotendVisualGlbUrl) ?? null)
        : null;
      const hotendGlbBounds = hotendVisualGlbUrl
        ? cadGlbBoundsCache.get(hotendVisualGlbUrl)
        : undefined;
      const cachedToolheadGlb = toolheadVisualGlbUrl
        ? (cadGlbResolvedCache.get(toolheadVisualGlbUrl) ?? null)
        : null;
      const cachedCarriageMountGlb = carriageMountVisualGlbUrl
        ? (cadGlbResolvedCache.get(carriageMountVisualGlbUrl) ?? null)
        : null;
      const toolheadGlbBounds = toolheadVisualGlbUrl
        ? cadGlbBoundsCache.get(toolheadVisualGlbUrl)
        : undefined;

      const toolheadGlbLoaded = Boolean(cachedToolheadGlb);
      const isStealthBurnerToolhead =
        toolheadGlbLoaded &&
        ((sim.spec.toolhead.preset_id || "").toLowerCase().includes("stealthburner") ||
          (toolheadVisualGlbUrl || "").toLowerCase().includes("stealthburner"));
      const activeToolheadSeSummary =
        thStruct?.cad_superelements_active?.find((se) => se.category === "toolheads") ?? null;
      // CAD Port 1 (hotend mount) comes from the backend: the active superelement summary, or the
      // toolhead manifest datums published as toolhead_visual_ports_mm for every CAD toolhead.
      const cadToolheadPorts = thStruct?.toolhead_visual_ports_mm ?? null;
      const rawCadToolheadPort1Mm: [number, number, number] | null = !toolheadGlbLoaded
        ? null
        : activeToolheadSeSummary?.port1_mm && activeToolheadSeSummary.port1_mm.length === 3
          ? ([
              activeToolheadSeSummary.port1_mm[0],
              activeToolheadSeSummary.port1_mm[1],
              activeToolheadSeSummary.port1_mm[2],
            ] as [number, number, number])
          : cadToolheadPorts?.port1_mm
            ? ([...cadToolheadPorts.port1_mm] as [number, number, number])
            : null;
      const isCadSelfContainedToolhead = toolheadGlbLoaded && !isDeltaArch && xRailMountTool === "front";
      // CAD toolheads carried on a TOP-mounted X rail (VzBot Vz-Printhead on MGN9H): Port 0 is the
      // carriage block's top face, directly above the X-beam axis (beam half-height + carriage height).
      const isCadTopMountToolhead =
        toolheadGlbLoaded && !isDeltaArch && xRailMountTool === "top" && rawCadToolheadPort1Mm != null;

      let hotendLen = Math.max(Math.min(Math.abs(nozRelY) * 0.72, 0.56), 0.34);
      if (cachedHotendGlb && hotendGlbBounds && !hotendGlbBounds.isEmpty()) {
        const glbTipDrop =
          hotendGlbBounds.min.y < -0.05
            ? -hotendGlbBounds.min.y
            : hotendGlbBounds.max.y - hotendGlbBounds.min.y;
        if (Number.isFinite(glbTipDrop) && glbTipDrop > 0.1) {
          hotendLen = Math.max(0.28, Math.min(1.1, glbTipDrop));
        }
      } else if (rawCadToolheadPort1Mm) {
        const nominalHotendMm =
          thStruct?.hotend_overall_length_mm ?? sim.spec.toolhead.hotend.overall_length_mm ?? 62;
        hotendLen = Math.max(0.28, Math.min(1.1, nominalHotendMm * SCALE));
      }

      // Toolheads that re-seat the hotend on a fixed nozzle datum (manifest `hotend_seat`): the Voron
      // StealthBurner swaps its printed hotend mount beneath Clockwork 2 so standard hotends put the
      // nozzle tip on the cooling-duct datum, while longer hotends butt against CW2 and protrude below.
      const hotendSeat = cadToolheadPorts?.hotend_seat ?? null;
      const cadToolheadPort1Mm: [number, number, number] | null =
        rawCadToolheadPort1Mm && hotendSeat
          ? ([
              rawCadToolheadPort1Mm[0],
              rawCadToolheadPort1Mm[1],
              Math.min(
                hotendSeat.port1_z_max_mm ?? Number.POSITIVE_INFINITY,
                hotendSeat.nozzle_datum_z_mm + hotendLen / SCALE
              ),
            ] as [number, number, number])
          : rawCadToolheadPort1Mm;
      const cadPort1Three = cadToolheadPort1Mm
        ? new THREE.Vector3(
            cadToolheadPort1Mm[0] * SCALE,
            cadToolheadPort1Mm[2] * SCALE,
            -cadToolheadPort1Mm[1] * SCALE
          )
        : null;
      const collarYRelToTh = nozRelY + hotendLen;

      const hotendGlbLoaded = Boolean(cachedHotendGlb);
      const hotendGlbTopAbovePort =
        hotendGlbLoaded && hotendGlbBounds && !hotendGlbBounds.isEmpty() && hotendGlbBounds.min.y < -0.05
          ? Math.max(0, hotendGlbBounds.max.y)
          : 0;
      const hotendGlbHalfX =
        hotendGlbLoaded && hotendGlbBounds && !hotendGlbBounds.isEmpty()
          ? Math.max(Math.abs(hotendGlbBounds.min.x), Math.abs(hotendGlbBounds.max.x))
          : 0;
      const hotendGlbRearZ =
        hotendGlbLoaded && hotendGlbBounds && !hotendGlbBounds.isEmpty()
          ? Math.max(0, -hotendGlbBounds.min.z)
          : 0;
      // Keep the procedural clamp collar seated cleanly AT or ABOVE topY (y = 0 in cogGroup)
      // when a real CAD hotend GLB is loaded so it never swallows the hotend's top cooling windows/screws.
      const clampBotY = hotendGlbLoaded ? Math.max(0, hotendGlbTopAbovePort) : 0;

      // Backplate front face Z coordinate (relative to X-beam centerline) for each x_rail_mount
      const plateThick = carPlateMm * SCALE; // User-tunable 2..15 mm X-carriage backplate
      const clampH = hotendClampMm * SCALE; // User-tunable 3..20 mm hotend mount collar/clamp height
      const plateW = Math.max(0.48, carLenX + 0.054); // >= 48 mm wide, always clears MGN9/12/15 wipers cleanly
      const plateH = 0.38; // 38 mm tall (extended if needed to support hotend mount)
      let backplateFrontZ = 0;
      if (!isDeltaArch) {
        if (isCadSelfContainedToolhead) {
          // Self-contained CAD toolheads (e.g., Microwaved Bowden SLM) bolt directly onto the MGN carriage face
          backplateFrontZ = beamHalfZ + carTotalH;
        } else if (xRailMountTool === "front") {
          backplateFrontZ = beamHalfZ + carTotalH + plateThick; // clears MGN carriage even at 15 mm!
        } else {
          const plateInnerZ = Math.max(beamHalfZ + 0.03, carWidth * 0.5 + 0.006);
          backplateFrontZ = plateInnerZ + plateThick; // clears BOTH beam front & top/bot carriage!
        }
      }

      // On top/bottom/dual_top_bottom mounts with a CAD toolhead, clear any rear flange protrusion behind Port 0
      const cadToolheadBackClearZ =
        !isDeltaArch &&
        !isCadSelfContainedToolhead &&
        !isCadTopMountToolhead &&
        cadPort1Three &&
        toolheadGlbBounds &&
        !toolheadGlbBounds.isEmpty() &&
        toolheadGlbBounds.min.z < -0.002
          ? -toolheadGlbBounds.min.z + 0.004
          : 0;

      // Compute exact rest positions for Stage 2 (Hotend Mount Collar / Port 1) and Stage 3 (Nozzle Tip).
      // When a self-contained CAD toolhead GLB is loaded with an exact CAD Port 1 datum (e.g., Microwaved
      // Port 0 = MGN12H carriage bolt face, Port 1 = hotend crown mount at [0, -9.76, +30.50] mm),
      // lock Port 0 flush onto the MGN carriage and place Stage 2 / Stage 3 directly at Port 1!
      const baseNozRelZ = baseNoz.z - baseTh.z;
      const targetHotendRelZ = cadPort1Three && !isDeltaArch
        ? backplateFrontZ + cadToolheadBackClearZ + cadPort1Three.z
        : isDeltaArch
          ? baseNozRelZ
          : Math.max(baseNozRelZ, backplateFrontZ + Math.max(0.16, hotendGlbRearZ + 0.025));
      const rearBridgeZ = isDeltaArch ? 0 : -(targetHotendRelZ - backplateFrontZ);

      // CAD Port 0 (carriage bolt face) relative to the X-beam toolhead node, in Three.js coordinates
      const cadPort0LocalInTh = isCadTopMountToolhead
        ? new THREE.Vector3(0, beamHalfY + carTotalH, 0)
        : new THREE.Vector3(0, 0, backplateFrontZ + cadToolheadBackClearZ);
      const stage2RestPos = cadPort1Three && !isDeltaArch
        ? new THREE.Vector3(
            baseTh.x + cadPort0LocalInTh.x + cadPort1Three.x,
            baseTh.y + cadPort0LocalInTh.y + cadPort1Three.y,
            baseTh.z + cadPort0LocalInTh.z + cadPort1Three.z
          )
        : new THREE.Vector3(
            baseNoz.x,
            baseNoz.y + hotendLen,
            baseTh.z + targetHotendRelZ
          );
      const stage3RestPos = cadPort1Three && !isDeltaArch
        ? new THREE.Vector3(stage2RestPos.x, stage2RestPos.y - hotendLen, stage2RestPos.z)
        : new THREE.Vector3(baseNoz.x, baseNoz.y, baseTh.z + targetHotendRelZ);
      const stage2Offset = stage2RestPos.clone().sub(baseCog);
      const stage3Offset = stage3RestPos.clone().sub(baseNoz);

      // Shared mechanical hardware materials
      const mgnBlockMat = new THREE.MeshStandardMaterial({
        color: mgnBlockColorObj,
        emissive: mgnBlockEmissive,
        emissiveIntensity: mgnBlockEmissiveInt,
        metalness: isHeatMode ? 0.35 : 0.86,
        roughness: isHeatMode ? 0.38 : 0.22,
      });
      const darkScrewMat = new THREE.MeshStandardMaterial({
        color: 0x1f2937,
        metalness: 0.78,
        roughness: 0.34,
      });
      const boltHeadMat = new THREE.MeshStandardMaterial({
        color: 0xe2e8f0,
        metalness: 0.92,
        roughness: 0.16,
      });
      const backplateMat = new THREE.MeshStandardMaterial({
        color: backplateColorObj,
        emissive: backplateEmissive,
        emissiveIntensity: backplateEmissiveInt,
        metalness: isHeatMode ? 0.3 : backplateApp.metalness,
        roughness: isHeatMode ? 0.36 : backplateApp.roughness,
      });

      // =====================================================================
      // STAGE 1A: MGN Carriage Block(s) on Exact Rail Face (or Hex Delta Effector) at thAnchor
      // =====================================================================
      const thGroup = new THREE.Group();
      const railShoeGroup = new THREE.Group();
      const backplateGroup = new THREE.Group();
      const isModalSubdiv = viewMode === "modal";

      const m3SocketGeo = new THREE.CylinderGeometry(0.018, 0.018, 0.018, 8);

      if (isDeltaArch) {
        // Delta architecture: Hexagonal CNC/CF Delta Effector Platform centered at thAnchor
        const effRadius = 0.32;
        const effThick = Math.max(0.035, carPlateMm * SCALE);
        const effPlate = new THREE.Mesh(
          new THREE.CylinderGeometry(effRadius, effRadius, effThick, 6, isModalSubdiv ? 2 : 1),
          backplateMat
        );
        tagInspectable(effPlate, mountStrutInspectInfo);
        backplateGroup.add(effPlate);

        // Central stainless bearing/bore collar
        const effHub = new THREE.Mesh(
          new THREE.CylinderGeometry(0.145, 0.145, effThick + 0.014, 18, isModalSubdiv ? 2 : 1),
          mgnBlockMat
        );
        tagInspectable(effHub, carriageInspectInfo);
        backplateGroup.add(effHub);

        // 3 pairs of ball-joint clevis bosses at 120 deg toward delta arm endpoints
        const clevisGeo = isModalSubdiv
          ? new THREE.BoxGeometry(0.11, 0.05, 0.075, 2, 2, 2)
          : new THREE.BoxGeometry(0.11, 0.05, 0.075);
        const ballGeo = new THREE.SphereGeometry(0.028, 10, 10);
        for (let i = 0; i < 3; i++) {
          const ang = (i / 3) * Math.PI * 2 + Math.PI / 6;
          for (const side of [-1, 1]) {
            const tang = ang + Math.PI * 0.5;
            const cxOff = Math.cos(ang) * (effRadius - 0.02) + Math.cos(tang) * side * 0.095;
            const czOff = Math.sin(ang) * (effRadius - 0.02) + Math.sin(tang) * side * 0.095;
            const clevis = new THREE.Mesh(clevisGeo, backplateMat);
            clevis.position.set(cxOff, 0, czOff);
            clevis.rotation.y = -ang;
            backplateGroup.add(clevis);
            const ball = new THREE.Mesh(ballGeo, boltHeadMat);
            ball.position.set(
              cxOff + Math.cos(ang) * 0.045,
              0,
              czOff + Math.sin(ang) * 0.045
            );
            thGroup.add(ball);
          }
        }
      } else {
        // CoreXY & Cartesian Bedslinger: HIWIN MGN Carriage Block(s) flush on exact X-rail face
        const wiperMat = new THREE.MeshStandardMaterial({
          color: isHeatMode ? mgnBlockColorObj : 0x15803d,
          emissive: mgnBlockEmissive,
          emissiveIntensity: mgnBlockEmissiveInt * 0.8,
          metalness: 0.16,
          roughness: 0.52,
        });
        const m3BossGeo = new THREE.CylinderGeometry(0.019, 0.019, 0.012, 10);
        const railPadMat =
          viewMode !== "assembly"
            ? new THREE.MeshStandardMaterial({
                color: isHeatMode ? mgnBlockColorObj : 0x64748b,
                metalness: 0.72,
                roughness: 0.34,
                transparent: true,
                opacity: 0.82,
              })
            : null;

        const xCarVis = geom.carriage_visuals?.x ?? null;
        const cachedXCarGlb =
          xCarVis?.visual_glb_url
            ? (cadGlbResolvedCache.get(xCarVis.visual_glb_url) ?? null)
            : null;

        const addMgnCarriage = (face: "front" | "top" | "bottom") => {
          const isFrontFace = face === "front";
          const ySign = face === "top" ? 1 : -1;

          if (cachedXCarGlb && xCarVis) {
            const port1Off = xCarVis.port1_z_mm * SCALE;
            const carOriginOff = carTotalH - port1Off;
            const isXCarPerPartHeat = viewMode === "fea_stress" || viewMode === "modal";
            const xCarModeObj =
              viewMode === "modal"
                ? sim.modal_fea.modes[
                    Math.min(selectedModeIdx, Math.max(0, sim.modal_fea.modes.length - 1))
                  ]
                : undefined;
            const xCarPartFields =
              viewMode === "modal" ? xCarModeObj?.mode_part_fields : sim.static_fea.part_fields;
            const matchedXCarField = isXCarPerPartHeat
              ? resolveIntraPartField({
                  partFields: xCarPartFields,
                  candidateKeys: [
                    "x_carriage",
                    "carriage_x",
                    "rail_carriage_x",
                    "mgn_carriage_x",
                    xCarVis.asset_id,
                  ],
                  assetId: xCarVis.asset_id,
                })
              : null;
            const preparedXCarField = matchedXCarField
              ? prepareIntraPartField(matchedXCarField.field, viewMode === "modal")
              : null;
            const xCarVertexColorFn = isXCarPerPartHeat
              ? createIntraPartVertexColorFn({
                  isStructural: true,
                  baseHeat01: 0.45,
                  isModalMode: viewMode === "modal",
                  defaultStage: "chassis",
                  preparedField: preparedXCarField,
                  port0Mm: [0, 0, 0],
                  port1Mm: [0, 0, xCarVis.port1_z_mm],
                })
              : undefined;
            const xCarInspectInfo: InspectedPartInfo = {
              ...carriageInspectInfo,
              stressMpa: matchedXCarField?.field.max_stress_mpa ?? carriageInspectInfo.stressMpa,
              localFlexUm: matchedXCarField?.field.max_flex_um ?? carriageInspectInfo.localFlexUm,
              cadAssetId: xCarVis.asset_id,
              cadGlbUrl: xCarVis.visual_glb_url,
              partFieldKey: matchedXCarField?.key ?? "x_carriage",
              cadPort0Mm: [0, 0, 0],
              cadPort1Mm: [0, 0, xCarVis.port1_z_mm],
            };
            const carClone = cloneCachedCadGlb(cachedXCarGlb, {
              isHeatMode,
              heatColor: mgnBlockColorObj,
              heatEmissive: mgnBlockEmissive,
              heatEmissiveIntensity: mgnBlockEmissiveInt,
              inspectInfo: xCarInspectInfo,
              tagInspectable,
              resolveSubmesh: xCarVertexColorFn
                ? () => ({
                    vertexColorFn: xCarVertexColorFn,
                  })
                : undefined,
            });
            if (face === "top") {
              carClone.rotation.x = -Math.PI * 0.5;
              carClone.position.set(0, beamHalfY + carOriginOff, 0);
            } else if (face === "bottom") {
              carClone.rotation.x = Math.PI * 0.5;
              carClone.position.set(0, -(beamHalfY + carOriginOff), 0);
            } else {
              carClone.position.set(0, 0, beamHalfZ + carOriginOff);
            }
            carClone.scale.setScalar(CAD_M_TO_THREE);
            carClone.name = `cad_x_carriage_${xCarVis.asset_id}_${face}`;
            thGroup.add(carClone);
          } else {
            const bodyGeo = isFrontFace
              ? new THREE.BoxGeometry(steelBodyLen, carWidth, carThick)
              : new THREE.BoxGeometry(steelBodyLen, carThick, carWidth);
            const wiperGeo = isFrontFace
              ? new THREE.BoxGeometry(wiperLen, carWidth - 0.008, carThick - 0.006)
              : new THREE.BoxGeometry(wiperLen, carThick - 0.006, carWidth - 0.008);

            const cx = 0;
            const cy = isFrontFace ? 0 : ySign * (beamHalfY + carCenterOff);
            const cz = isFrontFace ? beamHalfZ + carCenterOff : 0;

            // Brushed stainless steel central carriage block
            const steelBlock = new THREE.Mesh(bodyGeo, mgnBlockMat);
            steelBlock.position.set(cx, cy, cz);
            tagInspectable(steelBlock, carriageInspectInfo);
            thGroup.add(steelBlock);

            // Left & right authentic HIWIN dark-green wiper end-caps
            for (const sx of [-1, 1]) {
              const wiper = new THREE.Mesh(wiperGeo, wiperMat);
              wiper.position.set(sx * (steelBodyLen * 0.5 + wiperLen * 0.5), cy, cz);
              tagInspectable(wiper, carriageInspectInfo);
              thGroup.add(wiper);
            }

            // 4x dark metallic M3 mounting screw bosses on the carriage mounting face
            for (const sx of [-0.5, 0.5]) {
              for (const sw of [-0.5, 0.5]) {
                const boss = new THREE.Mesh(m3BossGeo, darkScrewMat);
                if (isFrontFace) {
                  boss.rotation.x = Math.PI * 0.5;
                  boss.position.set(sx * boltSpanX, sw * boltSpanW, beamHalfZ + carTotalH + 0.002);
                } else {
                  boss.position.set(
                    sx * boltSpanX,
                    ySign * (beamHalfY + carTotalH + 0.002),
                    sw * boltSpanW
                  );
                }
                thGroup.add(boss);
              }
            }
          }

          // In FEA/Modal/Sensitivity (where static full rail is hidden so beam bends cleanly),
          // add a compact local rail-shoe pad under the carriage so it rides flush on the deformed beam!
          if (railPadMat) {
            const padGeo = isFrontFace
              ? new THREE.BoxGeometry(carLenX + 0.14, railWidthTool, railThickTool)
              : new THREE.BoxGeometry(carLenX + 0.14, railThickTool, railWidthTool);
            const pad = new THREE.Mesh(padGeo, railPadMat);
            if (isFrontFace) {
              pad.position.set(0, 0, beamHalfZ + railThickTool * 0.5);
            } else {
              pad.position.set(0, ySign * (beamHalfY + railThickTool * 0.5), 0);
            }
            railShoeGroup.add(pad);
          }
        };

        if (xRailMountTool === "front") {
          addMgnCarriage("front");
        } else if (xRailMountTool === "top") {
          addMgnCarriage("top");
        } else if (xRailMountTool === "bottom") {
          addMgnCarriage("bottom");
        } else {
          // dual_top_bottom: TWO MGN carriage blocks, one on top rail & one on bottom rail!
          addMgnCarriage("top");
          addMgnCarriage("bottom");
        }

        // =====================================================================
        // STAGE 1B: X-Carriage Backplate (flush on MGN carriage face, ZERO beam/rail overlap!)
        // =====================================================================
        const beltTabGeo = isModalSubdiv
          ? new THREE.BoxGeometry(0.088, 0.15, 0.044, 2, 4, 2)
          : new THREE.BoxGeometry(0.088, 0.15, 0.044);
        const beltClampCapGeo = new THREE.BoxGeometry(0.068, 0.12, 0.018);
        const addBeltClampTabs = (zMid: number, yMid: number) => {
          for (const sx of [-1, 1]) {
            const tab = new THREE.Mesh(beltTabGeo, backplateMat);
            tab.position.set(sx * (plateW * 0.5 + 0.042), yMid, zMid);
            tagInspectable(tab, mountStrutInspectInfo);
            backplateGroup.add(tab);

            const cap = new THREE.Mesh(beltClampCapGeo, darkScrewMat);
            cap.position.set(sx * (plateW * 0.5 + 0.044), yMid, zMid + 0.026);
            backplateGroup.add(cap);

            for (const sy of [-0.036, 0.036]) {
              const screw = new THREE.Mesh(m3SocketGeo, boltHeadMat);
              screw.rotation.x = Math.PI * 0.5;
              screw.position.set(sx * (plateW * 0.5 + 0.044), yMid + sy, zMid + 0.038);
              backplateGroup.add(screw);
            }
          }
        };

        const effCollarRelY = stage2RestPos.y - baseTh.y;
        const backplateBotMinY = Math.min(-beamHalfY - 0.09, effCollarRelY - 0.015);
        const backplateTopMinY = Math.max(
          beamHalfY + 0.09,
          plateH * 0.5,
          effCollarRelY + (cadPort1Three ? 0.06 : clampBotY + clampH + 0.02)
        );

        if (cachedCarriageMountGlb && xRailMountTool === "front" && !isDeltaArch) {
          // Real 3D CAD Siboor / Voron Lightweight CNC 6061-T6 X-Carriage mounted flush to MGN12H face
          const bpStaticParts = sim.static_fea.toolhead_parts ?? [];
          const bpModeObj =
            viewMode === "modal"
              ? sim.modal_fea.modes[
                  Math.min(selectedModeIdx, Math.max(0, sim.modal_fea.modes.length - 1))
                ]
              : undefined;
          const bpModalParts = bpModeObj?.toolhead_part_flex;
          const isBpPerPartHeat = viewMode === "fea_stress" || viewMode === "modal";
          const bpCadMeta = thStruct?.cad_superelements_active?.find(
            (s) => s.id === "carriage_mount" || s.id === "x_carriage_mount"
          );
          const bpCadAssetId = bpCadMeta?.asset_id ?? "carriage_mount";
          const matchedBpField = isBpPerPartHeat
            ? resolveIntraPartField({
                partFields:
                  viewMode === "modal" ? bpModeObj?.mode_part_fields : sim.static_fea.part_fields,
                legacyToolheadFields:
                  viewMode === "modal"
                    ? bpModeObj?.toolhead_mode_fields
                    : sim.static_fea.toolhead_part_fields,
                candidateKeys: [
                  "carriage_mount",
                  "x_carriage_mount",
                  "toolhead_backplate",
                  "toolhead_mount",
                ],
                assetId: bpCadAssetId,
              })
            : null;
          const preparedBpField = matchedBpField
            ? prepareIntraPartField(matchedBpField.field, viewMode === "modal")
            : null;
          const bpResolved = resolveToolheadPartVisual({
            stage: "backplate",
            meshName: "siboor_cnc_carriage_body",
            staticParts: bpStaticParts,
            modalParts: bpModalParts,
            isModalMode: viewMode === "modal",
            isHeatMode: isBpPerPartHeat,
            fallbackInspect: mountStrutInspectInfo,
          });
          const bpInspectWithCad: InspectedPartInfo = {
            ...bpResolved.inspectInfo,
            cadAssetId: bpCadAssetId,
            cadGlbUrl: carriageMountVisualGlbUrl ?? undefined,
            partFieldKey: matchedBpField?.key ?? "carriage_mount",
            cadPort0Mm: [0, 0, 0],
            cadPort1Mm: [0, -14, 0],
          };
          const cadCarriage = cloneCachedCadGlb(cachedCarriageMountGlb, {
            isHeatMode,
            heatColor: isBpPerPartHeat ? bpResolved.heatColor : backplateColorObj,
            heatEmissive: isBpPerPartHeat ? bpResolved.heatEmissive : backplateEmissive,
            heatEmissiveIntensity: isBpPerPartHeat
              ? bpResolved.heatEmissiveIntensity
              : backplateEmissiveInt,
            inspectInfo: bpInspectWithCad,
            tagInspectable,
            resolveSubmesh: (meshName, centerCadMm) => {
              const stage = classifyToolheadSubmeshStage(meshName, "chassis");
              const effStage = stage === "chassis" ? "backplate" : stage;
              const rv = resolveToolheadPartVisual({
                stage: effStage,
                meshName,
                centerCadMm,
                defaultStage: "chassis",
                staticParts: bpStaticParts,
                modalParts: bpModalParts,
                isModalMode: viewMode === "modal",
                isHeatMode: isBpPerPartHeat,
                fallbackInspect: mountStrutInspectInfo,
              });
              const subInspect: InspectedPartInfo = {
                ...rv.inspectInfo,
                cadAssetId: bpInspectWithCad.cadAssetId,
                cadGlbUrl: bpInspectWithCad.cadGlbUrl,
                partFieldKey: bpInspectWithCad.partFieldKey,
                cadPort0Mm: bpInspectWithCad.cadPort0Mm,
                cadPort1Mm: bpInspectWithCad.cadPort1Mm,
              };
              return isBpPerPartHeat
                ? {
                    heatColor: rv.heatColor,
                    heatEmissive: rv.heatEmissive,
                    heatEmissiveIntensity: rv.heatEmissiveIntensity,
                    inspectInfo: subInspect,
                    vertexColorFn: createIntraPartVertexColorFn({
                      isStructural: rv.inspectInfo.isStructural ?? true,
                      baseHeat01: rv.heatScore01,
                      isModalMode: viewMode === "modal",
                      defaultStage: "chassis",
                      preparedField: preparedBpField,
                      port0Mm: [0, 0, 0],
                      port1Mm: [0, -14, 0],
                    }),
                  }
                : { inspectInfo: subInspect };
            },
          });
          cadCarriage.scale.setScalar(CAD_M_TO_THREE);
          cadCarriage.rotation.x = -Math.PI * 0.5;
          cadCarriage.position.set(0, 0, beamHalfZ + carTotalH);
          if (toolheadPunchIn && toolheadExplode) {
            applyCadSubmeshExplode(cadCarriage, "chassis");
          }
          backplateGroup.add(cadCarriage);
        } else if (isCadSelfContainedToolhead || isCadTopMountToolhead) {
          // Self-contained CAD toolhead GLB mounts directly to the MGN carriage; omit generic procedural backplate
        } else if (xRailMountTool === "front") {
          const zRear = beamHalfZ + carTotalH;
          const zCenter = zRear + plateThick * 0.5;
          const yBot = Math.min(-plateH * 0.5, backplateBotMinY);
          const yTop = backplateTopMinY;
          const hFront = yTop - yBot;
          const mainPlate = new THREE.Mesh(
            isModalSubdiv
              ? new THREE.BoxGeometry(plateW, hFront, plateThick, 8, 12, 2)
              : new THREE.BoxGeometry(plateW, hFront, plateThick),
            backplateMat
          );
          mainPlate.position.set(0, 0.5 * (yTop + yBot), zCenter);
          tagInspectable(mainPlate, mountStrutInspectInfo);
          backplateGroup.add(mainPlate);

          // 4x stainless M3 socket-head mounting bolts into MGN carriage
          for (const sx of [-0.5, 0.5]) {
            for (const sw of [-0.5, 0.5]) {
              const bolt = new THREE.Mesh(m3SocketGeo, boltHeadMat);
              bolt.rotation.x = Math.PI * 0.5;
              bolt.position.set(sx * boltSpanX, sw * boltSpanW, backplateFrontZ + 0.008);
              backplateGroup.add(bolt);
            }
          }
          addBeltClampTabs(zCenter - 0.004, 0);
        } else {
          const plateInnerZ = backplateFrontZ - plateThick;
          const zPlateCenter = plateInnerZ + plateThick * 0.5;
          const topFlangeY0 = beamHalfY + carTotalH;
          const flangeDepthZ = backplateFrontZ + carWidth * 0.5;
          const flangeCenterZ = 0.5 * (backplateFrontZ - carWidth * 0.5);

          const addHorizFlange = (ySign: 1 | -1) => {
            const flange = new THREE.Mesh(
              isModalSubdiv
                ? new THREE.BoxGeometry(plateW, plateThick, flangeDepthZ, 6, 2, 10)
                : new THREE.BoxGeometry(plateW, plateThick, flangeDepthZ),
              backplateMat
            );
            flange.position.set(0, ySign * (topFlangeY0 + plateThick * 0.5), flangeCenterZ);
            tagInspectable(flange, mountStrutInspectInfo);
            backplateGroup.add(flange);

            // 4x M3 mounting bolts through flange into MGN carriage
            for (const sx of [-0.5, 0.5]) {
              for (const sw of [-0.5, 0.5]) {
                const bolt = new THREE.Mesh(m3SocketGeo, boltHeadMat);
                bolt.position.set(
                  sx * boltSpanX,
                  ySign * (topFlangeY0 + plateThick + 0.008),
                  sw * boltSpanW
                );
                backplateGroup.add(bolt);
              }
            }

            // Side stiffening cheeks positioned strictly OUTSIDE the MGN carriage X-width and IN FRONT of the X-beam
            const cheekH = 0.095;
            const cheekThickX = 0.024;
            const cheekRearZ = Math.min(beamHalfZ + 0.008, plateInnerZ - 0.02);
            const cheekDepth = Math.max(plateInnerZ - cheekRearZ, 0.024);
            const cheekGeo = isModalSubdiv
              ? new THREE.BoxGeometry(cheekThickX, cheekH, cheekDepth, 2, 4, 6)
              : new THREE.BoxGeometry(cheekThickX, cheekH, cheekDepth);
            for (const sx of [-1, 1]) {
              const cheek = new THREE.Mesh(cheekGeo, backplateMat);
              cheek.position.set(
                sx * (plateW * 0.5 - cheekThickX * 0.5),
                ySign * (topFlangeY0 - cheekH * 0.5),
                cheekRearZ + cheekDepth * 0.5
              );
              backplateGroup.add(cheek);
            }
          };

          let frontYTop = backplateTopMinY;
          let frontYBot = backplateBotMinY;

          if (xRailMountTool === "top" || xRailMountTool === "dual_top_bottom") {
            addHorizFlange(1);
            frontYTop = Math.max(frontYTop, topFlangeY0 + plateThick);
          }
          if (xRailMountTool === "bottom" || xRailMountTool === "dual_top_bottom") {
            addHorizFlange(-1);
            frontYBot = Math.min(frontYBot, -(topFlangeY0 + plateThick));
          }

          const frontDropH = frontYTop - frontYBot;
          const frontDropPlate = new THREE.Mesh(
            isModalSubdiv
              ? new THREE.BoxGeometry(plateW, frontDropH, plateThick, 8, 10, 2)
              : new THREE.BoxGeometry(plateW, frontDropH, plateThick),
            backplateMat
          );
          frontDropPlate.position.set(0, 0.5 * (frontYTop + frontYBot), zPlateCenter);
          tagInspectable(frontDropPlate, mountStrutInspectInfo);
          backplateGroup.add(frontDropPlate);

          addBeltClampTabs(zPlateCenter - 0.004, 0);
        }
      }

      // MGN ball-raceway contact line relative to the X-beam axis node: the carriage block rolls
      // about this line, in the static FEA view and in the modal animation alike.
      const railPivotLocal = new THREE.Vector3();
      if (!isDeltaArch) {
        if (xRailMountTool === "front") {
          railPivotLocal.set(0, 0, beamHalfZ + railThickTool * 0.5);
        } else if (xRailMountTool === "top") {
          railPivotLocal.set(0, beamHalfY + railThickTool * 0.5, 0);
        } else if (xRailMountTool === "bottom") {
          railPivotLocal.set(0, -(beamHalfY + railThickTool * 0.5), 0);
        }
      }

      // Static FEA view (Pitfall 4C-3): roll the carriage block by the solver's own rotations so
      // the block and whatever is bolted to its face move as one body. Without rotations in the
      // result (older backend) the block stays square as before.
      const staticExploded = toolheadPunchIn && toolheadExplode;
      const staticRotBeam =
        viewMode === "fea_stress" && !isDeltaArch
          ? staticRotationToThree(activeNodalRotations?.[thNodeId], feaScale)
          : null;
      const staticRotJunction =
        viewMode === "fea_stress" && !isDeltaArch
          ? staticRotationToThree(
              activeNodalRotations?.[geom.toolhead_junction_node_id || cogNodeId],
              feaScale
            )
          : null;
      const staticCarriagePose =
        staticRotBeam && staticRotJunction
          ? computeStaticCarriagePose({
              thAnchor,
              rotBeam: staticRotBeam,
              rotJunction: staticRotJunction,
              railFrac: stageRailFrac,
              railPivotLocal,
              maxAngleRad: 0.34,
            })
          : null;

      thGroup.position.copy(thAnchor);
      if (staticCarriagePose) {
        thGroup.position.copy(staticCarriagePose.carriageOrigin);
        thGroup.quaternion.copy(staticCarriagePose.carriageQuat);
      }
      addLayered(thGroup, "toolhead");
      if (railShoeGroup.children.length > 0) {
        railShoeGroup.position.copy(thAnchor);
        if (staticCarriagePose) {
          railShoeGroup.quaternion.copy(staticCarriagePose.beamQuat);
        }
        addLayered(railShoeGroup, "toolhead");
      }

      // Compute Stage 1 FEA rotation quaternion (rest -> deformed th -> cog vector)
      const stage1FeaQuat = new THREE.Quaternion();
      if (viewMode === "fea_stress" && basePos[thNodeId] && basePos[cogNodeId]) {
        const cv0 = new THREE.Vector3().subVectors(basePos[cogNodeId], basePos[thNodeId]);
        const cv1 = new THREE.Vector3().subVectors(cogAnchor, thAnchor);
        if (cv0.lengthSq() > 1e-6 && cv1.lengthSq() > 1e-6) {
          stage1FeaQuat.setFromUnitVectors(cv0.normalize(), cv1.normalize());
          const qAng = 2 * Math.acos(Math.min(1, Math.abs(stage1FeaQuat.w)));
          if (qAng > 0.34) {
            stage1FeaQuat.slerp(new THREE.Quaternion(), 1 - 0.34 / qAng);
          }
        }
      }

      backplateGroup.position.copy(thAnchor);
      if (staticCarriagePose) {
        // The backplate is bolted flat on the carriage block: same pose, no wedge between them
        backplateGroup.position.copy(staticCarriagePose.carriageOrigin);
        backplateGroup.quaternion.copy(staticCarriagePose.carriageQuat);
      } else if (viewMode === "fea_stress") {
        backplateGroup.quaternion.identity().slerp(stage1FeaQuat, 0.4);
      }
      addLayered(backplateGroup, "toolhead");

      // =====================================================================
      // STAGE 2: Realistic Direct-Drive Extruder + Open-Cage Shroud + Dual Cooling Ducts + Hotend Clamp
      // Local origin (0, 0, 0) = bottom center of Hotend Mount Collar (directly above hotend!).
      // Center front below y = 0 is 100% OPEN so the ENTIRE hotend is clearly visible!
      // =====================================================================
      const cogGroup = new THREE.Group();
      const isDirectDrive = sim.spec.toolhead.extruder.type !== "bowden";
      const isCpapToolhead =
        (sim.spec.toolhead.preset_id || "").toLowerCase().includes("cpap") ||
        (sim.spec.toolhead.hotend.part_cooling_cfm ?? 0) >= 16;
      const extWidth = 0.32 + (bodyWallMm - 4.0) * 0.012; // Scales visibly with body_wall_thickness_mm

      const activeStaticThParts = sim.static_fea.toolhead_parts ?? [];
      const activeModeObj =
        viewMode === "modal"
          ? sim.modal_fea.modes[Math.min(selectedModeIdx, Math.max(0, sim.modal_fea.modes.length - 1))]
          : undefined;
      const activeModalThParts = activeModeObj?.toolhead_part_flex;
      const isToolheadPerPartHeat = viewMode === "fea_stress" || viewMode === "modal";
      const activeModePartFields =
        viewMode === "modal" ? activeModeObj?.mode_part_fields : sim.static_fea.part_fields;
      const activeLegacyThFields =
        viewMode === "modal"
          ? activeModeObj?.toolhead_mode_fields
          : sim.static_fea.toolhead_part_fields;
      const thCadSeMeta = thStruct?.cad_superelements_active?.find(
        (s) => s.id === "toolhead_mount"
      );
      const hotendCadSeMeta = thStruct?.cad_superelements_active?.find(
        (s) => s.id === "nozzle_stem"
      );
      const matchedToolheadField = isToolheadPerPartHeat
        ? resolveIntraPartField({
            partFields: activeModePartFields,
            legacyToolheadFields: activeLegacyThFields,
            candidateKeys: ["toolhead_mount", "toolhead", sim.spec.toolhead.preset_id],
            assetId: thCadSeMeta?.asset_id,
          })
        : null;
      const preparedToolheadField = matchedToolheadField
        ? prepareIntraPartField(matchedToolheadField.field, viewMode === "modal")
        : null;
      const matchedHotendField = isToolheadPerPartHeat
        ? resolveIntraPartField({
            partFields: activeModePartFields,
            legacyToolheadFields: activeLegacyThFields,
            candidateKeys: ["nozzle_stem", "hotend", sim.spec.toolhead.hotend.preset_id],
            assetId: hotendCadSeMeta?.asset_id,
          })
        : null;
      const preparedHotendField = matchedHotendField
        ? prepareIntraPartField(matchedHotendField.field, viewMode === "modal")
        : null;

      const resolvedChassisVis = resolveToolheadPartVisual({
        stage: "chassis",
        staticParts: activeStaticThParts,
        modalParts: activeModalThParts,
        isModalMode: viewMode === "modal",
        isHeatMode: isToolheadPerPartHeat,
        fallbackInspect: cogInspectInfo,
      });
      const resolvedHotendNeckVis = resolveToolheadPartVisual({
        stage: "hotend_neck",
        staticParts: activeStaticThParts,
        modalParts: activeModalThParts,
        isModalMode: viewMode === "modal",
        isHeatMode: isToolheadPerPartHeat,
        fallbackInspect: nozStemInspectInfo,
      });
      const resolvedHeaterNozVis = resolveToolheadPartVisual({
        stage: "heater_nozzle",
        staticParts: activeStaticThParts,
        modalParts: activeModalThParts,
        isModalMode: viewMode === "modal",
        isHeatMode: isToolheadPerPartHeat,
        fallbackInspect: nozzleInspectInfo,
      });

      if (cachedToolheadGlb) {
        // Real 3D CAD Toolhead GLB (PrintSim SI meters Z-up -> Three.js Y-up via Rx(-90 deg) * 10.0)
        // Port 0 = MGN carriage bolt face at local (0, 0, 0); Port 1 = hotend top crown at cadPort1Three.
        const thCadAssetId =
          thCadSeMeta?.asset_id ?? sim.spec.toolhead.preset_id ?? "toolhead_mount";
        const thInspectWithCad: InspectedPartInfo = {
          ...resolvedChassisVis.inspectInfo,
          cadAssetId: thCadAssetId,
          cadGlbUrl: toolheadVisualGlbUrl ?? undefined,
          partFieldKey: matchedToolheadField?.key ?? "toolhead_mount",
          cadPort0Mm: [0, 0, 0],
          cadPort1Mm: cadToolheadPort1Mm ?? [0, -22, 0],
        };
        const cadToolhead = cloneCachedCadGlb(cachedToolheadGlb, {
          isHeatMode,
          heatColor: isToolheadPerPartHeat ? resolvedChassisVis.heatColor : bodyColorObj,
          heatEmissive: isToolheadPerPartHeat ? resolvedChassisVis.heatEmissive : bodyEmissive,
          heatEmissiveIntensity: isToolheadPerPartHeat
            ? resolvedChassisVis.heatEmissiveIntensity
            : bodyEmissiveInt,
          inspectInfo: thInspectWithCad,
          tagInspectable,
          resolveSubmesh: (meshName, centerCadMm) => {
            const stage = classifyToolheadSubmeshStage(meshName, "chassis");
            const rv = resolveToolheadPartVisual({
              stage,
              meshName,
              centerCadMm,
              defaultStage: "chassis",
              staticParts: activeStaticThParts,
              modalParts: activeModalThParts,
              isModalMode: viewMode === "modal",
              isHeatMode: isToolheadPerPartHeat,
              fallbackInspect: cogInspectInfo,
            });
            const subInspect: InspectedPartInfo = {
              ...rv.inspectInfo,
              cadAssetId: thCadAssetId,
              cadGlbUrl: toolheadVisualGlbUrl ?? undefined,
              partFieldKey: matchedToolheadField?.key ?? "toolhead_mount",
              cadPort0Mm: [0, 0, 0],
              cadPort1Mm: cadToolheadPort1Mm ?? [0, -22, 0],
            };
            return isToolheadPerPartHeat
              ? {
                  heatColor: rv.heatColor,
                  heatEmissive: rv.heatEmissive,
                  heatEmissiveIntensity: rv.heatEmissiveIntensity,
                  inspectInfo: subInspect,
                  vertexColorFn: createIntraPartVertexColorFn({
                    isStructural: rv.inspectInfo.isStructural ?? true,
                    baseHeat01: rv.heatScore01,
                    isModalMode: viewMode === "modal",
                    defaultStage: "chassis",
                    preparedField: preparedToolheadField,
                    port0Mm: [0, 0, 0],
                    port1Mm: cadToolheadPort1Mm ?? [0, -22, 0],
                  }),
                }
              : { inspectInfo: subInspect };
          },
        });
        cadToolhead.scale.setScalar(CAD_M_TO_THREE);
        cadToolhead.rotation.x = -Math.PI * 0.5;
        const hideBottomBrace =
          thStruct?.use_hotend_bottom_brace === false ||
          sim.spec.toolhead.use_hotend_bottom_brace === false ||
          !thStruct?.cad_hotend_brace_available;
        const activeShieldMode = thStruct?.nozzle_shield_mode ?? "microwaved";
        const hideMbtShield =
          !thStruct?.nozzle_shield_options?.includes("microwaved") ||
          activeShieldMode !== "microwaved";
        if (hideBottomBrace || hideMbtShield || (isStealthBurnerToolhead && cachedCarriageMountGlb)) {
          cadToolhead.traverse((obj) => {
            const nm = (obj.name || "").toLowerCase();
            if (
              hideBottomBrace &&
              (nm === "hotend_brace" ||
                nm === "fastener_11" ||
                nm === "fastener_12" ||
                nm === "fastener_13")
            ) {
              obj.visible = false;
            }
            if (hideMbtShield && (nm === "mbt_shield" || nm === "fastener_19")) {
              obj.visible = false;
            }
            if (isStealthBurnerToolhead && cachedCarriageMountGlb) {
              // Hide printed ABS rear X-carriage halves AND their leftover M3 heatsets/screws
              // (CAD Y > -15.5 mm, Z < +28 mm) when the real CNC 6061-T6 X-carriage CAD is mounted
              if (nm === "sb_body_58" || nm === "sb_body_59" || nm === "sb_body_61") {
                obj.visible = false;
              } else if (nm.startsWith("sb_hw") && obj instanceof THREE.Mesh && obj.geometry) {
                if (!obj.geometry.boundingBox) obj.geometry.computeBoundingBox();
                const bb = obj.geometry.boundingBox;
                if (bb) {
                  const cy = 0.5 * (bb.min.y + bb.max.y);
                  const cz = 0.5 * (bb.min.z + bb.max.z);
                  if (cy > -0.0155 && cz < 0.028) {
                    obj.visible = false;
                  }
                }
              }
            }
          });
        }
        if (cadPort1Three) {
          // cogGroup origin IS Port 1 (hotend top mount), so shifting by -cadPort1Three keeps Port 1
          // concentric with the hotend (on CoreXY/Cartesian AND Delta) and locks Port 0 flush to MGN12H!
          cadToolhead.position.set(-cadPort1Three.x, -cadPort1Three.y, -cadPort1Three.z);
        } else {
          let thPosY = -collarYRelToTh;
          let thPosZ = isDeltaArch ? 0 : rearBridgeZ;
          if (toolheadGlbBounds && !toolheadGlbBounds.isEmpty()) {
            if (toolheadGlbBounds.min.y < -0.05) {
              thPosY = Math.max(-collarYRelToTh, -hotendLen + 0.04 - toolheadGlbBounds.min.y);
            } else {
              thPosY = -toolheadGlbBounds.min.y;
            }
            thPosZ = isDeltaArch
              ? -0.5 * (toolheadGlbBounds.min.z + toolheadGlbBounds.max.z)
              : rearBridgeZ + Math.max(0, -toolheadGlbBounds.min.z);
          }
          cadToolhead.position.set(0, thPosY, thPosZ);
        }
        if (toolheadPunchIn && toolheadExplode) {
          applyCadSubmeshExplode(cadToolhead, "chassis");
        }
        cogGroup.add(cadToolhead);
      } else {
        const bodyMat = new THREE.MeshStandardMaterial({
          color: bodyColorObj,
          emissive: bodyEmissive,
          emissiveIntensity: bodyEmissiveInt,
          metalness: isHeatMode ? 0.28 : bodyApp.metalness,
          roughness: isHeatMode ? 0.38 : bodyApp.roughness,
        });
        const clampMat = new THREE.MeshStandardMaterial({
          color: clampColorObj,
          emissive: clampEmissive,
          emissiveIntensity: clampEmissiveInt,
          metalness: isHeatMode ? 0.3 : clampApp.metalness,
          roughness: isHeatMode ? 0.36 : clampApp.roughness,
        });
        const accentTrimColor = isHeatMode
          ? bodyColorObj
          : bodyMatId === "abs_printed"
            ? new THREE.Color(0xdc2626) // Authentic Voron-red accent strip on charcoal ABS
            : new THREE.Color(0x475569);
        const accentTrimMat = new THREE.MeshStandardMaterial({
          color: accentTrimColor,
          emissive: bodyEmissive,
          emissiveIntensity: bodyEmissiveInt * 0.7,
          metalness: isHeatMode ? 0.25 : 0.2,
          roughness: 0.42,
        });

      // 2A. Hotend Mount Collar / Clamping Block (y in [clampBotY, clampBotY + clampH], colored by hotend_mount_material)
      const clampCollar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.148, 0.148, clampH, 22, isModalSubdiv ? 4 : 1),
        clampMat
      );
      clampCollar.position.set(0, clampBotY + clampH * 0.5, 0);
      tagInspectable(clampCollar, nozStemInspectInfo);
      cogGroup.add(clampCollar);

      // Rear structural saddle bridging Hotend Mount Collar flush to X-carriage backplate (ZERO gap!)
      if (!isDeltaArch) {
        const bridgeDepth = Math.max(Math.abs(rearBridgeZ), 0.08);
        const clampWeb = new THREE.Mesh(
          isModalSubdiv
            ? new THREE.BoxGeometry(0.32, clampH, bridgeDepth, 4, 3, 8)
            : new THREE.BoxGeometry(0.32, clampH, bridgeDepth),
          clampMat
        );
        clampWeb.position.set(0, clampBotY + clampH * 0.5, rearBridgeZ * 0.5);
        tagInspectable(clampWeb, nozStemInspectInfo);
        cogGroup.add(clampWeb);
      }

      // Twin front clamping M3 bolts on Hotend Mount Collar
      for (const sx of [-1, 1]) {
        const cb = new THREE.Mesh(m3SocketGeo, boltHeadMat);
        cb.rotation.x = Math.PI * 0.5;
        cb.position.set(sx * 0.11, clampBotY + clampH * 0.5, 0.148);
        cogGroup.add(cb);
      }

      // 2B. Upper Direct-Drive Extruder Assembly (or sleek Bowden coupler turret)
      const extBotY = clampBotY + clampH;
      if (isDirectDrive) {
        const extH = 0.22;
        const extDepth = isDeltaArch ? 0.22 : Math.max(Math.abs(rearBridgeZ) + 0.12, 0.24);
        const extCenterZ = isDeltaArch ? 0 : rearBridgeZ + extDepth * 0.5;

        // Sculpted main extruder gear housing (bolts flush against backplateFrontZ)
        const extHousing = new THREE.Mesh(
          isModalSubdiv
            ? new THREE.BoxGeometry(extWidth, extH, extDepth, 6, 6, 8)
            : new THREE.BoxGeometry(extWidth, extH, extDepth),
          bodyMat
        );
        extHousing.position.set(0, extBotY + extH * 0.5, extCenterZ);
        tagInspectable(extHousing, cogInspectInfo);
        cogGroup.add(extHousing);

        // Sleek chamfered front face cap + Voron-red/accent trim bar
        const frontFaceTrim = new THREE.Mesh(
          new THREE.BoxGeometry(Math.max(0.24, extWidth - 0.06), 0.032, 0.022),
          accentTrimMat
        );
        frontFaceTrim.position.set(0, extBotY + extH - 0.026, extCenterZ + extDepth * 0.5 + 0.008);
        cogGroup.add(frontFaceTrim);

        // Exposed extruder drive gear hub window on front-right
        const driveGearMat = new THREE.MeshStandardMaterial({
          color: isHeatMode ? bodyColorObj : 0x334155,
          metalness: 0.72,
          roughness: 0.34,
        });
        const driveGear = new THREE.Mesh(
          new THREE.CylinderGeometry(0.068, 0.068, 0.036, 16),
          driveGearMat
        );
        driveGear.rotation.x = Math.PI * 0.5;
        driveGear.position.set(0.065, extBotY + extH * 0.52, extCenterZ + extDepth * 0.5 + 0.004);
        cogGroup.add(driveGear);

        // Compact NEMA14 36 mm Round Pancake Stepper Motor (authentic Orbiter / Sherpa / CW2 silhouette!)
        // Positioned cleanly in front of rearBridgeZ so it NEVER clips the backplate or X-beam!
        const pancakeR = 0.172; // ~34.4-36 mm OD
        const pancakeDepth = 0.135; // 13.5 mm pancake stator
        const pancakeCenterZ = isDeltaArch
          ? -0.02
          : Math.max(rearBridgeZ + pancakeDepth * 0.5 + 0.025, -0.02);
        const pancakePos = new THREE.Vector3(-0.075, extBotY + extH * 0.88, pancakeCenterZ);

        const statorMat = new THREE.MeshStandardMaterial({
          color: isHeatMode ? bodyColorObj : 0x161b22,
          emissive: bodyEmissive,
          emissiveIntensity: bodyEmissiveInt * 0.5,
          metalness: 0.65,
          roughness: 0.36,
        });
        const endbellMat = new THREE.MeshStandardMaterial({
          color: isHeatMode ? bodyColorObj : 0xcbd5e1,
          metalness: 0.88,
          roughness: 0.22,
        });

        const statorCyl = new THREE.Mesh(
          new THREE.CylinderGeometry(pancakeR, pancakeR, pancakeDepth, 24),
          statorMat
        );
        statorCyl.rotation.x = Math.PI * 0.5;
        statorCyl.position.copy(pancakePos);
        tagInspectable(statorCyl, cogInspectInfo);
        cogGroup.add(statorCyl);

        // Brushed CNC silver front & rear NEMA14 endbells
        const endbellGeo = new THREE.CylinderGeometry(pancakeR + 0.004, pancakeR + 0.004, 0.018, 24);
        for (const sz of [-1, 1]) {
          const cap = new THREE.Mesh(endbellGeo, endbellMat);
          cap.rotation.x = Math.PI * 0.5;
          cap.position.set(
            pancakePos.x,
            pancakePos.y,
            pancakePos.z + sz * (pancakeDepth * 0.5 + 0.008)
          );
          cogGroup.add(cap);
        }

        // Center motor boss + 4 perimeter M3 motor bolts on front face
        const motorShaftHub = new THREE.Mesh(
          new THREE.CylinderGeometry(0.036, 0.036, 0.02, 14),
          boltHeadMat
        );
        motorShaftHub.rotation.x = Math.PI * 0.5;
        motorShaftHub.position.set(
          pancakePos.x,
          pancakePos.y,
          pancakePos.z + pancakeDepth * 0.5 + 0.02
        );
        cogGroup.add(motorShaftHub);

        const motorBoltGeo = new THREE.CylinderGeometry(0.013, 0.013, 0.016, 8);
        for (let mi = 0; mi < 4; mi++) {
          const ang = (mi / 4) * Math.PI * 2 + Math.PI * 0.25;
          const mb = new THREE.Mesh(motorBoltGeo, darkScrewMat);
          mb.rotation.x = Math.PI * 0.5;
          mb.position.set(
            pancakePos.x + Math.cos(ang) * 0.135,
            pancakePos.y + Math.sin(ang) * 0.135,
            pancakePos.z + pancakeDepth * 0.5 + 0.02
          );
          cogGroup.add(mb);
        }

        // Stainless knurled filament idler thumbscrew tensioner on +X side
        const thumbPost = new THREE.Mesh(
          new THREE.CylinderGeometry(0.016, 0.016, 0.075, 10),
          boltHeadMat
        );
        thumbPost.rotation.z = Math.PI * 0.5;
        thumbPost.position.set(extWidth * 0.5 + 0.035, extBotY + extH * 0.65, 0.01);
        cogGroup.add(thumbPost);

        const thumbKnob = new THREE.Mesh(
          new THREE.CylinderGeometry(0.036, 0.036, 0.036, 14),
          boltHeadMat
        );
        thumbKnob.rotation.z = Math.PI * 0.5;
        thumbKnob.position.set(extWidth * 0.5 + 0.075, extBotY + extH * 0.65, 0.01);
        cogGroup.add(thumbKnob);

        // Top filament guide chimney + PTFE Bowden collet + short translucent PTFE guide stub
        const chimney = new THREE.Mesh(
          new THREE.CylinderGeometry(0.046, 0.056, 0.055, 14),
          bodyMat
        );
        chimney.position.set(0.02, extBotY + extH + 0.025, 0);
        cogGroup.add(chimney);

        const colletRing = new THREE.Mesh(
          new THREE.CylinderGeometry(0.038, 0.038, 0.022, 12),
          darkScrewMat
        );
        colletRing.position.set(0.02, extBotY + extH + 0.06, 0);
        cogGroup.add(colletRing);

        const ptfeStub = new THREE.Mesh(
          new THREE.CylinderGeometry(0.02, 0.02, 0.085, 10),
          new THREE.MeshStandardMaterial({
            color: 0xe2e8f0,
            roughness: 0.35,
            metalness: 0.05,
            transparent: true,
            opacity: 0.78,
          })
        );
        ptfeStub.position.set(0.02, extBotY + extH + 0.11, 0);
        cogGroup.add(ptfeStub);
      } else {
        // Bowden extruder setup: compact CNC turret + brass pneumatic push-fit coupler + PTFE stub
        const bowdenTurret = new THREE.Mesh(
          new THREE.CylinderGeometry(0.095, 0.115, 0.11, 16),
          bodyMat
        );
        bowdenTurret.position.set(0, extBotY + 0.055, 0);
        tagInspectable(bowdenTurret, cogInspectInfo);
        cogGroup.add(bowdenTurret);

        const brassCoupler = new THREE.Mesh(
          new THREE.CylinderGeometry(0.048, 0.048, 0.045, 6),
          new THREE.MeshStandardMaterial({ color: 0xf59e0b, metalness: 0.88, roughness: 0.2 })
        );
        brassCoupler.position.set(0, extBotY + 0.132, 0);
        cogGroup.add(brassCoupler);

        const ptfeStub = new THREE.Mesh(
          new THREE.CylinderGeometry(0.02, 0.02, 0.12, 10),
          new THREE.MeshStandardMaterial({
            color: 0xe2e8f0,
            roughness: 0.35,
            metalness: 0.05,
            transparent: true,
            opacity: 0.78,
          })
        );
        ptfeStub.position.set(0, extBotY + 0.21, 0);
        cogGroup.add(ptfeStub);
      }

      // 2C. Lower Open-Cage Shroud + Continuous Dual Angled Part-Cooling Fan Ducts
      // Flanking left (-X) and right (+X) sides ONLY — CENTER FRONT IS 100% OPEN so the entire hotend shines!
      const cageDropLen = Math.max(hotendLen - 0.12, 0.2);
      const cageDepth = isDeltaArch ? 0.16 : Math.max(Math.abs(rearBridgeZ) + 0.07, 0.19);
      const cageCenterZ = isDeltaArch ? -0.01 : rearBridgeZ + cageDepth * 0.5;

      // Cheek thickness driven directly by body_wall_thickness_mm (grows outward, never clips hotend!)
      const cheekInnerX = Math.max(
        isChubeHotend ? (isChubeCompact ? 0.198 : 0.212) : 0.189,
        hotendGlbHalfX > 0 ? hotendGlbHalfX + 0.055 : 0
      );
      const cheekThickX = 0.022 + (bodyWallMm - 2.0) * 0.0055;
      const sideCheekX = cheekInnerX + cheekThickX * 0.5;
      const sideCheekOuterX = cheekInnerX + cheekThickX;

      // Continuous duct geometry anchor Y coordinates (ZERO floating gaps at any hotendLen!)
      const ductElbowY = -(hotendLen - 0.145);
      const ductTipY = -(hotendLen - 0.068);
      const cheekTopY = clampBotY + Math.min(0.035, clampH * 0.55);
      const cheekBotY = ductElbowY - 0.012;
      const cheekH = Math.max(cheekTopY - cheekBotY, 0.14);
      const cheekCenterY = 0.5 * (cheekTopY + cheekBotY);

      const sideCheekGeo = isModalSubdiv
        ? new THREE.BoxGeometry(cheekThickX, cheekH, cageDepth * 0.78, 2, 8, 4)
        : new THREE.BoxGeometry(cheekThickX, cheekH, cageDepth * 0.78);
      const sideTrimGeo = isModalSubdiv
        ? new THREE.BoxGeometry(0.014, cheekH * 0.88, 0.024, 1, 8, 1)
        : new THREE.BoxGeometry(0.014, cheekH * 0.88, 0.024);
      const ductElbowGeo = new THREE.CylinderGeometry(0.031, 0.031, 0.105, 12);
      const ductNozzleOutletGeo = new THREE.BoxGeometry(0.036, 0.014, 0.078);
      const downUnit = new THREE.Vector3(0, -1, 0);

      for (const sx of [-1, 1]) {
        // Side structural cage rail extending seamlessly from collar down to duct elbow
        const cheek = new THREE.Mesh(sideCheekGeo, bodyMat);
        cheek.position.set(sx * sideCheekX, cheekCenterY, cageCenterZ - 0.012);
        tagInspectable(cheek, cogInspectInfo);
        cogGroup.add(cheek);

        // Crisp accent edge trim along the front of each cheek
        const trim = new THREE.Mesh(sideTrimGeo, accentTrimMat);
        trim.position.set(
          sx * (sideCheekOuterX + 0.004),
          cheekCenterY,
          cageCenterZ + cageDepth * 0.37
        );
        cogGroup.add(trim);

        // Upper cooling discharge point pStart (bottom of blower fan OR bottom of CPAP manifold tube)
        let pStart: THREE.Vector3;
        if (isCpapToolhead) {
          // Twin high-flow CPAP side manifold tubes anchored at top collar & sweeping down to duct elbow
          const cpapTop = new THREE.Vector3(sx * (sideCheekOuterX + 0.044), cheekTopY, -0.01);
          pStart = new THREE.Vector3(
            sx * (sideCheekOuterX + 0.036),
            Math.max(ductElbowY + 0.05, cheekTopY - cheekH * 0.65),
            0.002
          );
          const cpapDir = pStart.clone().sub(cpapTop);
          const cpapLen = cpapDir.length() + 0.024;
          const cpapTube = new THREE.Mesh(
            new THREE.CylinderGeometry(0.042, 0.034, cpapLen, 14, isModalSubdiv ? 8 : 1),
            bodyMat
          );
          cpapTube.position.copy(cpapTop).add(pStart).multiplyScalar(0.5);
          if (cpapDir.lengthSq() > 1e-6) {
            cpapTube.quaternion.setFromUnitVectors(downUnit, cpapDir.clone().normalize());
          }
          tagInspectable(cpapTube, cogInspectInfo);
          cogGroup.add(cpapTube);
        } else {
          // Compact dual 4010/5015 angled blower fan housings flush on the outer cheek
          const fanH = 0.19;
          const fanCenterX = sideCheekOuterX + 0.044;
          const fanCenterY = -Math.min(0.125, cageDropLen * 0.34);
          const fanBody = new THREE.Mesh(
            new THREE.BoxGeometry(0.072, fanH, 0.175),
            darkScrewMat
          );
          fanBody.position.set(sx * fanCenterX, fanCenterY, -0.006);
          fanBody.rotation.z = -sx * 0.1; // subtle outward top lean, bottom discharge angles inward
          tagInspectable(fanBody, cogInspectInfo);
          cogGroup.add(fanBody);

          // Subtle fan intake ring on outer face of each blower
          const fanIntake = new THREE.Mesh(
            new THREE.CylinderGeometry(0.065, 0.065, 0.014, 16),
            bodyMat
          );
          fanIntake.rotation.z = Math.PI * 0.5 - sx * 0.1;
          fanIntake.position.set(sx * (fanCenterX + 0.038), fanCenterY, -0.006);
          cogGroup.add(fanIntake);

          pStart = new THREE.Vector3(sx * (fanCenterX - 0.012), fanCenterY - fanH * 0.44, -0.002);
        }

        // Continuous angled duct chute bridging fan/CPAP bottom outlet -> duct elbow (ZERO gap!)
        const pElbow = new THREE.Vector3(sx * (cheekInnerX + 0.016), ductElbowY, 0.004);
        const pTip = new THREE.Vector3(sx * (cheekInnerX - 0.038), ductTipY, 0.006);

        const chuteVec = pElbow.clone().sub(pStart);
        const chuteLen = Math.max(chuteVec.length() + 0.026, 0.04);
        const chuteMesh = new THREE.Mesh(
          isModalSubdiv
            ? new THREE.BoxGeometry(0.058, chuteLen, 0.106, 2, 6, 2)
            : new THREE.BoxGeometry(0.058, chuteLen, 0.106),
          bodyMat
        );
        chuteMesh.position.copy(pStart).add(pElbow).multiplyScalar(0.5);
        if (chuteVec.lengthSq() > 1e-6) {
          chuteMesh.quaternion.setFromUnitVectors(downUnit, chuteVec.clone().normalize());
        }
        tagInspectable(chuteMesh, cogInspectInfo);
        cogGroup.add(chuteMesh);

        // Smooth rounded elbow knuckle sealing chute -> inward air nozzle seamlessly
        const elbowMesh = new THREE.Mesh(ductElbowGeo, bodyMat);
        elbowMesh.rotation.x = Math.PI * 0.5;
        elbowMesh.position.copy(pElbow);
        tagInspectable(elbowMesh, cogInspectInfo);
        cogGroup.add(elbowMesh);

        // Angled lower part-cooling air nozzle tip pointing inward toward nozzle tip (100% open front!)
        const tipVec = pTip.clone().sub(pElbow);
        const tipLen = Math.max(tipVec.length() + 0.018, 0.06);
        const airNozzle = new THREE.Mesh(
          isModalSubdiv
            ? new THREE.BoxGeometry(0.05, tipLen, 0.1, 2, 4, 2)
            : new THREE.BoxGeometry(0.05, tipLen, 0.1),
          bodyMat
        );
        airNozzle.position.copy(pElbow).add(pTip).multiplyScalar(0.5);
        if (tipVec.lengthSq() > 1e-6) {
          airNozzle.quaternion.setFromUnitVectors(downUnit, tipVec.clone().normalize());
        }
        tagInspectable(airNozzle, cogInspectInfo);
        cogGroup.add(airNozzle);

        // Crisp dark inner air-outlet port lip at the duct tip
        const outletLip = new THREE.Mesh(ductNozzleOutletGeo, darkScrewMat);
        outletLip.position.copy(pTip);
        outletLip.quaternion.copy(airNozzle.quaternion);
        cogGroup.add(outletLip);
      }

      // Top-rear CPAP hose coupler manifold + Y-bridge connecting both side CPAP tubes cleanly
      if (isCpapToolhead) {
        const cpapBridgeSpan = (sideCheekOuterX + 0.044) * 2;
        const cpapYBridge = new THREE.Mesh(
          isModalSubdiv
            ? new THREE.BoxGeometry(cpapBridgeSpan, 0.055, 0.068, 6, 2, 2)
            : new THREE.BoxGeometry(cpapBridgeSpan, 0.055, 0.068),
          bodyMat
        );
        cpapYBridge.position.set(0, cheekTopY + 0.01, rearBridgeZ * 0.55 - 0.01);
        tagInspectable(cpapYBridge, cogInspectInfo);
        cogGroup.add(cpapYBridge);

        const cpapInlet = new THREE.Mesh(
          new THREE.CylinderGeometry(0.068, 0.074, 0.11, 16),
          darkScrewMat
        );
        cpapInlet.position.set(0.095, extBotY + 0.24, rearBridgeZ + 0.075);
        cpapInlet.rotation.x = -0.22;
        cogGroup.add(cpapInlet);
      }
      }

      cogGroup.position.copy(cogAnchor).add(stage2Offset);
      const cadBoltedToCarriage = isCadSelfContainedToolhead || isCadTopMountToolhead;
      if (viewMode === "fea_stress") {
        cogGroup.quaternion.copy(stage1FeaQuat);
        if (cadPort1Three && !isDeltaArch) {
          const port0LocalInTh = cadPort0LocalInTh.clone();
          if (staticCarriagePose && cadBoltedToCarriage) {
            // Bolted straight onto the carriage block: the rigid CAD body takes the block's pose,
            // so the 4x M3 face stays shut. Its own flex shows as the hotend lean below.
            cogGroup.quaternion.copy(staticCarriagePose.carriageQuat);
            cogGroup.position
              .copy(port0LocalInTh)
              .add(cadPort1Three)
              .applyQuaternion(staticCarriagePose.carriageQuat)
              .add(staticCarriagePose.carriageOrigin);
          } else {
            // Pivot CAD toolhead cleanly around Port 0 / carriage bolt face (not Port 1!)
            // so microwaved_bowden stays seated flush on the MGN12 carriage instead of swinging off.
            const port0World = cadBoltedToCarriage
              ? thAnchor.clone().add(port0LocalInTh)
              : port0LocalInTh
                  .applyQuaternion(backplateGroup.quaternion)
                  .add(backplateGroup.position);
            const port1FromPort0 = cadPort1Three.clone().applyQuaternion(stage1FeaQuat);
            cogGroup.position.copy(port0World).add(port1FromPort0);
          }
        }
      }
      if (toolheadPunchIn && toolheadExplode) {
        cogGroup.position.z += 0.34;
      }
      addLayered(cogGroup, "toolhead");

      // =====================================================================
      // STAGE 3: High-Detail Articulated Hotend Assembly
      // Local origin (0, 0, 0) = EXACT nozzle tip apex; local +Y runs dead-vertical up to y = hotendLen
      // (bottom of Hotend Mount Collar), articulating cleanly with toolhead_cog -> nozzle_tip!
      // =====================================================================
      const nozzleGroup = new THREE.Group();
      const topY = hotendLen;

      if (cachedHotendGlb) {
        // Real 3D CAD Hotend GLB: Port 0 (top mounting flange) at [0, 0, 0], Port 1 (nozzle tip) at [0, 0, -L_m].
        // Rx(-90 deg) maps PrintSim (+X, +Y, +Z) -> Three.js (+X, +Z, -Y); scale 10.0 maps m -> Three.js units.
        const hotendCadAssetId =
          hotendCadSeMeta?.asset_id ?? sim.spec.toolhead.hotend.preset_id ?? "nozzle_stem";
        const hotendPort1Mm: [number, number, number] = [
          0,
          0,
          -(sim.spec.toolhead.hotend.overall_length_mm ?? 60),
        ];
        const hotendInspectWithCad: InspectedPartInfo = {
          ...resolvedHotendNeckVis.inspectInfo,
          cadAssetId: hotendCadAssetId,
          cadGlbUrl: hotendVisualGlbUrl ?? undefined,
          partFieldKey: matchedHotendField?.key ?? "nozzle_stem",
          cadPort0Mm: [0, 0, 0],
          cadPort1Mm: hotendPort1Mm,
        };
        const cadHotend = cloneCachedCadGlb(cachedHotendGlb, {
          isHeatMode,
          heatColor: isToolheadPerPartHeat ? resolvedHotendNeckVis.heatColor : hotendShellColorObj,
          heatEmissive: isToolheadPerPartHeat
            ? resolvedHotendNeckVis.heatEmissive
            : hotendShellEmissive,
          heatEmissiveIntensity: isToolheadPerPartHeat
            ? resolvedHotendNeckVis.heatEmissiveIntensity
            : hotendShellEmissiveInt,
          inspectInfo: hotendInspectWithCad,
          tagInspectable,
          resolveSubmesh: (meshName, centerCadMm) => {
            const stage = classifyToolheadSubmeshStage(meshName, "hotend_neck");
            const rv = resolveToolheadPartVisual({
              stage,
              meshName,
              centerCadMm,
              defaultStage: "hotend_neck",
              staticParts: activeStaticThParts,
              modalParts: activeModalThParts,
              isModalMode: viewMode === "modal",
              isHeatMode: isToolheadPerPartHeat,
              fallbackInspect: nozStemInspectInfo,
            });
            const subInspect: InspectedPartInfo = {
              ...rv.inspectInfo,
              cadAssetId: hotendCadAssetId,
              cadGlbUrl: hotendVisualGlbUrl ?? undefined,
              partFieldKey: matchedHotendField?.key ?? "nozzle_stem",
              cadPort0Mm: [0, 0, 0],
              cadPort1Mm: hotendPort1Mm,
            };
            return isToolheadPerPartHeat
              ? {
                  heatColor: rv.heatColor,
                  heatEmissive: rv.heatEmissive,
                  heatEmissiveIntensity: rv.heatEmissiveIntensity,
                  inspectInfo: subInspect,
                  vertexColorFn: createIntraPartVertexColorFn({
                    isStructural: rv.inspectInfo.isStructural ?? true,
                    baseHeat01: rv.heatScore01,
                    isModalMode: viewMode === "modal",
                    defaultStage: "hotend_neck",
                    preparedField: preparedHotendField,
                    port0Mm: [0, 0, 0],
                    port1Mm: hotendPort1Mm,
                  }),
                }
              : { inspectInfo: subInspect };
          },
        });
        cadHotend.scale.setScalar(CAD_M_TO_THREE);
        const hideStockTricornBucket =
          Boolean(thStruct?.nozzle_shield_options?.length) &&
          thStruct?.nozzle_shield_mode !== "stock";
        if (hideStockTricornBucket) {
          cadHotend.traverse((obj) => {
            if ((obj.name || "").toLowerCase() === "ti_shield_bucket") {
              obj.visible = false;
            }
          });
        }
        // Coupled assembly GLBs (e.g. assemblies/microwaved_bowden__tricorn_long) are already baked in the
        // exact Microwaved assembly orientation (brace in +Y toward the MGN12H rail); only standalone
        // hotends/tricorn_* GLBs need a 180 deg vertical spin to face Microwaved's Ti Hotend_Brace.
        const isCoupledAssemblyGlb = Boolean(hotendVisualGlbUrl?.includes("/assemblies/"));
        const hotendYawRad = isCoupledAssemblyGlb
          ? 0
          : ((cadToolheadPorts?.hotend_yaw_deg ?? 0) * Math.PI) / 180;
        cadHotend.rotation.set(-Math.PI * 0.5, 0, hotendYawRad);
        const hotendYOffset =
          hotendGlbBounds && !hotendGlbBounds.isEmpty() && hotendGlbBounds.min.y >= -0.05
            ? -hotendGlbBounds.min.y
            : topY;
        cadHotend.position.set(0, hotendYOffset, 0);
        if (toolheadPunchIn && toolheadExplode) {
          applyCadSubmeshExplode(cadHotend, "hotend_neck");
        }
        nozzleGroup.add(cadHotend);
      } else {
      const nozzleMat = new THREE.MeshStandardMaterial({
        color: nozzleColorObj,
        emissive: nozzleEmissive,
        emissiveIntensity: nozzleEmissiveInt,
        metalness: isHeatMode ? 0.35 : 0.9,
        roughness: isHeatMode ? 0.32 : 0.18,
      });
      const hotendShellMat = new THREE.MeshStandardMaterial({
        color: hotendShellColorObj,
        emissive: hotendShellEmissive,
        emissiveIntensity: hotendShellEmissiveInt,
        metalness: isHeatMode ? 0.32 : isChubeHotend ? 0.86 : 0.84,
        roughness: isHeatMode ? 0.36 : isChubeHotend ? 0.26 : 0.24,
      });
      const heaterBlockMat = new THREE.MeshStandardMaterial({
        color: heaterBlockColorObj,
        emissive: hotendShellEmissive,
        emissiveIntensity: hotendShellEmissiveInt * 0.8,
        metalness: isHeatMode ? 0.32 : 0.88,
        roughness: isHeatMode ? 0.36 : 0.22,
      });

      // Precision Brass / Hardened Steel Nozzle (tip apex at exact local y = 0)
      const nozzleCone = new THREE.Mesh(
        new THREE.ConeGeometry(0.044, 0.092, 16, isModalSubdiv ? 2 : 1),
        nozzleMat
      );
      nozzleCone.rotation.x = Math.PI;
      nozzleCone.position.y = 0.046;
      tagInspectable(nozzleCone, nozzleInspectInfo);
      nozzleGroup.add(nozzleCone);

      const nozzleHex = new THREE.Mesh(new THREE.CylinderGeometry(0.056, 0.056, 0.038, 6), nozzleMat);
      nozzleHex.position.y = 0.111;
      tagInspectable(nozzleHex, nozzleInspectInfo);
      nozzleGroup.add(nozzleHex);

      const nozzleNeck = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.025, 12), nozzleMat);
      nozzleNeck.position.y = 0.14;
      nozzleGroup.add(nozzleNeck);

      if (isChubeHotend) {
        // Luke's Lab Chube (Compact: Ø22.23 mm + 4× M3 16 mm PCD + sock;
        // Air / Conduction: Ø25.4 mm + 6× M3 Torx 18 mm PCD + shield + side fan OR CNC Al conduction block)
        const shellBotY = isChubeCompact ? 0.162 : 0.178;
        const flangeH = 0.036;
        const shellTopY = Math.max(topY - flangeH, shellBotY + 0.14);
        const shellLen = shellTopY - shellBotY;
        const chubeR = isChubeCompact ? 0.111 : 0.127;

        // Exposed gleaming copper melt core peeking from bottom of satin-titanium shell
        const copperCore = new THREE.Mesh(
          new THREE.CylinderGeometry(chubeR * 0.74, chubeR * 0.65, 0.052, 20, isModalSubdiv ? 2 : 1),
          heaterBlockMat
        );
        copperCore.position.y = isChubeCompact ? 0.15 : 0.16;
        tagInspectable(copperCore, nozStemInspectInfo);
        nozzleGroup.add(copperCore);

        // Satin-titanium cylindrical outer structural tube (Ø22.23 mm Compact / Ø25.4 mm Air & Conduction)
        const tiShell = new THREE.Mesh(
          new THREE.CylinderGeometry(chubeR, chubeR, shellLen, 28, isModalSubdiv ? 12 : 1),
          hotendShellMat
        );
        tiShell.position.y = 0.5 * (shellBotY + shellTopY);
        tagInspectable(tiShell, nozStemInspectInfo);
        nozzleGroup.add(tiShell);

        // Machined circumferential CNC accent rings on the titanium shell
        const tiRingGeo = new THREE.TorusGeometry(chubeR + 0.001, 0.004, 8, 28);
        for (const frac of [0.16, 0.84]) {
          const ring = new THREE.Mesh(tiRingGeo, darkScrewMat);
          ring.rotation.x = Math.PI * 0.5;
          ring.position.y = shellBotY + shellLen * frac;
          nozzleGroup.add(ring);
        }

        // Top circular mounting flange + visible M3 bolts (4× on 16 mm PCD for Compact; 6× on 18 mm PCD for Air/Conduction)
        const flange = new THREE.Mesh(
          new THREE.CylinderGeometry(chubeR + 0.025, chubeR + 0.025, flangeH, 24),
          hotendShellMat
        );
        flange.position.y = shellTopY + flangeH * 0.5;
        tagInspectable(flange, nozStemInspectInfo);
        nozzleGroup.add(flange);

        const m3TorxGeo = new THREE.CylinderGeometry(0.017, 0.017, 0.022, 8);
        const boltCount = isChubeCompact ? 4 : 6;
        const boltPcdR = isChubeCompact ? 0.08 : 0.09;
        const boltPhase = isChubeCompact ? Math.PI * 0.25 : 0;
        for (let bi = 0; bi < boltCount; bi++) {
          const ang = boltPhase + (bi / boltCount) * Math.PI * 2;
          const bolt = new THREE.Mesh(m3TorxGeo, boltHeadMat);
          bolt.position.set(
            Math.cos(ang) * boltPcdR,
            shellTopY + flangeH + 0.008,
            Math.sin(ang) * boltPcdR
          );
          nozzleGroup.add(bolt);
        }

        if (isChubeCompact) {
          // Chube Compact: Ø26.22 mm × 12 mm lower silicone sock wrapping the bottom melt section
          const compactSock = new THREE.Mesh(
            new THREE.CylinderGeometry(0.131, 0.126, Math.min(0.12, shellLen * 0.44), 24),
            new THREE.MeshStandardMaterial({
              color: isHeatMode ? heaterBlockColorObj : 0x1e293b,
              metalness: 0.08,
              roughness: 0.72,
            })
          );
          compactSock.position.y = shellBotY + Math.min(0.06, shellLen * 0.22);
          nozzleGroup.add(compactSock);
        } else if (presetLow.includes("conduction")) {
          // Chube Conduction: iconic bright machined CNC Aluminum conduction heatsink block
          const condH = Math.min(0.145, shellLen * 0.48);
          const condBlock = new THREE.Mesh(
            isModalSubdiv
              ? new THREE.BoxGeometry(0.31, condH, 0.27, 4, 6, 4)
              : new THREE.BoxGeometry(0.31, condH, 0.27),
            new THREE.MeshStandardMaterial({
              color: isHeatMode ? hotendShellColorObj : 0xd8e2ee,
              emissive: hotendShellEmissive,
              emissiveIntensity: hotendShellEmissiveInt * 0.6,
              metalness: isHeatMode ? 0.35 : 0.9,
              roughness: isHeatMode ? 0.36 : 0.18,
            })
          );
          condBlock.position.y = shellTopY - condH * 0.52;
          tagInspectable(condBlock, nozStemInspectInfo);
          nozzleGroup.add(condBlock);
        } else if (presetLow.includes("air")) {
          // Chube Air: compact 2510 axial cooling fan module mounted neatly on the left (-X) side
          // hugging the 25.4 mm titanium shell cleanly inside the open-cage shroud (ZERO clipping!)
          const chubeFan = new THREE.Mesh(
            isModalSubdiv
              ? new THREE.BoxGeometry(0.062, 0.19, 0.19, 2, 6, 2)
              : new THREE.BoxGeometry(0.062, 0.19, 0.19),
            darkScrewMat
          );
          chubeFan.position.set(-0.158, shellTopY - Math.min(0.1, shellLen * 0.45), 0.01);
          nozzleGroup.add(chubeFan);
          const chubeFanHub = new THREE.Mesh(
            new THREE.CylinderGeometry(0.064, 0.064, 0.016, 16),
            boltHeadMat
          );
          chubeFanHub.rotation.z = Math.PI * 0.5;
          chubeFanHub.position.set(-0.192, shellTopY - Math.min(0.1, shellLen * 0.45), 0.01);
          nozzleGroup.add(chubeFanHub);
        }
      } else if (hotendMountStyle === "dragon_4bolt_m25") {
        // Phaetus Dragon HF/UHF, Rapido 2 HF/UHF, Mellow Goliath:
        // Warm copper-plated heater block (+ extended melt core / sock accent for UHF / Goliath)
        // + 4 clearly visible shiny titanium M2.5 standoff posts + finned heatsink!
        const isUhfBlock =
          presetLow.includes("uhf") ||
          presetLow.includes("goliath") ||
          (sim.spec.toolhead.hotend.melt_zone_length_mm ?? 0) >= 24;
        const siliconeSockMat = isUhfBlock
          ? new THREE.MeshStandardMaterial({
              color: isHeatMode ? heaterBlockColorObj : 0x1e293b,
              metalness: 0.08,
              roughness: 0.72,
            })
          : null;
        const blockH = isUhfBlock ? 0.155 : 0.115;
        const blockBotY = 0.148;
        const blockCenterY = blockBotY + blockH * 0.5;
        const blockTopY = blockBotY + blockH;

        if (isUhfBlock && siliconeSockMat && (presetLow.includes("rapido") || presetLow.includes("goliath"))) {
          // Extended cylindrical/rectangular high-flow copper melt zone + silicone sock lower accent
          const copperCore = new THREE.Mesh(
            new THREE.CylinderGeometry(0.096, 0.096, blockH, 20, isModalSubdiv ? 4 : 1),
            heaterBlockMat
          );
          copperCore.position.y = blockCenterY;
          tagInspectable(copperCore, nozStemInspectInfo);
          nozzleGroup.add(copperCore);

          const sockCollar = new THREE.Mesh(
            new THREE.CylinderGeometry(0.104, 0.102, blockH * 0.42, 20, isModalSubdiv ? 2 : 1),
            siliconeSockMat
          );
          sockCollar.position.y = blockBotY + blockH * 0.24;
          nozzleGroup.add(sockCollar);
        } else {
          // Machined rectangular copper heater block + lower silicone boot strip for UHF
          const blockMesh = new THREE.Mesh(
            isModalSubdiv
              ? new THREE.BoxGeometry(0.215, blockH, 0.16, 3, 4, 3)
              : new THREE.BoxGeometry(0.215, blockH, 0.16),
            heaterBlockMat
          );
          blockMesh.position.y = blockCenterY;
          tagInspectable(blockMesh, nozStemInspectInfo);
          nozzleGroup.add(blockMesh);

          if (isUhfBlock && siliconeSockMat) {
            const sockBand = new THREE.Mesh(
              new THREE.BoxGeometry(0.224, blockH * 0.36, 0.168),
              siliconeSockMat
            );
            sockBand.position.y = blockBotY + blockH * 0.2;
            nozzleGroup.add(sockBand);
          }

          // Visible stainless heater cartridge protruding slightly on -X side
          const cartridge = new THREE.Mesh(
            new THREE.CylinderGeometry(0.028, 0.028, 0.24, 12),
            boltHeadMat
          );
          cartridge.rotation.z = Math.PI * 0.5;
          cartridge.position.set(-0.015, blockCenterY - 0.008, -0.025);
          nozzleGroup.add(cartridge);
        }

        const sinkBotY = Math.max(blockTopY + 0.088, topY * 0.58);
        const sinkTopY = Math.max(topY - 0.022, sinkBotY + 0.105);
        const sinkH = sinkTopY - sinkBotY;

        // Central internal bimetallic throat
        const throatLen = Math.max(sinkBotY - blockTopY, 0.04);
        const throat = new THREE.Mesh(
          new THREE.CylinderGeometry(0.018, 0.018, throatLen, 10, isModalSubdiv ? 10 : 1),
          boltHeadMat
        );
        throat.position.y = blockTopY + throatLen * 0.5;
        nozzleGroup.add(throat);

        // 4 clearly visible shiny titanium M2.5 standoff posts bridging heatsink down to copper block!
        const standoffLen = Math.max(sinkBotY - blockTopY + 0.01, 0.055);
        const standoffGeo = new THREE.CylinderGeometry(
          0.015,
          0.015,
          standoffLen,
          10,
          isModalSubdiv ? 12 : 1
        );
        const standoffCorners: Array<[number, number]> = [
          [-0.072, -0.056],
          [0.072, -0.056],
          [-0.072, 0.056],
          [0.072, 0.056],
        ];
        for (const [sx, sz] of standoffCorners) {
          const standoff = new THREE.Mesh(standoffGeo, boltHeadMat);
          standoff.position.set(sx, blockTopY + standoffLen * 0.5 - 0.005, sz);
          tagInspectable(standoff, nozStemInspectInfo);
          nozzleGroup.add(standoff);
        }

        // Finned cylindrical aluminum heatsink (5 crisp radial fins)
        const sinkCore = new THREE.Mesh(
          new THREE.CylinderGeometry(0.064, 0.064, sinkH, 16, isModalSubdiv ? 6 : 1),
          hotendShellMat
        );
        sinkCore.position.y = 0.5 * (sinkBotY + sinkTopY);
        tagInspectable(sinkCore, nozStemInspectInfo);
        nozzleGroup.add(sinkCore);

        const finGeo = new THREE.CylinderGeometry(0.114, 0.114, 0.012, 20);
        const finCount = 5;
        for (let fi = 0; fi < finCount; fi++) {
          const fin = new THREE.Mesh(finGeo, hotendShellMat);
          fin.position.y = sinkBotY + ((fi + 0.5) / finCount) * sinkH;
          nozzleGroup.add(fin);
        }

        // Top 4-bolt mounting collar
        const topCollar = new THREE.Mesh(
          new THREE.CylinderGeometry(0.115, 0.115, 0.022, 18),
          hotendShellMat
        );
        topCollar.position.y = sinkTopY + 0.011;
        nozzleGroup.add(topCollar);
      } else if (hotendMountStyle === "groove_mount") {
        // E3D V6 Groove Mount:
        // Machined rectangular Al heater block (23 x 11.5 x 16 mm) + stainless heater cartridge
        // + VISIBLY SLENDER 2.8 mm OD titanium/stainless heatbreak neck + 6 radial Al cooling fins + groove collar!
        const blockH = 0.115;
        const blockBotY = 0.148;
        const blockCenterY = blockBotY + blockH * 0.5;
        const blockTopY = blockBotY + blockH;

        const blockMesh = new THREE.Mesh(
          isModalSubdiv
            ? new THREE.BoxGeometry(0.23, blockH, 0.16, 3, 4, 3)
            : new THREE.BoxGeometry(0.23, blockH, 0.16),
          heaterBlockMat
        );
        blockMesh.position.y = blockCenterY;
        tagInspectable(blockMesh, nozStemInspectInfo);
        nozzleGroup.add(blockMesh);

        // Protruding stainless heater cartridge cylinder + red silicone lead stubs
        const cartridge = new THREE.Mesh(
          new THREE.CylinderGeometry(0.03, 0.03, 0.255, 12),
          boltHeadMat
        );
        cartridge.rotation.z = Math.PI * 0.5;
        cartridge.position.set(-0.018, blockCenterY - 0.008, -0.025);
        nozzleGroup.add(cartridge);

        const leadStub = new THREE.Mesh(
          new THREE.CylinderGeometry(0.012, 0.012, 0.055, 8),
          new THREE.MeshStandardMaterial({
            color: isHeatMode ? heaterBlockColorObj : 0xdc2626,
            metalness: 0.1,
            roughness: 0.55,
          })
        );
        leadStub.rotation.z = Math.PI * 0.5;
        leadStub.position.set(-0.168, blockCenterY - 0.008, -0.025);
        nozzleGroup.add(leadStub);

        // Visibly slender 2.8 mm OD (r = 0.0145) thin-walled heatbreak neck!
        const neckTopY = Math.max(blockTopY + 0.095, topY * 0.56);
        const neckLen = neckTopY - blockTopY;
        const thinNeck = new THREE.Mesh(
          new THREE.CylinderGeometry(0.0145, 0.0145, neckLen, 12, isModalSubdiv ? 12 : 1),
          boltHeadMat
        );
        thinNeck.position.y = blockTopY + neckLen * 0.5;
        tagInspectable(thinNeck, nozStemInspectInfo);
        nozzleGroup.add(thinNeck);

        // Stack of 6 thin radial 22 mm OD aluminum cooling fins (r = 0.11)
        const sinkTopY = Math.max(topY - 0.052, neckTopY + 0.11);
        const sinkH = sinkTopY - neckTopY;
        const sinkCore = new THREE.Mesh(
          new THREE.CylinderGeometry(0.048, 0.048, sinkH, 16, isModalSubdiv ? 6 : 1),
          hotendShellMat
        );
        sinkCore.position.y = 0.5 * (neckTopY + sinkTopY);
        tagInspectable(sinkCore, nozStemInspectInfo);
        nozzleGroup.add(sinkCore);

        const v6FinGeo = new THREE.CylinderGeometry(0.11, 0.11, 0.01, 20);
        const v6FinCount = 6;
        for (let fi = 0; fi < v6FinCount; fi++) {
          const fin = new THREE.Mesh(v6FinGeo, hotendShellMat);
          fin.position.y = neckTopY + ((fi + 0.5) / v6FinCount) * sinkH;
          nozzleGroup.add(fin);
        }

        // Machined silver V6 groove-mount collar (16 mm OD lower lip -> 12 mm recessed groove -> 16 mm upper lip)
        const grooveNeck = new THREE.Mesh(
          new THREE.CylinderGeometry(0.058, 0.058, 0.032, 16),
          hotendShellMat
        );
        grooveNeck.position.y = sinkTopY + 0.016;
        nozzleGroup.add(grooveNeck);

        const grooveLip = new THREE.Mesh(
          new THREE.CylinderGeometry(0.08, 0.08, 0.022, 16),
          hotendShellMat
        );
        grooveLip.position.y = sinkTopY + 0.041;
        nozzleGroup.add(grooveLip);
      } else {
        // rigid_4bolt_m3 (E3D Revo Voron):
        // Compact ceramic HeaterCore ring + silicone boot accent + slim stainless transition tube
        // + anodized red/dark-silver 6-fin heatsink + square 4-bolt flange with 4x M3 socket cap screws!
        const ceramicRing = new THREE.Mesh(
          new THREE.CylinderGeometry(0.074, 0.074, 0.072, 18, isModalSubdiv ? 4 : 1),
          heaterBlockMat
        );
        ceramicRing.position.y = 0.184;
        tagInspectable(ceramicRing, nozStemInspectInfo);
        nozzleGroup.add(ceramicRing);

        const revoSock = new THREE.Mesh(
          new THREE.CylinderGeometry(0.082, 0.08, 0.036, 18),
          new THREE.MeshStandardMaterial({
            color: isHeatMode ? heaterBlockColorObj : 0xdc2626,
            metalness: 0.1,
            roughness: 0.58,
          })
        );
        revoSock.position.y = 0.172;
        nozzleGroup.add(revoSock);

        const sinkBotY = Math.max(0.285, topY * 0.52);
        const stemLen = Math.max(sinkBotY - 0.22, 0.05);
        const stemTube = new THREE.Mesh(
          new THREE.CylinderGeometry(0.028, 0.028, stemLen, 14, isModalSubdiv ? 10 : 1),
          boltHeadMat
        );
        stemTube.position.y = 0.22 + stemLen * 0.5;
        nozzleGroup.add(stemTube);

        const sinkTopY = Math.max(topY - 0.034, sinkBotY + 0.11);
        const sinkH = sinkTopY - sinkBotY;
        const revoCore = new THREE.Mesh(
          new THREE.CylinderGeometry(0.062, 0.062, sinkH, 16, isModalSubdiv ? 6 : 1),
          hotendShellMat
        );
        revoCore.position.y = 0.5 * (sinkBotY + sinkTopY);
        tagInspectable(revoCore, nozStemInspectInfo);
        nozzleGroup.add(revoCore);

        const revoFinGeo = new THREE.CylinderGeometry(0.108, 0.108, 0.011, 20);
        const revoFinCount = 6;
        for (let fi = 0; fi < revoFinCount; fi++) {
          const fin = new THREE.Mesh(revoFinGeo, hotendShellMat);
          fin.position.y = sinkBotY + ((fi + 0.5) / revoFinCount) * sinkH;
          nozzleGroup.add(fin);
        }

        const topFlange = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.032, 0.24), hotendShellMat);
        topFlange.position.y = sinkTopY + 0.016;
        tagInspectable(topFlange, nozStemInspectInfo);
        nozzleGroup.add(topFlange);

        const boltGeo = new THREE.CylinderGeometry(0.017, 0.017, 0.024, 8);
        const boltCorners: Array<[number, number]> = [
          [-0.085, -0.085],
          [0.085, -0.085],
          [-0.085, 0.085],
          [0.085, 0.085],
        ];
        for (const [bx, bz] of boltCorners) {
          const b = new THREE.Mesh(boltGeo, boltHeadMat);
          b.position.set(bx, sinkTopY + 0.036, bz);
          nozzleGroup.add(b);
        }
      }
      }

      // Align articulated hotendGroup: dead-vertical at rest, articulating cleanly with cog -> nozzle flex!
      const baseHotendRefDir = new THREE.Vector3().subVectors(baseCog, baseNoz);
      if (baseHotendRefDir.lengthSq() > 1e-6) {
        baseHotendRefDir.normalize();
      } else {
        baseHotendRefDir.set(0, 1, 0);
      }
      nozzleGroup.position.copy(nozAnchor).add(stage3Offset);
      if (viewMode === "fea_stress") {
        // On a carriage-bolted CAD toolhead the hotend runs from its drawn seat (Port 1) to the
        // solver's nozzle position, so the tip lands on the solved node and the body's own flex
        // reads as hotend lean. Otherwise it follows the CoG -> nozzle node line as before.
        const hotendAimsFromSeat =
          staticCarriagePose != null &&
          cadBoltedToCarriage &&
          Boolean(cadPort1Three) &&
          !staticExploded;
        const hotendRefDir = hotendAimsFromSeat
          ? stage2RestPos.clone().sub(stage3RestPos).normalize()
          : baseHotendRefDir;
        const curHotendDir = hotendAimsFromSeat
          ? cogGroup.position.clone().sub(nozAnchor).sub(stage3Offset)
          : new THREE.Vector3().subVectors(cogAnchor, nozAnchor);
        if (curHotendDir.lengthSq() > 1e-6) {
          nozzleGroup.quaternion.setFromUnitVectors(hotendRefDir, curHotendDir.normalize());
          const qAng = 2 * Math.acos(Math.min(1, Math.abs(nozzleGroup.quaternion.w)));
          if (qAng > 0.42) {
            nozzleGroup.quaternion.slerp(new THREE.Quaternion(), 1 - 0.42 / qAng);
          }
        }
        if (thStruct?.cad_hotend_braced) {
          // Lower Ti Hotend_Brace locks Tricorn coherently to the toolhead body:
          // tightly damp/clamp relative rotation so Tricorn never shears through Hotend_Brace.
          const relQ = cogGroup.quaternion.clone().invert().multiply(nozzleGroup.quaternion);
          const relAng = 2 * Math.acos(Math.min(1, Math.abs(relQ.w)));
          const maxBracedRel = 0.015;
          if (relAng > maxBracedRel) {
            nozzleGroup.quaternion
              .copy(cogGroup.quaternion)
              .slerp(nozzleGroup.quaternion, maxBracedRel / relAng);
          } else {
            nozzleGroup.quaternion.slerp(cogGroup.quaternion, 0.85);
          }
        }
        // Pin hotend top face (local 0, hotendLen, 0) flush inside bottom of green collar!
        const topVec = new THREE.Vector3(0, hotendLen, 0).applyQuaternion(nozzleGroup.quaternion);
        nozzleGroup.position.copy(cogGroup.position).sub(topVec);
      }
      if (toolheadPunchIn && toolheadExplode) {
        nozzleGroup.position.z += 0.34;
        nozzleGroup.position.y -= 0.38;
      }
      addLayered(nozzleGroup, "toolhead");

      // Publish where the toolhead was just drawn (mm from the X-beam axis node, backend axes) so
      // the backend can check it against toolhead_structure.visual_placement.
      {
        const toBackendMm = (v: THREE.Vector3): [number, number, number] => [
          Math.round(((v.x - thAnchor.x) / SCALE) * 1000) / 1000,
          Math.round((-(v.z - thAnchor.z) / SCALE) * 1000) / 1000,
          Math.round(((v.y - thAnchor.y) / SCALE) * 1000) / 1000,
        ];
        const cadSeated =
          Boolean(cadPort1Three) && !isDeltaArch && (isCadSelfContainedToolhead || isCadTopMountToolhead);
        // How far the toolhead's bolt face is drawn from the carriage block's, at four points
        // 10 mm out from Port 0: zero when the two are drawn as one bolted body.
        let boltFaceGapMm: number | null = null;
        if (cadSeated && cadPort1Three && !staticExploded) {
          const d = 10 * SCALE;
          const probes = (
            isCadTopMountToolhead
              ? [
                  [d, 0, d],
                  [-d, 0, d],
                  [d, 0, -d],
                  [-d, 0, -d],
                ]
              : [
                  [d, d, 0],
                  [-d, d, 0],
                  [d, -d, 0],
                  [-d, -d, 0],
                ]
          ).map(([px, py, pz]) => new THREE.Vector3(px, py, pz).add(cadPort0LocalInTh));
          // Port 0 is at -Port 1 inside the hotend-mount group
          const offsetInToolhead = cadPort0LocalInTh.clone().add(cadPort1Three).negate();
          boltFaceGapMm =
            Math.round(
              (boltedFaceGap(
                thGroup.position,
                thGroup.quaternion,
                cogGroup.position,
                cogGroup.quaternion,
                probes,
                offsetInToolhead
              ) /
                SCALE) *
                1000
            ) / 1000;
        }
        publishSceneState({
          view_mode: viewMode,
          rest_pose: viewMode !== "fea_stress" && !(toolheadPunchIn && toolheadExplode),
          toolhead: {
            cad_toolhead: toolheadGlbLoaded,
            toolhead_asset_url: toolheadVisualGlbUrl ?? null,
            hotend_asset_url: hotendGlbLoaded ? (hotendVisualGlbUrl ?? null) : null,
            // The CAD mesh sits at -Port 1 inside the hotend-mount group, so its origin (Port 0) is:
            port0_from_xbeam_axis_mm:
              cadSeated && cadPort1Three
                ? toBackendMm(
                    cogGroup.position
                      .clone()
                      .sub(cadPort1Three.clone().applyQuaternion(cogGroup.quaternion))
                  )
                : null,
            carriage_bolt_face_gap_mm: boltFaceGapMm,
            hotend_mount_from_xbeam_axis_mm: toBackendMm(cogGroup.position),
            nozzle_tip_from_xbeam_axis_mm: toBackendMm(nozzleGroup.position),
            hotend_drop_mm: Math.round((hotendLen / SCALE) * 1000) / 1000,
            hotend_yaw_deg: hotendVisualGlbUrl?.includes("/assemblies/")
              ? 0
              : (cadToolheadPorts?.hotend_yaw_deg ?? 0),
          },
        });
      }

      // =====================================================================
      // CLEAN PUNCH-IN & FEA/MODAL ENGINEERING OVERLAYS
      // Assembly view = PURE clean CAD (zero floating rings or pips!)
      // FEA & Modal Punch-In = subtle translucent cyan rest ghost + tiny 1.5 mm node pips/crosshairs
      // =====================================================================
      if (
        (viewMode === "fea_stress" || viewMode === "modal") &&
        basePos[thNodeId] &&
        basePos[cogNodeId] &&
        basePos[nozNodeId]
      ) {
        const ghostGeo = new THREE.BufferGeometry().setFromPoints([
          baseTh,
          stage2RestPos,
          stage3RestPos,
        ]);
        const ghostMat = new THREE.LineBasicMaterial({
          color: toolheadPunchIn ? 0x38bdf8 : 0x94a3b8,
          transparent: true,
          opacity: toolheadPunchIn ? 0.45 : 0.35,
        });
        addLayered(new THREE.Line(ghostGeo, ghostMat), "toolhead");

        if (toolheadPunchIn) {
          // Faint translucent cyan undeformed ghost silhouette of extruder + hotend + nozzle
          const ghostSilMat = new THREE.MeshBasicMaterial({
            color: 0x38bdf8,
            wireframe: true,
            transparent: true,
            opacity: 0.16,
            depthWrite: false,
          });
          const ghostBody = new THREE.Mesh(
            new THREE.BoxGeometry(extWidth, 0.24, 0.24),
            ghostSilMat
          );
          ghostBody.position.set(
            stage2RestPos.x,
            stage2RestPos.y + clampBotY + clampH + 0.11,
            stage2RestPos.z
          );
          addLayered(ghostBody, "toolhead");

          const ghostHotendGrp = new THREE.Group();
          const ghostNoz = new THREE.Mesh(new THREE.ConeGeometry(0.044, 0.092, 10), ghostSilMat);
          ghostNoz.rotation.x = Math.PI;
          ghostNoz.position.y = 0.046;
          ghostHotendGrp.add(ghostNoz);
          const ghostShellR = isChubeHotend ? (isChubeCompact ? 0.111 : 0.127) : 0.096;
          const ghostShellLen = Math.max(topY - 0.14, 0.16);
          const ghostShell = new THREE.Mesh(
            new THREE.CylinderGeometry(ghostShellR, ghostShellR, ghostShellLen, 12),
            ghostSilMat
          );
          ghostShell.position.y = 0.14 + ghostShellLen * 0.5;
          ghostHotendGrp.add(ghostShell);
          ghostHotendGrp.position.copy(stage3RestPos);
          addLayered(ghostHotendGrp, "toolhead");

          // Live nozzle-tip displacement vector line (rest tip -> deflected/animated tip)
          const dispLineGeo = new THREE.BufferGeometry().setFromPoints([
            stage3RestPos.clone(),
            nozzleGroup.position.clone(),
          ]);
          const dispLineMat = new THREE.LineBasicMaterial({
            color: 0xf43f5e,
            transparent: true,
            opacity: 0.88,
          });
          const dispLine = new THREE.Line(dispLineGeo, dispLineMat);
          dispLine.frustumCulled = false;
          addLayered(dispLine, "toolhead");
          if (viewMode === "modal") {
            stateRef.current.modalNozzleDispLine = dispLine;
          }

          // Crisp, tiny 1.5 mm translucent engineering node pips + delicate crosshairs (NO clunky torus donuts!)
          const pipGeo = new THREE.SphereGeometry(0.015, 10, 10);
          const addNodePip = (pos: THREE.Vector3, colorHex: number) => {
            const pipMat = new THREE.MeshBasicMaterial({
              color: colorHex,
              transparent: true,
              opacity: 0.72,
              depthWrite: false,
            });
            const pip = new THREE.Mesh(pipGeo, pipMat);
            pip.position.copy(pos);
            addLayered(pip, "toolhead");

            const tick = 0.038;
            const crossGeo = new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(pos.x - tick, pos.y, pos.z),
              new THREE.Vector3(pos.x + tick, pos.y, pos.z),
              new THREE.Vector3(pos.x, pos.y - tick, pos.z),
              new THREE.Vector3(pos.x, pos.y + tick, pos.z),
              new THREE.Vector3(pos.x, pos.y, pos.z - tick),
              new THREE.Vector3(pos.x, pos.y, pos.z + tick),
            ]);
            const crossMat = new THREE.LineBasicMaterial({
              color: colorHex,
              transparent: true,
              opacity: 0.48,
            });
            addLayered(new THREE.LineSegments(crossGeo, crossMat), "toolhead");
          };
          addNodePip(baseTh, 0x38bdf8); // Carriage node on X-beam
          addNodePip(stage2RestPos, 0xfbbf24); // Hotend mount / Stage 2 pivot
          addNodePip(stage3RestPos, 0xf43f5e); // Rest nozzle tip
        }
      }

      if (viewMode === "modal") {
        const collarRelToTh = stage2RestPos.clone().sub(baseTh);
        const xClampHalf = boltSpanX * 0.55;
        const wClampHalf = boltSpanW * 0.55;
        const bpPivotLocal = new THREE.Vector3();
        if (isDeltaArch) {
          bpPivotLocal.set(0, 0, 0);
        } else if (xRailMountTool === "front") {
          // Hinge at bottom edge of the 4-screw hard-clamped bolted pad
          bpPivotLocal.set(0, -wClampHalf, beamHalfZ + carTotalH);
        } else if (xRailMountTool === "top") {
          bpPivotLocal.set(0, beamHalfY + carTotalH, wClampHalf);
        } else if (xRailMountTool === "bottom") {
          bpPivotLocal.set(0, -(beamHalfY + carTotalH), wClampHalf);
        } else {
          bpPivotLocal.set(0, 0, wClampHalf);
        }

        const bodyRootLocal = isDeltaArch
          ? new THREE.Vector3(0, -collarYRelToTh, 0)
          : cadPort1Three
            ? new THREE.Vector3(-cadPort1Three.x, -cadPort1Three.y, -cadPort1Three.z)
            : new THREE.Vector3(0, 0, rearBridgeZ);

        const plateInnerZRef = backplateFrontZ - plateThick;
        const topFlangeY0Ref = beamHalfY + carTotalH;
        const frontBackplateBotMinY = Math.min(-beamHalfY - 0.09, collarYRelToTh - 0.015);
        const frontBackplateTopMinY = Math.max(
          beamHalfY + 0.09,
          plateH * 0.5,
          collarYRelToTh + clampH + 0.02
        );

        const computeBackplateS = (x: number, y: number, z: number): number => {
          if (isDeltaArch) {
            const r = Math.hypot(x, z);
            return THREE.MathUtils.clamp((0.3 - r) / (0.3 - 0.145), 0, 1);
          }
          if (xRailMountTool === "front") {
            // Hard-mounted 4-screw clamped zone: strictly zero elastic bending across the bolted pad
            if (Math.abs(x) <= xClampHalf && Math.abs(y) <= wClampHalf) {
              return 0;
            }
            const yBotSpan = Math.max(
              -wClampHalf - Math.min(collarYRelToTh, frontBackplateBotMinY),
              0.08
            );
            const sYBot =
              y < -wClampHalf ? THREE.MathUtils.clamp((-wClampHalf - y) / yBotSpan, 0, 1) : 0;
            const yTopSpan = Math.max(frontBackplateTopMinY - wClampHalf, 0.12);
            const sYTop =
              y > wClampHalf ? THREE.MathUtils.clamp((y - wClampHalf) / yTopSpan, 0, 1) * 0.35 : 0;
            const xWingSpan = Math.max(plateW * 0.5 - xClampHalf, 0.08);
            const sX = THREE.MathUtils.clamp((Math.abs(x) - xClampHalf) / xWingSpan, 0, 1);
            return THREE.MathUtils.clamp(Math.max(sYBot, 0.55 * sX, sYTop), 0, 1);
          }
          // Hard-mounted 4-screw horizontal bolted pad on top/bottom MGN carriage face
          if (Math.abs(x) <= xClampHalf && z <= wClampHalf) {
            return 0;
          }
          const sZ = THREE.MathUtils.clamp(
            (z - wClampHalf) / Math.max(plateInnerZRef - wClampHalf, 0.08),
            0,
            1
          );
          const xWingSpan = Math.max(plateW * 0.5 - xClampHalf, 0.08);
          const sX = THREE.MathUtils.clamp((Math.abs(x) - xClampHalf) / xWingSpan, 0, 1);
          if (xRailMountTool === "top") {
            const sDrop = THREE.MathUtils.clamp(
              (topFlangeY0Ref - y) / Math.max(topFlangeY0Ref - (collarYRelToTh + clampH), 0.16),
              0,
              1
            );
            return THREE.MathUtils.clamp(Math.max(0.65 * sZ + 0.35 * sZ * sDrop, 0.25 * sX), 0, 1);
          }
          if (xRailMountTool === "bottom") {
            const sRise = THREE.MathUtils.clamp(
              (y + topFlangeY0Ref) / Math.max(topFlangeY0Ref * 1.5, 0.18),
              0,
              1
            );
            return THREE.MathUtils.clamp(Math.max(0.75 * sZ + 0.25 * sZ * sRise, 0.25 * sX), 0, 1);
          }
          return THREE.MathUtils.clamp(Math.max(sZ, 0.25 * sX), 0, 1);
        };

        const collarBpS = isDeltaArch
          ? 1.0
          : computeBackplateS(collarRelToTh.x, collarRelToTh.y, backplateFrontZ);
        const collarBpW = 0.5 * collarBpS * collarBpS * (3 - collarBpS);

        const computeBodyS = (x: number, y: number, z: number): number => {
          if (isDeltaArch) {
            const yMountInCog = Math.max(-collarYRelToTh, 0.12);
            return THREE.MathUtils.clamp((yMountInCog - y) / yMountInCog, 0, 1);
          }
          if (cadPort1Three) {
            // Self-contained CAD monoblock bolted directly to the MGN carriage at Port 0 = bodyRootLocal:
            // keep the entire 4x M3 bolted mounting pad 100% solid (s2 = 0, zero sliding or separation)
            // and transition C1-smoothly into elastic flexure outward toward Port 1 (s2 = 1 at Port 1)!
            const dx = Math.abs(x - bodyRootLocal.x);
            const dy = Math.abs(y - bodyRootLocal.y);
            const dz = z - bodyRootLocal.z; // +Z projects forward away from MGN carriage face
            const padHalfX = Math.max(boltSpanX * 0.68, 0.135);
            const padHalfY = Math.max(boltSpanW * 0.68, 0.135);
            const padDepthZ = 0.038; // 3.8 mm clamped mounting flange under the 4x M3 screws
            if (dx <= padHalfX && dy <= padHalfY && dz <= padDepthZ) {
              return 0;
            }
            const ex = Math.max(0, dx - padHalfX);
            const ey = Math.max(0, dy - padHalfY);
            const ez = Math.max(0, dz - padDepthZ);
            const refEx = Math.max(0, Math.abs(cadPort1Three.x) - padHalfX);
            const refEy = Math.max(0, Math.abs(cadPort1Three.y) - padHalfY);
            const refEz = Math.max(0, cadPort1Three.z - padDepthZ);
            const refSpan = Math.max(Math.hypot(refEx, refEy, refEz), 0.08);
            const sRadial = Math.hypot(ex, ey, ez) / refSpan;
            // Forward Z projection locks the entire front hotend centerline plane (Port 1 + Hotend_Brace)
            // to flex coherently (s = 1) while keeping the 4-bolt MGN pad strictly rigid (s = 0).
            const sForward = refEz > 0.02 ? ez / refEz : 0;
            return THREE.MathUtils.clamp(Math.max(sRadial, sForward), 0, 1);
          }
          const bodySpanZ = Math.max(Math.abs(rearBridgeZ) * 0.65, 0.09);
          return THREE.MathUtils.clamp((z - rearBridgeZ) / bodySpanZ, 0, 1);
        };

        const resolvedModalHotendStyle = thStruct?.cad_hotend_braced
          ? "braced"
          : isChubeHotend
            ? "chube_6bolt_m3_18pcd"
            : hotendMountStyle;
        const hotendLut = getHotendProfileLUT(resolvedModalHotendStyle);
        const elasticMeshes: ElasticDeformMesh[] = [];
        const replacedGeos = new Set<THREE.BufferGeometry>();

        const registerElasticGroup = (
          targetGroup: THREE.Group,
          stage: "backplate" | "body" | "hotend"
        ) => {
          targetGroup.updateMatrixWorld(true);
          const invTargetWorld = targetGroup.matrixWorld.clone().invert();
          const meshesToBake: THREE.Mesh[] = [];
          targetGroup.traverseVisible((obj) => {
            if (obj instanceof THREE.Mesh && obj.geometry) {
              meshesToBake.push(obj);
            }
          });
          const relMatrix = new THREE.Matrix4();
          for (const child of meshesToBake) {
            relMatrix.multiplyMatrices(invTargetWorld, child.matrixWorld);
            const origGeo = child.geometry;
            const bakedGeo = origGeo.clone();
            bakedGeo.applyMatrix4(relMatrix);

            const rawPosAttr = bakedGeo.getAttribute("position");
            if (!rawPosAttr || rawPosAttr.count === 0) {
              bakedGeo.dispose();
              continue;
            }
            const count = rawPosAttr.count;
            let posAttr: THREE.BufferAttribute;
            if (
              rawPosAttr instanceof THREE.BufferAttribute &&
              rawPosAttr.array instanceof Float32Array
            ) {
              posAttr = rawPosAttr;
            } else {
              const flatPos = new Float32Array(count * 3);
              for (let i = 0; i < count; i++) {
                flatPos[i * 3] = rawPosAttr.getX(i);
                flatPos[i * 3 + 1] = rawPosAttr.getY(i);
                flatPos[i * 3 + 2] = rawPosAttr.getZ(i);
              }
              posAttr = new THREE.BufferAttribute(flatPos, 3);
              bakedGeo.setAttribute("position", posAttr);
            }

            const rawNormAttr = bakedGeo.getAttribute("normal");
            let restNorm: Float32Array | null = null;
            if (rawNormAttr && rawNormAttr.count === count) {
              if (
                rawNormAttr instanceof THREE.BufferAttribute &&
                rawNormAttr.array instanceof Float32Array
              ) {
                restNorm = new Float32Array(rawNormAttr.array);
              } else {
                const flatNorm = new Float32Array(count * 3);
                for (let i = 0; i < count; i++) {
                  flatNorm[i * 3] = rawNormAttr.getX(i);
                  flatNorm[i * 3 + 1] = rawNormAttr.getY(i);
                  flatNorm[i * 3 + 2] = rawNormAttr.getZ(i);
                }
                bakedGeo.setAttribute("normal", new THREE.BufferAttribute(flatNorm, 3));
                restNorm = new Float32Array(flatNorm);
              }
            }

            child.geometry = bakedGeo;
            if (child.parent !== targetGroup) {
              targetGroup.add(child);
            }
            child.position.set(0, 0, 0);
            child.rotation.set(0, 0, 0);
            child.scale.set(1, 1, 1);
            child.updateMatrix();
            replacedGeos.add(origGeo);

            const restPos = new Float32Array(posAttr.array as Float32Array);
            const flexS = new Float32Array(count);

            let bpFlexS: Float32Array | undefined;
            let hotendSlope: Float32Array | undefined;
            let hotendDisp: Float32Array | undefined;

            if (stage === "backplate") {
              for (let i = 0; i < count; i++) {
                const o = i * 3;
                flexS[i] = computeBackplateS(restPos[o], restPos[o + 1], restPos[o + 2]);
              }
            } else if (stage === "body") {
              bpFlexS = new Float32Array(count);
              for (let i = 0; i < count; i++) {
                const o = i * 3;
                const qx = restPos[o];
                const qy = restPos[o + 1];
                const qz = restPos[o + 2];
                flexS[i] = computeBodyS(qx, qy, qz);
                if (isDeltaArch) {
                  bpFlexS[i] = 1.0;
                } else {
                  // Evaluate Stage-1 backplate flex at the projected rear mounting plane (bit-for-bit seam lock!)
                  bpFlexS[i] = computeBackplateS(
                    qx + collarRelToTh.x,
                    qy + collarRelToTh.y,
                    backplateFrontZ
                  );
                }
              }
            } else {
              hotendSlope = new Float32Array(count);
              hotendDisp = new Float32Array(count);
              const invLen = 1 / Math.max(hotendLen, 0.1);
              for (let i = 0; i < count; i++) {
                const y0 = restPos[i * 3 + 1];
                const s = THREE.MathUtils.clamp((hotendLen - y0) * invLen, 0, 1);
                flexS[i] = s;
                hotendSlope[i] = sampleProfileLUT(hotendLut.slope, s);
                hotendDisp[i] = sampleProfileLUT(hotendLut.disp, s);
              }
            }

            bakedGeo.computeBoundingBox();
            bakedGeo.computeBoundingSphere();
            if (bakedGeo.boundingSphere) {
              bakedGeo.boundingSphere.radius += 0.45;
            }

            elasticMeshes.push({
              mesh: child,
              geometry: bakedGeo,
              restPos,
              restNorm,
              flexS,
              bpFlexS,
              hotendSlope,
              hotendDisp,
              stage,
            });
          }
        };

        registerElasticGroup(backplateGroup, "backplate");
        registerElasticGroup(cogGroup, "body");
        registerElasticGroup(nozzleGroup, "hotend");

        // Dispose any original shared/unshared geometries replaced during elastic baking (zero WebGL leaks)
        const liveThGeos = new Set<THREE.BufferGeometry>();
        thGroup.traverse((obj) => {
          if (obj instanceof THREE.Mesh && obj.geometry) {
            liveThGeos.add(obj.geometry);
          }
        });
        replacedGeos.forEach((g) => {
          if (!liveThGeos.has(g)) g.dispose();
        });

        stateRef.current.modalToolhead = thGroup;
        stateRef.current.modalRailShoe =
          railShoeGroup.children.length > 0 ? railShoeGroup : undefined;
        stateRef.current.modalToolheadNodeId = thNodeId;
        stateRef.current.modalBackplateGroup = backplateGroup;
        stateRef.current.modalCogMarker = cogGroup;
        stateRef.current.modalCogNodeId = cogNodeId;
        stateRef.current.modalCogParentNodeId = thNodeId;
        stateRef.current.modalCogOffset.copy(stage2Offset);
        stateRef.current.modalNozzleMarker = nozzleGroup;
        stateRef.current.modalNozzleNodeId = nozNodeId;
        stateRef.current.modalNozzleRefNodeId = cogNodeId;
        stateRef.current.modalNozzleOffset.copy(stage3Offset);
        stateRef.current.modalNozzleBaseDir.copy(baseHotendRefDir);
        stateRef.current.modalHotendLen = hotendLen;
        stateRef.current.modalElasticMeshes = elasticMeshes;
        stateRef.current.modalRailFlexFrac = stageRailFrac;
        stateRef.current.modalPlateFlexFrac = stagePlateFrac;
        stateRef.current.modalBodyFlexFrac = stageBodyFrac;
        stateRef.current.modalCollarBpW = collarBpW;
        stateRef.current.modalHotendStyle = resolvedModalHotendStyle;
        stateRef.current.modalHotendBraced = Boolean(thStruct?.cad_hotend_braced);
        stateRef.current.modalBackplatePivotLocal.copy(bpPivotLocal);
        stateRef.current.modalRailPivotLocal.copy(railPivotLocal);
        stateRef.current.modalBodyRootLocal.copy(bodyRootLocal);
        stateRef.current.modalCollarRelToTh.copy(collarRelToTh);
        stateRef.current.modalBodyDepthRef = isDeltaArch ? 0.22 : Math.max(Math.abs(rearBridgeZ) + 0.12, 0.24);
      }
    } else if (thAnchor) {
      // Translucent toolhead reference in Virtual Print (toolpath) mode
      const thGroup = new THREE.Group();
      const [ex, ey, ez] = geom.toolhead_envelope_mm;
      const body = new THREE.Mesh(
        new THREE.BoxGeometry(ex * SCALE, ez * SCALE * 0.72, ey * SCALE),
        new THREE.MeshStandardMaterial({
          color: 0xe63946,
          roughness: 0.4,
          transparent: true,
          opacity: 0.35,
        })
      );
      body.position.y = -ez * SCALE * 0.2;
      thGroup.add(body);

      const nozzle = new THREE.Mesh(
        new THREE.ConeGeometry(0.08, 0.22, 10),
        new THREE.MeshStandardMaterial({ color: 0xfbbf24, metalness: 0.85, roughness: 0.2 })
      );
      nozzle.rotation.x = Math.PI;
      nozzle.position.y = -ez * SCALE * 0.65;
      thGroup.add(nozzle);

      thGroup.position.copy(thAnchor);
      addLayered(thGroup, "toolhead");
    }

    // Glowing #1 Problem Area hotspot beacon in Adjoint ROI (sensitivity) mode
    if (viewMode === "sensitivity" && sim.sensitivity) {
      let primarySub: SubsystemKey | undefined = sim.sensitivity.primary_problem_subsystem;
      if (!primarySub && sim.sensitivity.subsystem_breakdown) {
        let bestShare = -1;
        for (const key of SUBSYSTEM_ORDER) {
          const share = sim.sensitivity.subsystem_breakdown[key]?.compliance_share_pct ?? -1;
          if (share > bestShare) {
            bestShare = share;
            primarySub = key;
          }
        }
      }

      let beaconCenter: THREE.Vector3 | null = null;
      let beaconRadius = 0.48;
      if (primarySub === "toolhead" && cogAnchor && nozAnchor) {
        beaconCenter = cogAnchor.clone().lerp(nozAnchor, 0.42);
        beaconRadius = 0.44;
      } else if (primarySub === "gantry") {
        if (basePos["y_car_l"] && basePos["y_car_r"]) {
          beaconCenter = basePos["y_car_l"].clone().add(basePos["y_car_r"]).multiplyScalar(0.5);
        } else if (thAnchor) {
          beaconCenter = thAnchor.clone();
        }
        beaconRadius = 0.56;
      } else if (primarySub === "bed") {
        beaconCenter = bedBaseCenter.clone().add(new THREE.Vector3(0, 0.08, 0));
        beaconRadius = 0.72;
      } else if (primarySub === "frame") {
        const topTargetId = sim.sensitivity.top_stiffen_targets?.[0]?.id;
        const targetMember = topTargetId
          ? geom.members.find((mm) => mm.id === topTargetId)
          : undefined;
        if (targetMember && basePos[targetMember.start_id] && basePos[targetMember.end_id]) {
          beaconCenter = basePos[targetMember.start_id]
            .clone()
            .add(basePos[targetMember.end_id])
            .multiplyScalar(0.5);
          beaconRadius = 0.52;
        }
      }

      if (beaconCenter) {
        const beaconGroup = new THREE.Group();
        const outerRing = new THREE.Mesh(
          new THREE.TorusGeometry(beaconRadius, 0.022, 12, 36),
          new THREE.MeshBasicMaterial({
            color: 0xef4444,
            transparent: true,
            opacity: 0.78,
          })
        );
        outerRing.rotation.x = Math.PI * 0.5;
        beaconGroup.add(outerRing);

        const vertRing = new THREE.Mesh(
          new THREE.TorusGeometry(beaconRadius * 0.82, 0.014, 10, 32),
          new THREE.MeshBasicMaterial({
            color: 0xfca5a5,
            transparent: true,
            opacity: 0.52,
          })
        );
        beaconGroup.add(vertRing);

        beaconGroup.position.copy(beaconCenter);
        group.add(beaconGroup);
      }
    }

    // Virtual Print Toolpath overlay
    if (viewMode === "toolpath" && sim.virtual_print.segments.length > 0) {
      const positions: number[] = [];
      const colors: number[] = [];
      const defectHex: Record<string, string> = {
        ok: "#22c55e",
        ringing: "#f59e0b",
        smoothing: "#fb923c",
        underextrusion: "#ef4444",
        step_skip: "#d946ef",
        belt_slip: "#f43f5e",
        cooling: "#38bdf8",
        travel: "#475569",
      };

      for (const seg of sim.virtual_print.segments) {
        if (seg.layer_index > layerLimit) continue;
        if (!seg.is_extrusion) continue; // keep view crisp with extrusion moves
        const p0 = toThree(
          [orig[0] + seg.start_mm[0], orig[1] + seg.start_mm[1], orig[2] + seg.start_mm[2]],
          cx,
          cy
        );
        const p1 = toThree(
          [orig[0] + seg.end_mm[0], orig[1] + seg.end_mm[1], orig[2] + seg.end_mm[2]],
          cx,
          cy
        );
        positions.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);
        const col = new THREE.Color(defectHex[seg.defect] || "#22c55e");
        colors.push(col.r, col.g, col.b, col.r, col.g, col.b);
      }

      if (positions.length > 0) {
        const tpGeo = new THREE.BufferGeometry();
        tpGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
        tpGeo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
        const tpMat = new THREE.LineBasicMaterial({ vertexColors: true });
        group.add(new THREE.LineSegments(tpGeo, tpMat));
      }
    }

    // Reconcile pinned Part Inspector selection with newly built meshes after spec/mode change
    if (stateRef.current.pinnedKey) {
      const matched = stateRef.current.inspectableMeshes.find(
        (mesh) => (mesh.userData?.inspectInfo as InspectedPartInfo | undefined)?.key === stateRef.current.pinnedKey
      );
      if (matched && matched.userData?.inspectInfo) {
        stateRef.current.pinnedMesh = matched;
        applyInspectHighlight(matched, "pin", 0.65);
        setPinnedPart(matched.userData.inspectInfo as InspectedPartInfo);
      } else {
        stateRef.current.pinnedMesh = null;
        stateRef.current.pinnedKey = null;
        setPinnedPart(null);
      }
    }
    applyFeaVisibility(
      hiddenFeaLayersRef.current,
      hiddenFeaPartsRef.current,
      viewMode,
      flexIsolationRef.current,
      flexIsolationStyleRef.current
    );
    } finally {
      requestRenderRef.current?.();
    }
  }, [
    sim,
    solidFea,
    tetFea,
    showTetPart,
    topoResult,
    showCarvedGhost,
    viewMode,
    selectedModeIdx,
    feaScale,
    feaLoadCase,
    layerLimit,
    adjointLens,
    modalColorMode,
    modalScaleMode,
    showBedWarp,
    toolheadPunchIn,
    toolheadExplode,
    cadGlbVersion,
  ]);

  // Smooth camera transition into / out of Toolhead Punch-In macro view
  useEffect(() => {
    const cam = stateRef.current.camera;
    const ctrl = stateRef.current.controls;
    if (!cam || !ctrl) return;

    const wasPunchIn = prevPunchInRef.current;
    const hadSimBefore = hadSimForPunchInRef.current;
    if (sim) {
      hadSimForPunchInRef.current = true;
    }
    prevPunchInRef.current = toolheadPunchIn;

    if (toolheadPunchIn && sim) {
      const geom = sim.geometry;
      const thId = geom.toolhead_node_id || "toolhead";
      const cogId = geom.toolhead_cog_node_id || "toolhead_cog";
      const nozId = geom.nozzle_node_id || "nozzle_tip";
      const bp = stateRef.current.basePositions;
      const pTh = bp[thId];
      const pCog = bp[cogId];
      const pNoz = bp[nozId];

      let mid: THREE.Vector3 | null = null;
      const isDeltaCam = geom.architecture === "delta";
      if (pTh && pNoz) {
        // Frame vertically from X-beam/extruder down to nozzle tip, shifted slightly forward into the toolhead center
        mid = new THREE.Vector3(
          pTh.x,
          pTh.y * 0.44 + pNoz.y * 0.56,
          pTh.z + (isDeltaCam ? 0 : 0.24)
        );
      } else if (pCog) {
        mid = pCog.clone();
      } else if (pTh) {
        mid = pTh.clone();
      }

      if (mid) {
        if (!wasPunchIn) {
          if (!hadSimBefore && hadSavedCameraOnMountRef.current) {
            // Restored from a reload while already in Toolhead Punch-In: keep the saved camera pose
            lastPunchTargetRef.current = mid.clone();
          } else {
            // Save current full-printer camera pose to restore smoothly on exit
            savedCameraRef.current = {
              pos: cam.position.clone(),
              target: ctrl.target.clone(),
            };
            // Front-right 3/4 slightly-below-gantry macro view (~220 mm distance) so the X-beam, linear rail,
            // MGN carriage, backplate, extruder, and full exposed hotend down to nozzle tip are framed front-and-center!
            const macroOffset = new THREE.Vector3(1.26, -0.22, 1.78);
            cameraAnimRef.current.targetLook.copy(mid);
            cameraAnimRef.current.targetPos.copy(mid).add(macroOffset);
            cameraAnimRef.current.active = true;
            lastPunchTargetRef.current = mid.clone();
            requestRenderRef.current?.();
          }
        } else if (
          !lastPunchTargetRef.current ||
          lastPunchTargetRef.current.distanceTo(mid) > 0.08
        ) {
          // Toolhead position moved (e.g., user adjusted X/Y/Z test position) — smoothly shift camera by delta
          const delta = lastPunchTargetRef.current
            ? mid.clone().sub(lastPunchTargetRef.current)
            : new THREE.Vector3();
          cameraAnimRef.current.targetLook.copy(mid);
          cameraAnimRef.current.targetPos.copy(cam.position).add(delta);
          cameraAnimRef.current.active = true;
          lastPunchTargetRef.current = mid.clone();
          requestRenderRef.current?.();
        }
      }
    } else if (wasPunchIn && !toolheadPunchIn) {
      // Restore previous camera position & full-printer target smoothly
      const saved = savedCameraRef.current;
      if (saved) {
        cameraAnimRef.current.targetPos.copy(saved.pos);
        cameraAnimRef.current.targetLook.copy(saved.target);
      } else {
        cameraAnimRef.current.targetPos.set(7.5, 6.2, 8.2);
        cameraAnimRef.current.targetLook.set(0, 2.3, 0);
      }
      cameraAnimRef.current.active = true;
      lastPunchTargetRef.current = null;
      requestRenderRef.current?.();
    }
  }, [toolheadPunchIn, sim]);

  const maxLayers = Math.max(0, (sim?.virtual_print.layer_count ?? 1) - 1);
  const clampedModeIdx =
    sim && sim.modal_fea.modes.length > 0
      ? Math.min(selectedModeIdx, sim.modal_fea.modes.length - 1)
      : 0;
  const activeMode = sim?.modal_fea.modes[clampedModeIdx];
  const limitingSummary = sim?.modal_fea.limiting_modal_summary;
  const primaryLimitingModeIdx =
    sim && sim.modal_fea.modes.length > 0
      ? (() => {
          if (limitingSummary?.primary_structural_mode_number != null) {
            const byNum = sim.modal_fea.modes.findIndex(
              (m) => m.mode_number === limitingSummary.primary_structural_mode_number
            );
            if (byNum >= 0) return byNum;
          }
          return sim.modal_fea.modes.findIndex((m) => Boolean(m.is_primary_limiting_mode));
        })()
      : -1;
  const primaryLimitingModeNum =
    limitingSummary?.primary_structural_mode_number ??
    (primaryLimitingModeIdx >= 0 ? sim?.modal_fea.modes[primaryLimitingModeIdx]?.mode_number : undefined);

  const xRailMountHud: XRailMountType =
    sim?.geometry.linear_rails?.x_rail_mount ??
    sim?.spec.gantry.x_rail_mount ??
    (sim?.spec.gantry.dual_x_rails ? "dual_top_bottom" : "front");
  const yRailMountHud: YRailMountType =
    sim?.geometry.linear_rails?.y_rail_mount ?? sim?.spec.gantry.y_rail_mount ?? "top";
  const isCoreXyHud = sim?.geometry.architecture === "corexy";
  const X_MOUNT_HUD_LABELS: Record<XRailMountType, string> = {
    front: "Front",
    top: "Top",
    bottom: "Bottom",
    dual_top_bottom: "Dual Top+Bot",
  };
  const Y_MOUNT_HUD_LABELS: Record<YRailMountType, string> = {
    top: "Top",
    inner: "Inner",
    bottom: "Bottom",
  };
  const railHudBadgeText =
    sim &&
    sim.geometry.architecture !== "delta" &&
    (xRailMountHud !== "front" || (isCoreXyHud && yRailMountHud !== "top"))
      ? isCoreXyHud
        ? `X ${X_MOUNT_HUD_LABELS[xRailMountHud]} · Y ${Y_MOUNT_HUD_LABELS[yRailMountHud]}`
        : `X ${X_MOUNT_HUD_LABELS[xRailMountHud]}`
      : null;

  const bedPlateFeaHud = sim?.bed_plate_fea ?? null;
  const bedPlateFlatnessHudUm =
    bedPlateFeaHud != null
      ? (bedPlateFeaHud.plate_flatness_um ?? bedPlateFeaHud.total_flatness_error_um)
      : null;
  const canShowBedWarpHud =
    Boolean(bedPlateFeaHud) &&
    (viewMode === "assembly" ||
      viewMode === "fea_stress" ||
      viewMode === "modal" ||
      viewMode === "sensitivity");
  const bedWarpHintHot =
    canShowBedWarpHud &&
    !showBedWarp &&
    (bedPlateFlatnessHudUm ?? 0) >= 50;
  const bedWarpActive = canShowBedWarpHud && showBedWarp && Boolean(bedPlateFeaHud);
  const activeToolsCount =
    (toolheadPunchIn ? 1 : 0) + (bedWarpActive ? 1 : 0) + (showHudDetails ? 1 : 0);
  const hasContextTools =
    canPunchIn || (canShowBedWarpHud && Boolean(bedPlateFeaHud));
  const isInteractivePrinterView =
    viewMode === "assembly" ||
    viewMode === "fea_stress" ||
    viewMode === "modal" ||
    viewMode === "sensitivity";
  const isPrinterAssemblyView = isInteractivePrinterView || viewMode === "toolpath";
  const rankedFlexParts = useMemo(
    () => buildRankedFlexParts(sim, viewMode, activeMode),
    [sim, viewMode, activeMode]
  );
  const topFlexItem = rankedFlexParts[0] ?? null;
  const flexIsoActive = isPrinterAssemblyView && isFlexIsolationActive(flexIsolation);
  const flexIsoLabel = flexIsoActive ? describeFlexIsolation(flexIsolation) : "";
  const hasEnclosurePanelsHud = Boolean(
    sim?.geometry.shell_panels?.some(
      (p) => p.bay !== "backbone" && p.bay !== "top_brace" && p.bay !== "front_brace"
    )
  );
  const displayVisLayers = hasEnclosurePanelsHud
    ? FEA_VIS_LAYERS
    : FEA_VIS_LAYERS.filter((l) => l.id !== "panels");
  const hiddenTotalCount = hiddenFeaLayers.size + hiddenFeaParts.size;
  const hasHiddenVisibility = isPrinterAssemblyView && hiddenTotalCount > 0;

  const isPinnedPartIsolated = useMemo(() => {
    if (!pinnedPart || !flexIsoActive) return false;
    if (flexIsolation.kind === "part_key") {
      return (
        flexIsolation.partKey === pinnedPart.key ||
        (Boolean(pinnedPart.toolheadPartKey) &&
          flexIsolation.toolheadPartKey === pinnedPart.toolheadPartKey)
      );
    }
    if (flexIsolation.kind === "part_group") {
      return flexIsolation.partGroupId === pinnedPart.partGroupId;
    }
    return false;
  }, [pinnedPart, flexIsoActive, flexIsolation]);

  // Collect every inspectable CAD superelement / hardware part on the printer
  const isolatedCadPartOptions = useMemo<IsolatedCadPartOption[]>(() => {
    if (!sim) return [];
    const opts: IsolatedCadPartOption[] = [];
    const seen = new Set<string>();
    const pushOpt = (opt: IsolatedCadPartOption) => {
      if (seen.has(opt.id)) return;
      seen.add(opt.id);
      opts.push(opt);
    };

    const thStruct = sim.geometry.toolhead_structure;
    const partFields =
      viewMode === "modal" ? activeMode?.mode_part_fields : sim.static_fea.part_fields;
    const legacyThFields =
      viewMode === "modal"
        ? activeMode?.toolhead_mode_fields
        : sim.static_fea.toolhead_part_fields;

    const thSeMeta = thStruct?.cad_superelements_active?.find((s) => s.id === "toolhead_mount");
    const hotendSeMeta = thStruct?.cad_superelements_active?.find((s) => s.id === "nozzle_stem");
    const carSeMeta = thStruct?.cad_superelements_active?.find(
      (s) => s.id === "carriage_mount" || s.id === "x_carriage_mount"
    );

    if (toolheadVisualGlbUrl) {
      const thAssetId =
        thSeMeta?.asset_id ?? sim.spec.toolhead.preset_id ?? "toolhead_mount";
      const mf = resolveIntraPartField({
        partFields,
        legacyToolheadFields: legacyThFields,
        candidateKeys: ["toolhead_mount", "toolhead", thAssetId],
        assetId: thAssetId,
      });
      pushOpt({
        id: "toolhead_mount",
        label: thSeMeta?.name || `Toolhead (${sim.spec.toolhead.preset_id || "CAD"})`,
        subsystem: "toolhead",
        assetId: thAssetId,
        glbUrl: toolheadVisualGlbUrl,
        partFieldKey: mf?.key ?? "toolhead_mount",
        port0Mm: [0, 0, 0],
        port1Mm: (thStruct?.toolhead_visual_ports_mm?.port1_mm as [number, number, number] | undefined) ?? [
          0, -22, 0,
        ],
        stressMpa: mf?.field.max_stress_mpa,
        localFlexUm: mf?.field.max_flex_um,
      });
    }

    if (hotendVisualGlbUrl) {
      const hAssetId =
        hotendSeMeta?.asset_id ?? sim.spec.toolhead.hotend.preset_id ?? "nozzle_stem";
      const mf = resolveIntraPartField({
        partFields,
        legacyToolheadFields: legacyThFields,
        candidateKeys: ["nozzle_stem", "hotend", hAssetId],
        assetId: hAssetId,
      });
      pushOpt({
        id: "nozzle_stem",
        label: hotendSeMeta?.name || `Hotend (${sim.spec.toolhead.hotend.preset_id || "CAD"})`,
        subsystem: "toolhead",
        assetId: hAssetId,
        glbUrl: hotendVisualGlbUrl,
        partFieldKey: mf?.key ?? "nozzle_stem",
        port0Mm: [0, 0, 0],
        port1Mm: [0, 0, -(sim.spec.toolhead.hotend.overall_length_mm ?? 60)],
        stressMpa: mf?.field.max_stress_mpa,
        localFlexUm: mf?.field.max_flex_um,
      });
    }

    if (carriageMountVisualGlbUrl) {
      const cAssetId = carSeMeta?.asset_id ?? "carriage_mount";
      const mf = resolveIntraPartField({
        partFields,
        legacyToolheadFields: legacyThFields,
        candidateKeys: ["carriage_mount", "x_carriage_mount", "toolhead_backplate", cAssetId],
        assetId: cAssetId,
      });
      pushOpt({
        id: "carriage_mount",
        label: carSeMeta?.name || "X-Carriage Backplate (CAD)",
        subsystem: "toolhead",
        assetId: cAssetId,
        glbUrl: carriageMountVisualGlbUrl,
        partFieldKey: mf?.key ?? "carriage_mount",
        port0Mm: [0, 0, 0],
        port1Mm: [0, -14, 0],
        stressMpa: mf?.field.max_stress_mpa,
        localFlexUm: mf?.field.max_flex_um,
      });
    }

    const xCarVis = sim.geometry.carriage_visuals?.x;
    if (xCarVis?.visual_glb_url) {
      const mf = resolveIntraPartField({
        partFields,
        candidateKeys: ["x_carriage", "carriage_x", "rail_carriage_x", xCarVis.asset_id],
        assetId: xCarVis.asset_id,
      });
      pushOpt({
        id: "x_carriage",
        label: `HIWIN X-Carriage (${xCarVis.asset_id.replace(/_/g, " ")})`,
        subsystem: "gantry",
        assetId: xCarVis.asset_id,
        glbUrl: xCarVis.visual_glb_url,
        partFieldKey: mf?.key ?? "x_carriage",
        port0Mm: [0, 0, 0],
        port1Mm: [0, 0, xCarVis.port1_z_mm],
        stressMpa: mf?.field.max_stress_mpa,
        localFlexUm: mf?.field.max_flex_um,
      });
    }

    if (gantryCadAssets && sim.geometry.gantry_brackets?.hardware_kit !== "procedural") {
      const kitLabel = sim.geometry.gantry_brackets?.hardware_kit_label ?? "Gantry";
      const stationToSens: Record<string, { sensId: string; label: string; sub: SubsystemKey }> = {
        xy_left: { sensId: "xy_joint_l", label: `${kitLabel} — Left XY-Joint`, sub: "gantry" },
        xy_right: { sensId: "xy_joint_r", label: `${kitLabel} — Right XY-Joint`, sub: "gantry" },
        rear_left: { sensId: "corner_mount_rl", label: `${kitLabel} — Rear-Left Motor Mount`, sub: "gantry" },
        rear_right: { sensId: "corner_mount_rr", label: `${kitLabel} — Rear-Right Motor Mount`, sub: "gantry" },
        front_left: { sensId: "corner_mount_fl", label: `${kitLabel} — Front-Left Idler`, sub: "gantry" },
        front_right: { sensId: "corner_mount_fr", label: `${kitLabel} — Front-Right Idler`, sub: "gantry" },
        z_drive_left: { sensId: "z_drive_fl", label: `${kitLabel} — Z-Drive (Left)`, sub: "gantry" },
        z_drive_right: { sensId: "z_drive_fr", label: `${kitLabel} — Z-Drive (Right)`, sub: "gantry" },
        z_joint: { sensId: "z_joint_fl", label: `${kitLabel} — Z-Joint`, sub: "gantry" },
        trident_bed_arm_left: { sensId: "trident_bed_arm_fl", label: `${kitLabel} — Left Bed Arm`, sub: "bed" },
        trident_bed_arm_right: { sensId: "trident_bed_arm_fr", label: `${kitLabel} — Right Bed Arm`, sub: "bed" },
        trident_bed_arm_rear: { sensId: "trident_bed_arm_r", label: `${kitLabel} — Rear Bed Arm`, sub: "bed" },
        trident_z_mount_left: { sensId: "trident_z_mount_left", label: `${kitLabel} — Left Z-Mount`, sub: "gantry" },
        trident_z_mount_right: { sensId: "trident_z_mount_right", label: `${kitLabel} — Right Z-Mount`, sub: "gantry" },
        trident_z_mount_rear: { sensId: "trident_z_mount_rear", label: `${kitLabel} — Rear Z-Mount`, sub: "gantry" },
      };
      for (const [stationKey, asset] of Object.entries(gantryCadAssets)) {
        if (!asset?.visual_glb_url) continue;
        const meta = stationToSens[stationKey];
        const mf = resolveIntraPartField({
          partFields,
          candidateKeys: [meta?.sensId, stationKey, asset.asset_id],
          assetId: asset.asset_id,
        });
        pushOpt({
          id: `gantry_cad:${stationKey}`,
          label: meta?.label ?? `${kitLabel} — ${stationKey.replace(/_/g, " ")}`,
          subsystem: meta?.sub ?? "gantry",
          assetId: asset.asset_id,
          glbUrl: asset.visual_glb_url,
          partFieldKey: mf?.key ?? meta?.sensId ?? stationKey,
          port0Mm: asset.port0_mm,
          port1Mm: asset.port1_mm,
          stressMpa: mf?.field.max_stress_mpa,
          localFlexUm: mf?.field.max_flex_um,
        });
      }
    }

    if (frameBraceVisuals && frameBraceVisuals.length > 0) {
      const fb0 = frameBraceVisuals[0];
      const mf = resolveIntraPartField({
        partFields,
        candidateKeys: [fb0.id, fb0.asset_id, "frame_bracing"],
        assetId: fb0.asset_id,
      });
      pushOpt({
        id: fb0.id,
        label: sim.geometry.frame_bracing?.cad_asset_name ?? "Frame Corner Brace / Gusset (CAD)",
        subsystem: "frame",
        assetId: fb0.asset_id,
        glbUrl: fb0.visual_glb_url,
        partFieldKey: mf?.key ?? fb0.id,
        port0Mm: [0, 0, 0],
        port1Mm: [20, 20, 0],
        stressMpa: mf?.field.max_stress_mpa,
        localFlexUm: mf?.field.max_flex_um,
      });
    }

    // Also include any backend `part_fields` entries not already listed above
    if (partFields) {
      for (const [fKey, fVal] of Object.entries(partFields)) {
        if (!fVal || !fVal.points_mm || fVal.points_mm.length < 4) continue;
        const alreadyCovered = opts.some(
          (o) =>
            o.partFieldKey === fKey ||
            o.id === fKey ||
            (fVal.asset_id && o.assetId.toLowerCase() === fVal.asset_id.toLowerCase())
        );
        if (alreadyCovered) continue;
        pushOpt({
          id: fKey,
          label: fVal.label || fKey.replace(/_/g, " "),
          subsystem: "gantry",
          assetId: fVal.asset_id || fKey,
          partFieldKey: fKey,
          stressMpa: fVal.max_stress_mpa,
          localFlexUm: fVal.max_flex_um,
        });
      }
    }

    return opts;
  }, [
    sim,
    viewMode,
    activeMode,
    toolheadVisualGlbUrl,
    hotendVisualGlbUrl,
    carriageMountVisualGlbUrl,
    gantryCadAssets,
    frameBraceVisuals,
  ]);

  const activeIsolatedPartOption = useMemo(() => {
    if (!partFeaInspector) return null;
    return (
      isolatedCadPartOptions.find((o) => o.id === partFeaInspector.partId) ??
      isolatedCadPartOptions[0] ??
      null
    );
  }, [partFeaInspector, isolatedCadPartOptions]);

  const activeIsolatedPartField = useMemo(() => {
    if (!sim || !activeIsolatedPartOption) return null;
    const partFields =
      viewMode === "modal" ? activeMode?.mode_part_fields : sim.static_fea.part_fields;
    const legacyThFields =
      viewMode === "modal"
        ? activeMode?.toolhead_mode_fields
        : sim.static_fea.toolhead_part_fields;
    return (
      resolveIntraPartField({
        partFields,
        legacyToolheadFields: legacyThFields,
        candidateKeys: [
          activeIsolatedPartOption.partFieldKey,
          activeIsolatedPartOption.id,
          activeIsolatedPartOption.assetId,
        ],
        assetId: activeIsolatedPartOption.assetId,
      })?.field ?? null
    );
  }, [sim, viewMode, activeMode, activeIsolatedPartOption]);

  const pinnedPartCadOption = useMemo<IsolatedCadPartOption | null>(() => {
    if (!pinnedPart) return null;
    const byUrl = pinnedPart.cadGlbUrl
      ? isolatedCadPartOptions.find((o) => o.glbUrl === pinnedPart.cadGlbUrl)
      : undefined;
    if (byUrl) return byUrl;
    const byField = pinnedPart.partFieldKey
      ? isolatedCadPartOptions.find((o) => o.partFieldKey === pinnedPart.partFieldKey)
      : undefined;
    if (byField) return byField;
    const byAsset = pinnedPart.cadAssetId
      ? isolatedCadPartOptions.find((o) => o.assetId === pinnedPart.cadAssetId)
      : undefined;
    if (byAsset) return byAsset;
    if (pinnedPart.cadGlbUrl) {
      return {
        id: pinnedPart.key,
        label: pinnedPart.name,
        subsystem: pinnedPart.subsystem,
        assetId: pinnedPart.cadAssetId || pinnedPart.key,
        glbUrl: pinnedPart.cadGlbUrl,
        partFieldKey: pinnedPart.partFieldKey,
        port0Mm: pinnedPart.cadPort0Mm,
        port1Mm: pinnedPart.cadPort1Mm,
        stressMpa: pinnedPart.stressMpa,
        localFlexUm: pinnedPart.localFlexUm,
      };
    }
    return null;
  }, [pinnedPart, isolatedCadPartOptions]);

  const frameIsolatedPartCamera = useCallback(() => {
    const isoGrp = stateRef.current.isolatedPartGroup;
    const cam = stateRef.current.camera;
    const ctrl = stateRef.current.controls;
    if (!isoGrp || !cam || !ctrl) return;
    isoGrp.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(isoGrp);
    if (box.isEmpty()) return;
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const halfFovRad = THREE.MathUtils.degToRad(cam.fov * 0.5);
    const radius = Math.max(sphere.radius, 0.45);
    const dist = Math.min(Math.max((radius / Math.sin(halfFovRad)) * 1.45, 2.2), 9.0);
    const dir = new THREE.Vector3(0.68, 0.42, 0.72).normalize();
    cameraAnimRef.current.targetLook.copy(sphere.center);
    cameraAnimRef.current.targetPos.copy(sphere.center).addScaledVector(dir, dist);
    cameraAnimRef.current.active = true;
    requestRenderRef.current?.();
  }, []);

  const openSinglePartInspector = useCallback(
    (partIdOrOpt: string | IsolatedCadPartOption) => {
      const targetId = typeof partIdOrOpt === "string" ? partIdOrOpt : partIdOrOpt.id;
      const cam = stateRef.current.camera;
      const ctrl = stateRef.current.controls;
      if (!savedSinglePartCamRef.current && cam && ctrl) {
        savedSinglePartCamRef.current = {
          pos: cam.position.clone(),
          target: ctrl.target.clone(),
        };
      }
      setPinnedPart(null);
      if (stateRef.current.pinnedMesh) {
        applyInspectHighlight(stateRef.current.pinnedMesh, "none");
        stateRef.current.pinnedMesh = null;
        stateRef.current.pinnedKey = null;
      }
      setPartFeaInspector((prev) => ({
        partId: targetId,
        metric: prev?.metric ?? "stress",
        clipAxis: prev?.clipAxis ?? "off",
        clipFrac: prev?.clipFrac ?? 0.5,
        clipFlip: prev?.clipFlip ?? false,
        showPointCloud: prev?.showPointCloud ?? true,
        flexExaggeration: prev?.flexExaggeration ?? 2.0,
      }));
    },
    []
  );

  const exitSinglePartInspector = useCallback(() => {
    setPartFeaInspector(null);
    lastIsolatedPartIdRef.current = null;
    setIsolatedPartBoundsMm(null);
    const isoGrp = stateRef.current.isolatedPartGroup;
    const dynGrp = stateRef.current.dynamicGroup;
    if (isoGrp) {
      disposeGroupChildren(isoGrp);
      isoGrp.visible = false;
    }
    if (dynGrp) {
      dynGrp.visible = true;
    }
    if (savedSinglePartCamRef.current) {
      cameraAnimRef.current.targetPos.copy(savedSinglePartCamRef.current.pos);
      cameraAnimRef.current.targetLook.copy(savedSinglePartCamRef.current.target);
      cameraAnimRef.current.active = true;
      savedSinglePartCamRef.current = null;
    }
    requestRenderRef.current?.();
  }, []);

  // Automatically close single-part inspector if switching away from printer structural views
  useEffect(() => {
    if (
      partFeaInspector &&
      viewMode !== "assembly" &&
      viewMode !== "fea_stress" &&
      viewMode !== "modal" &&
      viewMode !== "sensitivity"
    ) {
      exitSinglePartInspector();
    }
  }, [viewMode, partFeaInspector, exitSinglePartInspector]);

  // Build & update the isolated single-object 3D FEA cutaway scene
  useEffect(() => {
    const isoGrp = stateRef.current.isolatedPartGroup;
    const dynGrp = stateRef.current.dynamicGroup;
    if (!isoGrp || !dynGrp) return;

    if (!partFeaInspector || !activeIsolatedPartOption) {
      disposeGroupChildren(isoGrp);
      isoGrp.visible = false;
      dynGrp.visible = true;
      requestRenderRef.current?.();
      return;
    }

    dynGrp.visible = false;
    isoGrp.visible = true;
    disposeGroupChildren(isoGrp);

    const opt = activeIsolatedPartOption;
    const isModalIso = viewMode === "modal";
    const field = activeIsolatedPartField;
    const preparedField = prepareIntraPartField(
      field ?? undefined,
      isModalIso,
      partFeaInspector.metric
    );
    const port0Mm: [number, number, number] = opt.port0Mm ?? [0, 0, 0];
    const port1Mm: [number, number, number] = opt.port1Mm ?? [0, -25, 0];
    const cachedGlb = opt.glbUrl ? (cadGlbResolvedCache.get(opt.glbUrl) ?? null) : null;

    // 1. Compute CAD-local bounding box (in mm) from GLB or field points
    const cadMin = new THREE.Vector3(Infinity, Infinity, Infinity);
    const cadMax = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
    if (cachedGlb) {
      const tmpBox = new THREE.Box3();
      cachedGlb.traverse((obj) => {
        if (obj instanceof THREE.Mesh && obj.geometry) {
          if (!obj.geometry.boundingBox) obj.geometry.computeBoundingBox();
          if (obj.geometry.boundingBox) {
            tmpBox.copy(obj.geometry.boundingBox);
            cadMin.min(tmpBox.min.clone().multiplyScalar(1000));
            cadMax.max(tmpBox.max.clone().multiplyScalar(1000));
          }
        }
      });
    }
    if (!Number.isFinite(cadMin.x) && field?.points_mm && field.points_mm.length > 0) {
      for (const p of field.points_mm) {
        cadMin.x = Math.min(cadMin.x, p[0]);
        cadMin.y = Math.min(cadMin.y, p[1]);
        cadMin.z = Math.min(cadMin.z, p[2]);
        cadMax.x = Math.max(cadMax.x, p[0]);
        cadMax.y = Math.max(cadMax.y, p[1]);
        cadMax.z = Math.max(cadMax.z, p[2]);
      }
    }
    if (!Number.isFinite(cadMin.x)) {
      cadMin.set(-20, -20, -20);
      cadMax.set(20, 20, 20);
    }

    setIsolatedPartBoundsMm({
      min: [cadMin.x, cadMin.y, cadMin.z],
      max: [cadMax.x, cadMax.y, cadMax.z],
    });

    const cadCenterMm = cadMin.clone().add(cadMax).multiplyScalar(0.5);
    const cadSizeMm = cadMax.clone().sub(cadMin);
    const maxDimMm = Math.max(cadSizeMm.x, cadSizeMm.y, cadSizeMm.z, 12.0);
    // Normalize display size so any part (15 mm carriage or 120 mm gantry joint) fits ~3.2 units
    const mmToDisplay = 3.2 / maxDimMm;
    const displayOriginY = 1.9;

    // Helper: CAD mm -> world Three.js display space (Rx(-90 deg) maps CAD (x,y,z) -> Three (x,z,-y))
    const cadMmToWorld = (xMm: number, yMm: number, zMm: number, out: THREE.Vector3) => {
      const dx = (xMm - cadCenterMm.x) * mmToDisplay;
      const dy = (yMm - cadCenterMm.y) * mmToDisplay;
      const dz = (zMm - cadCenterMm.z) * mmToDisplay;
      out.set(dx, dz + displayOriginY, -dy);
      return out;
    };

    // 2. Build Three.js world-space clipping plane for X / Y / Z cutaway in CAD mm
    const clipPlanes: THREE.Plane[] = [];
    let clipWorldCoord = 0;
    let clipAxisNormalWorld: THREE.Vector3 | null = null;
    if (partFeaInspector.clipAxis !== "off") {
      const sign = partFeaInspector.clipFlip ? -1 : 1;
      const axis = partFeaInspector.clipAxis;
      const frac = partFeaInspector.clipFrac;
      if (axis === "x") {
        const cutMm = cadMin.x + cadSizeMm.x * frac;
        const cutW = (cutMm - cadCenterMm.x) * mmToDisplay;
        clipWorldCoord = cutW;
        clipAxisNormalWorld = new THREE.Vector3(1, 0, 0);
        clipPlanes.push(new THREE.Plane(new THREE.Vector3(-sign, 0, 0), sign * cutW));
      } else if (axis === "y") {
        // CAD +Y maps to Three -Z
        const cutMm = cadMin.y + cadSizeMm.y * frac;
        const cutW = -(cutMm - cadCenterMm.y) * mmToDisplay;
        clipWorldCoord = cutW;
        clipAxisNormalWorld = new THREE.Vector3(0, 0, 1);
        clipPlanes.push(new THREE.Plane(new THREE.Vector3(0, 0, sign), -sign * cutW));
      } else {
        // CAD +Z maps to Three +Y
        const cutMm = cadMin.z + cadSizeMm.z * frac;
        const cutW = (cutMm - cadCenterMm.z) * mmToDisplay + displayOriginY;
        clipWorldCoord = cutW;
        clipAxisNormalWorld = new THREE.Vector3(0, 1, 0);
        clipPlanes.push(new THREE.Plane(new THREE.Vector3(0, -sign, 0), sign * cutW));
      }
    }

    // Cantilever bend direction for exaggerated elastic flex preview (perpendicular to Port0->Port1)
    const pVec = new THREE.Vector3(
      port1Mm[0] - port0Mm[0],
      port1Mm[1] - port0Mm[1],
      port1Mm[2] - port0Mm[2]
    );
    const pLen = Math.max(pVec.length(), 10.0);
    const pDir = pVec.lengthSq() > 1e-4 ? pVec.clone().normalize() : new THREE.Vector3(0, -1, 0);
    const bendDir = new THREE.Vector3(1, 0, 0);
    if (Math.abs(pDir.dot(bendDir)) > 0.9) bendDir.set(0, 0, 1);
    bendDir.crossVectors(pDir, bendDir).normalize();
    const maxBendMm = maxDimMm * 0.014 * partFeaInspector.flexExaggeration;

    const flexPrepared = prepareIntraPartField(field ?? undefined, isModalIso, "flex");
    const evalNormFlex = (xMm: number, yMm: number, zMm: number): number => {
      if (flexPrepared && flexPrepared.count >= 4) {
        const { pts, vals, count } = flexPrepared;
        let bestD2 = 1e18;
        let bestV = 0;
        for (let i = 0; i < count; i++) {
          const dx = xMm - pts[i * 3];
          const dy = yMm - pts[i * 3 + 1];
          const dz = zMm - pts[i * 3 + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestV = vals[i];
          }
        }
        return bestV;
      }
      const s = Math.min(
        1.1,
        Math.max(
          0,
          ((xMm - port0Mm[0]) * pDir.x +
            (yMm - port0Mm[1]) * pDir.y +
            (zMm - port0Mm[2]) * pDir.z) /
            pLen
        )
      );
      return s * s;
    };

    const vertexColorFn = createIntraPartVertexColorFn({
      isStructural: true,
      baseHeat01: 0.92,
      isModalMode: isModalIso,
      defaultStage: opt.id === "nozzle_stem" ? "hotend_neck" : "chassis",
      preparedField,
      port0Mm,
      port1Mm,
    });

    // 3. Render the isolated CAD solid mesh with vertex FEA colors, DoubleSide interior, and clip plane
    if (cachedGlb) {
      const partClone = cachedGlb.clone(true);
      const tmpCol = new THREE.Color();
      partClone.traverse((obj) => {
        if (!(obj instanceof THREE.Mesh) || !obj.geometry) return;
        obj.geometry = obj.geometry.clone();
        const posAttr = obj.geometry.getAttribute("position");
        if (posAttr && posAttr.count > 0) {
          const colors = new Float32Array(posAttr.count * 3);
          for (let vi = 0; vi < posAttr.count; vi++) {
            const xMm = posAttr.getX(vi) * 1000;
            const yMm = posAttr.getY(vi) * 1000;
            const zMm = posAttr.getZ(vi) * 1000;
            if (vertexColorFn) {
              vertexColorFn(xMm, yMm, zMm, tmpCol);
            } else {
              stressColorInto(0.35, tmpCol);
            }
            colors[vi * 3] = tmpCol.r;
            colors[vi * 3 + 1] = tmpCol.g;
            colors[vi * 3 + 2] = tmpCol.b;

            if (maxBendMm > 1e-4) {
              const fNorm = evalNormFlex(xMm, yMm, zMm);
              const shiftM = (fNorm * maxBendMm) / 1000;
              posAttr.setXYZ(
                vi,
                posAttr.getX(vi) + bendDir.x * shiftM,
                posAttr.getY(vi) + bendDir.y * shiftM,
                posAttr.getZ(vi) + bendDir.z * shiftM
              );
            }
          }
          if (maxBendMm > 1e-4) {
            posAttr.needsUpdate = true;
            obj.geometry.computeVertexNormals();
          }
          obj.geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
        }

        const isoMat = new THREE.MeshStandardMaterial({
          color: 0xffffff,
          vertexColors: true,
          metalness: 0.22,
          roughness: 0.36,
          side: THREE.DoubleSide,
          clippingPlanes: clipPlanes,
          clipShadows: true,
          transparent: partFeaInspector.showPointCloud && partFeaInspector.clipAxis === "off",
          opacity:
            partFeaInspector.showPointCloud && partFeaInspector.clipAxis === "off" ? 0.68 : 1.0,
        });
        obj.material = isoMat;
      });

      const partWrap = new THREE.Group();
      const cadScale = 1000 * mmToDisplay;
      partClone.scale.setScalar(cadScale);
      partClone.rotation.x = -Math.PI * 0.5;
      // Offset so CAD bounding-box center lands at (0, displayOriginY, 0)
      partClone.position.set(
        -cadCenterMm.x * mmToDisplay,
        -cadCenterMm.z * mmToDisplay + displayOriginY,
        cadCenterMm.y * mmToDisplay
      );
      partWrap.add(partClone);
      isoGrp.add(partWrap);
    }

    // 4. Internal 3D FEA Point Cloud (from `field.points_mm`, showing internal stress & flex!)
    if (partFeaInspector.showPointCloud && preparedField && preparedField.count >= 4) {
      const k = preparedField.count;
      const cloudPos = new Float32Array(k * 3);
      const cloudCol = new Float32Array(k * 3);
      const tmpW = new THREE.Vector3();
      const tmpC = new THREE.Color();
      for (let i = 0; i < k; i++) {
        let xMm = preparedField.pts[i * 3];
        let yMm = preparedField.pts[i * 3 + 1];
        let zMm = preparedField.pts[i * 3 + 2];
        if (maxBendMm > 1e-4) {
          const fNorm = flexPrepared ? flexPrepared.vals[i] : preparedField.vals[i];
          xMm += bendDir.x * fNorm * maxBendMm;
          yMm += bendDir.y * fNorm * maxBendMm;
          zMm += bendDir.z * fNorm * maxBendMm;
        }
        cadMmToWorld(xMm, yMm, zMm, tmpW);
        cloudPos[i * 3] = tmpW.x;
        cloudPos[i * 3 + 1] = tmpW.y;
        cloudPos[i * 3 + 2] = tmpW.z;

        const val = Math.min(1, Math.max(0.03, preparedField.vals[i]));
        stressColorInto(val, tmpC);
        cloudCol[i * 3] = tmpC.r;
        cloudCol[i * 3 + 1] = tmpC.g;
        cloudCol[i * 3 + 2] = tmpC.b;
      }
      const cloudGeo = new THREE.BufferGeometry();
      cloudGeo.setAttribute("position", new THREE.BufferAttribute(cloudPos, 3));
      cloudGeo.setAttribute("color", new THREE.BufferAttribute(cloudCol, 3));
      const cloudMat = new THREE.PointsMaterial({
        size: 0.085,
        vertexColors: true,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.94,
        clippingPlanes: clipPlanes,
      });
      const cloudPts = new THREE.Points(cloudGeo, cloudMat);
      cloudPts.name = "isolated_internal_fea_cloud";
      isoGrp.add(cloudPts);
    }

    // 5. Visual Cutaway Slice Frame when Clip Plane is active
    if (partFeaInspector.clipAxis !== "off" && clipAxisNormalWorld) {
      const planeSize = 3.8;
      const planeGeo = new THREE.PlaneGeometry(planeSize, planeSize);
      const edgesGeo = new THREE.EdgesGeometry(planeGeo);
      planeGeo.dispose();
      const frameMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.65,
      });
      const frameLines = new THREE.LineSegments(edgesGeo, frameMat);
      if (partFeaInspector.clipAxis === "x") {
        frameLines.rotation.y = Math.PI * 0.5;
        frameLines.position.set(clipWorldCoord, displayOriginY, 0);
      } else if (partFeaInspector.clipAxis === "y") {
        frameLines.position.set(0, displayOriginY, clipWorldCoord);
      } else {
        frameLines.rotation.x = Math.PI * 0.5;
        frameLines.position.set(0, clipWorldCoord, 0);
      }
      isoGrp.add(frameLines);
    }

    // Auto-frame camera when entering isolated mode or switching to a different part
    if (lastIsolatedPartIdRef.current !== opt.id) {
      lastIsolatedPartIdRef.current = opt.id;
      frameIsolatedPartCamera();
    } else {
      requestRenderRef.current?.();
    }
  }, [
    partFeaInspector,
    activeIsolatedPartOption,
    activeIsolatedPartField,
    viewMode,
    cadGlbVersion,
    frameIsolatedPartCamera,
  ]);

  return (
    <div className="viewport-wrap">
      <div
        ref={containerRef}
        className="viewport-canvas"
        role="img"
        aria-label="Interactive 3D view of the printer. Drag to orbit, scroll to zoom."
      />

      {webglError && (
        <div className="viewport-webgl-fallback" role="status">
          <div className="viewport-webgl-fallback-card">
            <strong>3D WebGL Viewport Unavailable</strong>
            <p>
              This browser could not create a WebGL context ({webglError}). Enable hardware
              acceleration or open PrintSim in Chrome, Firefox, or Safari for the interactive 3D
              model — all Design, FEA, Resonance, ADXL, and BOM panels remain fully functional.
            </p>
          </div>
        </div>
      )}

      <div className="viewport-hud-top">
        <div className="viewport-hud-top-left">
          <div className="hud-pill-group hud-view-modes" role="group" aria-label="View mode">
            {(
              [
                ["assembly", "Assembly", "3D Printer Structural Assembly"],
                ["fea_stress", "FEA", "Frame Static FEA Stress & Deflection"],
                ["modal", "Modal", "Animated 3D Modal Vibration Shapes"],
                ["sensitivity", "ROI", "Adjoint Structural Sensitivity & Upgrade ROI"],
                ["toolpath", "Print", "Virtual G-code Print Defect Simulation"],
                ["solid_part", "Part FEA", "3D Solid Tet10 / Hex8 Bracket FEA"],
                ["topology", "Topo", "3D SIMP Topology Optimization"],
              ] as Array<[ViewMode, string, string]>
            ).map(([id, label, tooltip]) => (
              <button
                key={id}
                type="button"
                className={`hud-pill ${viewMode === id ? "active" : ""}`}
 aria-pressed={viewMode === id}
                onClick={() => onViewModeChange(id)}
                title={tooltip}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="hud-tools-wrap" ref={toolsMenuRef}>
            <button
              type="button"
              className={`hud-tools-trigger ${toolsMenuOpen ? "open" : ""} ${
                activeToolsCount > 0 ? "has-active" : ""
              }`}
              onClick={() => setToolsMenuOpen((o) => !o)}
              aria-expanded={toolsMenuOpen}
              aria-haspopup="menu"
              title="Viewport overlays, macro punch-in, bed warp mesh & render tools"
            >
              {activeToolsCount > 0 && <span className="hud-tools-dot" aria-hidden="true" />}
              <span>Tools</span>
              {activeToolsCount > 0 && (
                <span className="hud-tools-count">{activeToolsCount}</span>
              )}
              <span className="hud-tools-caret" aria-hidden="true">
                ▾
              </span>
            </button>

            {toolsMenuOpen && (
              <div className="hud-tools-popover" role="menu">
                {canPunchIn && (
                  <button
                    type="button"
                    role="menuitemcheckbox"
                    aria-checked={toolheadPunchIn}
                    className={`hud-tools-item ${toolheadPunchIn ? "active" : ""}`}
                    onClick={() => setToolheadPunchIn(!toolheadPunchIn)}
                    title="Macro zoom locked onto the X-rail, carriage backplate, toolhead body, and hotend to inspect local flex and whip"
                  >
                    <span className="hud-tools-item-label">Toolhead Focus</span>
                    <span className={`hud-tools-toggle ${toolheadPunchIn ? "on" : ""}`}>
                      {toolheadPunchIn ? "ON" : "OFF"}
                    </span>
                  </button>
                )}

                {toolheadPunchIn && viewMode === "modal" && (
                  <button
                    type="button"
                    role="menuitemcheckbox"
                    aria-checked={isToolheadIsolated}
                    className={`hud-tools-item ${isToolheadIsolated ? "active-green" : ""}`}
                    onClick={() => setIsolateToolheadModal((v) => !v)}
                    title="Freeze frame, gantry, and X-rail carriage stationary so you only see relative flex inside the backplate, toolhead body, clamp, and hotend"
                  >
                    <span className="hud-tools-item-label">Isolate Toolhead Flex</span>
                    <span className={`hud-tools-toggle ${isToolheadIsolated ? "on-green" : ""}`}>
                      {isToolheadIsolated ? "ON" : "OFF"}
                    </span>
                  </button>
                )}

                {canShowBedWarpHud && bedPlateFeaHud && bedPlateFlatnessHudUm != null && (
                  <button
                    type="button"
                    role="menuitemcheckbox"
                    aria-checked={showBedWarp}
                    className={`hud-tools-item ${showBedWarp ? "active-amber" : ""}`}
                    onClick={() => setShowBedWarp(!showBedWarp)}
                    title={`Toggle 3D MITC4 Heated Bed Thermal/Gravity Warp Mesh (Plate flatness: ${bedPlateFlatnessHudUm.toFixed(
                      1
                    )} µm${
                      (bedPlateFeaHud.rigid_tilt_um ?? 0) >= 1
                        ? `, Rigid tilt: ${(bedPlateFeaHud.rigid_tilt_um ?? 0).toFixed(1)} µm`
                        : ""
                    }, Taco: ${bedPlateFeaHud.taco_buckling_um.toFixed(1)} µm)`}
                  >
                    <span className="hud-tools-item-label">Bed Thermal / Warp Mesh</span>
                    <span className="hud-tools-item-meta">
                      <span
                        className={`hud-tools-badge ${bedWarpHintHot ? "hot" : ""}`}
                      >
                        {Math.round(bedPlateFlatnessHudUm)} µm
                      </span>
                      <span className={`hud-tools-toggle ${showBedWarp ? "on-amber" : ""}`}>
                        {showBedWarp ? "ON" : "OFF"}
                      </span>
                    </span>
                  </button>
                )}

                {hasContextTools && <div className="hud-tools-divider" />}

                {isolatedCadPartOptions.length > 0 && (
                  <button
                    type="button"
                    role="menuitemcheckbox"
                    aria-checked={Boolean(partFeaInspector)}
                    className={`hud-tools-item ${partFeaInspector ? "active" : ""}`}
                    onClick={() => {
                      setToolsMenuOpen(false);
                      if (partFeaInspector) {
                        exitSinglePartInspector();
                      } else {
                        openSinglePartInspector(isolatedCadPartOptions[0]);
                      }
                    }}
                    title="Isolate any CAD part on the printer and slice inside it with a 3D cutaway plane and internal FEA stress/flex field cloud"
                  >
                    <span className="hud-tools-item-label">Inspect Inside Part (3D FEA)</span>
                    <span className={`hud-tools-toggle ${partFeaInspector ? "on" : ""}`}>
                      {partFeaInspector ? "ON" : "OFF"}
                    </span>
                  </button>
                )}

                <button
                  type="button"
                  role="menuitemcheckbox"
                  aria-checked={ecoDpr}
                  className={`hud-tools-item ${ecoDpr ? "active" : ""}`}
                  onClick={() => setEcoDpr((v) => !v)}
                  title="Toggle 1× pixel ratio (Eco) vs 1.5× Retina DPR to reduce GPU fill rate"
                >
                  <span className="hud-tools-item-label">Eco 1× DPR</span>
                  <span className={`hud-tools-toggle ${ecoDpr ? "on" : ""}`}>
                    {ecoDpr ? "ON" : "OFF"}
                  </span>
                </button>

                <button
                  type="button"
                  role="menuitemcheckbox"
                  aria-checked={showHudDetails}
                  className={`hud-tools-item ${showHudDetails ? "active" : ""}`}
                  onClick={() => setShowHudDetails((prev) => !prev)}
                  title="Toggle detailed HUD overlays over the 3D viewport (all full details are also in the right panel)"
                >
                  <span className="hud-tools-item-label">Viewport Detail Banners</span>
                  <span className={`hud-tools-toggle ${showHudDetails ? "on" : ""}`}>
                    {showHudDetails ? "FULL" : "CLEAN"}
                  </span>
                </button>
              </div>
            )}
          </div>

          {isPrinterAssemblyView && sim && (
            <div className="hud-display-wrap" ref={displayMenuRef}>
              <button
                type="button"
                className={`hud-tools-trigger ${displayMenuOpen ? "open" : ""} ${
                  hasHiddenVisibility ? "has-active" : ""
                }`}
                onClick={() => setDisplayMenuOpen((o) => !o)}
                aria-expanded={displayMenuOpen}
                aria-controls="vp-display-popover"
                title="Show or hide printer layers and individual parts, or reset the 3D camera"
              >
                {hasHiddenVisibility && (
                  <span className="hud-tools-dot amber" aria-hidden="true" />
                )}
                <span>Display</span>
                {hasHiddenVisibility && (
                  <span className="hud-tools-count amber">{hiddenTotalCount}</span>
                )}
                <span className="hud-tools-caret" aria-hidden="true">
                  ▾
                </span>
              </button>

              {displayMenuOpen && (
                <div
                  id="vp-display-popover"
                  className="display-popover"
                  role="region"
                  aria-label="Display & Part Visibility"
                >
                  <div className="flex-finder-head">
                    <span className="flex-finder-title">Display &amp; Visibility</span>
                    <button
                      type="button"
                      className="part-inspector-close"
                      onClick={() => setDisplayMenuOpen(false)}
                      aria-label="Close Display Menu"
                      title="Close Display Menu"
                    >
                      ×
                    </button>
                  </div>

                  <div className="display-section">
                    <div className="display-section-head">
                      <span id="vp-display-layers-label" className="display-section-label">
                        Layers (click to hide)
                      </span>
                    </div>
                    <div
                      className="display-layer-grid"
                      role="group"
                      aria-labelledby="vp-display-layers-label"
                    >
                      {displayVisLayers.map((layer) => {
                        const isHidden = hiddenFeaLayers.has(layer.id);
                        return (
                          <button
                            key={layer.id}
                            type="button"
                            className={`hud-pill hud-pill-compact hud-hide-pill ${
                              isHidden ? "is-hidden" : ""
                            }`}
                            aria-pressed={isHidden}
                            onClick={() => toggleFeaLayer(layer.id)}
                            title={isHidden ? `Show ${layer.label}` : layer.title}
                          >
                            {layer.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {hiddenFeaParts.size > 0 && (
                    <div className="display-section">
                      <div className="display-section-head">
                        <span className="display-section-label">
                          Hidden Parts ({hiddenFeaParts.size})
                        </span>
                      </div>
                      <div className="display-hidden-list" role="list">
                        {Array.from(hiddenFeaParts).map((partKey) => {
                          const label = resolveHiddenPartLabel(partKey);
                          return (
                            <div key={partKey} className="display-hidden-row" role="listitem">
                              <span className="display-hidden-name" title={label}>
                                {label}
                              </span>
                              <button
                                type="button"
                                className="flex-finder-mini-btn"
                                onClick={() => unhideFeaPart(partKey)}
                                aria-label={`Show ${label}`}
                                title={`Show ${label}`}
                              >
                                Show
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <div className="display-footer">
                    <button
                      type="button"
                      className="flex-finder-reset-btn"
                      onClick={() => {
                        resetPrinterCameraView();
                        setDisplayMenuOpen(false);
                      }}
                      title="Reset 3D camera framing to full printer view"
                    >
                      Reset View
                    </button>
                    {hasHiddenVisibility && (
                      <button
                        type="button"
                        className="hud-pill hud-pill-compact hud-show-all-btn"
                        onClick={showAllFea}
                        title="Restore all hidden layers and parts"
                      >
                        Show All
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {isInteractivePrinterView && sim && rankedFlexParts.length > 0 && (
            <div className="hud-flex-finder-wrap" ref={flexFinderRef}>
              <button
                type="button"
                className={`hud-tools-trigger hud-flex-trigger ${flexFinderOpen ? "open" : ""} ${
                  flexIsoActive ? "has-active" : ""
                }`}
                onClick={() => setFlexFinderOpen((o) => !o)}
                aria-expanded={flexFinderOpen}
                aria-controls="vp-flex-finder-drawer"
                title="Find and isolate the parts causing the most nozzle flex in 3D"
              >
                {flexIsoActive && <span className="hud-tools-dot" aria-hidden="true" />}
                <span>Flex Finder</span>
                {topFlexItem && (
                  <span className="hud-flex-top-badge">
                    {Math.round(topFlexItem.complianceSharePct)}%
                  </span>
                )}
                <span className="hud-tools-caret" aria-hidden="true">
                  ▾
                </span>
              </button>

              {flexFinderOpen && (
                <div
                  id="vp-flex-finder-drawer"
                  className="flex-finder-drawer"
                  role="region"
                  aria-label="Flex Finder — Top Flexing Parts"
                >
                  <div className="flex-finder-head">
                    <span className="flex-finder-title">
                      {viewMode === "modal" && activeMode
                        ? `Mode ${activeMode.mode_number} Flex Contributors`
                        : "Top Flex Contributors"}
                    </span>
                    <div className="flex-finder-head-actions">
                      <div
                        className="flex-finder-style-toggle"
                        role="group"
                        aria-label="Isolation display style"
                      >
                        <button
                          type="button"
                          className={`flex-finder-mini-btn ${
                            flexIsolationStyle === "xray" ? "active" : ""
                          }`}
                          aria-pressed={flexIsolationStyle === "xray"}
                          onClick={() => setFlexIsolationStyle("xray")}
                          title="X-Ray: ghost non-selected parts to 9% opacity for spatial context (click-through enabled)"
                        >
                          X-Ray
                        </button>
                        <button
                          type="button"
                          className={`flex-finder-mini-btn ${
                            flexIsolationStyle === "solo" ? "active" : ""
                          }`}
                          aria-pressed={flexIsolationStyle === "solo"}
                          onClick={() => setFlexIsolationStyle("solo")}
                          title="Solo: completely hide all non-selected parts"
                        >
                          Solo
                        </button>
                      </div>
                      <button
                        type="button"
                        className="part-inspector-close"
                        onClick={() => setFlexFinderOpen(false)}
                        aria-label="Close Flex Finder"
                        title="Close Flex Finder"
                      >
                        ×
                      </button>
                    </div>
                  </div>

                  {/* Quick X-Ray Flex Threshold Filter */}
                  <div className="flex-finder-threshold-row">
                    <span className="flex-finder-row-label">Show:</span>
                    <div className="flex-finder-pill-row" role="group" aria-label="Flex share threshold">
                      <button
                        type="button"
                        className={`flex-finder-mini-btn ${!flexIsoActive ? "active" : ""}`}
                        aria-pressed={!flexIsoActive}
                        onClick={() => clearFlexIsolation(true)}
                        title="Show all parts normally"
                      >
                        All
                      </button>
                      {([5, 10, 20] as const).map((pct) => {
                        const target: FlexIsolationTarget = {
                          kind: "top_flexers",
                          minSharePct: pct,
                        };
                        const isActive = isSameFlexIsolation(flexIsolation, target);
                        return (
                          <button
                            key={pct}
                            type="button"
                            className={`flex-finder-mini-btn ${isActive ? "active" : ""}`}
                            aria-pressed={isActive}
                            onClick={() =>
                              selectOrToggleFlexIsolation(target, {
                                focusCamera: false,
                                pinPart: false,
                              })
                            }
                            title={`Isolate only parts causing ≥ ${pct}% of nozzle flex`}
                          >
                            ≥ {pct}%
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* 4-Subsystem Quick Isolate */}
                  {sim.sensitivity?.subsystem_breakdown && (
                    <div className="flex-finder-sub-row" role="group" aria-label="Isolate subsystem">
                      {SUBSYSTEM_ORDER.map((sub) => {
                        const pct =
                          sim.sensitivity?.subsystem_breakdown?.[sub]?.compliance_share_pct ?? 0;
                        const target: FlexIsolationTarget = {
                          kind: "subsystem",
                          subsystem: sub,
                          label: subsystemLabel(sub),
                        };
                        const isActive = isSameFlexIsolation(flexIsolation, target);
                        return (
                          <button
                            key={sub}
                            type="button"
                            className={`flex-finder-sub-pill ${isActive ? "active" : ""}`}
                            aria-pressed={isActive}
                            onClick={() =>
                              selectOrToggleFlexIsolation(target, {
                                focusCamera: true,
                                pinPart: false,
                              })
                            }
                            title={`Isolate ${subsystemLabel(sub)} (${Math.round(pct)}% of flex)`}
                          >
                            <span
                              className="swatch-dot"
                              style={{ background: SUBSYSTEM_META[sub].color }}
                            />
                            <span>{SUBSYSTEM_META[sub].label}</span>
                            <strong>{Math.round(pct)}%</strong>
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {/* Ranked Part List */}
                  <div className="flex-finder-list" role="list">
                    {rankedFlexParts.slice(0, 10).map((item, idx) => {
                      const isActive = isSameFlexIsolation(flexIsolation, item.target);
                      const pct = Math.max(0, Math.min(100, item.complianceSharePct));
                      const sevCls =
                        pct >= 25 ? "sev-bad" : pct >= 10 ? "sev-warn" : "sev-neutral";
                      return (
                        <button
                          key={item.id}
                          type="button"
                          role="listitem"
                          className={`flex-finder-item ${isActive ? "active" : ""} ${
                            item.isToolheadSubpart ? "is-subpart" : ""
                          }`}
                          aria-pressed={isActive}
                          onClick={() =>
                            selectOrToggleFlexIsolation(item.target, {
                              focusCamera: true,
                              pinPart: true,
                            })
                          }
                          title={
                            item.actionHint
                              ? `${item.label} — ${item.actionHint}`
                              : `Click to isolate and focus ${item.label} in 3D`
                          }
                        >
                          <div className="flex-finder-item-top">
                            <span className="flex-finder-rank">#{idx + 1}</span>
                            <span
                              className="swatch-dot"
                              style={{ background: SUBSYSTEM_META[item.subsystem].color }}
                            />
                            <span className="flex-finder-name">{item.label}</span>
                            <span className={`flex-finder-pct ${sevCls}`}>
                              {pct >= 1 ? `${pct.toFixed(0)}%` : `${pct.toFixed(1)}%`}
                            </span>
                          </div>
                          <div className="flex-finder-item-bar-row">
                            <div className="flex-finder-bar-track">
                              <div
                                className={`flex-finder-bar-fill ${sevCls}`}
                                style={{ width: `${Math.max(pct, 2)}%` }}
                              />
                            </div>
                            {item.estHzGain != null && item.estHzGain > 0 && (
                              <span className="flex-finder-gain">
                                +{formatHzGain(item.estHzGain)} Hz
                              </span>
                            )}
                            {item.localFlexUm != null && item.localFlexUm > 0 && (
                              <span className="flex-finder-um">
                                {item.localFlexUm < 0.1
                                  ? item.localFlexUm.toFixed(2)
                                  : item.localFlexUm.toFixed(1)}{" "}
                                µm
                              </span>
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {flexIsoActive && (
                    <div className="flex-finder-footer">
                      <button
                        type="button"
                        className="flex-finder-reset-btn"
                        onClick={() => clearFlexIsolation(true)}
                      >
                        Reset Isolation &amp; View
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {hasHiddenVisibility && (
            <button
              type="button"
              className="hud-active-chip hidden-parts"
              onClick={showAllFea}
              title="Restore all hidden layers and parts across every view mode"
            >
              × Show All ({hiddenTotalCount} hidden)
            </button>
          )}

          {flexIsoActive && (
            <div className="hud-iso-active-group" role="group" aria-label="Active flex isolation">
              <button
                type="button"
                className="hud-active-chip flex-isolated"
                onClick={() => clearFlexIsolation(true)}
                title={`Clear isolation (${flexIsoLabel}) and restore full printer view`}
              >
                × Isolated: {flexIsoLabel}
              </button>
              <button
                type="button"
                className="hud-active-chip flex-iso-style"
                onClick={() =>
                  setFlexIsolationStyle((s) => (s === "xray" ? "solo" : "xray"))
                }
                title={
                  flexIsolationStyle === "xray"
                    ? "Switch to Solo mode (hide surrounding parts completely)"
                    : "Switch to X-Ray mode (ghost surrounding parts for context)"
                }
              >
                {flexIsolationStyle === "xray" ? "X-Ray" : "Solo"}
              </button>
            </div>
          )}

          {toolheadPunchIn && (
            <button
              type="button"
              className="hud-active-chip punch-in"
              onClick={() => setToolheadPunchIn(false)}
              title="Exit Toolhead Focus macro zoom"
            >
              × Toolhead Focus
            </button>
          )}

          {isToolheadIsolated && (
            <button
              type="button"
              className="hud-active-chip isolated"
              onClick={() => setIsolateToolheadModal(false)}
              title="Exit Carriage-Locked Toolhead Flex Isolation"
            >
              × Carriage-Locked
            </button>
          )}

          {bedWarpActive && (
            <button
              type="button"
              className="hud-active-chip bed-warp"
              onClick={() => setShowBedWarp(false)}
              title="Hide 3D Bed Thermal / Warp Mesh"
            >
              × Bed Warp
            </button>
          )}
        </div>

        {showHudDetails && viewMode === "modal" && sim && limitingSummary && (() => {
          const shares = limitingSummary.compliance_share_pct;
          const totalShare = Math.max(
            MODAL_COMPLIANCE_SOURCES.reduce((acc, s) => acc + Math.max(0, shares[s.key] ?? 0), 0),
            1e-6
          );
          const bnKind = limitingSummary.limiting_kind;
          const bnColor =
            bnKind === "belt"
              ? "#f59e0b"
              : bnKind === "motor"
                ? "#a78bfa"
                : bnKind === "bracket"
                  ? "#fb7185"
                  : (shares.frame ?? 0) >= 60
                    ? "#ef4444"
                    : "#38bdf8";
          const bnText =
            bnKind === "structural"
              ? `Structural Mode M${limitingSummary.primary_structural_mode_number} ${Math.round(
                  shares.frame ?? 0
                )}%`
              : bnKind === "belt"
                ? `Belt Stretch ${Math.round(shares.belt ?? 0)}%`
                : bnKind === "motor"
                  ? `Motor Stiffness ${Math.round(shares.motor ?? 0)}%`
                  : `Gantry Brackets ${Math.round(shares.bracket ?? 0)}%`;

          const freqMap: Record<"frame" | "belt" | "motor" | "bracket", number> = {
            frame: limitingSummary.structural_freq_hz,
            belt: limitingSummary.belt_freq_hz,
            motor: limitingSummary.motor_freq_hz,
            bracket: limitingSummary.bracket_freq_hz,
          };

          const showFocusBtn =
            primaryLimitingModeIdx >= 0 && primaryLimitingModeIdx !== clampedModeIdx;

          return (
            <div className="hud-card hud-limiting-banner">
              <div className="hud-limiting-top">
                <div className="hud-limiting-badges">
                  <span className="hud-limiting-main-pill">
                    LIMITING: {limitingSummary.limiting_axis}-Axis ·{" "}
                    {limitingSummary.effective_freq_hz.toFixed(1)} Hz (
                    {shaperDisplayName(limitingSummary.recommended_shaper)} · ≤
                    {Math.round(limitingSummary.max_accel_mm_s2).toLocaleString()} mm/s²)
                  </span>
                  <span className="hud-limiting-compare">
                    ({limitingSummary.other_axis}:{" "}
                    {limitingSummary.other_axis_effective_freq_hz.toFixed(1)} Hz)
                  </span>
                  <span
                    className="hud-limiting-bn-pill"
                    style={{
                      background: `${bnColor}22`,
                      borderColor: `${bnColor}66`,
                      color: bnColor,
                    }}
                    title={limitingSummary.headline}
                  >
                    #1 {bnText}
                  </span>
                </div>

                {showFocusBtn && (
                  <button
                    type="button"
                    className="hud-focus-limiting-btn"
                    onClick={() => onSelectModeIdx(primaryLimitingModeIdx)}
                    title={`Snap 3D modal animation to Mode ${limitingSummary.primary_structural_mode_number} (${limitingSummary.primary_structural_mode_label})`}
                  >
                    Focus Limiting Mode M{limitingSummary.primary_structural_mode_number}
                  </button>
                )}
              </div>

              <div className="hud-limiting-mid">
                <div className="hud-limiting-comp-group">
                  <div
                    className="hud-limiting-bar"
                    title={`${limitingSummary.limiting_axis}-Axis compliance breakdown`}
                  >
                    {MODAL_COMPLIANCE_SOURCES.map((src) => {
                      const rawPct = Math.max(0, shares[src.key] ?? 0);
                      const normPct = (rawPct / totalShare) * 100;
                      if (normPct < 0.5) return null;
                      return (
                        <div
                          key={src.key}
                          className="hud-limiting-bar-seg"
                          style={{ width: `${normPct}%`, background: src.color }}
                          title={`${src.short}: ${rawPct.toFixed(0)}% (${freqMap[src.key].toFixed(0)} Hz)`}
                        />
                      );
                    })}
                  </div>
                  <div className="hud-limiting-freq-strip">
                    {MODAL_COMPLIANCE_SOURCES.map((src, i) => {
                      const f = freqMap[src.key];
                      const showFreq = Number.isFinite(f) && f > 0 && f < 9999;
                      return (
                        <React.Fragment key={src.key}>
                          {i > 0 && <span className="hud-limiting-dot">·</span>}
                          <span className="hud-limiting-freq-item">
                            <span className="swatch-dot" style={{ background: src.color }} />
                            {src.short}
                            {showFreq ? <strong> {Math.round(f)}Hz</strong> : null}
                          </span>
                        </React.Fragment>
                      );
                    })}
                  </div>
                </div>

                {limitingSummary.top_overall_causes &&
                  limitingSummary.top_overall_causes.length > 0 && (
                    <div className="hud-limiting-cause-chips">
                      {limitingSummary.top_overall_causes.slice(0, 3).map((cause, idx) => {
                        const cColor = CAUSE_CATEGORY_COLORS[cause.category] ?? "#38bdf8";
                        return (
                          <span
                            key={cause.id}
                            className="hud-limiting-cause-chip"
                            style={{ borderLeftColor: cColor }}
                            title={cause.detail}
                          >
                            <span className="hud-limiting-rank" style={{ color: cColor }}>
                              #{idx + 1}
                            </span>
                            <span className="hud-limiting-cause-lbl">{cause.label}</span>
                            <strong>{Math.round(cause.share_pct)}%</strong>
                            {cause.est_hz_gain > 0 && (
                              <span className="hud-limiting-cause-gain">
                                (+{formatHzGain(cause.est_hz_gain)} Hz)
                              </span>
                            )}
                          </span>
                        );
                      })}
                    </div>
                  )}
              </div>

              {limitingSummary.belt_included_note && (
                <div
                  className="hud-limiting-note"
                  title={limitingSummary.belt_included_note}
                >
                  {limitingSummary.belt_included_note}
                </div>
              )}
            </div>
          );
        })()}
      </div>

      {/* Compact Hover Pill for 3D Part Raycasting */}
      {hoveredPart && hoveredPart.key !== pinnedPart?.key && (
        <div className="viewport-hover-pill">
          <span
            className="swatch-dot"
            style={{ background: SUBSYSTEM_META[hoveredPart.subsystem].color }}
          />
          <strong className="viewport-hover-name">{hoveredPart.name}</strong>
          {hoveredPart.complianceSharePct != null && hoveredPart.complianceSharePct >= 1 && (
            <span className="viewport-hover-stat">
              {hoveredPart.complianceSharePct.toFixed(0)}% flex
            </span>
          )}
          {hoveredPart.bedFlatnessUm != null && (
            <span className="viewport-hover-stat">
              {hoveredPart.bedFlatnessUm.toFixed(0)} µm flat err
            </span>
          )}
          <span className="viewport-hover-hint">Click to inspect</span>
        </div>
      )}

      {/* Floating 3D Part Inspector Card */}
      {pinnedPart && sim && (
        <div className="part-inspector-card">
          <div className="part-inspector-head">
            <div className="part-inspector-title-wrap">
              <span
                className="part-inspector-sub-badge"
                style={{
                  borderColor: SUBSYSTEM_META[pinnedPart.subsystem].color,
                  color: SUBSYSTEM_META[pinnedPart.subsystem].color,
                }}
              >
                {SUBSYSTEM_META[pinnedPart.subsystem].label}
              </span>
              <strong className="part-inspector-title">{pinnedPart.name}</strong>
            </div>
            <div className="part-inspector-actions">
              {isPrinterAssemblyView && (
                <>
                  <button
                    type="button"
                    className={`part-inspector-action-btn ${
                      isPinnedPartIsolated ? "active" : ""
                    }`}
                    aria-pressed={isPinnedPartIsolated}
                    onClick={() => {
                      const target: FlexIsolationTarget = pinnedPart.toolheadPartKey
                        ? {
                            kind: "part_key",
                            partKey: pinnedPart.key,
                            partGroupId: pinnedPart.partGroupId,
                            toolheadPartKey: pinnedPart.toolheadPartKey,
                            label: pinnedPart.name,
                            subsystem: pinnedPart.subsystem,
                          }
                        : {
                            kind: "part_group",
                            partGroupId: pinnedPart.partGroupId,
                            label: pinnedPart.name,
                            subsystem: pinnedPart.subsystem,
                          };
                      selectOrToggleFlexIsolation(target, {
                        focusCamera: false,
                        pinPart: false,
                      });
                    }}
                    title={
                      isPinnedPartIsolated
                        ? `Exit isolation of ${pinnedPart.name}`
                        : `Isolate ${pinnedPart.name} (${flexIsolationStyle === "xray" ? "X-Ray" : "Solo"})`
                    }
                    aria-label={
                      isPinnedPartIsolated
                        ? `Un-isolate ${pinnedPart.name}`
                        : `Isolate ${pinnedPart.name}`
                    }
                  >
                    {isPinnedPartIsolated ? "Un-isolate" : "Isolate"}
                  </button>
                  <button
                    type="button"
                    className="part-inspector-action-btn"
                    onClick={() => {
                      focusCameraOnTarget(
                        {
                          kind: "part_key",
                          partKey: pinnedPart.key,
                          partGroupId: pinnedPart.partGroupId,
                          toolheadPartKey: pinnedPart.toolheadPartKey,
                          label: pinnedPart.name,
                          subsystem: pinnedPart.subsystem,
                        },
                        false
                      );
                    }}
                    title={`Focus 3D camera on ${pinnedPart.name}`}
                    aria-label={`Focus camera on ${pinnedPart.name}`}
                  >
                    Focus
                  </button>
                  <button
                    type="button"
                    className="part-inspector-hide-btn"
                    onClick={() => hideFeaPart(pinnedPart.key, pinnedPart.name)}
                    title="Hide this part (restore anytime from Display or the Show All chip)"
                    aria-label={`Hide ${pinnedPart.name}`}
                  >
                    Hide
                  </button>
                </>
              )}
              <button
                type="button"
                className="part-inspector-close"
                onClick={handleCloseInspector}
                title="Close Part Inspector"
                aria-label="Close Part Inspector"
              >
                ×
              </button>
            </div>
          </div>

          {(pinnedPart.material || pinnedPart.profile) && (
            <div className="part-inspector-meta">
              {pinnedPart.profile && <span>{pinnedPart.profile.replace(/_/g, " ")}</span>}
              {pinnedPart.profile && pinnedPart.material && <span>·</span>}
              {pinnedPart.material && <span>{pinnedPart.material.replace(/_/g, " ")}</span>}
            </div>
          )}

          <div className="part-inspector-grid">
            {pinnedPart.complianceSharePct != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Nozzle Flex</span>
                <span className="part-inspector-val">
                  {pinnedPart.complianceSharePct.toFixed(1)}%
                  {pinnedPart.stationComplianceSharePct != null &&
                  Math.abs(pinnedPart.complianceSharePct - pinnedPart.stationComplianceSharePct) >= 0.2
                    ? ` (${pinnedPart.stationComplianceSharePct.toFixed(1)}% ea)`
                    : ""}
                </span>
              </div>
            )}
            {pinnedPart.localFlexUm != null && pinnedPart.localFlexUm > 0 && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Local Flex</span>
                <span className="part-inspector-val">
                  {pinnedPart.localFlexUm < 0.1
                    ? pinnedPart.localFlexUm.toFixed(2)
                    : pinnedPart.localFlexUm.toFixed(1)}{" "}
                  µm
                </span>
              </div>
            )}
            {pinnedPart.partStiffnessNPerMm != null && pinnedPart.partStiffnessNPerMm > 0 && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Part Stiffness</span>
                <span className="part-inspector-val">
                  {Math.round(pinnedPart.partStiffnessNPerMm).toLocaleString()} N/mm
                </span>
              </div>
            )}
            {pinnedPart.modalFlexPct != null && viewMode === "modal" && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Mode Flex Share</span>
                <span className="part-inspector-val">
                  {pinnedPart.modalFlexPct.toFixed(1)}%
                </span>
              </div>
            )}
            {pinnedPart.kineticSharePct != null && viewMode === "modal" && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Mode Kinetic</span>
                <span className="part-inspector-val">
                  {pinnedPart.kineticSharePct.toFixed(1)}%
                </span>
              </div>
            )}
            {pinnedPart.bracketFlexUm != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Bracket Flex</span>
                <span className="part-inspector-val">
                  {pinnedPart.bracketFlexUm < 0.1
                    ? pinnedPart.bracketFlexUm.toFixed(2)
                    : pinnedPart.bracketFlexUm.toFixed(1)}{" "}
                  µm
                </span>
              </div>
            )}
            {pinnedPart.bracketTwistMrad != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Bracket Twist</span>
                <span className="part-inspector-val">
                  {pinnedPart.bracketTwistMrad.toFixed(3)} mrad
                </span>
              </div>
            )}
            {pinnedPart.transmittedForceN != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Transmitted Load</span>
                <span className="part-inspector-val">
                  {pinnedPart.transmittedForceN.toFixed(1)} N
                </span>
              </div>
            )}
            {pinnedPart.rotStiffnessNmRad != null && pinnedPart.rotStiffnessNmRad > 0 && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Joint Stiffness</span>
                <span className="part-inspector-val">
                  {Math.round(pinnedPart.rotStiffnessNmRad).toLocaleString()} N·m/rad
                </span>
              </div>
            )}
            {pinnedPart.torsionStiffnessNmRad != null && pinnedPart.torsionStiffnessNmRad > 0 && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Torsion Stiff.</span>
                <span className="part-inspector-val">
                  {Math.round(pinnedPart.torsionStiffnessNmRad).toLocaleString()} N·m/rad
                </span>
              </div>
            )}
            {pinnedPart.nodeDispUm != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Corner Disp.</span>
                <span className="part-inspector-val">
                  {pinnedPart.nodeDispUm < 0.1
                    ? pinnedPart.nodeDispUm.toFixed(2)
                    : pinnedPart.nodeDispUm.toFixed(1)}{" "}
                  µm
                </span>
              </div>
            )}
            {pinnedPart.unitMassG != null && pinnedPart.unitMassG > 0 && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Hardware Mass</span>
                <span className="part-inspector-val">
                  {pinnedPart.unitMassG.toFixed(1)} g
                  {pinnedPart.totalCount && pinnedPart.totalCount > 1
                    ? ` × ${pinnedPart.totalCount}`
                    : ""}
                </span>
              </div>
            )}
            {pinnedPart.stressMpa != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">von Mises</span>
                <span className="part-inspector-val">
                  {pinnedPart.stressMpa.toFixed(2)} MPa
                  {pinnedPart.yieldMpa ? ` / ${Math.round(pinnedPart.yieldMpa)}` : ""}
                </span>
              </div>
            )}
            {pinnedPart.heatScore != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Adjoint ROI</span>
                <span
                  className={`part-inspector-val ${
                    pinnedPart.heatScore > 0.25
                      ? "tag-warn"
                      : pinnedPart.heatScore < -0.2
                        ? "tag-ok"
                        : ""
                  }`}
                >
                  {pinnedPart.heatScore >= 0 ? "+" : ""}
                  {(pinnedPart.heatScore * 100).toFixed(0)}%
                </span>
              </div>
            )}
            {pinnedPart.estHzGain != null && pinnedPart.estHzGain > 0 && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Stiffen Gain</span>
                <span className="part-inspector-val tag-ok">
                  +{formatHzGain(pinnedPart.estHzGain)} Hz
                </span>
              </div>
            )}
            {pinnedPart.hzPer100g != null && Math.abs(pinnedPart.hzPer100g) >= 0.01 && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Mass Sens.</span>
                <span className="part-inspector-val">
                  {pinnedPart.hzPer100g > 0 ? "+" : ""}
                  {pinnedPart.hzPer100g.toFixed(2)} Hz/100g
                </span>
              </div>
            )}
            {pinnedPart.bedFlatnessUm != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Bed Flatness</span>
                <span
                  className={`part-inspector-val ${
                    pinnedPart.bedRisk === "critical" || pinnedPart.bedRisk === "high"
                      ? "tag-bad"
                      : pinnedPart.bedRisk === "moderate"
                        ? "tag-warn"
                        : "tag-ok"
                  }`}
                >
                  {pinnedPart.bedFlatnessUm.toFixed(1)} µm
                </span>
              </div>
            )}
            {pinnedPart.bedTacoUm != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Taco Warp</span>
                <span className="part-inspector-val">{pinnedPart.bedTacoUm.toFixed(1)} µm</span>
              </div>
            )}
            {pinnedPart.bedModeHz != null && (
              <div className="part-inspector-cell">
                <span className="part-inspector-label">Plate Mode f₁</span>
                <span className="part-inspector-val">{pinnedPart.bedModeHz.toFixed(0)} Hz</span>
              </div>
            )}
          </div>

          {pinnedPart.whyItHurts && (
            <div className="part-inspector-why">{pinnedPart.whyItHurts}</div>
          )}
          {pinnedPart.actionHint && (
            <div className="part-inspector-hint">
              <span className="sens-fix-prefix">Main limit:</span> {pinnedPart.actionHint}
            </div>
          )}
          {pinnedPartCadOption && (
            <button
              type="button"
              className="part-inspector-inspect-btn"
              onClick={() => openSinglePartInspector(pinnedPartCadOption)}
              title={`Isolate ${pinnedPartCadOption.label} and inspect internal 3D FEA stress & elastic flex with cutaway plane`}
            >
              Inspect Inside Part (3D FEA)
            </button>
          )}
        </div>
      )}

      {/* Single-Object In-Part 3D FEA Cutaway Inspector */}
      {partFeaInspector && activeIsolatedPartOption && (
        <PartFeaInspector
          options={isolatedCadPartOptions}
          activeOption={activeIsolatedPartOption}
          state={partFeaInspector}
          field={activeIsolatedPartField}
          isModalMode={viewMode === "modal"}
          modeLabel={activeMode ? `Mode ${activeMode.mode_number} (${activeMode.frequency_hz.toFixed(1)} Hz)` : undefined}
          boundsMm={isolatedPartBoundsMm}
          onChangePart={(nextPartId) =>
            setPartFeaInspector((prev) => (prev ? { ...prev, partId: nextPartId } : prev))
          }
          onChangeState={(patch) =>
            setPartFeaInspector((prev) => (prev ? { ...prev, ...patch } : prev))
          }
          onResetCamera={frameIsolatedPartCamera}
          onExit={exitSinglePartInspector}
        />
      )}

      <div className="viewport-hud-bottom">
        {toolheadPunchIn && sim && (() => {
          const bd = sim.static_fea.toolhead_flex_breakdown;
          const thStruct = sim.geometry.toolhead_structure;
          const fallbackMat =
            sim.geometry.mount_material ?? sim.spec.toolhead.mount_material ?? "abs_printed";
          const bpMat = getToolheadMaterialAppearance(
            thStruct?.carriage_mount_material ??
              sim.spec.toolhead.carriage_mount_material ??
              fallbackMat
          );
          const bodyMatInfo = getToolheadMaterialAppearance(
            thStruct?.body_material ?? sim.spec.toolhead.body_material ?? fallbackMat
          );
          const clampMatInfo = getToolheadMaterialAppearance(
            thStruct?.hotend_mount_material ??
              sim.spec.toolhead.hotend_mount_material ??
              sim.spec.toolhead.body_material ??
              fallbackMat
          );
          const bpThickMm =
            thStruct?.carriage_plate_thickness_mm ??
            sim.spec.toolhead.carriage_plate_thickness_mm ??
            5.0;
          const bodyThickMm =
            thStruct?.body_wall_thickness_mm ?? sim.spec.toolhead.body_wall_thickness_mm ?? 4.0;
          const clampThickMm =
            thStruct?.hotend_mount_thickness_mm ??
            sim.spec.toolhead.hotend_mount_thickness_mm ??
            8.0;
          const heStiff =
            bd?.hotend_stiffness_n_per_mm ??
            thStruct?.hotend_stiffness_n_per_mm ??
            sim.spec.toolhead.hotend.structural_stiffness_n_per_mm ??
            450;

          const railPct = Math.max(0, Math.min(100, bd?.rail_and_xbeam_pct ?? 0));
          const bodyPct = Math.max(0, Math.min(100, bd?.carriage_and_body_pct ?? 0));
          const hotendPct = Math.max(0, Math.min(100, bd?.hotend_and_nozzle_pct ?? 0));
          const hasFourWayHud =
            bd?.rail_carriage_pct != null && bd?.toolhead_body_pct != null;
          const railCarPct = hasFourWayHud
            ? Math.max(0, Math.min(100, bd!.rail_carriage_pct!))
            : 0;
          const bodyOnlyPct = hasFourWayHud
            ? Math.max(0, Math.min(100, bd!.toolhead_body_pct!))
            : 0;
          const domSource = bd?.dominant_flex_source;
          const domPct =
            domSource === "hotend_nozzle"
              ? hotendPct
              : domSource === "rail_carriage" && hasFourWayHud
                ? railCarPct
                : domSource === "toolhead_body" && hasFourWayHud
                  ? bodyOnlyPct
                  : domSource === "carriage_body"
                    ? bodyPct
                    : railPct;
          const isCadSelfContainedHud = Boolean(thStruct?.cad_toolhead_self_contained);
          const hudBars: Array<[string, number, string, boolean]> = hasFourWayHud
            ? [
                ["X-Beam & Frame", railPct, "#38bdf8", domSource === "rail_xbeam"],
                ["MGN Rail / Carriage", railCarPct, "#14b8a6", domSource === "rail_carriage"],
                ["Toolhead Body", bodyOnlyPct, "#f59e0b", domSource === "toolhead_body"],
                ["Hotend & Brace", hotendPct, "#f43f5e", domSource === "hotend_nozzle"],
              ]
            : [
                ["X-Beam & Rail Flex", railPct, "#38bdf8", domSource === "rail_xbeam"],
                [
                  "Carriage Backplate & Body",
                  bodyPct,
                  "#f59e0b",
                  domSource === "carriage_body",
                ],
                [
                  "Hotend & Nozzle Stem",
                  hotendPct,
                  "#f43f5e",
                  domSource === "hotend_nozzle",
                ],
              ];

          return (
            <div className="hud-card th-flex-hud-card">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  minWidth: 0,
                  width: "100%",
                }}
              >
                <span
                  style={{
                    fontSize: 11,
                    fontWeight: 700,
                    textTransform: "uppercase",
                    letterSpacing: "0.05em",
                    color: "var(--accent)",
                    minWidth: 0,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  Toolhead Flex Breakdown
                </span>
                <span
                  style={{
                    fontSize: 11,
                    fontWeight: 600,
                    color: "var(--text)",
                    fontVariantNumeric: "tabular-nums",
                    whiteSpace: "nowrap",
                    flexShrink: 0,
                  }}
                >
                  {bd
                    ? `Tip ${Math.round(bd.effective_tip_stiffness_n_per_mm)} N/mm`
                    : `${Math.round(heStiff)} N/mm hotend`}
                </span>
              </div>

              {bd ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 5, minWidth: 0, width: "100%" }}>
                  {hudBars.map(([label, pct, color, isDom]) => (
                    <div key={label} style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          fontSize: 11,
                        }}
                      >
                        <span
                          style={{
                            color: isDom ? "#f8fafc" : "#cbd5e1",
                            fontWeight: isDom ? 700 : 500,
                          }}
                        >
                          {label}
                        </span>
                        <strong style={{ color, fontVariantNumeric: "tabular-nums" }}>
                          {pct.toFixed(0)}%
                        </strong>
                      </div>
                      <div
                        style={{
                          height: 5,
                          borderRadius: 4,
                          background: "rgba(15, 23, 42, 0.95)",
                          border: "1px solid rgba(39, 50, 71, 0.85)",
                          overflow: "hidden",
                        }}
                      >
                        <div
                          style={{
                            width: `${pct}%`,
                            height: "100%",
                            background: color,
                            borderRadius: 4,
                            transition: "width 0.22s ease",
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 11, color: "var(--muted)" }}>
                  Stage breakdown populates from static FEA toolhead compliance model.
                </div>
              )}

              {(() => {
                const thStaticParts = sim.static_fea.toolhead_parts ?? [];
                const activeModeObj =
                  viewMode === "modal"
                    ? sim.modal_fea.modes[clampedModeIdx]
                    : undefined;
                const thModalParts = activeModeObj?.toolhead_part_flex ?? [];
                if (thStaticParts.length === 0) return null;

                const isModalView = viewMode === "modal";
                const rows = thStaticParts
                  .map((sp) => {
                    const mp = thModalParts.find((m) => m.id === sp.id);
                    const pct = isModalView
                      ? mp?.modal_flex_pct ?? 0
                      : sp.compliance_share_pct;
                    const sortScore = isModalView
                      ? (mp?.modal_flex_pct ?? 0) + (mp?.kinetic_share_pct ?? 0) * 0.05
                      : sp.compliance_share_pct + (sp.is_structural ? 0.01 : 0);
                    return { sp, mp, pct, sortScore };
                  })
                  .sort((a, b) => b.sortScore - a.sortScore);

                const handleSelectPartRow = (sp: (typeof thStaticParts)[number], mp?: (typeof thModalParts)[number]) => {
                  const targetKey = `th_part_${sp.id}`;
                  const matchedMesh = stateRef.current.inspectableMeshes.find((mesh) => {
                    const info = mesh.userData?.inspectInfo as InspectedPartInfo | undefined;
                    return info?.key === targetKey || info?.toolheadPartKey === targetKey;
                  });
                  if (stateRef.current.pinnedMesh) {
                    applyInspectHighlight(stateRef.current.pinnedMesh, "none");
                  }
                  if (matchedMesh && matchedMesh.userData?.inspectInfo) {
                    stateRef.current.pinnedMesh = matchedMesh;
                    stateRef.current.pinnedKey = targetKey;
                    applyInspectHighlight(matchedMesh, "pin", 0.65);
                    setPinnedPart(matchedMesh.userData.inspectInfo as InspectedPartInfo);
                  } else {
                    stateRef.current.pinnedMesh = null;
                    stateRef.current.pinnedKey = targetKey;
                    setPinnedPart({
                      key: targetKey,
                      name: sp.name,
                      subsystem: "toolhead",
                      partGroupId: "toolhead_mount",
                      role: "toolhead",
                      material: sp.material,
                      profile:
                        sp.source === "cad_3d_recovery"
                          ? "3D CAD Tet4 Recovery"
                          : sp.is_structural
                            ? "Structural Stage"
                            : "Non-Structural Rider",
                      complianceSharePct: sp.is_structural ? sp.compliance_share_pct : undefined,
                      localFlexUm: sp.local_flex_um,
                      nodeDispUm: sp.total_disp_um,
                      bracketTwistMrad: sp.twist_mrad > 0 ? sp.twist_mrad : undefined,
                      partStiffnessNPerMm: sp.stiffness_n_per_mm ?? undefined,
                      unitMassG: sp.mass_g > 0 ? sp.mass_g : undefined,
                      stressMpa: sp.stress_mpa ?? undefined,
                      yieldMpa: sp.yield_mpa ?? undefined,
                      modalFlexPct: mp?.modal_flex_pct,
                      kineticSharePct: mp?.kinetic_share_pct,
                      partSource: sp.source,
                      isStructural: sp.is_structural,
                      whyItHurts: sp.why_it_hurts,
                      actionHint: sp.action_hint,
                    });
                  }
                  requestRenderRef.current?.();
                };

                return (
                  <div className="th-parts-section">
                    <div className="th-parts-header">
                      <span>
                        Individual Parts ({isModalView ? `M${activeModeObj?.mode_number ?? 1} Flex` : "FEA Flex"})
                      </span>
                      <button
                        type="button"
                        className={`hud-pill ${toolheadExplode ? "active" : ""}`}
                        aria-pressed={toolheadExplode}
                        onClick={() => setToolheadExplode((v) => !v)}
                        title="Separate toolhead stages to inspect internal parts"
                      >
                        {toolheadExplode ? "Exploded" : "Explode"}
                      </button>
                    </div>
                    <div className="th-parts-list">
                      {rows.map(({ sp, mp, pct }) => {
                        const partKey = `th_part_${sp.id}`;
                        const isPinned = pinnedPart?.key === partKey;
                        const isPartHidden =
                          isInteractivePrinterView && hiddenFeaParts.has(partKey);
                        const tierCls =
                          !sp.is_structural
                            ? "cool"
                            : pct >= 25
                              ? "hot"
                              : pct >= 10
                                ? "warm"
                                : "";
                        return (
                          <div key={sp.id} className="th-part-item">
                            <button
                              type="button"
                              className={`th-part-row ${isPinned ? "active" : ""} ${isPartHidden ? "is-part-hidden" : ""}`}
                              onClick={() => handleSelectPartRow(sp, mp)}
                              title={`${sp.name} — Click to inspect stats & highlight`}
                            >
                              <div className="th-part-row-top">
                                <span
                                  className={`th-part-name ${sp.is_structural ? "" : "non-structural"}`}
                                >
                                  {sp.name}
                                </span>
                                {sp.source === "cad_3d_recovery" && (
                                  <span className="th-part-cad-tag">3D CAD</span>
                                )}
                                <span className={`th-part-pct-val ${tierCls}`}>
                                  {sp.is_structural ? `${pct.toFixed(0)}%` : "Rider"}
                                </span>
                              </div>
                              <div className="th-part-row-sub">
                                <span className="th-part-flex-val">
                                  {isModalView
                                    ? `KE ${(mp?.kinetic_share_pct ?? 0).toFixed(0)}%`
                                    : sp.local_flex_um > 0
                                      ? `${sp.local_flex_um < 0.1 ? sp.local_flex_um.toFixed(2) : sp.local_flex_um.toFixed(1)} µm${
                                          sp.stiffness_n_per_mm
                                            ? ` · ${Math.round(sp.stiffness_n_per_mm).toLocaleString()} N/mm`
                                            : ""
                                        }`
                                      : `${sp.mass_g.toFixed(0)} g`}
                                </span>
                                <div className="th-part-bar-track">
                                  <div
                                    className={`th-part-bar-fill ${tierCls}`}
                                    style={{
                                      width: `${Math.min(100, Math.max(sp.is_structural ? pct : (mp?.kinetic_share_pct ?? 0), 2))}%`,
                                    }}
                                  />
                                </div>
                              </div>
                            </button>
                            {isInteractivePrinterView && (
                              <button
                                type="button"
                                className={`th-part-hide-btn ${isPartHidden ? "is-hidden" : ""}`}
                                aria-pressed={isPartHidden}
                                aria-label={isPartHidden ? `Show ${sp.name}` : `Hide ${sp.name}`}
                                title={
                                  isPartHidden
                                    ? `Show ${sp.name} in 3D view`
                                    : `Hide ${sp.name} to select parts behind it`
                                }
                                onClick={() => toggleFeaPart(partKey, sp.name)}
                              >
                                {isPartHidden ? "Show" : "Hide"}
                              </button>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}

              {showHudDetails && (
                <div className="th-flex-meta-strip">
                  {isCadSelfContainedHud ? (
                    <>
                      <span className="th-flex-meta-item">
                        CAD Body:{" "}
                        <strong>
                          {thStruct?.stage_stiffnesses_n_per_mm?.body_n_per_mm
                            ? `${Math.round(thStruct.stage_stiffnesses_n_per_mm.body_n_per_mm).toLocaleString()} N/mm`
                            : bodyMatInfo.shortLabel}
                        </strong>
                      </span>
                      {thStruct?.assembled_toolhead_mass_g != null && (
                        <span className="th-flex-meta-item">
                          Mass: <strong>{Math.round(thStruct.assembled_toolhead_mass_g)} g</strong>
                        </span>
                      )}
                      <span className="th-flex-meta-item">
                        Hotend:{" "}
                        <strong>
                          {Math.round(heStiff).toLocaleString()} N/mm
                          {thStruct?.cad_hotend_braced ? " (Braced)" : ""}
                        </strong>
                      </span>
                    </>
                  ) : (
                    <>
                      <span className="th-flex-meta-item">
                        Backplate:{" "}
                        <strong>
                          {bpMat.shortLabel} ({bpThickMm.toFixed(1)}mm)
                        </strong>
                      </span>
                      <span className="th-flex-meta-item">
                        Body:{" "}
                        <strong>
                          {bodyMatInfo.shortLabel} ({bodyThickMm.toFixed(1)}mm)
                        </strong>
                      </span>
                      <span className="th-flex-meta-item">
                        Clamp:{" "}
                        <strong>
                          {clampMatInfo.shortLabel} ({clampThickMm.toFixed(1)}mm)
                        </strong>
                      </span>
                      <span className="th-flex-meta-item">
                        Hotend: <strong>{Math.round(heStiff).toLocaleString()} N/mm</strong>
                      </span>
                    </>
                  )}
                </div>
              )}

              {isToolheadIsolated && (
                <div
                  style={{
                    fontSize: 11,
                    lineHeight: 1.35,
                    color: "#a7f3d0",
                    background: "rgba(16, 185, 129, 0.12)",
                    border: "1px solid rgba(52, 211, 153, 0.35)",
                    borderRadius: 6,
                    padding: "4px 7px",
                  }}
                >
                  <strong>Carriage-Locked Isolation:</strong> Frame &amp; gantry sway frozen — showing
                  only relative flex from the MGN rail carriage to the nozzle tip
                  {activeMode?.toolhead_flop_pct != null
                    ? ` (${Math.round(activeMode.toolhead_flop_pct)}% of this mode)`
                    : ""}
                  .
                </div>
              )}

              {showHudDetails && bd && domSource && (
                <div style={{ fontSize: 11, lineHeight: 1.35, color: "#cbd5e1" }}>
                  <span className="sens-fix-prefix">Main limit:</span>{" "}
                  {PUNCHIN_FLEX_SOURCE_LABELS[domSource]} ({Math.round(domPct)}% of toolhead tip
                  flex).
                </div>
              )}
            </div>
          );
        })()}

        {canShowBedWarpHud && showBedWarp && bedPlateFeaHud && (
          <div className="hud-card bed-warp-hud">
            {showHudDetails && <span className="badge-pill">2D MITC4 Bed Plate</span>}
            <div className="bed-warp-legend">
              <span style={{ color: "#60a5fa" }}>Valley</span>
              <div className="legend-gradient bed-warp" />
              <span style={{ color: "#f87171" }}>Crown/Bow</span>
            </div>
            <span style={{ color: "var(--muted)" }}>|</span>
            <span>
              Flatness:{" "}
              <strong
                className={
                  bedPlateFeaHud.first_layer_risk === "critical" ||
                  bedPlateFeaHud.first_layer_risk === "high"
                    ? "tag-bad"
                    : bedPlateFeaHud.first_layer_risk === "moderate"
                      ? "tag-warn"
                      : "tag-ok"
                }
              >
                {(bedPlateFlatnessHudUm ?? bedPlateFeaHud.total_flatness_error_um).toFixed(1)} µm
              </strong>
            </span>
            {showHudDetails && (
              <>
                {(bedPlateFeaHud.rigid_tilt_um ?? 0) >= 1 && (
                  <>
                    <span>|</span>
                    <span>
                      Tilt: <strong>{(bedPlateFeaHud.rigid_tilt_um ?? 0).toFixed(1)} µm</strong>
                    </span>
                  </>
                )}
                <span style={{ color: "var(--muted)" }}>|</span>
                <span>
                  Taco: <strong>{bedPlateFeaHud.taco_buckling_um.toFixed(1)} µm</strong>
                </span>
                <span style={{ color: "var(--muted)" }}>|</span>
                <span>
                  Plate 1st Mode: <strong>{bedPlateFeaHud.plate_first_mode_hz.toFixed(0)} Hz</strong>
                </span>
              </>
            )}
          </div>
        )}
        {viewMode === "fea_stress" && sim && (
          <>
            <div className="hud-card">
              <span style={{ color: "var(--muted)", fontWeight: 500 }}>Load:</span>
              {(["xy", "x", "y", "gravity"] as FeaLoadCase[]).map((id) => (
                <button
                  key={id}
                  type="button"
                  className={`hud-pill ${feaLoadCase === id ? "active" : ""}`}
 aria-pressed={feaLoadCase === id}
                  style={{ padding: "3px 8px", fontSize: 11 }}
                  title={FEA_LOAD_META[id].explanation}
                  onClick={() => onFeaLoadCaseChange(id)}
                >
                  {FEA_LOAD_META[id].label}
                </button>
              ))}
              <button
                type="button"
                className={`hud-pill ${toolheadPunchIn ? "active" : ""}`}
                aria-pressed={toolheadPunchIn}
                title="Zoom into the toolhead and inspect individual toolhead parts, flex, and stats"
                onClick={() => setToolheadPunchIn(!toolheadPunchIn)}
              >
                Toolhead Focus
              </button>
            </div>
            <div className="hud-card">
              {sim.geometry.shell_panels && sim.geometry.shell_panels.length > 0 && (
                <span className="badge-pill">
                  MITC4 {sim.geometry.panel_mesh_n ? `${sim.geometry.panel_mesh_n}×${sim.geometry.panel_mesh_n}` : "Shell"} ·{" "}
                  {sim.geometry.shell_panels.length} quads
                </span>
              )}
              <span>0 MPa</span>
              <div className="legend-gradient" />
              <span>
                {Math.max(
                  sim.static_fea.max_von_mises_mpa,
                  sim.static_fea.panel_max_von_mises_mpa ?? 0
                ).toFixed(2)}{" "}
                MPa
              </span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <label style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--text)" }}>
                Deflection ×{feaScale}
                <input
                  type="range"
                  min={50}
                  max={2500}
                  step={50}
                  value={feaScale}
                  onChange={(e) => onFeaScaleChange(Number(e.target.value))}
                  style={{ width: 100 }}
                />
              </label>
            </div>
            {showHudDetails && (
              <div className="hud-card hud-guide-bar">
                <div className="hud-guide-row">
                  <span className="badge-pill hud-guide-pill">{FEA_LOAD_META[feaLoadCase].label}</span>
                  <span className="hud-guide-lead">{FEA_LOAD_META[feaLoadCase].explanation}</span>
                </div>
                {sim.static_fea.top_flex_explanation ? (
                  <div className="hud-guide-sub">
                    {sim.static_fea.top_flex_explanation}
                    {sim.static_fea.peak_stress_part_label &&
                      !sim.static_fea.top_flex_explanation
                        .toLowerCase()
                        .includes(sim.static_fea.peak_stress_part_label.toLowerCase()) && (
                        <>
                          {" "}
                          · Peak stress: <strong>{sim.static_fea.peak_stress_part_label}</strong>
                        </>
                      )}
                  </div>
                ) : sim.static_fea.peak_stress_part_label ? (
                  <div className="hud-guide-sub">
                    Peak von Mises stress in <strong>{sim.static_fea.peak_stress_part_label}</strong>
                  </div>
                ) : null}
              </div>
            )}
          </>
        )}

        {viewMode === "modal" && sim && (
          <>
            <div className="hud-card">
              <span className="hud-inline-label">Mode:</span>
              {(() => {
                const visibleModes = sim.modal_fea.modes.slice(0, 6).map((m, idx) => ({ m, idx }));
                if (primaryLimitingModeIdx >= 6 && sim.modal_fea.modes[primaryLimitingModeIdx]) {
                  visibleModes.push({
                    m: sim.modal_fea.modes[primaryLimitingModeIdx],
                    idx: primaryLimitingModeIdx,
                  });
                }
                return visibleModes.map(({ m, idx }) => {
                  const axisTag = m.excited_axis ? `${m.excited_axis}-Accel` : m.dominant_axis;
                  const isWorst = sim.modal_fea.worst_print_mode_number === m.mode_number;
                  const isPrimaryLimiting =
                    Boolean(m.is_primary_limiting_mode) ||
                    (primaryLimitingModeNum != null && m.mode_number === primaryLimitingModeNum);
                  const impMeta = m.print_impact_level
                    ? impactLevelMeta(m.print_impact_level)
                    : null;
                  const limAxis = limitingSummary?.limiting_axis;
                  return (
                    <button
                      key={m.mode_number}
                      type="button"
                      className={`hud-pill modal-mode-pill ${clampedModeIdx === idx ? "active" : ""} ${
                        isPrimaryLimiting ? "limiting-mode" : isWorst ? "worst-mode" : ""
                      }`}
                      aria-pressed={clampedModeIdx === idx}
                      onClick={() => onSelectModeIdx(idx)}
                      title={
                        [
                          `Mode ${m.mode_number} (${m.frequency_hz.toFixed(1)} Hz · ${axisTag})`,
                          m.mode_label ? `— ${m.mode_label}` : "",
                          m.limiting_axis_share_pct != null && limAxis
                            ? `• Drives ${Math.round(
                                m.limiting_axis_share_pct
                              )}% of ${limAxis}-axis structural compliance`
                            : "",
                          m.print_impact_score != null
                            ? `• Print Impact ${Math.round(m.print_impact_score)}/100`
                            : "",
                          isPrimaryLimiting
                            ? `• Primary limiting structural mode${limAxis ? ` on ${limAxis}-axis` : ""}`
                            : isWorst
                              ? "★ Worst print-impact mode"
                              : "",
                        ]
                          .filter(Boolean)
                          .join(" ")
                      }
                    >
                      {impMeta && (
                        <span
                          className="impact-dot-mini"
                          style={{ background: impMeta.dotColor }}
                        />
                      )}
                      {isPrimaryLimiting && <span className="limit-pill-tag">LIMIT</span>}
                      {!isPrimaryLimiting && isWorst && (
                        <span className="worst-star" title="Worst print-impact mode">
                          ★
                        </span>
                      )}
                      M{m.mode_number} · {m.frequency_hz.toFixed(1)} Hz ({axisTag})
                    </button>
                  );
                });
              })()}
              {!showHudDetails &&
                primaryLimitingModeIdx >= 0 &&
                primaryLimitingModeIdx !== clampedModeIdx &&
                primaryLimitingModeNum != null && (
                  <button
                    type="button"
                    className="hud-focus-limiting-btn hud-pill-compact"
                    onClick={() => onSelectModeIdx(primaryLimitingModeIdx)}
                    title={`Snap 3D modal animation to Limiting Mode M${primaryLimitingModeNum}${
                      limitingSummary?.primary_structural_mode_label
                        ? ` (${limitingSummary.primary_structural_mode_label})`
                        : ""
                    }`}
                  >
                    ★ Focus Limiting M{primaryLimitingModeNum}
                  </button>
                )}
              <button
                type="button"
                className={`hud-pill ${toolheadPunchIn ? "active" : ""}`}
                aria-pressed={toolheadPunchIn}
                title="Zoom into the toolhead and inspect individual toolhead parts, modal flex, and stats"
                onClick={() => setToolheadPunchIn(!toolheadPunchIn)}
              >
                Toolhead Focus
              </button>
              <span className="hud-divider" aria-hidden="true">|</span>
              <span id="vp-modal-scale-label" className="hud-inline-label">
                Visual:
              </span>
              <div
                className="hud-pill-inline-group"
                role="group"
                aria-labelledby="vp-modal-scale-label"
              >
                <button
                  type="button"
                  className={`hud-pill hud-pill-compact ${modalScaleMode === "impact" ? "active" : ""}`}
                  aria-pressed={modalScaleMode === "impact"}
                  aria-label="Impact — scales motion and heatmap by real print severity"
                  onClick={() => setModalScaleMode("impact")}
                  title="Print Impact — scales motion & heatmap by how much this mode hurts real prints"
                >
                  Impact
                </button>
                <button
                  type="button"
                  className={`hud-pill hud-pill-compact ${modalScaleMode === "shape" ? "active" : ""}`}
                  aria-pressed={modalScaleMode === "shape"}
                  aria-label="Shape — normalizes every mode to full amplitude for geometry inspection"
                  onClick={() => setModalScaleMode("shape")}
                  title="Mode Shape — normalizes every mode to full amplitude for geometry inspection"
                >
                  Shape
                </button>
              </div>
              <span className="hud-divider" aria-hidden="true">|</span>
              <span id="vp-modal-color-label" className="hud-inline-label">
                Color:
              </span>
              <div
                className="hud-pill-inline-group"
                role="group"
                aria-labelledby="vp-modal-color-label"
              >
                <button
                  type="button"
                  className={`hud-pill hud-pill-compact ${modalColorMode === "relative" ? "active" : ""}`}
                  aria-pressed={modalColorMode === "relative"}
                  onClick={() => setModalColorMode("relative")}
                  title="Color nodes by |u_node - u_bed| — whole-frame rocking stays cool blue while flopping toolheads blaze red"
                >
                  Relative to Bed
                </button>
                <button
                  type="button"
                  className={`hud-pill hud-pill-compact ${modalColorMode === "global" ? "active" : ""}`}
                  aria-pressed={modalColorMode === "global"}
                  onClick={() => setModalColorMode("global")}
                  title="Color nodes by absolute global modal displacement amplitude |u_node|"
                >
                  Global Motion
                </button>
              </div>
              <span className="hud-divider" aria-hidden="true">|</span>
              <label
                className="hud-scale-label"
                title="Dial modal animation visual scale (0.1× subtle to 2.0× exaggerated)"
              >
                <span>
                  Scale{" "}
                  <strong className="hud-scale-value">{modalAmpScale.toFixed(1)}×</strong>
                </span>
                <input
                  type="range"
                  min={0.1}
                  max={2.0}
                  step={0.1}
                  value={modalAmpScale}
                  onChange={(e) => setModalAmpScale(Number(e.target.value))}
                  className="hud-scale-slider"
                  aria-label="Modal display scale"
                />
              </label>
              <span className="hud-divider" aria-hidden="true">|</span>
              <button
                type="button"
                className={`hud-pill hud-pill-compact ${modalPaused ? "active" : ""}`}
                aria-pressed={modalPaused}
                onClick={() => setModalPaused((p) => !p)}
                title={
                  modalPaused
                    ? "Resume 3D modal vibration animation (~30 FPS)"
                    : "Pause 3D modal vibration animation (0 FPS idle GPU)"
                }
              >
                {modalPaused ? "▶ Play" : "⏸ Pause"}
              </button>
            </div>

            {activeMode && (() => {
              const axisTag = activeMode.excited_axis
                ? `${activeMode.excited_axis}-Accel`
                : activeMode.dominant_axis;
              const activeSeverity = getModalVisualSeverity(activeMode);
              const activeLegendScale = modalScaleMode === "impact" ? activeSeverity.colorScale : 1.0;
              const legendCapPct = Math.round(activeLegendScale * 100);
              const isWorstActive =
                sim.modal_fea.worst_print_mode_number === activeMode.mode_number;
              const isPrimaryLimitingActive =
                Boolean(activeMode.is_primary_limiting_mode) ||
                (primaryLimitingModeNum != null &&
                  activeMode.mode_number === primaryLimitingModeNum);
              const limAxis = limitingSummary?.limiting_axis;
              const share = activeMode.subsystem_share_pct;
              const topCauses = activeMode.top_causes?.slice(0, 4) ?? [];
              const firstCause = topCauses[0];

              return (
                <div
                  className={`hud-card hud-guide-bar modal-guide ${
                    isPrimaryLimitingActive ? "is-limiting-active" : ""
                  }`}
                >
                  <div className="hud-guide-row hud-guide-header">
                    <div className="hud-guide-badges">
                      <span className="badge-pill hud-guide-pill">
                        {isWorstActive ? "★ " : ""}Mode {activeMode.mode_number} ·{" "}
                        {activeMode.frequency_hz.toFixed(1)} Hz
                      </span>
                      <span className="badge-pill hud-axis-pill">{axisTag}</span>
                      <span
                        className={`modal-severity-pill ${activeSeverity.pillClass}`}
                        title={
                          modalScaleMode === "impact"
                            ? `Print impact: ${activeSeverity.label} (${Math.round(activeSeverity.score)}/100) — motion scaled to ${Math.round(activeSeverity.motionScale * 100)}% and heatmap capped at ${legendCapPct}%`
                            : `Print impact: ${activeSeverity.label} (${Math.round(activeSeverity.score)}/100) — Mode Shape view active (100% normalized geometry)`
                        }
                      >
                        <span className="modal-severity-bars" aria-hidden="true">
                          {[1, 2, 3, 4].map((seg) => (
                            <span
                              key={seg}
                              className={`modal-severity-seg seg-${seg} ${
                                seg <= activeSeverity.segments ? "lit" : ""
                              }`}
                            />
                          ))}
                        </span>
                        <span>{activeSeverity.label}</span>
                      </span>
                      {showHudDetails && isPrimaryLimitingActive && (
                        <span className="badge-pill hud-limit-mode-badge">
                          LIMITING {limAxis ?? activeMode.excited_axis ?? "XY"}-AXIS MODE
                          {activeMode.limiting_axis_share_pct != null
                            ? ` (${Math.round(activeMode.limiting_axis_share_pct)}% of ${
                                limAxis ?? "axis"
                              } struct flex)`
                            : ""}
                        </span>
                      )}
                      {showHudDetails && (activeMode.nozzle_whip_ratio ?? 0) >= 1.25 && (
                        <span
                          className={`badge-pill ${
                            (activeMode.nozzle_whip_ratio ?? 0) >= 1.8 ? "bad" : "warn"
                          }`}
                          title="Nozzle tip moves farther than the carriage due to rotational pitch/twist whip"
                        >
                          {activeMode.nozzle_whip_ratio!.toFixed(2)}× whip
                        </span>
                      )}
                      {showHudDetails &&
                        activeMode.toolhead_flop_pct != null &&
                        activeMode.toolhead_flop_pct >= 5 && (
                          <span
                            className={`badge-pill ${
                              activeMode.toolhead_flop_pct >= 50 ? "bad" : "warn"
                            }`}
                            title="Fraction of relative nozzle-to-bed motion coming from local toolhead mount/stem flop"
                          >
                            Toolhead Flop: {Math.round(activeMode.toolhead_flop_pct)}%
                          </span>
                        )}
                      {activeMode.mode_label && (
                        <strong className="hud-guide-title">{activeMode.mode_label}</strong>
                      )}
                      {!showHudDetails && firstCause && (
                        <span
                          className={`hud-mode-cause-chip ${
                            firstCause.kind === "mass" ? "mass" : "flex"
                          }`}
                          title={firstCause.detail}
                        >
                          <span style={{ color: "var(--accent)", fontWeight: 700 }}>#1</span>
                          <span className="hud-cause-name">{firstCause.label}</span>
                          <strong className="hud-cause-pct">
                            {Math.round(firstCause.share_pct)}%
                          </strong>
                        </span>
                      )}
                    </div>
                    <div className="hud-guide-meta">
                      <span
                        className="modal-legend-wrap"
                        title={
                          modalScaleMode === "impact"
                            ? `Heatmap weighted by print impact (${activeSeverity.label}): peak nodes reach ${legendCapPct}% of the blue-to-red scale`
                            : "Mode Shape heatmap: peak nodes normalized to 100% of the blue-to-red scale"
                        }
                      >
                        <span>Calm</span>
                        <span className="modal-legend-track" aria-hidden="true">
                          <span className="legend-gradient" />
                          {legendCapPct < 100 && (
                            <span
                              className="modal-legend-dim"
                              style={{ left: `${legendCapPct}%` }}
                            />
                          )}
                        </span>
                        <span>{modalScaleMode === "shape" ? "Peak" : "Severe"}</span>
                      </span>
                      <span>·</span>
                      {showHudDetails && (
                        <>
                          <span>
                            <strong style={{ color: "#f59e0b" }}>●</strong> CoG ·{" "}
                            <strong style={{ color: "#fbbf24" }}>▼</strong> Nozzle
                          </span>
                          <span>·</span>
                          <span>
                            XYZ:{" "}
                            <strong>
                              {activeMode.toolhead_participation_xyz
                                .map((v) => `${Math.round(v * 100)}%`)
                                .join("/")}
                            </strong>
                          </span>
                          {sim.geometry.shell_panels && sim.geometry.shell_panels.length > 0 && (
                            <>
                              <span>·</span>
                              <span>
                                MITC4{" "}
                                {sim.geometry.panel_mesh_n
                                  ? `${sim.geometry.panel_mesh_n}×${sim.geometry.panel_mesh_n}`
                                  : "Shell"}
                                {(sim.modal_fea.panel_drum_freq_hz ?? 0) > 0
                                  ? ` (${sim.modal_fea.panel_drum_freq_hz!.toFixed(0)} Hz)`
                                  : ""}
                              </span>
                            </>
                          )}
                          {sim.geometry.extrusion_filling &&
                            sim.geometry.extrusion_filling.id !== "none" && (
                              <>
                                <span>·</span>
                                <span className="hud-fill-badge">
                                  <span
                                    className="swatch-dot"
                                    style={{ background: sim.geometry.extrusion_filling.color_hex }}
                                  />
                                  {sim.geometry.extrusion_filling.short_name} (ζ=
                                  {sim.geometry.extrusion_filling.damping_ratio.toFixed(3)})
                                </span>
                              </>
                            )}
                          <span>·</span>
                        </>
                      )}
                      <button
                        type="button"
                        className="hud-inline-more-btn"
                        onClick={() => setShowHudDetails((prev) => !prev)}
                        title={
                          showHudDetails
                            ? "Collapse detailed HUD overlays"
                            : "Expand full mode causes, subsystem bars, and explanations"
                        }
                      >
                        {showHudDetails ? "Less ▴" : "More ▾"}
                      </button>
                    </div>
                  </div>

                  {showHudDetails && topCauses.length > 0 && (
                    <div className="hud-mode-causes">
                      <span className="hud-mode-causes-label">
                        Top Causes of Mode {activeMode.mode_number}:
                      </span>
                      <div className="hud-mode-causes-chips">
                        {topCauses.map((cause) => {
                          const isMass = cause.kind === "mass";
                          const canIsolateCause = cause.subsystem !== "drive";
                          const causeTarget: FlexIsolationTarget = {
                            kind: "part_group",
                            partGroupId: cause.id,
                            label: cause.label,
                            subsystem:
                              cause.subsystem !== "drive" ? cause.subsystem : undefined,
                          };
                          const isCauseIsolated =
                            canIsolateCause && isSameFlexIsolation(flexIsolation, causeTarget);
                          if (canIsolateCause) {
                            return (
                              <button
                                key={cause.id}
                                type="button"
                                className={`hud-mode-cause-chip is-clickable ${
                                  isMass ? "mass" : "flex"
                                } ${isCauseIsolated ? "is-isolated" : ""}`}
                                aria-pressed={isCauseIsolated}
                                onClick={() =>
                                  selectOrToggleFlexIsolation(causeTarget, {
                                    focusCamera: true,
                                    pinPart: true,
                                  })
                                }
                                title={`${cause.detail} — Click to isolate & focus in 3D`}
                              >
                                <span className={`cause-kind-tag ${isMass ? "mass" : "flex"}`}>
                                  {isMass ? "MASS" : "FLEX"}
                                </span>
                                <span className="hud-cause-name">{cause.label}</span>
                                <strong className="hud-cause-pct">
                                  {Math.round(cause.share_pct)}%
                                </strong>
                                {cause.est_hz_gain > 0 && (
                                  <span className="hud-cause-hz">
                                    +{formatHzGain(cause.est_hz_gain)} Hz
                                  </span>
                                )}
                              </button>
                            );
                          }
                          return (
                            <span
                              key={cause.id}
                              className={`hud-mode-cause-chip ${isMass ? "mass" : "flex"}`}
                              title={cause.detail}
                            >
                              <span className={`cause-kind-tag ${isMass ? "mass" : "flex"}`}>
                                {isMass ? "MASS" : "FLEX"}
                              </span>
                              <span className="hud-cause-name">{cause.label}</span>
                              <strong className="hud-cause-pct">{Math.round(cause.share_pct)}%</strong>
                              {cause.est_hz_gain > 0 && (
                                <span className="hud-cause-hz">
                                  +{formatHzGain(cause.est_hz_gain)} Hz
                                </span>
                              )}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {showHudDetails && share && (
                    <div className="subsystem-bar-wrap">
                      <div className="subsystem-bar-track" title="Modal strain/kinetic energy share by subsystem">
                        {SUBSYSTEM_ORDER.map((k) => {
                          const pct = Math.max(0, share[k] ?? 0);
                          if (pct <= 0.5) return null;
                          return (
                            <div
                              key={k}
                              className="subsystem-bar-seg"
                              style={{ width: `${pct}%`, background: SUBSYSTEM_META[k].color }}
                              title={`${SUBSYSTEM_META[k].label}: ${Math.round(pct)}%`}
                            />
                          );
                        })}
                      </div>
                      <div className="subsystem-bar-legend">
                        {SUBSYSTEM_ORDER.map((k) => (
                          <span key={k} className="subsystem-legend-item">
                            <span
                              className="swatch-dot"
                              style={{ background: SUBSYSTEM_META[k].color }}
                            />
                            {SUBSYSTEM_META[k].label}{" "}
                            <strong>{Math.round(share[k] ?? 0)}%</strong>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {showHudDetails && activeMode.what_is_shaking && (
                    <div className="hud-guide-line hud-guide-compact">
                      <span className="hud-guide-key">What&apos;s shaking:</span>{" "}
                      <span className="hud-guide-val">{activeMode.what_is_shaking}</span>
                    </div>
                  )}
                  {showHudDetails && activeMode.how_to_fix && (
                    <div className="hud-guide-line hud-fix-line hud-guide-compact">
                      <span className="hud-fix-key">Main limit:</span>{" "}
                      <span className="hud-fix-val">
                        {activeMode.how_to_fix.replace(/^\s*Main limit:\s*/i, "")}
                      </span>
                    </div>
                  )}
                </div>
              );
            })()}
          </>
        )}

        {viewMode === "sensitivity" && sim && (() => {
          const topStiff = sim.sensitivity?.top_stiffen_targets?.[0];
          const topLight = sim.sensitivity?.top_lighten_targets?.[0];
          const breakdown = sim.sensitivity?.subsystem_breakdown;
          const primarySub = sim.sensitivity?.primary_problem_subsystem;
          const stiffStatParts: string[] = [];
          if (topStiff) {
            if ((topStiff.est_hz_gain ?? 0) > 0) {
              stiffStatParts.push(`+${formatHzGain(topStiff.est_hz_gain!)} Hz potential`);
            }
            if (topStiff.compliance_share_pct >= 1) {
              stiffStatParts.push(`${topStiff.compliance_share_pct.toFixed(0)}% of flex`);
            }
            if (stiffStatParts.length === 0) {
              stiffStatParts.push(`+${topStiff.hz_per_usd.toFixed(2)} Hz/$`);
            }
          }
          const lightGain = topLight
            ? (topLight.hz_gain_per_100g_saved ?? Math.abs(topLight.hz_per_100g))
            : 0;

          return (
            <div className="hud-card hud-guide-bar sens-guide">
              <div className="hud-guide-row hud-guide-header">
                <div className="hud-sens-lens-row">
                  <span style={{ color: "var(--muted)", fontWeight: 600, fontSize: 11 }}>
                    Lens:
                  </span>
                  {ADJOINT_LENS_OPTIONS.map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      className={`hud-pill ${adjointLens === opt.id ? "active" : ""}`}
 aria-pressed={adjointLens === opt.id}
                      style={{ padding: "3px 8px", fontSize: 11 }}
                      onClick={() => setAdjointLens(opt.id)}
                      title={opt.title}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <div className="hud-guide-row hud-sens-legend">
                  <div className="legend-gradient sensitivity" />
                  {adjointLens !== "compliance" && (
                    <span style={{ color: "#22d3ee", fontWeight: 600 }}>Cyan = Inertia Hotspot</span>
                  )}
                  {adjointLens !== "compliance" && adjointLens !== "mass" && (
                    <span style={{ color: "var(--muted)" }}>·</span>
                  )}
                  <span style={{ color: "#94a3b8", fontWeight: 500 }}>Slate = Neutral</span>
                  {adjointLens !== "mass" && (
                    <>
                      <span style={{ color: "var(--muted)" }}>·</span>
                      <span style={{ color: "#fb923c", fontWeight: 600 }}>
                        Red/Orange = Compliance Hotspot
                      </span>
                    </>
                  )}
                </div>
              </div>

              {showHudDetails && breakdown && (
                <div className="subsystem-bar-wrap">
                  <div className="subsystem-bar-track" title="Static nozzle-to-bed print error share by subsystem">
                    {SUBSYSTEM_ORDER.map((k) => {
                      const pct = Math.max(0, breakdown[k]?.compliance_share_pct ?? 0);
                      if (pct <= 0.5) return null;
                      return (
                        <div
                          key={k}
                          className="subsystem-bar-seg"
                          style={{ width: `${pct}%`, background: SUBSYSTEM_META[k].color }}
                          title={`${breakdown[k]?.label ?? SUBSYSTEM_META[k].label}: ${Math.round(pct)}% of flex`}
                        />
                      );
                    })}
                  </div>
                  <div className="subsystem-bar-legend">
                    <span style={{ color: "var(--muted)", fontWeight: 500 }}>Print-Error Share:</span>
                    {SUBSYSTEM_ORDER.map((k) => {
                      const entry = breakdown[k];
                      const isPrimary = primarySub === k;
                      return (
                        <span
                          key={k}
                          className={`subsystem-legend-item ${isPrimary ? "primary" : ""}`}
                        >
                          <span
                            className="swatch-dot"
                            style={{ background: SUBSYSTEM_META[k].color }}
                          />
                          {SUBSYSTEM_META[k].label}{" "}
                          <strong>{Math.round(entry?.compliance_share_pct ?? 0)}%</strong>
                          {isPrimary && <span className="subsystem-primary-tag">#1</span>}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}

              {showHudDetails && (topStiff || topLight) && (
                <div className="hud-guide-row hud-sens-takeaway">
                  {topStiff && (
                    <span className="hud-sens-item">
                      <span className="hud-sens-tag stiffen">#1 Compliance:</span>{" "}
                      <strong>{topStiff.label ?? topStiff.id}</strong>{" "}
                      <span className="hud-sens-stat">({stiffStatParts.join(" · ")})</span>
                      {topStiff.action_hint && (
                        <>
                          {" "}
                          <span className="hud-fix-key">Main limit:</span>{" "}
                          <span className="hud-fix-val">{topStiff.action_hint}</span>
                        </>
                      )}
                    </span>
                  )}
                  {topLight && (
                    <span className="hud-sens-item">
                      <span className="hud-sens-tag lighten">#1 Inertia:</span>{" "}
                      <strong>{topLight.label ?? topLight.id}</strong>{" "}
                      <span className="hud-sens-stat">(+{lightGain.toFixed(2)} Hz / 100g)</span>
                    </span>
                  )}
                </div>
              )}
            </div>
          );
        })()}

        {viewMode === "toolpath" && sim && (
          <div className="hud-card">
            <span className="tag-ok">● OK</span>
            <span className="tag-warn">● Ringing</span>
            <span className="tag-bad">● Under-extrusion</span>
            <span style={{ color: "#d946ef" }}>● Step skip</span>
            <span style={{ color: "var(--muted)" }}>|</span>
            <label style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--text)" }}>
              Layer {Math.min(layerLimit, maxLayers) + 1}/{maxLayers + 1}
              <input
                type="range"
                min={0}
                max={maxLayers}
                value={Math.min(layerLimit, maxLayers)}
                onChange={(e) => onLayerLimitChange(Number(e.target.value))}
                style={{ width: 110 }}
              />
            </label>
          </div>
        )}

        {viewMode === "solid_part" && showTetPart && tetFea && (
          <>
            <div className="hud-card">
              <span className="badge-pill tet">
                {formatBackendLabel(tetFea.backend)} • {formatElementLabel(tetFea.element_type)}
              </span>
              <span>0 MPa</span>
              <div className="legend-gradient" />
              <span>{tetFea.max_von_mises_mpa.toFixed(2)} MPa</span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <label style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--text)" }}>
                Deform ×{Math.round(feaScale * 0.08)}
                <input
                  type="range"
                  min={50}
                  max={2500}
                  step={50}
                  value={feaScale}
                  onChange={(e) => onFeaScaleChange(Number(e.target.value))}
                  style={{ width: 85 }}
                />
              </label>
            </div>
            <div className="hud-card">
              <span>
                <strong>{tetFea.part_name}</strong>
              </span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <span>
                <strong>{tetFea.num_elements.toLocaleString()}</strong> els /{" "}
                <strong>{tetFea.num_dofs.toLocaleString()}</strong> DOF
              </span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <span>
                Max σ: <strong>{tetFea.max_von_mises_mpa.toFixed(2)} MPa</strong>
              </span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <span>
                SF:{" "}
                <strong className={tetFea.safety_factor < 1.5 ? "tag-bad" : "tag-ok"}>
                  {tetFea.safety_factor.toFixed(2)}×
                </strong>
              </span>
            </div>
          </>
        )}

        {viewMode === "solid_part" && showHexPart && solidFea && (
          <div className="hud-card">
            <span className="badge-pill">Voxel Hex8</span>
            <span>
              <strong>{solidFea.part_name}</strong> ({solidFea.num_elements} Hex8)
            </span>
            <span>0 MPa</span>
            <div className="legend-gradient" />
            <span>{solidFea.max_von_mises_mpa.toFixed(2)} MPa</span>
            <label style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--text)" }}>
              Deform ×{Math.round(feaScale * 0.08)}
              <input
                type="range"
                min={50}
                max={2500}
                step={50}
                value={feaScale}
                onChange={(e) => onFeaScaleChange(Number(e.target.value))}
                style={{ width: 90 }}
              />
            </label>
          </div>
        )}

        {viewMode === "solid_part" && !showTetPart && !showHexPart && (
          <div className="hud-card" style={{ color: "var(--muted)" }}>
            Run 3D Solid Part FEA from the <strong style={{ color: "var(--text)" }}>Parts &amp; Topo</strong> tab to
            inspect curved Tet10 or Hex8 stress results.
          </div>
        )}

        {viewMode === "topology" && topoResult && (
          <>
            <div className="hud-card">
              <span>0 MPa</span>
              <div className="legend-gradient" />
              <span>{topoResult.max_von_mises_mpa.toFixed(2)} MPa</span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <label style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--text)" }}>
                Deform ×{Math.round(feaScale * 0.08)}
                <input
                  type="range"
                  min={50}
                  max={2500}
                  step={50}
                  value={feaScale}
                  onChange={(e) => onFeaScaleChange(Number(e.target.value))}
                  style={{ width: 85 }}
                />
              </label>
              <span style={{ color: "var(--muted)" }}>|</span>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={showCarvedGhost}
                  onChange={(e) => setShowCarvedGhost(e.target.checked)}
                />
                <span>Show Carved Ghost</span>
              </label>
            </div>
            <div className="hud-card">
              <span>
                Mass:{" "}
                <strong>
                  {topoResult.baseline_mass_g.toFixed(1)}g → {topoResult.optimized_mass_g.toFixed(1)}g
                </strong>{" "}
                <span className="tag-ok">(-{topoResult.mass_reduction_pct.toFixed(1)}%)</span>
              </span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <span>
                Specific Stiffness:{" "}
                <strong className={topoResult.specific_stiffness_gain_pct >= 0 ? "tag-ok" : "tag-warn"}>
                  {topoResult.specific_stiffness_gain_pct >= 0 ? "+" : ""}
                  {topoResult.specific_stiffness_gain_pct.toFixed(1)}%
                </strong>
              </span>
              <span style={{ color: "var(--muted)" }}>|</span>
              <span>
                SF:{" "}
                <strong className={topoResult.safety_factor < 1.5 ? "tag-bad" : "tag-ok"}>
                  {topoResult.safety_factor.toFixed(2)}×
                </strong>
              </span>
            </div>
          </>
        )}

        {viewMode === "topology" && !topoResult && (
          <div className="hud-card" style={{ color: "var(--muted)" }}>
            Run 3D Topology Optimization from the <strong style={{ color: "var(--text)" }}>Parts &amp; Topo</strong> tab
            to carve and inspect optimal material paths.
          </div>
        )}

        {viewMode === "assembly" && beltSim && beltPlayback && sim?.geometry.belt_paths && (
          <BeltPlaybackHud run={beltSim} playback={beltPlayback} />
        )}

        {viewMode === "assembly" && (
          <div className="hud-card" style={{ color: "var(--muted)" }}>
            <span>
              <strong style={{ color: "#f59e0b" }}>●</strong> {showHudDetails ? "Toolhead CoG" : "CoG"}
            </span>
            <span>·</span>
            <span>
              <strong style={{ color: "#fbbf24" }}>▼</strong> {showHudDetails ? "Nozzle Tip" : "Nozzle"}
            </span>
            {showHudDetails && sim?.geometry.gantry_brackets && (
              <span className="hud-inline-badge">
                <span
                  className="swatch-dot"
                  style={{ background: sim.geometry.gantry_brackets.color_hex }}
                />
                Brackets:{" "}
                <strong style={{ color: "var(--text)" }}>
                  {sim.geometry.gantry_brackets.short_name}
                </strong>
              </span>
            )}
            {showHudDetails &&
              sim?.geometry.extrusion_filling &&
              sim.geometry.extrusion_filling.id !== "none" && (
                <span className="hud-fill-badge">
                  <span
                    className="swatch-dot"
                    style={{ background: sim.geometry.extrusion_filling.color_hex }}
                  />
                  Fill: <strong>{sim.geometry.extrusion_filling.short_name}</strong> (+
                  {sim.geometry.extrusion_filling.added_mass_kg.toFixed(1)} kg, ζ=
                  {sim.geometry.extrusion_filling.damping_ratio.toFixed(3)})
                </span>
              )}
            {showHudDetails && railHudBadgeText && (
              <span className="hud-fill-badge">
                <span className="swatch-dot" style={{ background: "#8e9aa8" }} />
                Rails: <strong>{railHudBadgeText}</strong>
              </span>
            )}
            <span>·</span>
            <span>
              {showHudDetails
                ? "Click part to inspect • Drag to orbit • Scroll to zoom"
                : "Click any part to inspect"}
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
