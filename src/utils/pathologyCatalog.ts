import type {
  AnalyzeResponse,
  BonePathologyClass,
  ClassProbabilities,
  ModalityType,
} from '../api/types';

export interface PathologyProfile {
  id: BonePathologyClass;
  code: string;
  title: string;
  shortTitle: string;
  subtitle: string;
  radiographicHallmarks: string[];
  pathologySummary: string;
  keyRadiomicsFeatures: string[];
  accentTone: 'rose' | 'amber' | 'sky' | 'emerald';
}

export interface ModalitySpec {
  id: ModalityType;
  label: string;
  shortLabel: string;
  protocolNote: string;
  typicalFindings: string;
}

export interface ReferenceScanPreset {
  id: string;
  sampleCase: BonePathologyClass;
  modality: ModalityType;
  title: string;
  anatomy: string;
  imagePath: string;
  filename: string;
  clinicalNote: string;
}

export const PATHOLOGY_PROFILES: Record<BonePathologyClass, PathologyProfile> = {
  metastasis: {
    id: 'metastasis',
    code: 'SECONDARY_BONE_METASTASIS',
    title: 'Secondary Bone Metastasis',
    shortTitle: 'Bone Metastasis',
    subtitle: 'Focal osteolytic, osteoblastic, or mixed skeletal invasion',
    radiographicHallmarks: [
      'Ill-defined permeative or moth-eaten osteolytic destruction',
      'Endosteal scalloping and focal cortical thinning or breach',
      'Asymmetric trabecular loss with high Mirels pathological fracture risk',
    ],
    pathologySummary:
      'Tumor cell seeding disrupts coupled osteoblast–osteoclast homeostasis in trabecular marrow, creating focal bone loss or reactive sclerosis requiring urgent orthopedic risk triage.',
    keyRadiomicsFeatures: ['GLCM Contrast', 'Cortical Thickness', 'Texture Entropy'],
    accentTone: 'rose',
  },
  paget: {
    id: 'paget',
    code: 'PAGETS_DISEASE',
    title: "Paget's Disease of Bone",
    shortTitle: "Paget's Disease",
    subtitle: 'Osteitis deformans — accelerated disorganized bone remodeling',
    radiographicHallmarks: [
      'Thickened, coarse trabecular markings and widened cortical bone',
      'Mixed lytic–sclerotic remodeling including "cotton-wool" radiodensity',
      'Long-bone bowing or pelvic iliopectineal cortical expansion (brim sign)',
    ],
    pathologySummary:
      'Excessive multinucleated osteoclastic resorption followed by chaotic osteoblastic woven bone formation produces mechanically inferior yet radiographically dense enlarged bone.',
    keyRadiomicsFeatures: ['GLCM Contrast', 'GLRLM Long-Run Emphasis', 'Cortical Thickness'],
    accentTone: 'amber',
  },
  oi: {
    id: 'oi',
    code: 'OSTEOGENESIS_IMPERFECTA',
    title: 'Osteogenesis Imperfecta (OI)',
    shortTitle: 'Osteogenesis Imperfecta',
    subtitle: 'Hereditary Type I collagen brittle-bone skeletal disorder',
    radiographicHallmarks: [
      'Diffuse generalized osteopenia with hyperlucent diaphyseal cortex',
      'Gracile over-tubulated long bones with angular bowing deformities',
      'Multiple transverse fractures at varying healing stages & hyperplastic callus',
    ],
    pathologySummary:
      'Mutations in COL1A1/COL1A2 destabilize fibrillar Type I collagen, reducing volumetric mineral density and structural bending rigidity across appendicular and axial skeletons.',
    keyRadiomicsFeatures: ['Bone Volume Fraction', 'Cortical Thickness', 'First-order Mean Intensity'],
    accentTone: 'sky',
  },
  healthy: {
    id: 'healthy',
    code: 'HEALTHY_SKELETAL_CONTROL',
    title: 'Healthy Skeletal Control',
    shortTitle: 'Healthy Control',
    subtitle: 'Normal trabecular architecture & intact cortical margin',
    radiographicHallmarks: [
      'Uniform dense cortical contour without endosteal scalloping or breach',
      'Ordered primary compressive and tensile trabecular latticework',
      'Absence of focal lytic lucency, cotton-wool sclerosis, or pathologic bowing',
    ],
    pathologySummary:
      'Baseline physiological skeletal mineralization and micro-architectural continuity with low biomechanical fracture vulnerability.',
    keyRadiomicsFeatures: ['Bone Volume Fraction', 'Cortical Thickness', 'First-order Mean Intensity'],
    accentTone: 'emerald',
  },
};

export const MODALITY_SPECS: Record<ModalityType, ModalitySpec> = {
  xray: {
    id: 'xray',
    label: '2D Digital X-ray',
    shortLabel: 'X-ray',
    protocolNote: 'Planar radiography (AP/lateral) — evaluates cortical thickness, bowing deformity, & focal trabecular lucency.',
    typicalFindings: '224×224 standardized projection with cortical envelope contrast enhancement',
  },
  ct: {
    id: 'ct',
    label: 'CT Scan (Bone Window)',
    shortLabel: 'CT Scan',
    protocolNote: 'Cross-sectional computed tomography slice — resolves endosteal scalloping, fine trabecular mosaic, and Hounsfield attenuation.',
    typicalFindings: 'Multi-planar trabecular & cortical bone-window radiomic profiling',
  },
  mri: {
    id: 'mri',
    label: 'MRI (Marrow & Soft-Tissue)',
    shortLabel: 'MRI Scan',
    protocolNote: 'T1/T2 & STIR marrow signal normalization — characterizes intramedullary infiltration, marrow edema, and periosteal extension.',
    typicalFindings: 'Percentile-clipped marrow contrast profiling paired with trabecular entropy',
  },
  bone_scan: {
    id: 'bone_scan',
    label: 'Bone Scintigraphy (Tc-99m)',
    shortLabel: 'Bone Scan',
    protocolNote: 'Whole-body nuclear MDP uptake — detects focal osteoblastic hotspot flare across axial & appendicular skeleton.',
    typicalFindings: 'High-sensitivity metabolic turnover & multifocal hotspot screening',
  },
};

export const REFERENCE_SCAN_PRESETS: ReferenceScanPreset[] = [
  {
    id: 'ref-paget-pelvis',
    sampleCase: 'paget',
    modality: 'xray',
    title: "Paget's Disease (Pelvis X-ray)",
    anatomy: 'Pelvis / Proximal Femur · X-ray',
    imagePath: '/demo/pelvis-xray-2.png',
    filename: 'paget-pelvis-xray.png',
    clinicalNote: 'Coarse thickened trabeculae & iliopectineal cortical expansion',
  },
  {
    id: 'ref-metastasis-femur-ct',
    sampleCase: 'metastasis',
    modality: 'ct',
    title: 'Bone Metastasis (Femur CT)',
    anatomy: 'Femoral Shaft · CT Bone Window',
    imagePath: '/demo/femur-xray-1.png',
    filename: 'metastasis-femur-ct.png',
    clinicalNote: 'Focal lytic lesion & cortical thinning requiring Mirels assessment',
  },
  {
    id: 'ref-oi-tibia-xray',
    sampleCase: 'oi',
    modality: 'xray',
    title: 'Osteogenesis Imperfecta (Tibia)',
    anatomy: 'Tibial Diaphysis · X-ray',
    imagePath: '/demo/tibia-xray-3.png',
    filename: 'oi-tibia-xray.png',
    clinicalNote: 'Diffuse osteopenia, gracile cortex & anterior bowing deformity',
  },
  {
    id: 'ref-healthy-femur',
    sampleCase: 'healthy',
    modality: 'xray',
    title: 'Healthy Skeletal Control',
    anatomy: 'Proximal Femur · X-ray',
    imagePath: '/demo/femur-xray-1.png',
    filename: 'healthy-femur-xray.png',
    clinicalNote: 'Intact cortical contour and physiological trabecular density',
  },
];

export function getPathologyProfile(cls: BonePathologyClass): PathologyProfile {
  return PATHOLOGY_PROFILES[cls] || PATHOLOGY_PROFILES.healthy;
}

export function getModalitySpec(modality: ModalityType): ModalitySpec {
  return MODALITY_SPECS[modality] || MODALITY_SPECS.xray;
}

export interface AbstentionAdvisorySummary {
  hasAdvisory: boolean;
  reason: 'none' | 'entropy' | 'ood' | 'both' | 'invalid_probs';
  validProbabilities: boolean;
}

export function evaluateAbstentionAdvisory(
  entropy: number | undefined,
  oodFlag: boolean | undefined,
  probabilities: ClassProbabilities,
): AbstentionAdvisorySummary {
  const vals = Object.values(probabilities);
  const validProbabilities =
    vals.length === 4 &&
    vals.every((v) => Number.isFinite(v) && v >= 0 && v <= 1) &&
    Math.abs(vals.reduce((sum, v) => sum + v, 0) - 1) < 0.02;

  if (!validProbabilities) {
    return { hasAdvisory: true, reason: 'invalid_probs', validProbabilities: false };
  }

  const highEntropy = !Number.isFinite(entropy) || (entropy as number) > 0.6;
  const ood = Boolean(oodFlag);

  if (highEntropy && ood) {
    return { hasAdvisory: true, reason: 'both', validProbabilities: true };
  }
  if (highEntropy) {
    return { hasAdvisory: true, reason: 'entropy', validProbabilities: true };
  }
  if (ood) {
    return { hasAdvisory: true, reason: 'ood', validProbabilities: true };
  }
  return { hasAdvisory: false, reason: 'none', validProbabilities: true };
}

export function sortProbabilitiesDescending(
  probabilities: ClassProbabilities,
): Array<{ id: BonePathologyClass; probability: number; profile: PathologyProfile }> {
  return (Object.entries(probabilities) as Array<[BonePathologyClass, number]>)
    .sort((a, b) => b[1] - a[1])
    .map(([id, probability]) => ({
      id,
      probability,
      profile: getPathologyProfile(id),
    }));
}

export interface HealthyReferenceAsset {
  modality: ModalityType;
  imagePath: string;
  title: string;
  anatomy: string;
  baselineFractureRange: string;
  baselineNote: string;
}

export const HEALTHY_REFERENCE_ASSETS: Record<ModalityType, HealthyReferenceAsset> = {
  xray: {
    modality: 'xray',
    imagePath: '/demo/healthy-xray-ref.png',
    title: 'Healthy Bone Control Reference (X-ray)',
    anatomy: 'Normal Femur & Knee · Planar Radiograph',
    baselineFractureRange: '6–22% (Low)',
    baselineNote: 'Uniform bright cortical walls, clear medullary canal, and ordered primary trabecular lattice with zero focal lucency or cortical breach.',
  },
  ct: {
    modality: 'ct',
    imagePath: '/demo/healthy-ct-ref.png',
    title: 'Healthy Bone Control Reference (CT Bone Window)',
    anatomy: 'Normal Hip & Proximal Femur · Axial/Coronal CT',
    baselineFractureRange: '6–22% (Low)',
    baselineNote: 'Dense continuous white cortical rim with homogeneous trabecular attenuation and sharp endosteal boundaries.',
  },
  mri: {
    modality: 'mri',
    imagePath: '/demo/healthy-mri-ref.png',
    title: 'Healthy Bone Control Reference (MRI T1 Marrow)',
    anatomy: 'Normal Femoral Shaft · T1-Weighted MRI',
    baselineFractureRange: '6–22% (Low)',
    baselineNote: 'Intact low-signal cortical rim enclosing uniform physiological marrow signal without marrow edema or infiltrative replacement.',
  },
  bone_scan: {
    modality: 'bone_scan',
    imagePath: '/demo/healthy-bone-scan-ref.png',
    title: 'Healthy Bone Control Reference (Tc-99m Bone Scan)',
    anatomy: 'Normal Whole-Body Skeleton · Scintigraphy',
    baselineFractureRange: '6–22% (Low)',
    baselineNote: 'Symmetric low-intensity physiological radiotracer uptake across axial and appendicular bones with no focal osteoblastic hotspots.',
  },
};

export function getHealthyReferenceAsset(modality: ModalityType): HealthyReferenceAsset {
  return HEALTHY_REFERENCE_ASSETS[modality] || HEALTHY_REFERENCE_ASSETS.xray;
}

export type HealthyDeltaSeverity = 'major' | 'minor' | 'aligned';

export interface HealthyStructuralComparisonItem {
  dimension: string;
  severity: HealthyDeltaSeverity;
  severityLabel: string;
  uploadedFinding: string;
  healthyExpectation: string;
  theoreticalMechanism: string;
}

export interface HealthyComparisonInsights {
  referenceAsset: HealthyReferenceAsset;
  overallDeltaSeverity: HealthyDeltaSeverity;
  overallDeltaLabel: string;
  healthyProbabilityPercent: number;
  fractureBaselineDeltaPercent: number;
  theoreticalOverview: string;
  structuralChanges: HealthyStructuralComparisonItem[];
}

export function buildHealthyComparisonInsights(result: AnalyzeResponse): HealthyComparisonInsights {
  const topClass = result.prediction.topClass;
  const healthyProb = Number.isFinite(result.prediction.probabilities?.healthy)
    ? result.prediction.probabilities.healthy
    : 0;
  const healthyProbabilityPercent = Math.round(healthyProb * 1000) / 10;
  const fracturePercent = Number.isFinite(result.fractureRisk?.percent) ? result.fractureRisk.percent : 0;
  const healthyBaselineMid = 14;
  const fractureBaselineDeltaPercent = Math.round(fracturePercent - healthyBaselineMid);
  const referenceAsset = getHealthyReferenceAsset(result.modality);
  const topShap = result.shap?.[0];

  const radiomicSeverity: HealthyDeltaSeverity =
    topClass === 'healthy' && healthyProb >= 0.7
      ? 'aligned'
      : (topShap && Math.abs(topShap.value) >= 0.3) || healthyProb < 0.35
      ? 'major'
      : 'minor';

  const fractureSeverity: HealthyDeltaSeverity =
    fracturePercent >= 60 ? 'major' : fracturePercent >= 25 ? 'minor' : 'aligned';

  if (topClass === 'metastasis') {
    return {
      referenceAsset,
      overallDeltaSeverity: 'major',
      overallDeltaLabel: 'Major Structural & Cortical Deviation',
      healthyProbabilityPercent,
      fractureBaselineDeltaPercent,
      theoreticalOverview:
        `Compared with the healthy ${getModalitySpec(result.modality).shortLabel} reference, the scan exhibits major focal structural disruption typical of osteolytic or mixed skeletal invasion. Whereas healthy bone preserves a continuous dense cortical wall and uniform trabecular load paths, metastatic marrow infiltration accelerates localized osteoclast-mediated resorption—raising the Fracture Index to ${fracturePercent}% (${fractureBaselineDeltaPercent >= 0 ? `+${fractureBaselineDeltaPercent}` : fractureBaselineDeltaPercent}% vs. healthy baseline).`,
      structuralChanges: [
        {
          dimension: 'Cortical Margin & Continuity',
          severity: 'major',
          severityLabel: 'Major Change',
          uploadedFinding: 'Focal cortical thinning, endosteal scalloping, or localized cortical breach along the lesion margin.',
          healthyExpectation: 'Continuous, uniform-thickness dense cortical wall with smooth endosteal and periosteal borders.',
          theoreticalMechanism: 'Tumor-secreted parathyroid hormone-related protein (PTHrP) & RANKL signaling activate focal osteoclastic erosion of load-bearing cortical bone.',
        },
        {
          dimension: 'Trabecular Matrix & Marrow',
          severity: 'major',
          severityLabel: 'Major Change',
          uploadedFinding: 'Permeative or moth-eaten radiolucent zones replacing ordered cancellous architecture.',
          healthyExpectation: 'Organized primary compressive and tensile trabecular latticework with uniform marrow signal.',
          theoreticalMechanism: 'Uncoupled osteoblast–osteoclast remodeling creates asymmetric trabecular voids that cannot redistribute axial compressive forces.',
        },
        {
          dimension: 'Radiomic Contrast & Density',
          severity: radiomicSeverity,
          severityLabel: radiomicSeverity === 'major' ? 'Major Shift' : 'Minor Shift',
          uploadedFinding: topShap
            ? `Primary driver ${topShap.name} (${topShap.value >= 0 ? `+${topShap.value}` : topShap.value}); Healthy class score ${healthyProbabilityPercent}%.`
            : `Elevated focal textural heterogeneity; Healthy class score ${healthyProbabilityPercent}%.`,
          healthyExpectation: 'Low spatial heterogeneity (GLCM Contrast) with high, steady Bone Volume Fraction across regions of interest.',
          theoreticalMechanism: 'Sharp boundary transitions between destroyed bone and adjacent normal matrix amplify gray-level contrast and texture entropy.',
        },
        {
          dimension: 'Pathologic Fracture Parameter',
          severity: fractureSeverity,
          severityLabel: fractureSeverity === 'major' ? 'Major Risk Elevation' : 'Minor Risk Elevation',
          uploadedFinding: `${fracturePercent}% Fracture Index (${result.fractureRisk.level.toUpperCase()} vulnerability).`,
          healthyExpectation: `${referenceAsset.baselineFractureRange} baseline structural vulnerability.`,
          theoreticalMechanism: 'Cortical breach disproportionately reduces cross-sectional moment of inertia (I_xx / J), sharply lowering torsional and bending failure thresholds.',
        },
      ],
    };
  }

  if (topClass === 'paget') {
    const corticalSeverity: HealthyDeltaSeverity = fracturePercent >= 50 ? 'major' : 'minor';
    return {
      referenceAsset,
      overallDeltaSeverity: 'major',
      overallDeltaLabel: 'Major Remodeling & Architectural Change',
      healthyProbabilityPercent,
      fractureBaselineDeltaPercent,
      theoreticalOverview:
        `Compared with the healthy ${getModalitySpec(result.modality).shortLabel} reference, the scan demonstrates accelerated, disorganized bone turnover rather than focal lytic destruction. Instead of the sleek uniform cortex and fine trabecular grid seen in healthy bone, Pagetic remodeling produces widened, coarse, cotton-wool sclerotic bone that looks denser on imaging yet is biomechanically weaker (${fracturePercent}% Fracture Index).`,
      structuralChanges: [
        {
          dimension: 'Cortical Width & Contour',
          severity: 'major',
          severityLabel: 'Major Change',
          uploadedFinding: 'Widened, thickened cortical envelope with irregular expansion (e.g., pelvic brim or bowing deformity).',
          healthyExpectation: 'Slender, smoothly contoured cortical margin with constant thickness along the diaphysis.',
          theoreticalMechanism: 'Hyperactive multinucleated osteoclasts followed by chaotic osteoblastic woven bone deposition expand outer bone diameter.',
        },
        {
          dimension: 'Trabecular Pattern ("Cotton-Wool")',
          severity: 'major',
          severityLabel: 'Major Change',
          uploadedFinding: 'Coarse, thickened trabecular striations and patchy mixed lytic–sclerotic radiodensities.',
          healthyExpectation: 'Delicate, finely spaced trabecular meshwork aligned cleanly along physiological stress trajectories.',
          theoreticalMechanism: 'Mosaic lamellar-woven cement lines disrupt orderly collagen orientation, producing coarse radiographic bands.',
        },
        {
          dimension: 'Radiomic Texture & Run-Length',
          severity: radiomicSeverity,
          severityLabel: radiomicSeverity === 'major' ? 'Major Shift' : 'Minor Shift',
          uploadedFinding: topShap
            ? `Primary driver ${topShap.name} (${topShap.value >= 0 ? `+${topShap.value}` : topShap.value}); Healthy class score ${healthyProbabilityPercent}%.`
            : `Coarse long-run textural elevation; Healthy class score ${healthyProbabilityPercent}%.`,
          healthyExpectation: 'Balanced spatial intensity distribution without clustered sclerotic patches.',
          theoreticalMechanism: 'Thickened sclerotic bands lengthen homogeneous gray-level runs (GLRLM) while increasing local contrast.',
        },
        {
          dimension: 'Pathologic Fracture Parameter',
          severity: corticalSeverity,
          severityLabel: corticalSeverity === 'major' ? 'Major Risk Elevation' : 'Minor–Moderate Elevation',
          uploadedFinding: `${fracturePercent}% Fracture Index (${result.fractureRisk.level.toUpperCase()} vulnerability).`,
          healthyExpectation: `${referenceAsset.baselineFractureRange} baseline structural vulnerability.`,
          theoreticalMechanism: 'Despite greater overall bone volume, disordered woven collagen lacks the tensile toughness of healthy lamellar bone, predisposing to chalk-stick or insufficiency fractures.',
        },
      ],
    };
  }

  if (topClass === 'oi') {
    return {
      referenceAsset,
      overallDeltaSeverity: 'major',
      overallDeltaLabel: 'Major Mineral Density & Cortical Thinning',
      healthyProbabilityPercent,
      fractureBaselineDeltaPercent,
      theoreticalOverview:
        `Compared with the healthy ${getModalitySpec(result.modality).shortLabel} reference, the scan shows generalized skeletal fragility characterized by diffuse osteopenia, thinned hyperlucent cortices, and gracile shaft geometry. Whereas healthy bone maintains thick mineralized cortical walls and straight load-bearing alignment, defective Type I collagen in OI reduces mineral density and raises Fracture Index to ${fracturePercent}%.`,
      structuralChanges: [
        {
          dimension: 'Cortical Thickness & Tubulation',
          severity: 'major',
          severityLabel: 'Major Change',
          uploadedFinding: 'Generalized cortical thinning, hyperlucent diaphysis, and gracile over-tubulated shaft or angular bowing.',
          healthyExpectation: 'Thick, bright mineralized cortical walls with straight physiological diaphyseal alignment.',
          theoreticalMechanism: 'COL1A1/COL1A2 mutations impair Type I collagen triple-helix stability, limiting periosteal apposition and mineral matrix deposition.',
        },
        {
          dimension: 'Trabecular Density & Healing Callus',
          severity: 'major',
          severityLabel: 'Major Change',
          uploadedFinding: 'Diffuse trabecular rarefaction (osteopenia), with possible transverse micro-fracture lines or callus remodeling.',
          healthyExpectation: 'Dense, continuous trabecular network with uniform mineral radiodensity and no fracture lines.',
          theoreticalMechanism: 'Reduced bone volume fraction lowers trabecular connectivity, causing brittle failure even under routine physiological loads.',
        },
        {
          dimension: 'Radiomic Intensity & Bone Volume',
          severity: radiomicSeverity,
          severityLabel: radiomicSeverity === 'major' ? 'Major Shift' : 'Minor Shift',
          uploadedFinding: topShap
            ? `Primary driver ${topShap.name} (${topShap.value >= 0 ? `+${topShap.value}` : topShap.value}); Healthy class score ${healthyProbabilityPercent}%.`
            : `Reduced mean attenuation and bone volume fraction; Healthy class score ${healthyProbabilityPercent}%.`,
          healthyExpectation: 'Higher first-order mean mineral intensity and robust Bone Volume Fraction.',
          theoreticalMechanism: 'Lower volumetric hydroxyapatite mineral density reduces X-ray/CT attenuation relative to healthy skeletal controls.',
        },
        {
          dimension: 'Pathologic Fracture Parameter',
          severity: fractureSeverity,
          severityLabel: fractureSeverity === 'major' ? 'Major Risk Elevation' : 'Minor Risk Elevation',
          uploadedFinding: `${fracturePercent}% Fracture Index (${result.fractureRisk.level.toUpperCase()} vulnerability).`,
          healthyExpectation: `${referenceAsset.baselineFractureRange} baseline structural vulnerability.`,
          theoreticalMechanism: 'Thin cortices combined with long-bone bowing create high bending moment arms, multiplying fracture risk under minor trauma.',
        },
      ],
    };
  }

  // Healthy Skeletal Control case — distinguish fully aligned vs minor borderline variance
  const hasMinorVariance = healthyProb < 0.78 || fracturePercent >= 22 || Boolean(result.uncertaintyDetail?.oodFlag);
  return {
    referenceAsset,
    overallDeltaSeverity: hasMinorVariance ? 'minor' : 'aligned',
    overallDeltaLabel: hasMinorVariance ? 'Aligned with Minor Borderline Variance' : 'Aligned with Healthy Baseline',
    healthyProbabilityPercent,
    fractureBaselineDeltaPercent,
    theoreticalOverview: hasMinorVariance
      ? `Your uploaded scan closely aligns with the healthy ${getModalitySpec(result.modality).shortLabel} reference in cortical continuity and trabecular layout, with only minor borderline variance (Healthy probability ${healthyProbabilityPercent}%, Fracture Index ${fracturePercent}%). No major osteolytic breach, cotton-wool remodeling, or generalized osteopenic bowing is indicated.`
      : `Your uploaded scan closely matches the healthy ${getModalitySpec(result.modality).shortLabel} reference architecture (Healthy probability ${healthyProbabilityPercent}%, Fracture Index ${fracturePercent}%). Both cortical thickness and trabecular matrix continuity fall within expected physiological ranges without major structural pathology.`,
    structuralChanges: [
      {
        dimension: 'Cortical Margin & Continuity',
        severity: 'aligned',
        severityLabel: 'Normal Range',
        uploadedFinding: 'Continuous, well-demarcated cortical envelope with no focal breach or abnormal widening.',
        healthyExpectation: 'Uniform dense cortical walls with crisp endosteal margins.',
        theoreticalMechanism: 'Balanced osteoblastic formation and osteoclastic resorption preserve cortical wall geometry.',
      },
      {
        dimension: 'Trabecular Matrix & Marrow',
        severity: hasMinorVariance ? 'minor' : 'aligned',
        severityLabel: hasMinorVariance ? 'Minor Variance' : 'Normal Range',
        uploadedFinding: hasMinorVariance
          ? 'Ordered trabecular structure with minor regional intensity variation or projection angle noise.'
          : 'Ordered compressive and tensile trabecular latticework with homogeneous attenuation.',
        healthyExpectation: 'Clean, uniformly distributed cancellous lattice without lytic or sclerotic foci.',
        theoreticalMechanism: 'Intact micro-architectural struts transmit axial and shear forces evenly across the metaphysis and diaphysis.',
      },
      {
        dimension: 'Radiomic Signature',
        severity: hasMinorVariance ? 'minor' : 'aligned',
        severityLabel: hasMinorVariance ? 'Minor Shift' : 'Normal Range',
        uploadedFinding: topShap
          ? `Top feature ${topShap.name} (${topShap.value >= 0 ? `+${topShap.value}` : topShap.value}); Healthy class score ${healthyProbabilityPercent}%.`
          : `Healthy class score ${healthyProbabilityPercent}% within expected physiological distribution.`,
        healthyExpectation: 'High Bone Volume Fraction and steady cortical thickness with low texture entropy.',
        theoreticalMechanism: 'Homogeneous mineralization keeps gray-level contrast and entropy low compared with pathological lesions.',
      },
      {
        dimension: 'Pathologic Fracture Parameter',
        severity: fractureSeverity,
        severityLabel: fractureSeverity === 'aligned' ? 'Low Baseline Risk' : 'Minor Elevation',
        uploadedFinding: `${fracturePercent}% Fracture Index (${result.fractureRisk.level.toUpperCase()} vulnerability).`,
        healthyExpectation: `${referenceAsset.baselineFractureRange} baseline structural vulnerability.`,
        theoreticalMechanism: 'Full cortical ring thickness preserves high bending and torsional moment of inertia under normal loading.',
      },
    ],
  };
}
