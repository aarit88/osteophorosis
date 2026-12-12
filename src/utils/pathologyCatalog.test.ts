import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  buildHealthyComparisonInsights,
  evaluateAbstentionAdvisory,
  getHealthyReferenceAsset,
  getModalitySpec,
  getPathologyProfile,
  REFERENCE_SCAN_PRESETS,
  sortProbabilitiesDescending,
} from './pathologyCatalog.js';

describe('pathologyCatalog pure helpers', () => {
  it('returns distinct pathology profiles for all four bone disorder classes', () => {
    const metastasis = getPathologyProfile('metastasis');
    const paget = getPathologyProfile('paget');
    const oi = getPathologyProfile('oi');
    const healthy = getPathologyProfile('healthy');

    assert.equal(metastasis.code, 'SECONDARY_BONE_METASTASIS');
    assert.match(paget.title, /Paget/i);
    assert.match(oi.title, /Osteogenesis Imperfecta/i);
    assert.equal(healthy.accentTone, 'emerald');
  });

  it('supports xray, ct, mri, and bone_scan modalities cleanly', () => {
    assert.match(getModalitySpec('xray').label, /X-ray/i);
    assert.match(getModalitySpec('ct').label, /CT Scan/i);
    assert.match(getModalitySpec('mri').label, /MRI/i);
    assert.match(getModalitySpec('bone_scan').label, /Scintigraphy/i);
  });

  it('includes reference scan presets covering all 4 classes across X-ray and CT', () => {
    const coveredClasses = new Set(REFERENCE_SCAN_PRESETS.map((preset) => preset.sampleCase));
    const coveredModalities = new Set(REFERENCE_SCAN_PRESETS.map((preset) => preset.modality));
    assert.deepEqual(coveredClasses, new Set(['paget', 'metastasis', 'oi', 'healthy']));
    assert.ok(coveredModalities.has('xray'));
    assert.ok(coveredModalities.has('ct'));
  });

  it('evaluates entropy and OOD abstention advisories accurately', () => {
    const validProbs = { metastasis: 0.75, paget: 0.15, oi: 0.05, healthy: 0.05 };
    assert.deepEqual(evaluateAbstentionAdvisory(0.32, false, validProbs), {
      hasAdvisory: false,
      reason: 'none',
      validProbabilities: true,
    });
    assert.equal(evaluateAbstentionAdvisory(0.72, false, validProbs).reason, 'entropy');
    assert.equal(evaluateAbstentionAdvisory(0.25, true, validProbs).reason, 'ood');
    assert.equal(evaluateAbstentionAdvisory(0.75, true, validProbs).reason, 'both');
    assert.equal(
      evaluateAbstentionAdvisory(0.2, false, { metastasis: NaN, paget: 0, oi: 0, healthy: 1 }).reason,
      'invalid_probs',
    );
  });

  it('sorts class probabilities from highest to lowest', () => {
    const sorted = sortProbabilitiesDescending({
      metastasis: 0.12,
      paget: 0.68,
      oi: 0.15,
      healthy: 0.05,
    });
    assert.deepEqual(
      sorted.map((item) => item.id),
      ['paget', 'oi', 'metastasis', 'healthy'],
    );
  });

  it('selects modality-matched healthy reference images and distinguishes major vs aligned changes', () => {
    assert.equal(getHealthyReferenceAsset('ct').imagePath, '/demo/healthy-ct-ref.png');
    assert.equal(getHealthyReferenceAsset('bone_scan').imagePath, '/demo/healthy-bone-scan-ref.png');

    const pagetInsights = buildHealthyComparisonInsights({
      requestId: 'req_test_paget',
      timestamp: new Date(0).toISOString(),
      modality: 'xray',
      imageUrl: '/api/v1/ephemeral/a.png',
      gradcamUrl: '/api/v1/ephemeral/b.png',
      prediction: {
        topClass: 'paget',
        confidence: 0.81,
        probabilities: { metastasis: 0.09, paget: 0.81, oi: 0.05, healthy: 0.05 },
        uncertainty: 'low',
      },
      uncertaintyDetail: {
        entropy: 0.35,
        confidenceInterval: [0.74, 0.88],
        oodFlag: false,
        calibrationBin: { predicted: 0.81, observed: 0.8 },
      },
      shap: [{ name: 'GLCM Contrast', value: 0.44 }],
      counterfactuals: [],
      fractureRisk: { level: 'medium', percent: 52 },
      disclaimer: 'Test',
    });
    assert.equal(pagetInsights.overallDeltaSeverity, 'major');
    assert.equal(pagetInsights.structuralChanges.length, 4);

    const healthyInsights = buildHealthyComparisonInsights({
      requestId: 'req_test_healthy',
      timestamp: new Date(0).toISOString(),
      modality: 'mri',
      imageUrl: '/api/v1/ephemeral/a.png',
      gradcamUrl: '/api/v1/ephemeral/b.png',
      prediction: {
        topClass: 'healthy',
        confidence: 0.89,
        probabilities: { metastasis: 0.04, paget: 0.04, oi: 0.03, healthy: 0.89 },
        uncertainty: 'low',
      },
      uncertaintyDetail: {
        entropy: 0.21,
        confidenceInterval: [0.83, 0.94],
        oodFlag: false,
        calibrationBin: { predicted: 0.89, observed: 0.88 },
      },
      shap: [{ name: 'Bone Volume Fraction', value: 0.38 }],
      counterfactuals: [],
      fractureRisk: { level: 'low', percent: 12 },
      disclaimer: 'Test',
    });
    assert.equal(healthyInsights.overallDeltaSeverity, 'aligned');
    assert.equal(healthyInsights.referenceAsset.imagePath, '/demo/healthy-mri-ref.png');
  });
});
