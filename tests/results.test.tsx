import React from 'react';
import { describe, it, expect } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import { GradCamCompare } from '../src/components/GradCamCompare';
import { HealthyReferenceCompare } from '../src/components/HealthyReferenceCompare';
import { UncertaintyCard } from '../src/components/UncertaintyCard';
import { AbstentionBanner } from '../src/components/AbstentionBanner';
import { AnalyzeResponse } from '../src/api/types';

describe('Results Subcomponents Rendering', () => {
  it('renders GradCamCompare with required caption', () => {
    render(
      <GradCamCompare
        originalUrl="/uploads/orig.png"
        gradcamUrl="/uploads/grad.png"
      />
    );

    expect(
      screen.getByText(/Simulated Grad-CAM — placeholder attention map/i)
    ).toBeInTheDocument();
  });

  it('renders HealthyReferenceCompare side-by-side with uploaded scan, healthy reference, and theoretical changes', () => {
    const fixture: AnalyzeResponse = {
      requestId: 'req_healthy_cmp_1',
      timestamp: new Date(0).toISOString(),
      modality: 'xray',
      imageUrl: '/api/v1/ephemeral/orig.png',
      gradcamUrl: '/api/v1/ephemeral/grad.png',
      prediction: {
        topClass: 'metastasis',
        confidence: 0.84,
        probabilities: { metastasis: 0.84, paget: 0.08, oi: 0.04, healthy: 0.04 },
        uncertainty: 'low',
      },
      uncertaintyDetail: {
        entropy: 0.35,
        confidenceInterval: [0.76, 0.91],
        oodFlag: false,
        calibrationBin: { predicted: 0.84, observed: 0.82 },
      },
      shap: [{ name: 'Cortical Thickness', value: -0.41 }],
      counterfactuals: [],
      fractureRisk: { level: 'high', percent: 82 },
      disclaimer: 'Research prototype only.',
    };

    render(<HealthyReferenceCompare result={fixture} />);

    expect(screen.getByText('Parallel Healthy Bone Reference Comparison')).toBeInTheDocument();
    expect(screen.getByText('Healthy Bone Control Reference (X-ray)')).toBeInTheDocument();
    expect(screen.getByAltText(/Healthy Bone Control Reference \(X-ray\)/i)).toHaveAttribute(
      'src',
      '/demo/healthy-xray-ref.png',
    );
    expect(screen.getByText(/Theoretical Explanation — Minor & Major Structural Changes/i)).toBeInTheDocument();
    expect(screen.getByText('Cortical Margin & Continuity')).toBeInTheDocument();
    expect(screen.getByText('82% Fracture Index (HIGH vulnerability).')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Overlay Lesion Heatmap/i }));
    expect(screen.getByRole('button', { name: /Hide Lesion Heatmap/i })).toBeInTheDocument();
  });

  it('renders UncertaintyCard with normalized entropy value', () => {
    const mockUncertainty = {
      entropy: 0.285,
      confidenceInterval: [0.72, 0.86] as [number, number],
      oodFlag: false,
      calibrationBin: { predicted: 0.8, observed: 0.78 },
    };

    const mockPrediction = {
      topClass: 'metastasis' as const,
      confidence: 0.82,
      probabilities: { metastasis: 0.82, paget: 0.08, oi: 0.05, healthy: 0.05 },
      uncertainty: 'low' as const,
    };

    render(
      <UncertaintyCard
        uncertaintyDetail={mockUncertainty}
        prediction={mockPrediction}
      />
    );

    expect(screen.getByText('0.285')).toBeInTheDocument();
    expect(screen.getByText(/Confident Prediction/i)).toBeInTheDocument();
  });

  it('renders AbstentionBanner when model uncertainty exceeds threshold', () => {
    render(<AbstentionBanner entropy={0.68} oodFlag={true} />);

    expect(
      screen.getByText(/Model Recommends Human Review — Primary Prediction Withheld/i)
    ).toBeInTheDocument();
  });
});
