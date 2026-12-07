import React from 'react';
import { BookOpen } from 'lucide-react';

export const AboutPage: React.FC = () => (
  <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
    <div className="card">
      <div className="card-title">
        <BookOpen size={18} color="#38bdf8" />
        About NeuroHome
      </div>
      <p style={{ color: '#cbd5e1', lineHeight: 1.6, marginTop: 0 }}>
        <strong>NeuroHome</strong> is a BTech research prototype demonstrating an{' '}
        <em>Agentic, Risk-Aware EEG-Based Smart Home Appliance Control System Using Confidence Gating and Dynamic Stopping</em>.
        Instead of directly triggering smart-home actions from noisy raw brain signals, NeuroHome combines calibrated deep learning
        ERP decoding with sequential evidence accumulation, appliance-level risk assessment, and a deterministic safety validator.
      </p>
    </div>

    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 16 }}>
      <SectionCard
        title="How EEG Control Works"
        text="Users focus on a target appliance icon in an oddball visual paradigm. Stimulus-locked ERP epochs (-200ms to +600ms, bandpass 1-15 Hz) are extracted from .mat recordings and scored for Target (P300) vs Non-Target responses."
      />
      <SectionCard
        title="Dynamic Stopping"
        text="Rather than waiting for all 10 stimulus repetitions on every command, NeuroHome evaluates successive trial groups and stops early once calibrated confidence and trial-to-trial prediction stability reach target criteria."
      />
      <SectionCard
        title="Confidence Gating"
        text="Calibrated command probabilities are categorized into High (>=0.90), Medium (0.70-0.89), and Low (<0.70). Low-confidence predictions are automatically rejected to avoid false actuations."
      />
      <SectionCard
        title="Risk Management"
        text="Each appliance carries a risk tier: Electric Light, TV, and Bluetooth Speaker are Low risk; Air Conditioner is Medium risk; Door Lock is High risk and enforces stricter confidence plus explicit user confirmation."
      />
      <SectionCard
        title="Agentic AI Orchestrator"
        text="A tool-using orchestrator observes EEG predictions, retrieves SQLite session memory, plans trial expansion if uncertain, invokes the independent risk engine and safety validator, executes approved simulator tools, verifies state, and reflects."
      />
      <SectionCard
        title="Research Limitations"
        text="NeuroHome is a software-only research prototype operating on offline EEG dataset replay (.mat files). It never connects to real electrical appliances or physical door locks and is not intended for clinical or real-home deployment."
      />
    </div>
  </div>
);

const SectionCard: React.FC<{ title: string; text: string }> = ({ title, text }) => (
  <div className="card">
    <h3 style={{ margin: '0 0 8px', fontSize: 15, color: '#38bdf8' }}>{title}</h3>
    <p style={{ margin: 0, fontSize: 13, color: '#cbd5e1', lineHeight: 1.55 }}>{text}</p>
  </div>
);
