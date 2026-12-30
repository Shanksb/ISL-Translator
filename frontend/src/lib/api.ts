export interface PredictionCandidate {
  label: string;
  confidence: number;
}

export interface PredictResponse {
  mode: 'alphabet' | 'word';
  model_ready: boolean;
  label: string | null;
  confidence: number;
  top_k: PredictionCandidate[];
  message: string | null;
}

export interface ModelStatus {
  ready: boolean;
  num_classes: number;
  labels: string[];
  metrics: {
    test_acc?: number;
    macro_f1?: number;
    train_samples?: number;
  } | null;
}

export interface HealthResponse {
  status: 'ok';
  device: string;
  alphabet_model: ModelStatus;
  word_model: ModelStatus;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error('Backend unreachable');
  return res.json();
}

export async function fetchLabels(): Promise<{ alphabets: string[]; words: string[] }> {
  const res = await fetch('/api/labels');
  if (!res.ok) throw new Error('Failed to load labels');
  return res.json();
}

export async function predictAlphabet(landmarks: number[]): Promise<PredictResponse> {
  const res = await fetch('/api/predict/alphabet', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ landmarks }),
  });
  if (!res.ok) throw new Error('Alphabet prediction failed');
  return res.json();
}

export async function predictWord(sequence: number[][]): Promise<PredictResponse> {
  const res = await fetch('/api/predict/word', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sequence }),
  });
  if (!res.ok) throw new Error('Word prediction failed');
  return res.json();
}
