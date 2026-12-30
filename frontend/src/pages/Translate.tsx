import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  Copy,
  Delete,
  Plus,
  RotateCcw,
  Space,
  Volume2,
} from 'lucide-react';
import HandTracker from '../components/HandTracker';
import {
  fetchHealth,
  predictAlphabet,
  predictWord,
  type HealthResponse,
  type PredictionCandidate,
} from '../lib/api';

type Mode = 'alphabet' | 'word';

const WORD_MIN_FRAMES = 14;
const WORD_MAX_FRAMES = 45;
const ALPHABET_THROTTLE_MS = 180;

export default function Translate() {
  const [mode, setMode] = useState<Mode>('alphabet');
  const [cameraActive, setCameraActive] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);

  const [currentLabel, setCurrentLabel] = useState<string | null>(null);
  const [confidence, setConfidence] = useState<number>(0);
  const [topK, setTopK] = useState<PredictionCandidate[]>([]);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [wordBufferCount, setWordBufferCount] = useState<number>(0);

  const [draftWord, setDraftWord] = useState('');
  const [sentence, setSentence] = useState<string[]>([]);
  const [dictionary, setDictionary] = useState<string[]>([]);
  const [copied, setCopied] = useState(false);

  const lastAlphaCallRef = useRef<number>(0);
  const alphaBusyRef = useRef<boolean>(false);
  const alphaQueueRef = useRef<string[]>([]);

  const wordBufferRef = useRef<number[][]>([]);
  const wordBusyRef = useRef<boolean>(false);
  const emptyFramesRef = useRef<number>(0);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setBackendOffline(false);
      })
      .catch(() => setBackendOffline(true));

    fetch('/words.json')
      .then((r) => r.json())
      .then((data) => {
        if (Array.isArray(data)) setDictionary(data.map((w) => String(w).toLowerCase()));
      })
      .catch(() => undefined);
  }, []);

  // Reset buffers when switching mode
  useEffect(() => {
    alphaQueueRef.current = [];
    wordBufferRef.current = [];
    emptyFramesRef.current = 0;
    setWordBufferCount(0);
    setCurrentLabel(null);
    setConfidence(0);
    setTopK([]);
    setStatusMessage(null);
  }, [mode]);

  const handleLandmarks = useCallback(
    (vector: number[], hasHands: boolean) => {
      if (mode === 'alphabet') {
        if (!hasHands) {
          alphaQueueRef.current = [];
          return;
        }
        const now = performance.now();
        if (alphaBusyRef.current || now - lastAlphaCallRef.current < ALPHABET_THROTTLE_MS) {
          return;
        }
        lastAlphaCallRef.current = now;
        alphaBusyRef.current = true;

        predictAlphabet(vector)
          .then((res) => {
            if (!res.model_ready) {
              setStatusMessage(res.message ?? 'Alphabet model not trained yet.');
              setCurrentLabel(null);
              setTopK([]);
              return;
            }
            setStatusMessage(null);
            if (res.label) {
              const queue = alphaQueueRef.current;
              queue.push(res.label);
              if (queue.length > 6) queue.shift();

              const counts = new Map<string, number>();
              for (const l of queue) counts.set(l, (counts.get(l) ?? 0) + 1);
              let best = res.label;
              let bestCount = 0;
              counts.forEach((c, lbl) => {
                if (c > bestCount) {
                  best = lbl;
                  bestCount = c;
                }
              });

              setCurrentLabel(best);
              setConfidence(res.confidence);
              setTopK(res.top_k);
            }
          })
          .catch(() => {
            setBackendOffline(true);
          })
          .finally(() => {
            alphaBusyRef.current = false;
          });
      } else {
        // Dynamic word mode: collect frames while hands are visible, predict when hands pause/drop
        if (hasHands) {
          emptyFramesRef.current = 0;
          const buf = wordBufferRef.current;
          buf.push(vector);
          if (buf.length > WORD_MAX_FRAMES) buf.shift();
          setWordBufferCount(buf.length);
          return;
        }

        emptyFramesRef.current += 1;
        if (emptyFramesRef.current >= 6 && wordBufferRef.current.length >= WORD_MIN_FRAMES && !wordBusyRef.current) {
          const seq = [...wordBufferRef.current];
          wordBufferRef.current = [];
          setWordBufferCount(0);
          wordBusyRef.current = true;

          predictWord(seq)
            .then((res) => {
              if (!res.model_ready) {
                setStatusMessage(res.message ?? 'Word model not trained yet.');
                return;
              }
              setStatusMessage(null);
              if (res.label) {
                setCurrentLabel(res.label);
                setConfidence(res.confidence);
                setTopK(res.top_k);
              }
            })
            .catch(() => setBackendOffline(true))
            .finally(() => {
              wordBusyRef.current = false;
            });
        } else if (emptyFramesRef.current >= 15 && wordBufferRef.current.length > 0) {
          wordBufferRef.current = [];
          setWordBufferCount(0);
        }
      }
    },
    [mode]
  );

  const suggestions =
    draftWord.length > 0
      ? dictionary.filter((w) => w.startsWith(draftWord.toLowerCase())).slice(0, 5)
      : [];

  const fullSentence = sentence.join(' ');

  function addPrediction() {
    if (!currentLabel) return;
    if (mode === 'alphabet') {
      setDraftWord((prev) => prev + currentLabel);
    } else {
      setSentence((prev) => [...prev, currentLabel.replace(/_/g, ' ')]);
    }
  }

  function commitDraftWord() {
    const trimmed = draftWord.trim();
    if (!trimmed) return;
    setSentence((prev) => [...prev, trimmed]);
    setDraftWord('');
  }

  function speakSentence() {
    const text = fullSentence || draftWord;
    if (!text || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'en-IN';
    window.speechSynthesis.speak(utter);
  }

  function copySentence() {
    const text = fullSentence || draftWord;
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  }

  const activeModel = mode === 'alphabet' ? health?.alphabet_model : health?.word_model;

  return (
    <div className="mx-auto max-w-7xl px-6 py-8">
      {/* Header + Mode Switch */}
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Live ISL Translator</h1>
          <p className="text-sm text-slate-400">
            {mode === 'alphabet'
              ? 'Hold a static two-handed ISL letter clearly in view.'
              : 'Perform a dynamic ISL word, then lower your hands briefly to classify.'}
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-white/10 bg-slate-900/80 p-1">
          {(['alphabet', 'word'] as Mode[]).map((m) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`rounded-lg px-4 py-2 text-xs font-semibold transition ${
                mode === m
                  ? 'bg-teal-400 text-slate-950 shadow'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              {m === 'alphabet' ? 'Alphabets (A–Z)' : 'Words / Phrases'}
            </button>
          ))}
        </div>
      </div>

      {/* Warning banner if backend or model not ready */}
      {(backendOffline || (activeModel && !activeModel.ready) || statusMessage) && (
        <div className="mb-6 flex items-start gap-3 rounded-xl border border-amber-400/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            {backendOffline
              ? 'FastAPI backend is unreachable. Start it with: uvicorn backend.app.main:app --reload'
              : statusMessage ??
                `The ${mode} model isn't trained yet. Hand tracking still works! Follow data/README.md to train it.`}
          </div>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Left: Webcam + MediaPipe */}
        <div className="lg:col-span-2">
          <HandTracker
            active={cameraActive}
            onToggle={() => setCameraActive((prev) => !prev)}
            onLandmarks={handleLandmarks}
          />

          {mode === 'word' && (
            <div className="mt-3 rounded-xl border border-white/10 bg-slate-900/60 p-3">
              <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
                <span>Gesture Sequence Buffer</span>
                <span>
                  {wordBufferCount}/{WORD_MAX_FRAMES} frames
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-teal-400 to-cyan-400 transition-all duration-100"
                  style={{ width: `${Math.min(100, (wordBufferCount / WORD_MAX_FRAMES) * 100)}%` }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Right: Prediction & Sentence Builder */}
        <div className="flex flex-col gap-5">
          {/* Prediction Card */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-5 backdrop-blur-sm">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Detected {mode === 'alphabet' ? 'Letter' : 'Word'}
              </span>
              {currentLabel && (
                <span className="rounded-full bg-teal-400/15 px-2.5 py-0.5 text-xs font-semibold text-teal-300">
                  {(confidence * 100).toFixed(0)}%
                </span>
              )}
            </div>

            <div className="my-4 flex h-20 items-center justify-center rounded-xl border border-white/10 bg-slate-950/70">
              <span className="font-display text-4xl font-bold tracking-wide text-teal-300">
                {currentLabel ? currentLabel.replace(/_/g, ' ') : '—'}
              </span>
            </div>

            {topK.length > 0 && (
              <div className="mb-4 space-y-1.5">
                {topK.map((cand) => (
                  <div key={cand.label} className="flex items-center gap-2 text-xs">
                    <span className="w-20 truncate font-medium text-slate-300">
                      {cand.label.replace(/_/g, ' ')}
                    </span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-teal-400/80"
                        style={{ width: `${cand.confidence * 100}%` }}
                      />
                    </div>
                    <span className="w-9 text-right text-slate-400">
                      {(cand.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                ))}
              </div>
            )}

            <button
              onClick={addPrediction}
              disabled={!currentLabel}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-teal-400 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-teal-300 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Plus className="h-4 w-4" />
              {mode === 'alphabet' ? 'Add Letter to Word' : 'Add Word to Sentence'}
            </button>
          </div>

          {/* Draft Word (Alphabet mode) */}
          {mode === 'alphabet' && (
            <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-5 backdrop-blur-sm">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Current Word
                </span>
                <button
                  onClick={() => setDraftWord((p) => p.slice(0, -1))}
                  className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-white"
                >
                  <Delete className="h-3.5 w-3.5" /> Backspace
                </button>
              </div>

              <div className="min-h-[44px] rounded-xl border border-white/10 bg-slate-950/70 px-3.5 py-2.5 font-mono text-lg text-white">
                {draftWord || <span className="text-slate-600">—</span>}
              </div>

              {suggestions.length > 0 && (
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  {suggestions.map((word) => (
                    <button
                      key={word}
                      onClick={() => setDraftWord(word)}
                      className="rounded-lg border border-teal-400/25 bg-teal-400/10 px-2.5 py-1 text-xs font-medium text-teal-200 transition hover:bg-teal-400/20"
                    >
                      {word}
                    </button>
                  ))}
                </div>
              )}

              <button
                onClick={commitDraftWord}
                disabled={!draftWord.trim()}
                className="mt-3 flex w-full items-center justify-center gap-2 rounded-xl border border-white/15 bg-white/5 px-4 py-2 text-xs font-semibold text-white transition hover:bg-white/10 disabled:opacity-40"
              >
                <Space className="h-3.5 w-3.5" /> Commit Word to Sentence
              </button>
            </div>
          )}

          {/* Sentence Builder */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-5 backdrop-blur-sm">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Sentence
              </span>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setSentence((p) => p.slice(0, -1))}
                  className="text-xs text-slate-400 hover:text-white"
                  title="Remove last word"
                >
                  Undo
                </button>
                <button
                  onClick={() => setSentence([])}
                  className="inline-flex items-center gap-1 text-xs text-rose-300 hover:text-rose-200"
                >
                  <RotateCcw className="h-3 w-3" /> Clear
                </button>
              </div>
            </div>

            <div className="min-h-[72px] rounded-xl border border-white/10 bg-slate-950/70 p-3.5 text-sm leading-relaxed text-white">
              {fullSentence || <span className="text-slate-600">Your translated sentence will appear here…</span>}
            </div>

            <div className="mt-3 grid grid-cols-2 gap-2">
              <button
                onClick={speakSentence}
                disabled={!fullSentence && !draftWord}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-sky-500/15 px-3 py-2 text-xs font-semibold text-sky-200 ring-1 ring-sky-400/30 transition hover:bg-sky-500/25 disabled:opacity-40"
              >
                <Volume2 className="h-3.5 w-3.5" /> Speak
              </button>
              <button
                onClick={copySentence}
                disabled={!fullSentence && !draftWord}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/15 bg-white/5 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 disabled:opacity-40"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-teal-300" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
