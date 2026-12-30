import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  BookOpen,
  Cpu,
  ShieldCheck,
  Sparkles,
  Volume2,
  Waves,
} from 'lucide-react';
import { fetchHealth, type HealthResponse } from '../lib/api';

export default function Home() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setOffline(true));
  }, []);

  const features = [
    {
      icon: Sparkles,
      title: 'Alphabets + Dynamic Words',
      desc: 'One unified platform for two-handed ISL letters (A–Z) using a residual MLP and dynamic words/phrases using a Bidirectional GRU.',
    },
    {
      icon: Cpu,
      title: 'Lighting-Invariant Landmarks',
      desc: 'Replaces heavy raw-pixel CNNs with compact 128-dim two-hand keypoints normalized around the wrist midpoint and palm size.',
    },
    {
      icon: ShieldCheck,
      title: 'Private & Fast',
      desc: 'Webcam frames never leave your device—MediaPipe runs right inside your browser and streams only tiny coordinate arrays to FastAPI.',
    },
    {
      icon: Volume2,
      title: 'Sentence Builder & Speech',
      desc: 'Combine letters or words with offline dictionary autocomplete and read your translated sentence aloud using Text-to-Speech.',
    },
  ];

  return (
    <div className="mx-auto max-w-7xl px-6 py-16 md:py-24">
      {/* Hero */}
      <section className="mx-auto max-w-3xl text-center">
        <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-teal-400/25 bg-teal-400/10 px-4 py-1.5 text-xs font-medium text-teal-200">
          <Waves className="h-3.5 w-3.5" />
          Indian Sign Language • Landmark AI Architecture
        </div>

        <h1 className="text-4xl font-bold tracking-tight text-white sm:text-6xl">
          Real-time{' '}
          <span className="bg-gradient-to-r from-teal-300 via-cyan-300 to-sky-400 bg-clip-text text-transparent">
            Indian Sign Language
          </span>{' '}
          translation
        </h1>

        <p className="mt-6 text-base leading-relaxed text-slate-300 sm:text-lg">
          Sign alphabets or full dynamic words in front of your webcam. SignSpeak tracks both
          hands locally in your browser and translates them into text and speech with zero video
          uploads.
        </p>

        <div className="mt-10 flex flex-wrap items-center justify-center gap-4">
          <Link
            to="/translate"
            className="inline-flex items-center gap-2 rounded-xl bg-teal-400 px-6 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-teal-500/25 transition hover:bg-teal-300"
          >
            Open Live Translator <ArrowRight className="h-4 w-4" />
          </Link>
          <Link
            to="/learn"
            className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-6 py-3 text-sm font-semibold text-slate-100 transition hover:bg-white/10"
          >
            <BookOpen className="h-4 w-4" /> Explore ISL Guide
          </Link>
        </div>

        {/* Backend & Model Status Strip */}
        <div className="mt-10 flex flex-wrap items-center justify-center gap-3 text-xs">
          {offline ? (
            <span className="rounded-full border border-amber-400/30 bg-amber-500/10 px-3.5 py-1.5 text-amber-200">
              API offline — start FastAPI backend on port 8000
            </span>
          ) : health ? (
            <>
              <span
                className={`rounded-full border px-3.5 py-1.5 ${
                  health.alphabet_model.ready
                    ? 'border-teal-400/30 bg-teal-500/10 text-teal-200'
                    : 'border-white/10 bg-white/5 text-slate-300'
                }`}
              >
                Alphabet model:{' '}
                {health.alphabet_model.ready
                  ? `Ready (${health.alphabet_model.num_classes} classes)`
                  : 'Not trained yet'}
              </span>
              <span
                className={`rounded-full border px-3.5 py-1.5 ${
                  health.word_model.ready
                    ? 'border-teal-400/30 bg-teal-500/10 text-teal-200'
                    : 'border-white/10 bg-white/5 text-slate-300'
                }`}
              >
                Word model:{' '}
                {health.word_model.ready
                  ? `Ready (${health.word_model.num_classes} classes)`
                  : 'Not trained yet'}
              </span>
            </>
          ) : (
            <span className="rounded-full border border-white/10 bg-white/5 px-3.5 py-1.5 text-slate-400">
              Checking model status…
            </span>
          )}
        </div>
      </section>

      {/* Feature Cards */}
      <section className="mt-24 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {features.map(({ icon: Icon, title, desc }) => (
          <div
            key={title}
            className="rounded-2xl border border-white/10 bg-slate-900/60 p-6 backdrop-blur-sm transition hover:border-teal-400/30 hover:bg-slate-900/80"
          >
            <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-teal-400/10 text-teal-300 ring-1 ring-teal-400/20">
              <Icon className="h-5 w-5" />
            </div>
            <h3 className="text-base font-semibold text-white">{title}</h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-400">{desc}</p>
          </div>
        ))}
      </section>
    </div>
  );
}
