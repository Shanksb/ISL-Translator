import { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { fetchLabels } from '../lib/api';

const ALPHABETS = Array.from({ length: 26 }, (_, i) => String.fromCharCode(65 + i));

export default function Learn() {
  const [words, setWords] = useState<string[]>([]);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    fetchLabels()
      .then((res) => setWords(res.words))
      .catch(() => undefined);
  }, []);

  return (
    <div className="mx-auto max-w-7xl px-6 py-10">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-white">Learn Indian Sign Language</h1>
        <p className="mt-2 text-sm text-slate-400">
          Click any alphabet card to inspect the two-handed sign clearly.
        </p>
      </div>

      {/* Alphabet Grid */}
      <section>
        <h2 className="mb-4 text-lg font-semibold text-slate-200">Alphabets (A–Z)</h2>
        <div className="grid grid-cols-3 gap-4 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-7">
          {ALPHABETS.map((letter) => (
            <button
              key={letter}
              onClick={() => setSelected(letter)}
              className="group overflow-hidden rounded-2xl border border-white/10 bg-slate-900/70 p-2.5 text-center transition hover:-translate-y-1 hover:border-teal-400/40 hover:bg-slate-900"
            >
              <div className="aspect-square overflow-hidden rounded-xl bg-slate-950">
                <img
                  src={`/alphabets/${letter}.webp`}
                  alt={`ISL letter ${letter}`}
                  loading="lazy"
                  className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                />
              </div>
              <span className="mt-2 block font-display text-sm font-bold text-teal-300">
                {letter}
              </span>
            </button>
          ))}
        </div>
      </section>

      {/* Trained Words */}
      <section className="mt-14">
        <h2 className="mb-3 text-lg font-semibold text-slate-200">Trained Dynamic Words</h2>
        {words.length > 0 ? (
          <div className="flex flex-wrap gap-2">
            {words.map((word) => (
              <span
                key={word}
                className="rounded-xl border border-teal-400/25 bg-teal-400/10 px-3.5 py-2 text-sm font-medium text-teal-200"
              >
                {word.replace(/_/g, ' ')}
              </span>
            ))}
          </div>
        ) : (
          <div className="rounded-2xl border border-white/10 bg-slate-900/50 p-6 text-sm text-slate-400">
            No dynamic word model trained yet. Once you run{' '}
            <code className="rounded bg-slate-800 px-1.5 py-0.5 text-teal-300">
              ml/train_words.py
            </code>
            , every supported word will appear here automatically.
          </div>
        )}
      </section>

      {/* Lightbox Modal */}
      {selected && (
        <div
          onClick={() => setSelected(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-6 backdrop-blur-sm"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative w-full max-w-md rounded-2xl border border-white/15 bg-slate-900 p-6 shadow-2xl"
          >
            <button
              onClick={() => setSelected(null)}
              className="absolute right-4 top-4 rounded-lg bg-white/5 p-1.5 text-slate-300 hover:bg-white/15 hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>
            <h3 className="mb-4 font-display text-2xl font-bold text-teal-300">
              Letter {selected}
            </h3>
            <img
              src={`/alphabets/${selected}.webp`}
              alt={`ISL letter ${selected}`}
              className="w-full rounded-xl border border-white/10 bg-slate-950 object-contain"
            />
          </div>
        </div>
      )}
    </div>
  );
}
