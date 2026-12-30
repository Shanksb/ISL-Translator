import { useEffect, useRef, useState } from 'react';
import {
  DrawingUtils,
  FilesetResolver,
  HandLandmarker,
} from '@mediapipe/tasks-vision';
import { Camera, CameraOff, Loader2 } from 'lucide-react';
import { extractFromResult } from '../lib/landmarks';

interface HandTrackerProps {
  active: boolean;
  onToggle: () => void;
  onLandmarks: (vector: number[], hasHands: boolean) => void;
}

export default function HandTracker({ active, onToggle, onLandmarks }: HandTrackerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastVideoTimeRef = useRef<number>(-1);
  const callbackRef = useRef(onLandmarks);

  const [status, setStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [handsDetected, setHandsDetected] = useState<number>(0);

  callbackRef.current = onLandmarks;

  useEffect(() => {
    let cancelled = false;

    async function stopCamera() {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setHandsDetected(0);
    }

    async function start() {
      if (!active) {
        await stopCamera();
        setStatus('idle');
        setErrorMsg(null);
        return;
      }

      try {
        setStatus('loading');
        setErrorMsg(null);

        if (!landmarkerRef.current) {
          const vision = await FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
          );
          const createLandmarker = (delegate: 'GPU' | 'CPU') =>
            HandLandmarker.createFromOptions(vision, {
              baseOptions: {
                modelAssetPath:
                  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
                delegate,
              },
              runningMode: 'VIDEO',
              numHands: 2,
              minHandDetectionConfidence: 0.35,
              minHandPresenceConfidence: 0.35,
              minTrackingConfidence: 0.35,
            });

          try {
            landmarkerRef.current = await createLandmarker('GPU');
          } catch {
            landmarkerRef.current = await createLandmarker('CPU');
          }
        }

        if (cancelled) return;

        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720, facingMode: 'user' },
          audio: false,
        });

        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        streamRef.current = stream;
        const video = videoRef.current!;
        video.srcObject = stream;
        await video.play();
        setStatus('ready');

        const drawLoop = () => {
          if (cancelled || !videoRef.current || !canvasRef.current || !landmarkerRef.current) {
            return;
          }
          const v = videoRef.current;
          const canvas = canvasRef.current;
          if (v.readyState >= 2 && v.currentTime !== lastVideoTimeRef.current) {
            lastVideoTimeRef.current = v.currentTime;
            canvas.width = v.videoWidth;
            canvas.height = v.videoHeight;

            // Process unmirrored frame so handedness matches training videos;
            // the UI mirrors visually via CSS `-scale-x-100`.
            const results = landmarkerRef.current.detectForVideo(v, performance.now());
            const ctx = canvas.getContext('2d');
            if (ctx) {
              ctx.clearRect(0, 0, canvas.width, canvas.height);
              const drawingUtils = new DrawingUtils(ctx);
              for (const landmarks of results.landmarks) {
                drawingUtils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
                  color: '#2dd4bf',
                  lineWidth: 3,
                });
                drawingUtils.drawLandmarks(landmarks, {
                  color: '#f8fafc',
                  fillColor: '#0d9488',
                  radius: 4,
                });
              }
            }

            const count = results.landmarks.length;
            setHandsDetected(count);
            const vector = extractFromResult(results);
            callbackRef.current(vector, count > 0);
          }

          rafRef.current = requestAnimationFrame(drawLoop);
        };

        rafRef.current = requestAnimationFrame(drawLoop);
      } catch (err) {
        if (cancelled) return;
        setStatus('error');
        setErrorMsg(
          err instanceof Error ? err.message : 'Unable to start camera or MediaPipe HandLandmarker.'
        );
      }
    }

    start();
    return () => {
      cancelled = true;
      stopCamera();
    };
  }, [active]);

  useEffect(() => {
    return () => {
      landmarkerRef.current?.close();
      landmarkerRef.current = null;
    };
  }, []);

  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-slate-900/70 shadow-2xl">
      <div className="relative aspect-video w-full bg-slate-950">
        <video
          ref={videoRef}
          playsInline
          muted
          className="h-full w-full -scale-x-100 object-cover"
        />
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full -scale-x-100 object-cover"
        />

        {status !== 'ready' && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-slate-950/85 p-6 text-center backdrop-blur-sm">
            {status === 'loading' ? (
              <>
                <Loader2 className="h-8 w-8 animate-spin text-teal-400" />
                <p className="text-sm font-medium text-slate-200">
                  Loading MediaPipe Hand Tracker in your browser…
                </p>
                <p className="text-xs text-slate-400">
                  Only lightweight hand keypoints are sent to the API — never your video.
                </p>
              </>
            ) : status === 'error' ? (
              <>
                <CameraOff className="h-8 w-8 text-rose-400" />
                <p className="text-sm font-medium text-rose-300">{errorMsg}</p>
                <button
                  onClick={onToggle}
                  className="rounded-lg bg-white/10 px-4 py-2 text-xs font-semibold text-white hover:bg-white/20"
                >
                  Dismiss
                </button>
              </>
            ) : (
              <>
                <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-500/10 text-teal-300 ring-1 ring-teal-500/30">
                  <Camera className="h-7 w-7" />
                </div>
                <p className="text-base font-medium text-slate-200">Camera is off</p>
                <p className="max-w-xs text-xs text-slate-400">
                  Start the camera to detect both hands locally with MediaPipe at real-time speed.
                </p>
                <button
                  onClick={onToggle}
                  className="mt-1 rounded-xl bg-teal-400 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-teal-500/20 transition hover:bg-teal-300"
                >
                  Start Camera
                </button>
              </>
            )}
          </div>
        )}

        {status === 'ready' && (
          <div className="absolute left-4 top-4 flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium backdrop-blur-md ${
                handsDetected > 0
                  ? 'border-teal-400/40 bg-teal-500/20 text-teal-200'
                  : 'border-white/15 bg-slate-900/70 text-slate-300'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  handsDetected > 0 ? 'bg-teal-400 animate-pulse' : 'bg-slate-400'
                }`}
              />
              {handsDetected === 0
                ? 'No hands detected'
                : `${handsDetected} ${handsDetected === 1 ? 'hand' : 'hands'} tracked`}
            </span>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-white/10 bg-slate-900/90 px-4 py-3">
        <span className="text-xs text-slate-400">
          Browser-side MediaPipe • 128-dim two-hand landmarks
        </span>
        <button
          onClick={onToggle}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
            active
              ? 'bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/30 hover:bg-rose-500/25'
              : 'bg-teal-500/15 text-teal-300 ring-1 ring-teal-500/30 hover:bg-teal-500/25'
          }`}
        >
          {active ? (
            <>
              <CameraOff className="h-3.5 w-3.5" /> Stop Camera
            </>
          ) : (
            <>
              <Camera className="h-3.5 w-3.5" /> Start Camera
            </>
          )}
        </button>
      </div>
    </div>
  );
}
