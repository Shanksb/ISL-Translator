/**
 * Canonical 128-dim two-hand landmark normalization matching `ml/landmarks.py`.
 *
 * Layout:
 *   [0..62]    Left hand  (21 * 3 x,y,z)
 *   [63..125]  Right hand (21 * 3 x,y,z)
 *   [126]      left_present  (0 or 1)
 *   [127]      right_present (0 or 1)
 */

import type { HandLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision';

export const NUM_LANDMARKS = 21;
export const COORDS_PER_HAND = NUM_LANDMARKS * 3;
export const FEATURE_DIM = COORDS_PER_HAND * 2 + 2;
const EPS = 1e-6;

function palmSize(hand: NormalizedLandmark[]): number {
  const dx = hand[9].x - hand[0].x;
  const dy = hand[9].y - hand[0].y;
  const dz = hand[9].z - hand[0].z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function normalizeTwoHands(
  left: NormalizedLandmark[] | null,
  right: NormalizedLandmark[] | null
): number[] {
  const out = new Array<number>(FEATURE_DIM).fill(0);
  const hasLeft = left !== null && left.length === NUM_LANDMARKS;
  const hasRight = right !== null && right.length === NUM_LANDMARKS;

  if (!hasLeft && !hasRight) return out;

  let ax = 0;
  let ay = 0;
  let az = 0;
  let scale = 1;

  if (hasLeft && hasRight) {
    ax = 0.5 * (left[0].x + right[0].x);
    ay = 0.5 * (left[0].y + right[0].y);
    az = 0.5 * (left[0].z + right[0].z);
    scale = 0.5 * (palmSize(left) + palmSize(right));
  } else if (hasLeft) {
    ax = left[0].x;
    ay = left[0].y;
    az = left[0].z;
    scale = palmSize(left);
  } else if (hasRight) {
    ax = right[0].x;
    ay = right[0].y;
    az = right[0].z;
    scale = palmSize(right);
  }

  if (scale < EPS) scale = 1;

  if (hasLeft) {
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      out[i * 3] = (left[i].x - ax) / scale;
      out[i * 3 + 1] = (left[i].y - ay) / scale;
      out[i * 3 + 2] = (left[i].z - az) / scale;
    }
    out[COORDS_PER_HAND * 2] = 1;
  }

  if (hasRight) {
    const offset = COORDS_PER_HAND;
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      out[offset + i * 3] = (right[i].x - ax) / scale;
      out[offset + i * 3 + 1] = (right[i].y - ay) / scale;
      out[offset + i * 3 + 2] = (right[i].z - az) / scale;
    }
    out[COORDS_PER_HAND * 2 + 1] = 1;
  }

  return out;
}

export function extractFromResult(result: HandLandmarkerResult): number[] {
  let left: NormalizedLandmark[] | null = null;
  let right: NormalizedLandmark[] | null = null;

  result.landmarks.forEach((handLms, idx) => {
    const handedness = result.handednesses[idx]?.[0]?.categoryName;
    if (handedness === 'Left') {
      if (!left) left = handLms;
      else if (!right) right = handLms;
    } else if (handedness === 'Right') {
      if (!right) right = handLms;
      else if (!left) left = handLms;
    } else if (!left) {
      left = handLms;
    } else if (!right) {
      right = handLms;
    }
  });

  return normalizeTwoHands(left, right);
}
