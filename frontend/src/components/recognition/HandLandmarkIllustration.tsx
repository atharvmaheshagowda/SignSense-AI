import { useEffect, useId, useRef, useState } from 'react';

type Pt = [number, number];

const FINGER_CHAINS: ReadonlyArray<{
  indices: readonly [number, number, number, number];
  radiusScale: number;
  creases: readonly number[];
}> = [
  { indices: [1, 2, 3, 4], radiusScale: 0.102, creases: [2, 3] },      // Thumb
  { indices: [5, 6, 7, 8], radiusScale: 0.088, creases: [6, 7] },      // Index
  { indices: [9, 10, 11, 12], radiusScale: 0.09, creases: [10, 11] },  // Middle
  { indices: [13, 14, 15, 16], radiusScale: 0.085, creases: [14, 15] },// Ring
  { indices: [17, 18, 19, 20], radiusScale: 0.076, creases: [18, 19] },// Pinky
];

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];

const FINGERTIPS_AND_WRIST = new Set([0, 4, 8, 12, 16, 20]);

interface HandLandmarkIllustrationProps {
  landmarks?: number[][];
  handDetected: boolean;
  className?: string;
}

function dist(a: Pt, b: Pt): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function safeNorm(dx: number, dy: number, fallback: Pt = [1, 0]): Pt {
  const len = Math.hypot(dx, dy);
  if (len < 1e-5) return fallback;
  return [dx / len, dy / len];
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function clone21Points(landmarks: number[][]): Pt[] {
  return landmarks
    .slice(0, 21)
    .map((pt) => [Number(pt[0] ?? 0.5), Number(pt[1] ?? 0.5)]);
}

/**
 * Frame-rate independent low-pass smoother for incoming 21 MediaPipe landmarks.
 * Never mutates input landmarks, snaps cleanly on new detection, and stops RAF when settled.
 */
function useSmoothedLandmarks(
  landmarks: number[][] | undefined,
  active: boolean
): Pt[] | null {
  const hasValid = Boolean(active && landmarks && landmarks.length >= 21);
  const [rendered, setRendered] = useState<Pt[] | null>(() =>
    hasValid && landmarks ? clone21Points(landmarks) : null
  );

  const currentRef = useRef<Pt[] | null>(
    hasValid && landmarks ? clone21Points(landmarks) : null
  );
  const targetRef = useRef<Pt[] | null>(
    hasValid && landmarks ? clone21Points(landmarks) : null
  );
  const rafRef = useRef<number | null>(null);
  const lastTimeRef = useRef<number | null>(null);

  useEffect(() => {
    if (!hasValid || !landmarks) {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      lastTimeRef.current = null;
      currentRef.current = null;
      targetRef.current = null;
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = null;
        setRendered(null);
      });
      return;
    }

    const nextTarget = clone21Points(landmarks);
    targetRef.current = nextTarget;

    if (!currentRef.current || currentRef.current.length < 21) {
      const snapped = nextTarget.map(([x, y]): Pt => [x, y]);
      currentRef.current = snapped;
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = null;
        setRendered(snapped);
      });
      return;
    }

    if (rafRef.current !== null) {
      return;
    }

    const step = (now: number) => {
      const target = targetRef.current;
      const cur = currentRef.current;
      if (!target || !cur) {
        rafRef.current = null;
        return;
      }

      const prev = lastTimeRef.current ?? now;
      const dtSec = clamp((now - prev) / 1000, 0.001, 0.05);
      lastTimeRef.current = now;

      const alpha = 1 - Math.exp(-dtSec * 26);
      let maxDelta = 0;
      const updated: Pt[] = new Array(21);

      for (let i = 0; i < 21; i += 1) {
        const dx = target[i][0] - cur[i][0];
        const dy = target[i][1] - cur[i][1];
        const nx = cur[i][0] + dx * alpha;
        const ny = cur[i][1] + dy * alpha;
        updated[i] = [nx, ny];
        maxDelta = Math.max(maxDelta, Math.abs(dx), Math.abs(dy));
      }

      currentRef.current = updated;
      setRendered(updated);

      if (maxDelta > 0.0005) {
        rafRef.current = requestAnimationFrame(step);
      } else {
        const finalPts = target.map(([x, y]): Pt => [x, y]);
        currentRef.current = finalPts;
        setRendered(finalPts);
        rafRef.current = null;
        lastTimeRef.current = null;
      }
    };

    rafRef.current = requestAnimationFrame(step);
  }, [hasValid, landmarks]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, []);

  return hasValid ? rendered : null;
}

/**
 * Project normalized MediaPipe (x, y) coordinates into 120x130 anatomical SVG space.
 * Applies 4:3 webcam aspect correction so hand spread preserves true camera geometry.
 */
function projectToAnatomicalSvg(rawPoints: Pt[]): {
  pts: Pt[];
  palmScale: number;
  wristLeft: Pt;
  wristRight: Pt;
  cuffLeft: Pt;
  cuffRight: Pt;
  ulnarMid: Pt;
} {
  const aspectPts: Pt[] = rawPoints.map(([x, y]) => [x * (4 / 3), y]);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (const [x, y] of aspectPts) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  const spanX = Math.max(0.08, maxX - minX);
  const spanY = Math.max(0.08, maxY - minY);
  const span = Math.max(spanX, spanY);

  const padX = 16;
  const padTop = 14;
  const padBottom = 22;
  const usableW = 120 - padX * 2;
  const usableH = 130 - padTop - padBottom;
  const usable = Math.min(usableW, usableH);

  const offsetX =
    padX + (usableW - usable) / 2 + ((span - spanX) / 2 / span) * usable;
  const offsetY =
    padTop + (usableH - usable) / 2 + ((span - spanY) / 2 / span) * usable;

  const pts: Pt[] = aspectPts.map(([x, y]) => [
    offsetX + ((x - minX) / span) * usable,
    offsetY + ((y - minY) / span) * usable,
  ]);

  const wrist = pts[0];
  const indexMcp = pts[5];
  const middleMcp = pts[9];
  const pinkyMcp = pts[17];

  const palmWidth = Math.max(12, dist(indexMcp, pinkyMcp));
  const palmHeight = Math.max(14, dist(wrist, middleMcp));
  const palmScale = clamp((palmWidth + palmHeight) * 0.5, 18, 56);

  const downDir = safeNorm(
    wrist[0] - middleMcp[0],
    wrist[1] - middleMcp[1],
    [0, 1]
  );
  const acrossDir = safeNorm(
    pinkyMcp[0] - indexMcp[0],
    pinkyMcp[1] - indexMcp[1],
    [1, 0]
  );

  const wristHalf = clamp(palmWidth * 0.42, 7, 22);
  const cuffDrop = clamp(palmScale * 0.25, 5, 13);

  const wristLeft: Pt = [
    wrist[0] - acrossDir[0] * wristHalf,
    wrist[1] - acrossDir[1] * wristHalf,
  ];
  const wristRight: Pt = [
    wrist[0] + acrossDir[0] * wristHalf,
    wrist[1] + acrossDir[1] * wristHalf,
  ];
  const cuffLeft: Pt = [
    wristLeft[0] + downDir[0] * cuffDrop,
    wristLeft[1] + downDir[1] * cuffDrop,
  ];
  const cuffRight: Pt = [
    wristRight[0] + downDir[0] * cuffDrop,
    wristRight[1] + downDir[1] * cuffDrop,
  ];
  const ulnarMid: Pt = [
    (pinkyMcp[0] + wristRight[0]) * 0.5,
    (pinkyMcp[1] + wristRight[1]) * 0.5,
  ];

  return {
    pts,
    palmScale,
    wristLeft,
    wristRight,
    cuffLeft,
    cuffRight,
    ulnarMid,
  };
}

function StaticPlaceholderWireframe({ className }: { className: string }) {
  return (
    <svg
      viewBox="0 0 120 130"
      className={`${className} select-none transition-opacity duration-200`}
      fill="none"
      aria-label="Static hand landmark placeholder wireframe"
    >
      <g stroke="#F3F1ED" strokeOpacity={0.26} strokeWidth={1.05} strokeLinecap="round">
        <line x1="42" y1="103" x2="45" y2="57" />
        <line x1="42" y1="103" x2="61" y2="54" />
        <line x1="42" y1="103" x2="77" y2="57" />
        <line x1="81" y1="106" x2="45" y2="57" />
        <line x1="81" y1="106" x2="61" y2="54" />
        <line x1="81" y1="106" x2="77" y2="57" />
        <line x1="81" y1="106" x2="91" y2="63" />
        <line x1="27" y1="81" x2="61" y2="54" />
        <line x1="27" y1="81" x2="42" y2="103" />
        <line x1="35" y1="71" x2="88" y2="79" />
      </g>

      <path
        d="M41.5 121 L41.5 103 C35.5 96 29.5 88 26.5 80 C21.5 70 15.5 62 14.5 55.5 C13.5 50.5 18 48.5 22 52 C26.5 56 31.5 64.5 36.5 69.5 L39.5 56 L39.5 22.5 C39.5 16.5 47.5 16.5 47.5 22.5 L48.5 51.5 L53.5 51.5 L55.5 15 C55.5 9 64 9 64 15 L64.5 51 L69 51.5 L72.5 22 C72.5 16 80.5 16 80.5 22 L79.5 54.5 L83.5 56.5 L89.5 36 C91 30.5 98.5 32.5 97 38.5 L90.5 64 C89.5 76 86 92 81.5 106 L81.5 121"
        stroke="#F3F1ED"
        strokeOpacity={0.86}
        strokeWidth={1.75}
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      <g stroke="#F3F1ED" strokeOpacity={0.78} strokeWidth={1.35} strokeLinecap="round">
        <line x1="41.5" y1="103" x2="81.5" y2="106" />
        <line x1="27" y1="80" x2="36.5" y2="69.5" />
        <line x1="36.5" y1="69.5" x2="87.5" y2="79" />
        <line x1="39.5" y1="56" x2="89.5" y2="64" />
        <line x1="43.5" y1="56.5" x2="43.5" y2="19" />
        <line x1="60" y1="54" x2="60" y2="11.5" />
        <line x1="76.5" y1="56.5" x2="76.5" y2="18.5" />
        <line x1="87.5" y1="63" x2="93.5" y2="34.5" />
        <line x1="41.5" y1="103" x2="27" y2="80" />
        <line x1="27" y1="80" x2="18" y2="54" />
        <line x1="17" y1="61" x2="24" y2="57" />
        <line x1="39.5" y1="33" x2="47.5" y2="33" />
        <line x1="39.5" y1="44" x2="48" y2="44" />
        <line x1="55.5" y1="26.5" x2="64" y2="26.5" />
        <line x1="55" y1="39.5" x2="64.5" y2="39.5" />
        <line x1="72.5" y1="32.5" x2="80.5" y2="32.5" />
        <line x1="71.5" y1="44.5" x2="80" y2="44.5" />
        <line x1="87" y1="45" x2="94.5" y2="47" />
        <line x1="84.5" y1="54" x2="92.5" y2="56" />
      </g>

      <g fill="#F3F1ED" fillOpacity={0.92}>
        <circle cx="41.5" cy="103" r="2.4" />
        <circle cx="81.5" cy="106" r="2.4" />
        <circle cx="27" cy="80" r="2.0" />
        <circle cx="36.5" cy="69.5" r="2.0" />
        <circle cx="20.5" cy="59" r="1.8" />
        <circle cx="16.5" cy="51.5" r="1.9" />
        <circle cx="87.5" cy="79" r="1.9" />
        <circle cx="44" cy="57" r="2.0" />
        <circle cx="60" cy="54" r="2.0" />
        <circle cx="76.5" cy="57" r="2.0" />
        <circle cx="88" cy="63" r="1.9" />
        <circle cx="43.5" cy="44" r="1.6" />
        <circle cx="43.5" cy="33" r="1.6" />
        <circle cx="43.5" cy="18.5" r="1.9" />
        <circle cx="60" cy="39.5" r="1.6" />
        <circle cx="60" cy="26.5" r="1.6" />
        <circle cx="60" cy="11" r="1.9" />
        <circle cx="76.5" cy="44.5" r="1.6" />
        <circle cx="76.5" cy="32.5" r="1.6" />
        <circle cx="76.5" cy="18" r="1.9" />
        <circle cx="89" cy="55" r="1.5" />
        <circle cx="91" cy="46" r="1.5" />
        <circle cx="94" cy="34.5" r="1.8" />
      </g>
    </svg>
  );
}

export function HandLandmarkIllustration({
  landmarks,
  handDetected,
  className = 'h-24 w-24',
}: HandLandmarkIllustrationProps) {
  const maskId = useId().replace(/:/g, '');
  const smoothed = useSmoothedLandmarks(landmarks, handDetected);

  if (!smoothed || smoothed.length < 21) {
    return <StaticPlaceholderWireframe className={className} />;
  }

  const {
    pts,
    palmScale,
    wristLeft,
    wristRight,
    cuffLeft,
    cuffRight,
    ulnarMid,
  } = projectToAnatomicalSvg(smoothed);

  const outlineWidth = 3.0;
  const palmContourPoints = [
    cuffLeft,
    wristLeft,
    pts[1],
    pts[2],
    pts[5],
    pts[9],
    pts[13],
    pts[17],
    ulnarMid,
    wristRight,
    cuffRight,
  ]
    .map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`)
    .join(' ');

  const fingerPaths = FINGER_CHAINS.map((chain) => {
    const r = clamp(palmScale * chain.radiusScale, 2.4, 5.2);
    const d = chain.indices
      .map((idx, pos) => {
        const [x, y] = pts[idx];
        return `${pos === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');
    return { d, r, chain };
  });

  const creaseSegments: Array<[Pt, Pt]> = [];
  for (const { r, chain } of fingerPaths) {
    const [b, j1, j2, tip] = chain.indices;
    const axisLookup: Record<number, [Pt, Pt]> = {
      [j1]: [pts[b], pts[j2]],
      [j2]: [pts[j1], pts[tip]],
    };
    for (const jointIdx of chain.creases) {
      const pair = axisLookup[jointIdx];
      if (!pair) continue;
      const tangent = safeNorm(
        pair[1][0] - pair[0][0],
        pair[1][1] - pair[0][1],
        [0, -1]
      );
      const normal: Pt = [-tangent[1], tangent[0]];
      const center = pts[jointIdx];
      const halfSpan = r * 0.9;
      creaseSegments.push([
        [center[0] - normal[0] * halfSpan, center[1] - normal[1] * halfSpan],
        [center[0] + normal[0] * halfSpan, center[1] + normal[1] * halfSpan],
      ]);
    }
  }

  return (
    <svg
      viewBox="0 0 120 130"
      className={`${className} select-none`}
      fill="none"
      aria-label="Live animated anatomical 21-point hand visualization"
    >
      <defs>
        <mask id={maskId}>
          <rect x="0" y="0" width="120" height="130" fill="#000000" />
          <polygon
            points={palmContourPoints}
            fill="#FFFFFF"
            stroke="#FFFFFF"
            strokeWidth={outlineWidth + 4}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
          {fingerPaths.map(({ d, r }, idx) => (
            <path
              key={`mask-out-${idx}`}
              d={d}
              stroke="#FFFFFF"
              strokeWidth={r * 2 + outlineWidth}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}
          <polygon
            points={palmContourPoints}
            fill="#000000"
            stroke="#000000"
            strokeWidth={4}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
          {fingerPaths.map(({ d, r }, idx) => (
            <path
              key={`mask-in-${idx}`}
              d={d}
              stroke="#000000"
              strokeWidth={r * 2}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}
          <line
            x1={cuffLeft[0]}
            y1={cuffLeft[1]}
            x2={cuffRight[0]}
            y2={cuffRight[1]}
            stroke="#000000"
            strokeWidth={6}
            strokeLinecap="round"
          />
        </mask>
      </defs>

      {/* Unified cream-white anatomical outer hand contour */}
      <rect
        x="0"
        y="0"
        width="120"
        height="130"
        fill="#F3F1ED"
        fillOpacity={0.9}
        mask={`url(#${maskId})`}
      />

      {/* Subtle internal anatomical palm struts */}
      <g stroke="#F3F1ED" strokeOpacity={0.28} strokeWidth={1.0} strokeLinecap="round">
        <line x1={wristLeft[0]} y1={wristLeft[1]} x2={pts[5][0]} y2={pts[5][1]} />
        <line x1={wristLeft[0]} y1={wristLeft[1]} x2={pts[9][0]} y2={pts[9][1]} />
        <line x1={wristLeft[0]} y1={wristLeft[1]} x2={pts[13][0]} y2={pts[13][1]} />
        <line x1={wristRight[0]} y1={wristRight[1]} x2={pts[5][0]} y2={pts[5][1]} />
        <line x1={wristRight[0]} y1={wristRight[1]} x2={pts[9][0]} y2={pts[9][1]} />
        <line x1={wristRight[0]} y1={wristRight[1]} x2={pts[13][0]} y2={pts[13][1]} />
        <line x1={pts[2][0]} y1={pts[2][1]} x2={pts[9][0]} y2={pts[9][1]} />
      </g>

      {/* Primary palm arches & MediaPipe kinematic connections */}
      <g stroke="#F3F1ED" strokeOpacity={0.78} strokeWidth={1.2} strokeLinecap="round">
        <line x1={wristLeft[0]} y1={wristLeft[1]} x2={wristRight[0]} y2={wristRight[1]} />
        <line x1={pts[2][0]} y1={pts[2][1]} x2={ulnarMid[0]} y2={ulnarMid[1]} />
        {HAND_CONNECTIONS.map(([a, b]) => (
          <line
            key={`bone-${a}-${b}`}
            x1={pts[a][0]}
            y1={pts[a][1]}
            x2={pts[b][0]}
            y2={pts[b][1]}
            strokeOpacity={0.55}
          />
        ))}
        {creaseSegments.map(([p1, p2], idx) => (
          <line
            key={`crease-${idx}`}
            x1={p1[0]}
            y1={p1[1]}
            x2={p2[0]}
            y2={p2[1]}
            strokeOpacity={0.68}
            strokeWidth={1.05}
          />
        ))}
      </g>

      {/* Wrist cuff anatomical anchor dots */}
      <g fill="#F3F1ED" fillOpacity={0.9}>
        <circle cx={wristLeft[0]} cy={wristLeft[1]} r="2.0" />
        <circle cx={wristRight[0]} cy={wristRight[1]} r="2.0" />
      </g>

      {/* 21 Live MediaPipe Landmark Nodes: subtle terracotta inner joints, cream tips/wrist */}
      {pts.map(([x, y], idx) => {
        const isCream = FINGERTIPS_AND_WRIST.has(idx);
        return (
          <circle
            key={idx}
            cx={x}
            cy={y}
            r={isCream ? 2.2 : 1.75}
            fill={isCream ? '#F3F1ED' : '#D97736'}
            stroke="#171615"
            strokeWidth={0.7}
          />
        );
      })}
    </svg>
  );
}
