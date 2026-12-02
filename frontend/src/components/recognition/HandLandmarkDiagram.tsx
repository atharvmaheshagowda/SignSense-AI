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

// Clean resting open-hand template used only when no live hand is detected
const IDLE_TEMPLATE_POINTS: ReadonlyArray<readonly [number, number]> = [
  [0.46, 0.88],
  [0.62, 0.82],
  [0.72, 0.71],
  [0.80, 0.61],
  [0.86, 0.52],
  [0.58, 0.56],
  [0.61, 0.41],
  [0.63, 0.30],
  [0.64, 0.21],
  [0.49, 0.54],
  [0.49, 0.37],
  [0.49, 0.25],
  [0.49, 0.15],
  [0.40, 0.56],
  [0.38, 0.40],
  [0.37, 0.29],
  [0.36, 0.20],
  [0.31, 0.61],
  [0.26, 0.49],
  [0.23, 0.40],
  [0.21, 0.32],
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

interface HandLandmarkDiagramProps {
  landmarks?: number[][];
  handDetected: boolean;
  className?: string;
}

function fitToViewBox(rawPoints: ReadonlyArray<readonly [number, number]>): Array<[number, number]> {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (const [x, y] of rawPoints) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  const spanX = Math.max(0.05, maxX - minX);
  const spanY = Math.max(0.05, maxY - minY);
  const span = Math.max(spanX, spanY);
  const pad = 14;
  const usable = 100 - pad * 2;
  const offsetX = pad + ((span - spanX) / 2 / span) * usable;
  const offsetY = pad + ((span - spanY) / 2 / span) * usable;

  return rawPoints.map(([x, y]) => [
    offsetX + ((x - minX) / span) * usable,
    offsetY + ((y - minY) / span) * usable,
  ]);
}

export function HandLandmarkDiagram({
  landmarks,
  handDetected,
  className = 'h-24 w-24',
}: HandLandmarkDiagramProps) {
  const hasLivePoints = Boolean(handDetected && landmarks && landmarks.length >= 21);
  const source: ReadonlyArray<readonly [number, number]> = hasLivePoints
    ? (landmarks!.slice(0, 21).map((pt) => [pt[0] ?? 0.5, pt[1] ?? 0.5]) as ReadonlyArray<
        readonly [number, number]
      >)
    : IDLE_TEMPLATE_POINTS;

  const pts = fitToViewBox(source);

  return (
    <svg
      viewBox="0 0 100 100"
      className={`${className} ${hasLivePoints ? 'opacity-100' : 'opacity-35'}`}
      aria-label={hasLivePoints ? 'Live 21-point hand landmark skeleton' : 'Hand landmark standby outline'}
    >
      {HAND_CONNECTIONS.map(([a, b]) => {
        const p1 = pts[a];
        const p2 = pts[b];
        if (!p1 || !p2) return null;
        return (
          <line
            key={`${a}-${b}`}
            x1={p1[0]}
            y1={p1[1]}
            x2={p2[0]}
            y2={p2[1]}
            stroke={hasLivePoints ? '#D6D0C9' : '#77716B'}
            strokeWidth={1.65}
            strokeLinecap="round"
          />
        );
      })}
      {pts.map(([x, y], idx) => {
        const isTip = FINGERTIPS.has(idx);
        return (
          <circle
            key={idx}
            cx={x}
            cy={y}
            r={isTip ? 2.5 : 1.9}
            fill={hasLivePoints ? (isTip ? '#F3F1ED' : '#D97736') : '#A7A09A'}
            stroke="#171615"
            strokeWidth={0.8}
          />
        );
      })}
    </svg>
  );
}
