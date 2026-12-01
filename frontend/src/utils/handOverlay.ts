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

/** Draw 21 MediaPipe hand landmarks & bones over the MJPEG camera canvas. */
export function drawHandLandmarks(
  canvas: HTMLCanvasElement,
  landmarks: number[][]
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (landmarks.length < 21) return;

  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(217, 119, 54, 0.9)';
  for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
    const a = landmarks[startIdx];
    const b = landmarks[endIdx];
    if (!a || !b || a.length < 2 || b.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(a[0] * canvas.width, a[1] * canvas.height);
    ctx.lineTo(b[0] * canvas.width, b[1] * canvas.height);
    ctx.stroke();
  }

  for (let i = 0; i < landmarks.length; i += 1) {
    const pt = landmarks[i];
    if (!pt || pt.length < 2) continue;
    const x = pt[0] * canvas.width;
    const y = pt[1] * canvas.height;
    const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;

    ctx.beginPath();
    ctx.arc(x, y, isTip ? 4.5 : 3.2, 0, Math.PI * 2);
    ctx.fillStyle = isTip ? '#F3F1ED' : '#D97736';
    ctx.fill();
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = '#171615';
    ctx.stroke();
  }
}
