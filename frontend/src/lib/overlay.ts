// Draws MediaPipe landmarks on a canvas laid exactly over the video.
// Landmarks are in UN-mirrored normalised image coordinates. The canvas is mirrored with the
// same CSS transform as the video, so we never flip coordinates here (and never touch model input).
import type { RecognitionResult } from '../types'

export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
]
// upper body only (face outline + arms + torso) - legs are usually out of frame
export const POSE_CONNECTIONS: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [15, 17], [15, 19], [15, 21], [17, 19], [16, 18], [16, 20], [16, 22], [18, 20], [9, 10],
]
const POSE_POINTS = [0, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]

/** Maps normalised image coords to canvas pixels for a media element shown with object-fit: cover. */
export function coverTransform(srcW: number, srcH: number, dstW: number, dstH: number) {
  const scale = Math.max(dstW / srcW, dstH / srcH)
  const drawW = srcW * scale
  const drawH = srcH * scale
  const offX = (dstW - drawW) / 2
  const offY = (dstH - drawH) / 2
  return (x: number, y: number): [number, number] => [offX + x * drawW, offY + y * drawH]
}

export function drawLandmarks(canvas: HTMLCanvasElement, srcW: number, srcH: number,
                              r: RecognitionResult | null, show: boolean) {
  const rect = canvas.getBoundingClientRect()
  const dpr = window.devicePixelRatio || 1
  const w = Math.round(rect.width * dpr)
  const h = Math.round(rect.height * dpr)
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, w, h)
  if (!show || !r || !srcW || !srcH) return
  const map = coverTransform(srcW, srcH, w, h)
  const lw = Math.max(2, 2 * dpr)

  if (r.pose) {
    ctx.strokeStyle = 'rgba(224, 242, 254, 0.9)'
    ctx.lineWidth = lw
    for (const [a, b] of POSE_CONNECTIONS) {
      const pa = r.pose[a], pb = r.pose[b]
      if (!pa || !pb || pa[2] < 0.5 || pb[2] < 0.5) continue
      const [x1, y1] = map(pa[0], pa[1]); const [x2, y2] = map(pb[0], pb[1])
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke()
    }
    ctx.fillStyle = '#7DD3FC'
    for (const i of POSE_POINTS) {
      const p = r.pose[i]
      if (!p || p[2] < 0.5) continue
      const [x, y] = map(p[0], p[1])
      ctx.beginPath(); ctx.arc(x, y, 4 * dpr, 0, Math.PI * 2); ctx.fill()
    }
  }
  for (const hand of r.hands) {
    const color = hand.mediapipe_label === 'Left' ? '#FBBF24' : '#F472B6'
    const pts = hand.points.map(([x, y]) => map(x, y))
    ctx.strokeStyle = color
    ctx.lineWidth = lw
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke()
    }
    pts.forEach(([x, y], i) => {
      ctx.fillStyle = i === 0 ? '#FFFFFF' : color
      ctx.beginPath(); ctx.arc(x, y, (i === 0 ? 5 : 3.5) * dpr, 0, Math.PI * 2); ctx.fill()
    })
    // bounding box
    const xs = pts.map((p) => p[0]); const ys = pts.map((p) => p[1])
    const pad = 10 * dpr
    ctx.setLineDash([6 * dpr, 4 * dpr])
    ctx.strokeRect(Math.min(...xs) - pad, Math.min(...ys) - pad,
      Math.max(...xs) - Math.min(...xs) + 2 * pad, Math.max(...ys) - Math.min(...ys) + 2 * pad)
    ctx.setLineDash([])
  }
}
