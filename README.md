# In‑Browser B/W Video Coloriser (GitHub Pages)

A **static** web app that colorises and enhances black‑and‑white videos entirely **in the browser** using **OpenCV.js**. No uploads to any server.

### What it does
- Detects grayscale frames
- Applies gentle, modern LAB‑space colorisation (warmth bias) with temporal chroma smoothing
- Auto contrast (CLAHE), gray‑world white balance
- Denoise (bilateral), unsharp mask, saturation boost
- Optional 1.5× or 2× upscale
- **Record** the processed preview to **WebM** via `MediaRecorder` and download

> Note: This is a fast heuristic coloriser (non‑ML). For cinema‑grade results, consider an ONNX Runtime Web model (e.g., DeOldify‑like) and host the model files in the repo; this demo favors speed and privacy.

### How to use
1. Open the page on desktop Chrome/Edge/Firefox (best performance). Safari/iOS preview works; WebM recording may vary.
2. Upload a B/W video.
3. Click **Start** to see the colorised preview. Adjust controls: Color Boost, Sharpness, De‑noise, Warmth, and Resolution.
4. Click **Record** to capture the processed canvas to WebM, then **Download**.

### Deploy to GitHub Pages
1. Put these files in a new repo (root or `/docs`).
2. GitHub → **Settings → Pages** → *Deploy from branch* (select root or `/docs`).
3. Share your URL. All processing is on‑device.

### Convert WebM → MP4
Use **HandBrake** or **ffmpeg** locally:
```bash
ffmpeg -i colorised.webm -c:v libx264 -crf 18 -preset slow -c:a aac colorised.mp4
```

### Performance tips
- Shorter clips (≤2–5 minutes) are smoother in‑browser.
- Reduce browser zoom; close other tabs.
- Lower the upscale or turn off recording for live preview on low‑power devices.
