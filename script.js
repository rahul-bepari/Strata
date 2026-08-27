/* =====================================================================
   STRATA
   A procedurally generated 3D landscape, raymarched entirely inside a
   single WebGL fragment shader. No mesh data ever leaves JavaScript —
   the only things sent to the GPU per frame are a handful of uniforms
   (camera position/orientation, seed, time of day, fog, render
   distance). The terrain, lighting, sky and materials are all math
   evaluated per-pixel on the GPU.

   File map:
     1. Small helpers
     2. GLSL shader sources (vertex + fragment, as template strings)
     3. Loading-screen sequencer
     4. WebGL bootstrap (context, program, buffers, uniforms)
     5. Camera controller (pointer lock + WASD)
     6. UI wiring (sliders, presets, seed/regenerate, compass, FPS)
     7. Screenshot capture
     8. Resize handling
     9. Main render loop
   ===================================================================== */

'use strict';

/* --------------------------------------------------------------------
   1. SMALL HELPERS
   -------------------------------------------------------------------- */

// Clamp a value between lo and hi.
function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

// Linear interpolation.
function lerp(a, b, t) { return a + (b - a) * t; }

// A cheap deterministic-looking random seed in [0, 999999].
function randomSeed() { return Math.floor(Math.random() * 1000000); }


/* --------------------------------------------------------------------
   2. GLSL SHADER SOURCES
   -------------------------------------------------------------------- */

// --- Vertex shader ----------------------------------------------------
// Strata's "geometry" is a single fullscreen quad (two triangles via a
// TRIANGLE_STRIP). It carries no 3D information at all — its only job
// is to hand the fragment shader a screen-space position so it can
// build a camera ray. All actual 3D scenery is computed in the
// fragment shader below via raymarching / signed-distance-style
// functions.
const VERTEX_SHADER_SRC = `
attribute vec2 a_position; // clip-space corners: (-1,-1) .. (1,1)
varying vec2 v_uv;         // 0..1 across the screen, passed to the fragment shader

void main() {
  // Remap clip space (-1..1) to uv space (0..1) for convenience in the
  // fragment shader.
  v_uv = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;

// --- Fragment shader ----------------------------------------------------
// This is where the entire world lives. Structure:
//   - hash/noise/fbm: build-your-own value noise (no external library)
//   - terrainHeight:  the procedural heightfield, seeded, domain-warped
//   - map:            treats "distance above the terrain surface" as a
//                      pseudo signed-distance function so we can reuse
//                      standard raymarching techniques (this is the
//                      same trick used in classic "Elevated"-style
//                      terrain shaders: it isn't a true Euclidean SDF,
//                      but it behaves like one well enough to sphere
//                      trace, soft-shadow and ambient-occlude against)
//   - raymarch:       walks the camera ray outward until it crosses
//                      the terrain surface, then refines the hit with
//                      a short binary search for a crisp silhouette
//   - normals/shading: central-difference normals, sun lighting, soft
//                      shadows, ambient occlusion, material blending,
//                      sky gradient + fog
const FRAGMENT_SHADER_SRC = `
precision highp float;

varying vec2 v_uv;

uniform vec2  u_resolution;   // canvas size in pixels, for aspect ratio
uniform float u_time;         // seconds since start, drives cloud/water drift
uniform float u_seed;         // world seed — offsets every noise lookup

uniform vec3  u_camPos;       // camera world position
uniform vec3  u_camForward;   // camera basis, built in JS from yaw/pitch
uniform vec3  u_camRight;
uniform vec3  u_camUp;
uniform float u_fov;          // vertical field of view, radians

uniform float u_timeOfDay;    // 0..1, one full day/night cycle
uniform float u_fogDensity;   // exponential fog coefficient
uniform float u_renderDist;   // far-plane / max march distance

/* ---------------------------------------------------------------------
   NOISE
   A from-scratch 2D value noise + fractional Brownian motion (fBm).
   No textures, no external noise library — just a hash function and
   bilinear interpolation between hashed lattice corners, smoothed with
   a Hermite curve (the classic "quintic-free" smoothstep interpolant).
--------------------------------------------------------------------- */

// Pseudo-random hash: takes a 2D lattice coordinate (+ world seed) and
// returns a pseudo-random float in [0,1). This is the only source of
// randomness in the entire shader — everything else is built on top
// of it.
float hash(vec2 p, float seed) {
  p = fract(p * vec2(127.1, 311.7) + seed * 17.0);
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

// Value noise: hash the four lattice corners around p, then blend
// between them with a smoothed interpolation factor so the result is
// continuous (no visible grid seams).
float noise(vec2 p, float seed) {
  vec2 i = floor(p);
  vec2 f = fract(p);

  float a = hash(i + vec2(0.0, 0.0), seed);
  float b = hash(i + vec2(1.0, 0.0), seed);
  float c = hash(i + vec2(0.0, 1.0), seed);
  float d = hash(i + vec2(1.0, 1.0), seed);

  // Hermite smoothing (3f^2 - 2f^3) instead of linear f, so the noise
  // has a continuous derivative and doesn't look faceted.
  vec2 u = f * f * (3.0 - 2.0 * f);

  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Fractional Brownian motion: stack several octaves of the noise
// above at increasing frequency and decreasing amplitude. This is
// what turns smooth "blobby" value noise into something that reads as
// natural terrain, with detail at multiple scales. The octave count
// is bounded by a constant loop (WebGL1 / GLSL ES 1.0 requires
// constant loop bounds) and cut short with an early break, so callers
// that only need a cheap approximation (shadows, AO) can ask for
// fewer octaves than the primary terrain sample.
float fbm(vec2 p, float seed, int octaves) {
  float total = 0.0;
  float amplitude = 0.5;
  float frequency = 1.0;
  for (int i = 0; i < 8; i++) {
    if (i >= octaves) break;
    total += noise(p * frequency, seed + float(i) * 11.0) * amplitude;
    frequency *= 2.03;   // slightly off 2.0 so octaves don't align into a lattice
    amplitude *= 0.5;
  }
  return total;
}

/* ---------------------------------------------------------------------
   TERRAIN
--------------------------------------------------------------------- */

// The heightfield itself. Two layers are combined:
//   - a broad, domain-warped base (fbm fed through another fbm, which
//     bends the sampling coordinates and produces winding valleys
//     instead of a uniform bumpy field)
//   - a "ridged" layer (1 - |noise|, mirrored around zero) which
//     produces sharp mountain ridgelines instead of smooth hills
// octaves is threaded through so distant/cheap samples (shadow rays,
// AO probes) can use fewer octaves than the primary camera ray.
float terrainHeight(vec2 p, int octaves) {
  // Domain warp: displace the sampling position by a lower-frequency
  // noise field before sampling the base fbm. This is what keeps the
  // terrain from looking like a generic Perlin bump field — it bends
  // ridgelines into curved, valley-like structures.
  vec2 warp = vec2(
    fbm(p * 0.06 + vec2(4.7, 1.3), u_seed, 3),
    fbm(p * 0.06 + vec2(9.2, 7.1), u_seed, 3)
  );

  float base = fbm(p * 0.045 + warp * 2.2, u_seed, octaves);

  // NOTE: GLSL ES 1.00 (WebGL1) only defines max()/min()/clamp() for
  // float/vec types, not int — an int overload was only added in
  // GLSL ES 3.00 (WebGL2). So the "at least 1" clamp below is written
  // out by hand with a ternary instead of max(octaves - 2, 1).
  int ridgeOctaves = (octaves - 2 < 1) ? 1 : octaves - 2;
  float ridgeSample = fbm(p * 0.11 - warp * 1.1, u_seed + 91.0, ridgeOctaves);
  float ridged = 1.0 - abs(ridgeSample * 2.0 - 1.0);
  ridged *= ridged; // sharpen the ridge crests

  float height = base * 11.0 + ridged * 7.5;

  // Gentle large-scale continental undulation so distant terrain isn't
  // flat on average.
  height += fbm(p * 0.012, u_seed + 5.0, 2) * 6.0 - 3.0;

  return height;
}

// The "map" function used by the raymarcher: signed distance from the
// query point to the terrain surface, measured along +Y. Positive
// above ground, negative below. This is not a true SDF (it isn't
// exact off-axis) but is the standard, well-behaved approximation
// used for heightfield raymarching.
float map(vec3 p) {
  return p.y - terrainHeight(p.xz, 5);
}

// Cheaper version of map() for shadow rays / ambient occlusion probes,
// where a handful of noise octaves is indistinguishable from the full
// six but meaningfully faster.
float mapCheap(vec3 p) {
  return p.y - terrainHeight(p.xz, 3);
}

/* ---------------------------------------------------------------------
   RAYMARCHING
--------------------------------------------------------------------- */

// Walk the ray outward in adaptive steps (bigger steps far from the
// surface, tiny steps near it), then refine the last interval with a
// short binary search once we've bracketed the crossing. Returns the
// distance along the ray, or a negative value if nothing was hit
// within u_renderDist.
float raymarch(vec3 ro, vec3 rd) {
  float t = 0.5;
  float prevT = t;
  float prevH = map(ro + rd * t);

  const int STEPS = 140;
  for (int i = 0; i < STEPS; i++) {
    vec3 p = ro + rd * t;
    float h = map(p);

    if (h < 0.0015 * t) {
      // Crossed the surface between prevT and t — refine with a short
      // binary search for a sub-step-accurate hit point. This is what
      // keeps distant ridgelines from looking staircased.
      float lo = prevT;
      float hi = t;
      for (int j = 0; j < 8; j++) {
        float mid = 0.5 * (lo + hi);
        float hm = map(ro + rd * mid);
        if (hm > 0.0) { lo = mid; } else { hi = mid; }
      }
      return 0.5 * (lo + hi);
    }

    if (t > u_renderDist) break;

    prevT = t;
    prevH = h;

    // Step size grows with distance from the surface (h) and with t
    // itself (so far-away, near-parallel rays don't take forever),
    // but is clamped so we never leap over thin features up close.
    t += clamp(h * 0.45, 0.03, 2.5 + t * 0.01);
  }

  return -1.0;
}

// Terrain surface normal via central differences of the heightfield.
// Cheap and robust — no analytic gradient needed since terrainHeight
// is itself just noise.
vec3 terrainNormal(vec2 p) {
  vec2 e = vec2(0.15, 0.0);
  float hL = terrainHeight(p - e.xy, 5);
  float hR = terrainHeight(p + e.xy, 5);
  float hD = terrainHeight(p - e.yx, 5);
  float hU = terrainHeight(p + e.yx, 5);
  return normalize(vec3(hL - hR, 2.0 * e.x, hD - hU));
}

// Soft shadows: march a secondary ray from the surface toward the sun,
// tracking the tightest "cone" of unoccluded angle seen so far (IQ's
// classic soft-shadow trick). Cheap-noise terrain is used since shadow
// rays run once per primary hit and don't need full detail.
float softShadow(vec3 ro, vec3 rd, float mint, float maxt, float softness) {
  float res = 1.0;
  float t = mint;
  for (int i = 0; i < 32; i++) {
    if (t > maxt) break;
    float h = mapCheap(ro + rd * t);
    res = min(res, softness * max(h, 0.0) / t);
    if (res < 0.004) break;
    t += clamp(h * 0.5, 0.05, 2.0);
  }
  return clamp(res, 0.0, 1.0);
}

// Ambient occlusion approximation: sample the heightfield "SDF" at a
// handful of small steps along the normal and compare the actual
// clearance to the ideal (unoccluded) clearance. Nooks and creases end
// up darker because nearby terrain eats into that clearance. This is
// the standard cheap raymarched-AO trick, not a full occlusion
// integral, but it reads convincingly.
float ambientOcclusion(vec3 p, vec3 n) {
  float occlusion = 0.0;
  float weight = 1.0;
  for (int i = 1; i <= 5; i++) {
    float stepDist = 0.06 * float(i) * float(i);
    float sampleDist = mapCheap(p + n * stepDist);
    occlusion += weight * clamp(stepDist - sampleDist, 0.0, 1.0);
    weight *= 0.6;
  }
  return clamp(1.0 - occlusion * 0.9, 0.0, 1.0);
}

/* ---------------------------------------------------------------------
   SKY + LIGHTING
--------------------------------------------------------------------- */

// Sun direction from the time-of-day slider: a full 0..1 cycle sweeps
// the sun across the sky on a fixed east-west arc, dipping below the
// horizon for night.
vec3 sunDirection() {
  float angle = (u_timeOfDay - 0.25) * 6.28318530718;
  return normalize(vec3(cos(angle), sin(angle), 0.35));
}

// Procedural sky gradient + sun disk + stars, blended by how high the
// sun currently is. Reused both for the background (when a camera ray
// misses the terrain entirely) and for fog tinting.
vec3 skyColor(vec3 rd, vec3 sunDir) {
  float sunHeight = sunDir.y;
  float dayFactor = smoothstep(-0.25, 0.35, sunHeight);   // 0 at night, 1 in daylight
  float duskFactor = 1.0 - smoothstep(0.0, 0.55, abs(sunHeight)); // peaks near the horizon

  vec3 zenithDay    = vec3(0.20, 0.45, 0.78);
  vec3 horizonDay    = vec3(0.66, 0.80, 0.86);
  vec3 zenithNight  = vec3(0.010, 0.014, 0.03);
  vec3 horizonNight = vec3(0.03, 0.045, 0.08);
  vec3 duskTint     = vec3(0.95, 0.45, 0.22);

  vec3 zenith  = mix(zenithNight, zenithDay, dayFactor);
  vec3 horizon = mix(horizonNight, horizonDay, dayFactor);

  // Warm the horizon at dawn/dusk.
  horizon = mix(horizon, duskTint, duskFactor * dayFactor * 0.85 + duskFactor * (1.0 - dayFactor) * 0.35);
  zenith  = mix(zenith, zenith + duskTint * 0.12, duskFactor * 0.4);

  float skyT = clamp(rd.y * 0.5 + 0.15, 0.0, 1.0);
  vec3 col = mix(horizon, zenith, pow(skyT, 0.55));

  // Sun disk + glow.
  float sunDot = max(dot(rd, sunDir), 0.0);
  col += vec3(1.0, 0.85, 0.55) * pow(sunDot, 800.0) * 3.0;      // sharp disk
  col += vec3(1.0, 0.7, 0.4) * pow(sunDot, 32.0) * 0.35 * (0.3 + dayFactor); // glow

  // Stars: a sparse hashed field over the ray direction, only visible
  // once the sun has properly set.
  float nightFactor = 1.0 - dayFactor;
  if (nightFactor > 0.01) {
    vec2 starUv = rd.xz / max(0.05, (rd.y * 0.5 + 0.6)) * 40.0;
    float starField = hash(floor(starUv), u_seed + 400.0);
    float twinkle = 0.6 + 0.4 * sin(u_time * 3.0 + starField * 40.0);
    float star = smoothstep(0.988, 0.999, starField) * twinkle;
    col += vec3(0.9, 0.95, 1.0) * star * nightFactor;
  }

  return col;
}

// Procedural material: blends grass / dirt / rock / snow / shoreline
// sand based on height and slope, exactly as a real terrain shader
// would, with a touch of noise-driven color variation so flat regions
// don't look like a flat color fill.
vec3 materialColor(vec3 p, vec3 n) {
  float height = p.y;
  float slope = 1.0 - clamp(n.y, 0.0, 1.0); // 0 = flat, 1 = vertical cliff

  vec3 sand  = vec3(0.62, 0.56, 0.40);
  vec3 grass = vec3(0.22, 0.36, 0.15);
  vec3 dirt  = vec3(0.35, 0.26, 0.16);
  vec3 rock  = vec3(0.34, 0.32, 0.31);
  vec3 snow  = vec3(0.93, 0.95, 0.98);

  // Base: grass transitioning to dirt/rock as slope increases.
  vec3 col = mix(grass, dirt, smoothstep(0.12, 0.35, slope));
  col = mix(col, rock, smoothstep(0.32, 0.62, slope));

  // Shoreline: low, flat ground goes sandy.
  col = mix(sand, col, smoothstep(-0.6, 0.4, height));

  // Snow caps: appears at lower altitude on flat ground (mountaintop
  // plateaus) than on steep faces, where it can't cling as easily.
  float snowLine = 7.0 - slope * 5.0;
  float snowMix = smoothstep(snowLine - 0.6, snowLine + 0.6, height) * smoothstep(0.75, 0.25, slope);
  col = mix(col, snow, snowMix);

  // Subtle per-pixel variation so large flat regions don't look flat-shaded.
  float variation = 0.85 + 0.3 * noise(p.xz * 1.7, u_seed + 200.0);
  col *= variation;

  return col;
}

/* ---------------------------------------------------------------------
   CAMERA RAY + MAIN SHADING
--------------------------------------------------------------------- */

void main() {
  vec2 uv = (v_uv - 0.5);
  uv.x *= u_resolution.x / u_resolution.y;

  // Build the camera ray from the JS-supplied orthonormal basis
  // (forward/right/up) and the vertical field of view. This keeps all
  // trig for yaw/pitch in JavaScript — the shader only needs simple
  // vector math per pixel.
  float tanHalfFov = tan(u_fov * 0.5);
  vec3 rd = normalize(u_camForward + uv.x * tanHalfFov * u_camRight + uv.y * tanHalfFov * u_camUp);
  vec3 ro = u_camPos;

  vec3 sunDir = sunDirection();
  vec3 sky = skyColor(rd, sunDir);

  float t = raymarch(ro, rd);
  vec3 color;

  if (t > 0.0) {
    vec3 p = ro + rd * t;
    vec3 n = terrainNormal(p.xz);

    vec3 albedo = materialColor(p, n);

    // Sun lighting.
    float ndotl = max(dot(n, sunDir), 0.0);
    float shadow = softShadow(p + n * 0.1, sunDir, 0.05, 60.0, 12.0);
    float ao = ambientOcclusion(p, n);

    float sunHeight = sunDir.y;
    float dayFactor = smoothstep(-0.25, 0.35, sunHeight);
    vec3 sunColor = mix(vec3(0.6, 0.35, 0.55), vec3(1.05, 0.98, 0.88), dayFactor);

    // Ambient term: sample the sky color straight up as a crude
    // hemisphere ambient, scaled by AO. Keeps shadowed terrain from
    // going pure black.
    vec3 ambient = skyColor(n, sunDir) * 0.55;

    vec3 lit = albedo * (ambient * ao + sunColor * ndotl * shadow * 1.6);

    // A dim rim of "bounce" light from the sky opposite the sun, purely
    // for shape readability in shadow.
    lit += albedo * skyColor(-sunDir, sunDir) * 0.08 * ao;

    color = lit;

    // Exponential distance fog, tinted by the sky color along the view
    // ray so fog matches the current time-of-day/weather mood.
    float fogAmount = 1.0 - exp(-t * t * u_fogDensity * 0.0009);
    fogAmount = clamp(fogAmount, 0.0, 1.0);
    color = mix(color, sky, fogAmount);
  } else {
    color = sky;
  }

  // Filmic-ish tone map + gamma correction so highlights (sun disk,
  // snow) roll off instead of clipping harshly.
  color = color / (color + vec3(1.0));
  color = pow(color, vec3(1.0 / 2.15));

  gl_FragColor = vec4(color, 1.0);
}
`;


/* --------------------------------------------------------------------
   3. LOADING SCREEN SEQUENCER
   -------------------------------------------------------------------- */

const loadingScreenEl = document.getElementById('loading-screen');
const loadingBarFillEl = document.getElementById('loading-bar-fill');
const loadingStatusEl = document.getElementById('loading-status');

// Drives the loading bar from real build stages (see initWebGL below).
// Each call bumps the bar to `pct` and updates the status line, so the
// progress genuinely reflects "context created" -> "vertex shader
// compiled" -> "fragment shader compiled" -> "linked" rather than
// being a fake timer.
function setLoadingProgress(pct, message) {
  loadingBarFillEl.style.width = clamp(pct, 0, 100) + '%';
  if (message) loadingStatusEl.textContent = message;
}

function finishLoading() {
  setLoadingProgress(100, 'ready.');
  setTimeout(() => {
    loadingScreenEl.classList.add('fade-out');
    document.getElementById('hud').classList.remove('hidden');
  }, 220);
}


/* --------------------------------------------------------------------
   4. WEBGL BOOTSTRAP
   -------------------------------------------------------------------- */

const canvas = document.getElementById('scene');

// preserveDrawingBuffer is required so the canvas can be captured with
// toDataURL() for the screenshot feature without racing the browser's
// buffer-clear-after-composite behaviour.
const gl = canvas.getContext('webgl', { antialias: true, preserveDrawingBuffer: true })
        || canvas.getContext('experimental-webgl', { antialias: true, preserveDrawingBuffer: true });

if (!gl) {
  loadingStatusEl.textContent = 'WebGL is not available in this browser.';
  throw new Error('WebGL unavailable');
}

// Compiles a single shader stage and throws with the GLSL compiler log
// on failure (much easier to debug than a silent black screen).
function compileShader(type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error('Shader compile error: ' + log);
  }
  return shader;
}

let program, uniforms, positionLoc;

function initWebGL() {
  setLoadingProgress(10, 'creating webgl context…');

  setLoadingProgress(30, 'compiling vertex shader…');
  const vertexShader = compileShader(gl.VERTEX_SHADER, VERTEX_SHADER_SRC);

  setLoadingProgress(55, 'compiling fragment shader (raymarcher)…');
  const fragmentShader = compileShader(gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);

  setLoadingProgress(75, 'linking program…');
  program = gl.createProgram();
  gl.attachShader(program, vertexShader);
  gl.attachShader(program, fragmentShader);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error('Program link error: ' + gl.getProgramInfoLog(program));
  }
  gl.useProgram(program);

  setLoadingProgress(88, 'uploading geometry…');

  // The entire "scene geometry" sent to the GPU: four corners of a
  // fullscreen quad. Everything else is shader math.
  const quadVerts = new Float32Array([
    -1, -1,
     1, -1,
    -1,  1,
     1,  1,
  ]);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);

  positionLoc = gl.getAttribLocation(program, 'a_position');
  gl.enableVertexAttribArray(positionLoc);
  gl.vertexAttribPointer(positionLoc, 2, gl.FLOAT, false, 0, 0);

  setLoadingProgress(96, 'binding uniforms…');
  uniforms = {
    resolution: gl.getUniformLocation(program, 'u_resolution'),
    time:       gl.getUniformLocation(program, 'u_time'),
    seed:       gl.getUniformLocation(program, 'u_seed'),
    camPos:     gl.getUniformLocation(program, 'u_camPos'),
    camForward: gl.getUniformLocation(program, 'u_camForward'),
    camRight:   gl.getUniformLocation(program, 'u_camRight'),
    camUp:      gl.getUniformLocation(program, 'u_camUp'),
    fov:        gl.getUniformLocation(program, 'u_fov'),
    timeOfDay:  gl.getUniformLocation(program, 'u_timeOfDay'),
    fogDensity: gl.getUniformLocation(program, 'u_fogDensity'),
    renderDist: gl.getUniformLocation(program, 'u_renderDist'),
  };

  finishLoading();
}


/* --------------------------------------------------------------------
   5. CAMERA CONTROLLER — pointer lock + WASD flight
   -------------------------------------------------------------------- */

const camera = {
  pos: { x: 0, y: 34, z: 0 },
  yaw: 0.0,     // radians, rotation around world up
  pitch: -0.15, // radians, clamped to avoid flipping over the poles
  speed: 18.0,  // world units per second
};

// The terrain heightfield in the shader tops out a little above y=21
// in the most extreme case (all noise layers stacking constructively).
// Rather than duplicate terrainHeight() in JS just to find a safe spawn
// point, we simply start comfortably above that worst case and let the
// player fly down — this keeps all terrain math confined to the shader,
// which is the whole point of a raymarched scene.

const keysDown = new Set();
let pointerLocked = false;

const hintPanel = document.getElementById('hint-panel');

canvas.addEventListener('click', () => {
  if (!pointerLocked) canvas.requestPointerLock();
});

document.addEventListener('pointerlockchange', () => {
  pointerLocked = document.pointerLockElement === canvas;
  if (pointerLocked) hintPanel.classList.add('dismissed');
});

document.addEventListener('mousemove', (e) => {
  if (!pointerLocked) return;
  const sensitivity = 0.0022;
  camera.yaw -= e.movementX * sensitivity;
  camera.pitch -= e.movementY * sensitivity;
  camera.pitch = clamp(camera.pitch, -1.5, 1.5);
});

window.addEventListener('keydown', (e) => {
  keysDown.add(e.code);
  if (e.code === 'Escape' && pointerLocked) document.exitPointerLock();
});
window.addEventListener('keyup', (e) => keysDown.delete(e.code));
// Prevent losing key state if the tab loses focus mid-press.
window.addEventListener('blur', () => keysDown.clear());

// Recomputed every frame from yaw/pitch. Kept as plain objects (not a
// matrix library) so the trig stays readable and easy to follow.
function computeCameraBasis() {
  const cosPitch = Math.cos(camera.pitch);
  const forward = {
    x: Math.sin(camera.yaw) * cosPitch,
    y: Math.sin(camera.pitch),
    z: Math.cos(camera.yaw) * cosPitch,
  };
  // World up is fixed; right = forward × worldUp gives a vector that
  // stays level regardless of pitch, which is what makes WASD feel
  // like flying rather than tumbling.
  const worldUp = { x: 0, y: 1, z: 0 };
  const right = normalize3(cross3(forward, worldUp));
  const up = normalize3(cross3(right, forward));
  return { forward, right, up };
}

function cross3(a, b) {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}
function normalize3(v) {
  const len = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

function updateCamera(dt, basis) {
  let moveX = 0, moveZ = 0, moveY = 0;
  if (keysDown.has('KeyW')) moveZ += 1;
  if (keysDown.has('KeyS')) moveZ -= 1;
  if (keysDown.has('KeyD')) moveX += 1;
  if (keysDown.has('KeyA')) moveX -= 1;
  if (keysDown.has('Space')) moveY += 1;
  if (keysDown.has('ShiftLeft') || keysDown.has('ShiftRight')) moveY -= 1;

  if (moveX === 0 && moveZ === 0 && moveY === 0) return;

  // Sprint with Ctrl for covering large procedural distances quickly.
  const boost = (keysDown.has('ControlLeft') || keysDown.has('ControlRight')) ? 2.6 : 1.0;
  const dist = camera.speed * boost * dt;

  // Normalize diagonal movement so strafing isn't faster than moving straight.
  const mag = Math.hypot(moveX, moveZ) || 1;
  const fx = basis.forward.x * (moveZ / mag);
  const fz = basis.forward.z * (moveZ / mag);
  const rx = basis.right.x * (moveX / mag);
  const rz = basis.right.z * (moveX / mag);

  camera.pos.x += (fx + rx) * dist;
  camera.pos.z += (fz + rz) * dist;
  camera.pos.y += moveY * dist;
}


/* --------------------------------------------------------------------
   6. UI WIRING
   -------------------------------------------------------------------- */

const world = {
  seed: randomSeed(),
  timeOfDay: 0.5,     // 0..1, noon by default
  fogDensity: 0.10,   // matches the u_fogDensity uniform units in-shader
  renderDistance: 380,
};

const seedValueEl = document.getElementById('seed-value');
const fpsValueEl = document.getElementById('fps-value');
const altValueEl = document.getElementById('alt-value');
const headingValueEl = document.getElementById('heading-value');
const compassRotor = document.getElementById('compass-rotor');

function refreshSeedDisplay() {
  seedValueEl.textContent = String(world.seed).padStart(6, '0');
}
refreshSeedDisplay();

document.getElementById('regenerate-btn').addEventListener('click', () => {
  world.seed = randomSeed();
  refreshSeedDisplay();
  // No shader recompile needed — the seed is just a uniform, so the
  // entire world regenerates on the very next drawn frame.
});

// --- time / fog / render-distance sliders ------------------------------
const timeSlider = document.getElementById('time-slider');
const fogSlider = document.getElementById('fog-slider');
const distSlider = document.getElementById('dist-slider');
const timeSliderValueEl = document.getElementById('time-slider-value');
const fogSliderValueEl = document.getElementById('fog-slider-value');
const distSliderValueEl = document.getElementById('dist-slider-value');

function formatClock(t) {
  const totalMinutes = Math.round(t * 24 * 60) % (24 * 60);
  const h = Math.floor(totalMinutes / 60);
  const m = totalMinutes % 60;
  return String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0');
}

function applyTimeSlider() {
  world.timeOfDay = Number(timeSlider.value) / 1000;
  timeSliderValueEl.textContent = formatClock(world.timeOfDay);
}
function applyFogSlider() {
  // Slider is 0..1000 -> fog density 0..0.5, non-linear so the useful
  // "light haze" range near the bottom isn't crushed into a few pixels.
  const t = Number(fogSlider.value) / 1000;
  world.fogDensity = t * t * 0.5;
  fogSliderValueEl.textContent = world.fogDensity.toFixed(3);
}
function applyDistSlider() {
  world.renderDistance = Number(distSlider.value);
  distSliderValueEl.textContent = String(world.renderDistance);
}

timeSlider.addEventListener('input', () => { applyTimeSlider(); clearPresetActive(); });
fogSlider.addEventListener('input', () => { applyFogSlider(); clearPresetActive(); });
distSlider.addEventListener('input', applyDistSlider);

applyTimeSlider();
applyFogSlider();
applyDistSlider();

// --- weather presets -----------------------------------------------------
// Presets are just convenient jumps that set the same sliders above —
// there's no separate shader path for "weather", it's all driven by
// the timeOfDay / fogDensity uniforms already in place.
const PRESETS = {
  clear:  { time: 0.50, fog: 0.05 },
  foggy:  { time: 0.45, fog: 0.62 },
  sunset: { time: 0.78, fog: 0.18 },
  night:  { time: 0.02, fog: 0.10 },
};

const presetButtons = Array.from(document.querySelectorAll('.preset-btn'));

function clearPresetActive() {
  presetButtons.forEach((b) => b.classList.remove('active'));
}

presetButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;
    presetButtons.forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');

    timeSlider.value = String(Math.round(preset.time * 1000));
    fogSlider.value = String(Math.round(Math.sqrt(preset.fog / 0.5) * 1000));
    applyTimeSlider();
    applyFogSlider();
  });
});

// --- FPS + compass + altitude readouts -----------------------------------
let fpsFrameCount = 0;
let fpsAccumTime = 0;

function updateHudReadouts(dt, basis) {
  fpsFrameCount++;
  fpsAccumTime += dt;
  if (fpsAccumTime >= 0.4) {
    const fps = Math.round(fpsFrameCount / fpsAccumTime);
    fpsValueEl.textContent = String(fps).padStart(2, '0');
    fpsFrameCount = 0;
    fpsAccumTime = 0;
  }

  altValueEl.textContent = camera.pos.y.toFixed(1);

  // Compass: heading 0deg = looking toward world -Z (matches the "N"
  // label at the top of the dial in its resting rotation).
  const headingDeg = ((camera.yaw * 180 / Math.PI) % 360 + 360) % 360;
  headingValueEl.textContent = String(Math.round(headingDeg)).padStart(3, '0') + '\u00b0';
  compassRotor.setAttribute('transform', `rotate(${-headingDeg} 70 70)`);
}


/* --------------------------------------------------------------------
   7. SCREENSHOT CAPTURE
   -------------------------------------------------------------------- */

const screenshotBtn = document.getElementById('screenshot-btn');
const screenshotToast = document.getElementById('screenshot-toast');
const screenshotPreview = document.getElementById('screenshot-preview');
const screenshotDownload = document.getElementById('screenshot-download');
const screenshotDismiss = document.getElementById('screenshot-dismiss');

screenshotBtn.addEventListener('click', () => {
  // The canvas was created with preserveDrawingBuffer: true specifically
  // so this works reliably right after a draw call.
  const dataUrl = canvas.toDataURL('image/png');
  screenshotPreview.src = dataUrl;
  screenshotDownload.href = dataUrl;
  screenshotDownload.download = `strata-seed-${world.seed}.png`;
  screenshotToast.classList.remove('hidden');
});

screenshotDismiss.addEventListener('click', () => {
  screenshotToast.classList.add('hidden');
});


/* --------------------------------------------------------------------
   8. RESIZE HANDLING
   -------------------------------------------------------------------- */

function resizeCanvas() {
  // Cap the device pixel ratio so very high-DPI displays don't force
  // the fragment shader (which is not cheap — it raymarches per pixel)
  // to run at an unreasonable resolution.
  const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
  const width = Math.floor(window.innerWidth * dpr);
  const height = Math.floor(window.innerHeight * dpr);

  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    gl.viewport(0, 0, width, height);
  }
}
window.addEventListener('resize', resizeCanvas);


/* --------------------------------------------------------------------
   9. MAIN RENDER LOOP
   -------------------------------------------------------------------- */

let lastFrameTime = performance.now();
const startTime = performance.now();

function frame(now) {
  const dt = Math.min((now - lastFrameTime) / 1000, 0.1); // clamp to avoid huge jumps after tab-switch
  lastFrameTime = now;

  resizeCanvas();

  const basis = computeCameraBasis();
  updateCamera(dt, basis);
  updateHudReadouts(dt, basis);

  gl.uniform2f(uniforms.resolution, canvas.width, canvas.height);
  gl.uniform1f(uniforms.time, (now - startTime) / 1000);
  gl.uniform1f(uniforms.seed, world.seed);

  gl.uniform3f(uniforms.camPos, camera.pos.x, camera.pos.y, camera.pos.z);
  gl.uniform3f(uniforms.camForward, basis.forward.x, basis.forward.y, basis.forward.z);
  gl.uniform3f(uniforms.camRight, basis.right.x, basis.right.y, basis.right.z);
  gl.uniform3f(uniforms.camUp, basis.up.x, basis.up.y, basis.up.z);
  gl.uniform1f(uniforms.fov, 60 * Math.PI / 180);

  gl.uniform1f(uniforms.timeOfDay, world.timeOfDay);
  gl.uniform1f(uniforms.fogDensity, world.fogDensity);
  gl.uniform1f(uniforms.renderDist, world.renderDistance);

  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  requestAnimationFrame(frame);
}

// --- boot ---------------------------------------------------------------
resizeCanvas();
try {
  initWebGL();
  requestAnimationFrame(frame);
} catch (err) {
  console.error(err);
  loadingStatusEl.textContent = 'failed to initialize: ' + err.message;
}