interface HeroNeuralFieldBridge {
  setTheme: (isDark: boolean) => void;
  setActive: (active: boolean) => void;
  setParallax: (nx: number, ny: number) => void;
  pulseAtClientPoint: (clientX: number, clientY: number, strength?: number) => void;
  resize: () => void;
}

declare global {
  interface Window {
    __heroNeuralField?: HeroNeuralFieldBridge;
  }
}

interface NeuralNode {
  bx: number; // Base X in logical 650x605 space
  by: number; // Base Y in logical 650x605 space
  x: number;
  y: number;
  ox: number; // Elastic spring displacement X from natural anchor
  oy: number; // Elastic spring displacement Y from natural anchor
  vx: number; // Spring velocity X
  vy: number; // Spring velocity Y
  depth: number; // 0.35 (far) .. 1.0 (near)
  radius: number;
  tier: 'hub' | 'mid' | 'fine';
  phase: number;
  driftAmpX: number;
  driftAmpY: number;
  driftSpeed: number;
  activation: number;
  hoverBoost: number;
  grabBoost: number; // Smooth 0..1 visual highlight when hovered for grab or actively dragged
  edgeFalloff: number; // 0..1 soft dome alpha mask
  birthProgress: number; // 0..1 smooth emergence animation for dynamically synthesized nodes
}

interface NeuralEdge {
  a: number;
  b: number;
  restLen: number;
  curve: number; // Perpendicular bezier bend offset
  baseAlpha: number;
  primary: boolean;
  waveGlow: number; // Transient illumination left as an activation wave sweeps along this edge
  growProgress: number; // 0..1 dynamic axon extension animation
  growFromB?: boolean; // When true, extends outward from node b toward node a
}

interface LongPressState {
  active: boolean;
  pointerId: number;
  x: number;
  y: number;
  startTime: number;
  duration: number;
  spawned: boolean;
  previewTargets: number[];
}

interface SynapticPulse {
  edgeIdx: number;
  reverse: boolean;
  t: number;
  speed: number;
  energy: number;
  hopsLeft: number;
  isActivationWave?: boolean;
  waveVisited?: Set<number>;
}

interface NodePulseRing {
  nodeIdx: number;
  progress: number; // 0..1
  maxRadius: number;
  strength: number;
}

interface RippleWave {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  strength: number;
}

const LOGICAL_W = 1440;
const LOGICAL_H = 810;
const SPATIAL_CELL_SIZE = 90;
const LONG_PRESS_MS = 460;
const LONG_PRESS_MOVE_TOLERANCE = 16;
const MAX_DYNAMIC_NODES = 48;
const HUB_COUNT = 24;
const INTERACTIVE_UI_SELECTOR =
  'button, a, input, textarea, .hero-index, .hero-desk, .badge, .topbar, .chapter-rail, .modal-backdrop';

// Zero-allocation uniform spatial hash grid using flat typed-array intrusive linked lists.
// Accelerates hit-testing, magnetic cursor queries, ripple wavefronts, and k-NN synthesis to O(1)/O(k).
class SpatialGrid {
  readonly cellSize: number;
  readonly invCellSize: number;
  readonly cols: number;
  readonly rows: number;
  private heads: Int32Array;
  private next: Int32Array;

  constructor(width: number, height: number, cellSize: number, initialCapacity: number) {
    this.cellSize = cellSize;
    this.invCellSize = 1 / cellSize;
    this.cols = Math.ceil(width / cellSize);
    this.rows = Math.ceil(height / cellSize);
    this.heads = new Int32Array(this.cols * this.rows);
    this.next = new Int32Array(Math.max(64, initialCapacity));
    this.heads.fill(-1);
  }

  clear(): void {
    this.heads.fill(-1);
  }

  private ensureCapacity(index: number): void {
    if (index < this.next.length) return;
    const grown = new Int32Array(Math.max(this.next.length * 2, index + 32));
    grown.set(this.next);
    this.next = grown;
  }

  insert(index: number, x: number, y: number): void {
    this.ensureCapacity(index);
    const cx = Math.max(0, Math.min(this.cols - 1, Math.floor(x * this.invCellSize)));
    const cy = Math.max(0, Math.min(this.rows - 1, Math.floor(y * this.invCellSize)));
    const cell = cy * this.cols + cx;
    this.next[index] = this.heads[cell];
    this.heads[cell] = index;
  }

  rebuild(nodes: NeuralNode[], useBase = false): void {
    this.clear();
    if (nodes.length > this.next.length) {
      this.ensureCapacity(nodes.length - 1);
    }
    const cols = this.cols;
    const maxCx = cols - 1;
    const maxCy = this.rows - 1;
    const inv = this.invCellSize;
    const heads = this.heads;
    const next = this.next;

    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      const x = useBase ? n.bx : n.x;
      const y = useBase ? n.by : n.y;
      let cx = Math.floor(x * inv);
      let cy = Math.floor(y * inv);
      if (cx < 0) cx = 0;
      else if (cx > maxCx) cx = maxCx;
      if (cy < 0) cy = 0;
      else if (cy > maxCy) cy = maxCy;
      const cell = cy * cols + cx;
      next[i] = heads[cell];
      heads[cell] = i;
    }
  }

  queryRadius(x: number, y: number, radius: number, visit: (nodeIdx: number) => void): void {
    const inv = this.invCellSize;
    const minCx = Math.max(0, Math.floor((x - radius) * inv));
    const maxCx = Math.min(this.cols - 1, Math.floor((x + radius) * inv));
    const minCy = Math.max(0, Math.floor((y - radius) * inv));
    const maxCy = Math.min(this.rows - 1, Math.floor((y + radius) * inv));
    const cols = this.cols;
    const heads = this.heads;
    const next = this.next;

    for (let cy = minCy; cy <= maxCy; cy++) {
      const rowOff = cy * cols;
      for (let cx = minCx; cx <= maxCx; cx++) {
        let idx = heads[rowOff + cx];
        while (idx !== -1) {
          visit(idx);
          idx = next[idx];
        }
      }
    }
  }

  // Visit only cells intersecting the annular band [innerR, outerR] around (x, y)
  queryRing(
    x: number,
    y: number,
    innerR: number,
    outerR: number,
    visit: (nodeIdx: number) => void
  ): void {
    const inv = this.invCellSize;
    const minCx = Math.max(0, Math.floor((x - outerR) * inv));
    const maxCx = Math.min(this.cols - 1, Math.floor((x + outerR) * inv));
    const minCy = Math.max(0, Math.floor((y - outerR) * inv));
    const maxCy = Math.min(this.rows - 1, Math.floor((y + outerR) * inv));
    const innerSq = innerR > 0 ? innerR * innerR : 0;
    const outerSq = outerR * outerR;
    const cs = this.cellSize;
    const cols = this.cols;
    const heads = this.heads;
    const next = this.next;

    for (let cy = minCy; cy <= maxCy; cy++) {
      const cellTop = cy * cs;
      const cellBottom = cellTop + cs;
      const nearY = y < cellTop ? cellTop : y > cellBottom ? cellBottom : y;
      const farY = Math.abs(y - cellTop) > Math.abs(y - cellBottom) ? cellTop : cellBottom;
      const dNearY = nearY - y;
      const dFarY = farY - y;
      const rowOff = cy * cols;

      for (let cx = minCx; cx <= maxCx; cx++) {
        const cellLeft = cx * cs;
        const cellRight = cellLeft + cs;
        const nearX = x < cellLeft ? cellLeft : x > cellRight ? cellRight : x;
        const farX = Math.abs(x - cellLeft) > Math.abs(x - cellRight) ? cellLeft : cellRight;
        const dNearX = nearX - x;
        const dFarX = farX - x;

        if (dNearX * dNearX + dNearY * dNearY > outerSq) continue;
        if (innerSq > 0 && dFarX * dFarX + dFarY * dFarY < innerSq) continue;

        let idx = heads[rowOff + cx];
        while (idx !== -1) {
          visit(idx);
          idx = next[idx];
        }
      }
    }
  }

  // Visit cells on Chebyshev ring `ring` around cell (baseCx, baseCy) for exact expanding k-NN search
  visitCellRing(baseCx: number, baseCy: number, ring: number, visit: (nodeIdx: number) => void): void {
    const cols = this.cols;
    const rows = this.rows;
    const heads = this.heads;
    const next = this.next;

    if (ring === 0) {
      if (baseCx >= 0 && baseCx < cols && baseCy >= 0 && baseCy < rows) {
        let idx = heads[baseCy * cols + baseCx];
        while (idx !== -1) {
          visit(idx);
          idx = next[idx];
        }
      }
      return;
    }

    const minCx = baseCx - ring;
    const maxCx = baseCx + ring;
    const minCy = baseCy - ring;
    const maxCy = baseCy + ring;

    const visitCell = (cx: number, cy: number) => {
      if (cx < 0 || cx >= cols || cy < 0 || cy >= rows) return;
      let idx = heads[cy * cols + cx];
      while (idx !== -1) {
        visit(idx);
        idx = next[idx];
      }
    };

    for (let cx = minCx; cx <= maxCx; cx++) {
      visitCell(cx, minCy);
      visitCell(cx, maxCy);
    }
    for (let cy = minCy + 1; cy <= maxCy - 1; cy++) {
      visitCell(minCx, cy);
      visitCell(maxCx, cy);
    }
  }
}

function createSeededRandom(seedInit: number): () => number {
  let seed = seedInit;
  return () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
}

function triggerHapticTick(ms: number): void {
  try {
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
      navigator.vibrate(ms);
    }
  } catch {
    // Ignore on platforms that restrict Vibration API
  }
}

// Gentle full-backdrop containment so the minimal mesh spans edge-to-edge with whisper-soft perimeter feathering
function backdropMask(x: number, y: number): number {
  const edgeX = Math.min(x, LOGICAL_W - x);
  const edgeY = Math.min(y, LOGICAL_H - y);
  const fx = Math.max(0, Math.min(1, edgeX / 48));
  const fy = Math.max(0, Math.min(1, edgeY / 44));
  return 0.25 + 0.75 * fx * fy;
}

// Smooth rubber-band tether: near-1:1 near origin, asymptotic haptic resistance beyond softLimit
function applyElasticTether(dx: number, dy: number, softLimit = 68, maxLimit = 148): { dx: number; dy: number } {
  const dist = Math.hypot(dx, dy);
  if (dist <= 0.001) return { dx: 0, dy: 0 };
  if (dist <= softLimit * 0.55) return { dx, dy };
  const excess = dist - softLimit * 0.55;
  const headroom = maxLimit - softLimit * 0.55;
  const eased = softLimit * 0.55 + headroom * Math.tanh(excess / (headroom * 1.15));
  const ratio = eased / dist;
  return { dx: dx * ratio, dy: dy * ratio };
}

function buildNeuralGraph(): {
  nodes: NeuralNode[];
  edges: NeuralEdge[];
  adj: number[][];
  neighbors: number[][];
} {
  const rand = createSeededRandom(91374);
  const nodes: NeuralNode[] = [];
  const buildGrid = new SpatialGrid(LOGICAL_W, LOGICAL_H, SPATIAL_CELL_SIZE, 220);

  // 24 curated architectural anchor hubs spanning the entire 1440x810 studio plane edge-to-edge
  const curatedHubs: Array<[number, number, number]> = [
    [92, 118, 0.84],
    [296, 98, 0.86],
    [524, 112, 0.78],
    [764, 96, 0.76],
    [1018, 108, 0.82],
    [1264, 124, 0.86],
    [1392, 232, 0.76],
    [152, 286, 0.92],
    [382, 268, 0.90],
    [618, 284, 0.78],
    [868, 274, 0.80],
    [1124, 294, 0.88],
    [76, 448, 0.86],
    [274, 464, 0.94],
    [496, 452, 0.88],
    [734, 468, 0.76],
    [986, 458, 0.84],
    [1238, 448, 0.86],
    [1378, 594, 0.78],
    [168, 668, 0.88],
    [412, 682, 0.90],
    [668, 664, 0.78],
    [932, 678, 0.84],
    [1188, 692, 0.82],
  ];

  curatedHubs.forEach(([x, y, depth], i) => {
    const idx = nodes.length;
    nodes.push({
      bx: x,
      by: y,
      x,
      y,
      ox: 0,
      oy: 0,
      vx: 0,
      vy: 0,
      depth,
      radius: 1.75 + depth * 0.7,
      tier: 'hub',
      phase: i * 0.85 + rand() * 1.6,
      driftAmpX: 3.1 + rand() * 3.0,
      driftAmpY: 2.6 + rand() * 2.8,
      driftSpeed: 0.19 + rand() * 0.13,
      activation: i === 7 || i === 13 || i === 17 ? 0.3 : 0,
      hoverBoost: 0,
      grabBoost: 0,
      edgeFalloff: backdropMask(x, y),
      birthProgress: 1,
    });
    buildGrid.insert(idx, x, y);
  });

  // Dense, expansive full-bleed minimal mesh (168 nodes total across 1440x810)
  const targetTotal = 168;
  let guard = 0;
  while (nodes.length < targetTotal && guard < 4200) {
    guard++;
    const x = 16 + rand() * (LOGICAL_W - 32);
    const y = 18 + rand() * (LOGICAL_H - 36);

    let tooClose = false;
    buildGrid.queryRadius(x, y, 72, (i) => {
      if (tooClose) return;
      const dx = nodes[i].bx - x;
      const dy = nodes[i].by - y;
      const minD = nodes[i].tier === 'hub' ? 68 : 54;
      if (dx * dx + dy * dy < minD * minD) {
        tooClose = true;
      }
    });
    if (tooClose) continue;

    const isMid = nodes.length < 102;
    const depth = isMid ? 0.54 + rand() * 0.34 : 0.3 + rand() * 0.28;
    const idx = nodes.length;
    nodes.push({
      bx: x,
      by: y,
      x,
      y,
      ox: 0,
      oy: 0,
      vx: 0,
      vy: 0,
      depth,
      radius: isMid ? 1.1 + depth * 0.5 : 0.72 + depth * 0.38,
      tier: isMid ? 'mid' : 'fine',
      phase: rand() * Math.PI * 2,
      driftAmpX: (isMid ? 3.4 : 2.1) + rand() * 2.8,
      driftAmpY: (isMid ? 2.9 : 1.9) + rand() * 2.6,
      driftSpeed: 0.14 + rand() * 0.15,
      activation: 0,
      hoverBoost: 0,
      grabBoost: 0,
      edgeFalloff: backdropMask(x, y),
      birthProgress: 1,
    });
    buildGrid.insert(idx, x, y);
  }

  const edges: NeuralEdge[] = [];
  const edgeKeys = new Set<string>();
  const adj: number[][] = nodes.map(() => []);
  const neighbors: number[][] = nodes.map(() => []);

  function addEdge(a: number, b: number, primary: boolean): void {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const key = `${lo}:${hi}`;
    if (edgeKeys.has(key)) return;
    edgeKeys.add(key);

    const dx = nodes[b].bx - nodes[a].bx;
    const dy = nodes[b].by - nodes[a].by;
    const dist = Math.hypot(dx, dy);
    const bendSign = (lo + hi) % 2 === 0 ? 1 : -1;
    // Ultra-clean architectural minimal curvature
    const curve = bendSign * Math.min(16, dist * (0.036 + rand() * 0.058));
    const avgDepth = (nodes[a].depth + nodes[b].depth) * 0.5;
    const baseAlpha = (primary ? 0.44 : 0.25) * avgDepth;

    const idx = edges.length;
    edges.push({
      a: lo,
      b: hi,
      restLen: dist,
      curve,
      baseAlpha,
      primary,
      waveGlow: 0,
      growProgress: 1,
    });
    adj[lo].push(idx);
    adj[hi].push(idx);
    neighbors[lo].push(hi);
    neighbors[hi].push(lo);
  }

  // Use the spatial grid to synthesize an expansive, intricately interconnected minimal lattice
  const connectRadius = 172;
  const connectRadiusSq = connectRadius * connectRadius;
  for (let i = 0; i < nodes.length; i++) {
    const ni = nodes[i];
    const dists: Array<{ j: number; dSq: number }> = [];
    buildGrid.queryRadius(ni.bx, ni.by, connectRadius, (j) => {
      if (i === j) return;
      const dx = nodes[j].bx - ni.bx;
      const dy = nodes[j].by - ni.by;
      const dSq = dx * dx + dy * dy;
      if (dSq <= connectRadiusSq) {
        dists.push({ j, dSq });
      }
    });
    dists.sort((u, v) => u.dSq - v.dSq);
    const maxDeg = ni.tier === 'hub' ? 6 : ni.tier === 'mid' ? 4 : 3;
    let added = 0;
    for (let k = 0; k < dists.length && added < maxDeg; k++) {
      const target = dists[k].j;
      if (adj[target].length >= 6) continue;
      const isPrimary = ni.tier === 'hub' && (nodes[target].tier === 'hub' || added < 2);
      addEdge(i, target, isPrimary);
      added++;
    }
  }

  // Long architectural spanning threads weaving left, center, and right studio zones into one continuous mesh
  const skipPairs: Array<[number, number]> = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [0, 7],
    [7, 8],
    [8, 9],
    [9, 10],
    [10, 11],
    [11, 6],
    [7, 12],
    [12, 13],
    [13, 14],
    [14, 15],
    [15, 16],
    [16, 17],
    [17, 18],
    [13, 19],
    [19, 20],
    [20, 21],
    [21, 22],
    [22, 23],
    [23, 18],
    [8, 14],
    [10, 16],
  ];
  skipPairs.forEach(([a, b]) => {
    if (a < nodes.length && b < nodes.length) {
      addEdge(a, b, true);
    }
  });

  return { nodes, edges, adj, neighbors };
}

function initHeroNeuralField(): void {
  const container = document.getElementById('heroNeuralField');
  const stageEl = document.getElementById('stage');
  const canvasEl = document.getElementById('heroNeuralCanvas') as HTMLCanvasElement | null;
  if (!container || !canvasEl) return;

  const rawCtx = canvasEl.getContext('2d', { alpha: true });
  if (!rawCtx) return;
  const ctx: CanvasRenderingContext2D = rawCtx;

  const canvas: HTMLCanvasElement = canvasEl;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const { nodes, edges, adj, neighbors } = buildNeuralGraph();
  const spatialGrid = new SpatialGrid(
    LOGICAL_W,
    LOGICAL_H,
    SPATIAL_CELL_SIZE,
    nodes.length + MAX_DYNAMIC_NODES + 16
  );
  spatialGrid.rebuild(nodes);

  // Preallocated scratch typed arrays & draw-batch buckets for zero-GC 60fps frames
  let scratchCap = nodes.length + MAX_DYNAMIC_NODES + 16;
  let anchorsX = new Float32Array(scratchCap);
  let anchorsY = new Float32Array(scratchCap);
  let magStamp = new Uint32Array(scratchCap);
  let magHover = new Float32Array(scratchCap);
  let magPullX = new Float32Array(scratchCap);
  let magPullY = new Float32Array(scratchCap);
  let frameStamp = 0;

  const qEdgeBuckets: [number[], number[], number[]] = [[], [], []];
  const activeEdges: number[] = [];
  const qNodeBuckets: [number[], number[], number[]] = [[], [], []];
  const qHubRings: number[] = [];
  const activeNodes: number[] = [];
  const ptrNearNodes: Array<{ idx: number; d: number; w: number }> = [];

  function ensureScratchCapacity(count: number): void {
    if (count <= scratchCap) return;
    scratchCap = Math.max(scratchCap * 2, count + 32);
    anchorsX = new Float32Array(scratchCap);
    anchorsY = new Float32Array(scratchCap);
    magStamp = new Uint32Array(scratchCap);
    magHover = new Float32Array(scratchCap);
    magPullX = new Float32Array(scratchCap);
    magPullY = new Float32Array(scratchCap);
  }

  const pulses: SynapticPulse[] = [];
  const ripples: RippleWave[] = [];
  const nodeRings: NodePulseRing[] = [];

  let isDarkTheme = document.body.classList.contains('theme-dark');
  let themeMix = isDarkTheme ? 1 : 0;
  let isActive = !document.body.classList.contains('is-chapter');

  // Pointer coordinates in logical 1440x810 space
  let pointerActive = false;
  let pointerX = -999;
  let pointerY = -999;
  let smoothPtrX = -999;
  let smoothPtrY = -999;

  // Interactive click-and-drag state with coupled elastic neighbor pull & release momentum
  let hoveredNodeIdx = -1;
  let draggedIdx = -1;
  let dragPointerId = -1;
  let dragStartPtrX = 0;
  let dragStartPtrY = 0;
  let dragMovedDist = 0;
  let dragGrabOffX = 0;
  let dragGrabOffY = 0;
  let dragLastPtrX = 0;
  let dragLastPtrY = 0;
  let dragLastTime = 0;
  let dragVelX = 0;
  let dragVelY = 0;
  let dragDetentBucket = 0;
  let dragHop1 = new Set<number>();
  let dragHop2 = new Set<number>();

  // Long-press empty-space node synthesis state
  const longPress: LongPressState = {
    active: false,
    pointerId: -1,
    x: 0,
    y: 0,
    startTime: 0,
    duration: LONG_PRESS_MS,
    spawned: false,
    previewTargets: [],
  };
  let userNodeCount = 0;
  let lastLongPressSpawnTs = 0;

  // Global hero parallax normalized [-1, 1]
  let parTargetX = 0;
  let parTargetY = 0;
  let parCurX = 0;
  let parCurY = 0;

  let elapsed = 0;
  let nextAmbientPulse = 1.1;
  let lastTs = 0;
  let rafId = 0;
  let dpr = 1;
  let viewScale = 1;
  let viewOffX = 0;
  let viewOffY = 0;

  function setCursorState(state: '' | 'grab' | 'grabbing'): void {
    if (!stageEl) return;
    if (!state) {
      delete stageEl.dataset.neuralCursor;
    } else if (stageEl.dataset.neuralCursor !== state) {
      stageEl.dataset.neuralCursor = state;
    }
  }

  function resize(): void {
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(1, rect.width || LOGICAL_W);
    const cssH = Math.max(1, rect.height || LOGICAL_H);
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    // Centered aspect-preserving cover transform so circles remain crisp across all screen ratios
    viewScale = Math.max(cssW / LOGICAL_W, cssH / LOGICAL_H);
    viewOffX = (cssW - LOGICAL_W * viewScale) * 0.5;
    viewOffY = (cssH - LOGICAL_H * viewScale) * 0.5;
    if (reducedMotion) {
      render(0);
    }
  }

  function clientToLogical(clientX: number, clientY: number): { x: number; y: number; inside: boolean } {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return { x: -999, y: -999, inside: false };
    }
    const localCssX = clientX - rect.left;
    const localCssY = clientY - rect.top;
    const s = Math.max(rect.width / LOGICAL_W, rect.height / LOGICAL_H);
    const ox = (rect.width - LOGICAL_W * s) * 0.5;
    const oy = (rect.height - LOGICAL_H * s) * 0.5;
    const x = (localCssX - ox) / s;
    const y = (localCssY - oy) / s;
    const inside = localCssX >= 0 && localCssX <= rect.width && localCssY >= 0 && localCssY <= rect.height;
    return { x, y, inside };
  }

  function hitTestNode(x: number, y: number): number {
    let bestIdx = -1;
    let bestScore = Infinity;
    spatialGrid.queryRadius(x, y, 34, (i) => {
      const n = nodes[i];
      if (n.edgeFalloff < 0.14) return;
      const hitRadius = n.tier === 'hub' ? 30 : n.tier === 'mid' ? 24 : 20;
      const dx = n.x - x;
      const dy = n.y - y;
      const dSq = dx * dx + dy * dy;
      if (dSq <= hitRadius * hitRadius) {
        const d = Math.sqrt(dSq);
        // Favor primary hubs slightly when two nodes overlap near the pointer
        const score = d - (n.tier === 'hub' ? 5 : 0);
        if (score < bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }
    });
    return bestIdx;
  }

  function launchPulseFromNode(nodeIdx: number, energy = 0.9, hopsLeft = 1): void {
    if (pulses.length >= 24) return;
    const incident = adj[nodeIdx];
    if (!incident || incident.length === 0) return;
    const edgeIdx = incident[Math.floor(Math.random() * incident.length)];
    const edge = edges[edgeIdx];
    pulses.push({
      edgeIdx,
      reverse: edge.b === nodeIdx,
      t: 0,
      speed: 0.45 + Math.random() * 0.28,
      energy,
      hopsLeft,
    });
  }

  function launchBurstFromNode(nodeIdx: number, count: number, energy: number): void {
    const incident = adj[nodeIdx];
    if (!incident || incident.length === 0) return;
    const total = Math.min(count, incident.length);
    for (let k = 0; k < total; k++) {
      if (pulses.length >= 36) break;
      const edgeIdx = incident[k];
      const edge = edges[edgeIdx];
      pulses.push({
        edgeIdx,
        reverse: edge.b === nodeIdx,
        t: 0,
        speed: 0.52 + Math.random() * 0.24,
        energy,
        hopsLeft: 1,
      });
    }
  }

  function spawnNodeRing(nodeIdx: number, maxRadius = 26, strength = 0.9): void {
    if (nodeRings.length >= 28) nodeRings.shift();
    nodeRings.push({
      nodeIdx,
      progress: 0,
      maxRadius,
      strength,
    });
  }

  // Fan out a deterministic multi-hop BFS activation wave from a node to all unvisited neighbors
  function dispatchActivationFanout(
    sourceIdx: number,
    energy: number,
    hopsLeft: number,
    visited: Set<number>
  ): void {
    const incident = adj[sourceIdx];
    if (!incident || incident.length === 0) return;

    for (let k = 0; k < incident.length; k++) {
      const edgeIdx = incident[k];
      const edge = edges[edgeIdx];
      const destIdx = edge.a === sourceIdx ? edge.b : edge.a;
      if (visited.has(destIdx)) continue;
      if (pulses.length >= 64) break;

      visited.add(destIdx);
      edge.waveGlow = Math.max(edge.waveGlow, 0.55 * energy);
      pulses.push({
        edgeIdx,
        reverse: edge.b === sourceIdx,
        t: 0,
        speed: 1.35 + Math.random() * 0.28,
        energy,
        hopsLeft,
        isActivationWave: true,
        waveVisited: visited,
      });
    }
  }

  function triggerNodeActivationWave(originIdx: number): void {
    const origin = nodes[originIdx];
    origin.activation = 1;
    spawnNodeRing(originIdx, origin.radius + 32, 1.0);
    triggerHapticTick(10);

    if (ripples.length < 6) {
      ripples.push({
        x: origin.x,
        y: origin.y,
        radius: origin.radius + 3,
        maxRadius: 158,
        strength: 0.78,
      });
    }

    const visited = new Set<number>([originIdx]);
    if (reducedMotion) {
      // Under reduced motion, softly highlight the clicked node and its direct neighbor connections
      const incident = adj[originIdx] || [];
      for (let k = 0; k < incident.length; k++) {
        const edge = edges[incident[k]];
        const destIdx = edge.a === originIdx ? edge.b : edge.a;
        edge.waveGlow = 0.85;
        nodes[destIdx].activation = Math.min(1, nodes[destIdx].activation + 0.78);
      }
    } else {
      // Propagate a 3-hop wave of light smoothly outward across connected neighbors
      dispatchActivationFanout(originIdx, 1.0, 2, visited);
    }

    ensureLoopRunning();
  }

  function triggerRippleAt(x: number, y: number, strength = 1.0): void {
    if (ripples.length < 6) {
      ripples.push({
        x,
        y,
        radius: 6,
        maxRadius: 185 + strength * 65,
        strength,
      });
    }

    const near: Array<{ idx: number; dSq: number }> = [];
    const rMax = 175;
    const rMaxSq = rMax * rMax;
    spatialGrid.queryRadius(x, y, rMax, (i) => {
      const dx = nodes[i].x - x;
      const dy = nodes[i].y - y;
      const dSq = dx * dx + dy * dy;
      if (dSq < rMaxSq) near.push({ idx: i, dSq });
    });
    near.sort((a, b) => a.dSq - b.dSq);
    const burstCount = Math.min(3, near.length);
    for (let k = 0; k < burstCount; k++) {
      const idx = near[k].idx;
      nodes[idx].activation = Math.min(1, nodes[idx].activation + 0.72 * strength);
      if (!reducedMotion) {
        launchPulseFromNode(idx, 0.85 * strength, 1);
      }
    }

    if (reducedMotion) {
      render(0);
    }
  }

  // Exact k-nearest-neighbor search using expanding Chebyshev spatial grid rings
  function findNearestNodes(x: number, y: number, count = 3, excludeIdx = -1): number[] {
    const baseCx = Math.max(0, Math.min(spatialGrid.cols - 1, Math.floor(x * spatialGrid.invCellSize)));
    const baseCy = Math.max(0, Math.min(spatialGrid.rows - 1, Math.floor(y * spatialGrid.invCellSize)));
    const maxRing = Math.max(
      baseCx,
      spatialGrid.cols - 1 - baseCx,
      baseCy,
      spatialGrid.rows - 1 - baseCy
    );

    const best: Array<{ idx: number; distSq: number }> = [];
    const insertCandidate = (idx: number) => {
      if (idx === excludeIdx) return;
      const n = nodes[idx];
      if (n.edgeFalloff < 0.12) return;
      const dx = n.x - x;
      const dy = n.y - y;
      const distSq = dx * dx + dy * dy;

      if (best.length < count) {
        best.push({ idx, distSq });
        best.sort((u, v) => u.distSq - v.distSq);
      } else if (distSq < best[count - 1].distSq) {
        best[count - 1].idx = idx;
        best[count - 1].distSq = distSq;
        best.sort((u, v) => u.distSq - v.distSq);
      }
    };

    for (let ring = 0; ring <= maxRing; ring++) {
      spatialGrid.visitCellRing(baseCx, baseCy, ring, insertCandidate);
      if (best.length >= count && ring >= 1) {
        const minNextRingDist = ring * spatialGrid.cellSize;
        if (best[count - 1].distSq <= minNextRingDist * minNextRingDist) {
          break;
        }
      }
    }

    const out: number[] = new Array(best.length);
    for (let k = 0; k < best.length; k++) {
      out[k] = best[k].idx;
    }
    return out;
  }

  function startLongPress(pointerId: number, x: number, y: number): void {
    const clampedX = Math.max(18, Math.min(LOGICAL_W - 18, x));
    const clampedY = Math.max(18, Math.min(LOGICAL_H - 18, y));
    if (userNodeCount >= MAX_DYNAMIC_NODES) {
      triggerRippleAt(clampedX, clampedY, 0.85);
      return;
    }
    longPress.active = true;
    longPress.pointerId = pointerId;
    longPress.x = clampedX;
    longPress.y = clampedY;
    longPress.startTime = performance.now();
    longPress.duration = LONG_PRESS_MS;
    longPress.spawned = false;
    longPress.previewTargets = findNearestNodes(clampedX, clampedY, 3);
    ensureLoopRunning();
  }

  function cancelLongPress(emitQuickRipple: boolean): void {
    if (!longPress.active) return;
    const x = longPress.x;
    const y = longPress.y;
    const wasSpawned = longPress.spawned;
    longPress.active = false;
    longPress.pointerId = -1;
    longPress.spawned = false;
    longPress.previewTargets = [];
    if (emitQuickRipple && !wasSpawned) {
      triggerRippleAt(x, y, 0.9);
    }
  }

  function spawnNeuralNodeAt(x: number, y: number): void {
    if (userNodeCount >= MAX_DYNAMIC_NODES) return;
    userNodeCount++;
    lastLongPressSpawnTs = performance.now();

    const isHub = userNodeCount % 3 === 0;
    const depth = 0.72 + ((userNodeCount * 0.13) % 0.18);
    // Compensate for current parallax offset so the newly synthesized node locks directly under the cursor
    const pxOff = -parCurX * 14 * depth;
    const pyOff = -parCurY * 9 * depth;
    const bx = x - pxOff;
    const by = y - pyOff;

    const newIdx = nodes.length;
    const newNode: NeuralNode = {
      bx,
      by,
      x,
      y,
      ox: 0,
      oy: 0,
      vx: 0,
      vy: 0,
      depth,
      radius: isHub ? 2.0 + depth * 0.85 : 1.45 + depth * 0.65,
      tier: isHub ? 'hub' : 'mid',
      phase: (newIdx * 1.37) % (Math.PI * 2),
      driftAmpX: 2.8 + (newIdx % 4) * 0.65,
      driftAmpY: 2.6 + (newIdx % 3) * 0.7,
      driftSpeed: 0.18 + (newIdx % 5) * 0.025,
      activation: 0.95,
      hoverBoost: 0.55,
      grabBoost: 0,
      edgeFalloff: Math.max(0.55, backdropMask(x, y)),
      birthProgress: reducedMotion ? 1 : 0,
    };

    nodes.push(newNode);
    adj.push([]);
    neighbors.push([]);
    ensureScratchCapacity(nodes.length);
    spatialGrid.insert(newIdx, x, y);

    const nearest = findNearestNodes(x, y, 3, newIdx);
    for (let k = 0; k < nearest.length; k++) {
      const nbIdx = nearest[k];
      const nb = nodes[nbIdx];
      const lo = Math.min(nbIdx, newIdx);
      const hi = Math.max(nbIdx, newIdx);
      const dist = Math.hypot(nb.x - x, nb.y - y);
      const bendSign = (lo + hi + k) % 2 === 0 ? 1 : -1;
      const curve = bendSign * Math.min(18, dist * (0.045 + ((lo + hi) % 5) * 0.015));
      const avgDepth = (nb.depth + depth) * 0.5;

      const edgeIdx = edges.length;
      edges.push({
        a: lo,
        b: hi,
        restLen: dist,
        curve,
        baseAlpha: 0.42 * avgDepth,
        primary: true,
        waveGlow: 0.85,
        growProgress: reducedMotion ? 1 : 0,
        growFromB: hi === newIdx,
      });
      adj[lo].push(edgeIdx);
      adj[hi].push(edgeIdx);
      neighbors[lo].push(hi);
      neighbors[hi].push(lo);

      nb.activation = Math.min(1, nb.activation + 0.45);
    }

    triggerHapticTick(14);
    spawnNodeRing(newIdx, newNode.radius + 32, 0.9);
    if (ripples.length < 6) {
      ripples.push({
        x,
        y,
        radius: newNode.radius + 3,
        maxRadius: 148,
        strength: 0.68,
      });
    }

    if (!reducedMotion) {
      dispatchActivationFanout(newIdx, 0.9, 1, new Set<number>([newIdx]));
    }

    hoveredNodeIdx = newIdx;
    setCursorState('grab');
    ensureLoopRunning();
  }

  function computeDragNeighborhood(rootIdx: number): void {
    dragHop1.clear();
    dragHop2.clear();
    const first = neighbors[rootIdx] || [];
    for (let i = 0; i < first.length; i++) {
      dragHop1.add(first[i]);
    }
    dragHop1.forEach((n1) => {
      const second = neighbors[n1] || [];
      for (let j = 0; j < second.length; j++) {
        const n2 = second[j];
        if (n2 !== rootIdx && !dragHop1.has(n2)) {
          dragHop2.add(n2);
        }
      }
    });
  }

  function startDrag(idx: number, pointerId: number, x: number, y: number): void {
    const n = nodes[idx];
    draggedIdx = idx;
    dragPointerId = pointerId;
    hoveredNodeIdx = idx;
    dragStartPtrX = x;
    dragStartPtrY = y;
    dragMovedDist = 0;
    dragGrabOffX = x - n.x;
    dragGrabOffY = y - n.y;
    dragLastPtrX = x;
    dragLastPtrY = y;
    dragLastTime = performance.now();
    dragVelX = 0;
    dragVelY = 0;
    dragDetentBucket = 0;
    computeDragNeighborhood(idx);

    n.activation = 1;
    setCursorState('grabbing');
    triggerHapticTick(7);
    spawnNodeRing(idx, n.radius + 18, 0.55);
    ensureLoopRunning();
  }

  function releaseDrag(): void {
    if (draggedIdx < 0) return;
    const idx = draggedIdx;
    const n = nodes[idx];
    const wasCleanClick = dragMovedDist <= 8;
    const stretchDist = Math.hypot(n.ox, n.oy);
    const stretchNorm = Math.min(1, stretchDist / 95);

    if (wasCleanClick) {
      // Clean click on a specific node: fire a full multi-hop network activation wave of light
      n.vx = 0;
      n.vy = 0;
      triggerNodeActivationWave(idx);
    } else {
      // Elastic drag release: impart damped momentum recoil & stretch-scaled synaptic cascade
      const maxThrow = 420;
      const throwVx = Math.max(-maxThrow, Math.min(maxThrow, dragVelX * 0.24));
      const throwVy = Math.max(-maxThrow, Math.min(maxThrow, dragVelY * 0.24));
      n.vx += throwVx;
      n.vy += throwVy;

      dragHop1.forEach((nbIdx) => {
        nodes[nbIdx].vx += throwVx * 0.32;
        nodes[nbIdx].vy += throwVy * 0.32;
        nodes[nbIdx].activation = Math.min(1, nodes[nbIdx].activation + 0.35 + stretchNorm * 0.45);
      });

      n.activation = Math.min(1, 0.7 + stretchNorm * 0.3);
      if (stretchNorm > 0.14) {
        if (ripples.length < 6) {
          ripples.push({
            x: n.x,
            y: n.y,
            radius: n.radius + 5,
            maxRadius: 135 + stretchNorm * 115,
            strength: 0.55 + stretchNorm * 0.65,
          });
        }
        launchBurstFromNode(idx, 3, 0.72 + stretchNorm * 0.28);
        triggerHapticTick(6);
      }
    }

    draggedIdx = -1;
    dragPointerId = -1;
    dragMovedDist = 0;
    dragHop1.clear();
    dragHop2.clear();

    hoveredNodeIdx = pointerActive ? hitTestNode(pointerX, pointerY) : -1;
    setCursorState(hoveredNodeIdx >= 0 ? 'grab' : '');
    ensureLoopRunning();
  }

  // Helper to evaluate a point along an edge's organic quadratic curve (straightens when stretched taut)
  function edgeControlPoint(edge: NeuralEdge, strain = 0): { cx: number; cy: number } {
    const a = nodes[edge.a];
    const b = nodes[edge.b];
    const mx = (a.x + b.x) * 0.5;
    const my = (a.y + b.y) * 0.5;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const effectiveCurve = edge.curve * (1 - strain * 0.72);
    return {
      cx: mx + nx * effectiveCurve,
      cy: my + ny * effectiveCurve,
    };
  }

  function quadPoint(
    ax: number,
    ay: number,
    cx: number,
    cy: number,
    bx: number,
    by: number,
    t: number
  ): { x: number; y: number } {
    const u = 1 - t;
    return {
      x: u * u * ax + 2 * u * t * cx + t * t * bx,
      y: u * u * ay + 2 * u * t * cy + t * t * by,
    };
  }

  function lerp(a: number, b: number, t: number): number {
    return a + (b - a) * t;
  }

  function hasActivePhysics(): boolean {
    if (
      draggedIdx >= 0 ||
      longPress.active ||
      ripples.length > 0 ||
      pulses.length > 0 ||
      nodeRings.length > 0
    ) {
      return true;
    }
    for (let i = 0; i < edges.length; i++) {
      if (edges[i].waveGlow > 0.015 || edges[i].growProgress < 0.999) return true;
    }
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (
        Math.abs(n.ox) > 0.15 ||
        Math.abs(n.oy) > 0.15 ||
        Math.abs(n.vx) > 0.4 ||
        Math.abs(n.vy) > 0.4 ||
        n.activation > 0.02 ||
        n.grabBoost > 0.02 ||
        n.birthProgress < 0.999
      ) {
        return true;
      }
    }
    return false;
  }

  function render(dt: number): void {
    elapsed += dt;
    const damp = (cur: number, tgt: number, lambda: number) =>
      dt > 0 ? cur + (tgt - cur) * (1 - Math.exp(-lambda * dt)) : tgt;

    const targetTheme = isDarkTheme ? 1 : 0;
    themeMix = damp(themeMix, targetTheme, 6.0);
    parCurX = damp(parCurX, parTargetX, 5.2);
    parCurY = damp(parCurY, parTargetY, 5.2);

    if (pointerActive) {
      if (smoothPtrX < -500) {
        smoothPtrX = pointerX;
        smoothPtrY = pointerY;
      } else {
        const ptrLambda = draggedIdx >= 0 ? 28.0 : 12.0;
        smoothPtrX = damp(smoothPtrX, pointerX, ptrLambda);
        smoothPtrY = damp(smoothPtrY, pointerY, ptrLambda);
      }
    }

    // Advance long-press synthesis charge and spawn node once threshold completes
    let longPressProgress = 0;
    if (longPress.active) {
      longPressProgress = Math.min(
        1,
        Math.max(0, (performance.now() - longPress.startTime) / longPress.duration)
      );
      longPress.previewTargets = findNearestNodes(longPress.x, longPress.y, 3);
      if (longPressProgress >= 1 && !longPress.spawned) {
        const sx = longPress.x;
        const sy = longPress.y;
        longPress.spawned = true;
        longPress.active = false;
        longPress.pointerId = -1;
        longPress.previewTargets = [];
        longPressProgress = 0;
        spawnNeuralNodeAt(sx, sy);
      }
    }

    // Precompute dragged node's live displacement for coupled elastic neighbor pull
    const draggedOx = draggedIdx >= 0 ? nodes[draggedIdx].ox : 0;
    const draggedOy = draggedIdx >= 0 ? nodes[draggedIdx].oy : 0;

    // 1. Spatial-grid-accelerated magnetic cursor field (queries only nearby grid cells)
    const interactRadius = 172;
    const interactRadiusSq = interactRadius * interactRadius;
    ptrNearNodes.length = 0;
    frameStamp = (frameStamp + 1) >>> 0;
    if (frameStamp === 0) {
      magStamp.fill(0);
      frameStamp = 1;
    }

    if (pointerActive && smoothPtrX > -400 && draggedIdx < 0) {
      spatialGrid.queryRadius(smoothPtrX, smoothPtrY, interactRadius + 24, (i) => {
        const n = nodes[i];
        const dx = smoothPtrX - n.x;
        const dy = smoothPtrY - n.y;
        const distSq = dx * dx + dy * dy;
        if (distSq < interactRadiusSq) {
          const dist = Math.sqrt(distSq);
          const prox = 1 - dist / interactRadius;
          const easeProx = prox * prox;
          const pull = Math.min(18, dist * 0.14) * easeProx * n.depth;
          const invD = dist > 0.001 ? 1 / dist : 0;
          magStamp[i] = frameStamp;
          magHover[i] = easeProx;
          magPullX[i] = dx * invD * pull;
          magPullY[i] = dy * invD * pull;
          if (dist < 148) {
            ptrNearNodes.push({ idx: i, d: dist, w: easeProx });
          }
        }
      });
    }

    // 1b. Update node kinematics (ambient float + parallax + magnetic hover + haptic 2nd-order spring drag)
    ensureScratchCapacity(nodes.length);
    const subSteps = dt > 0 ? 2 : 0;
    const subDt = subSteps > 0 ? dt / subSteps : 0;

    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (n.birthProgress < 1) {
        n.birthProgress = reducedMotion ? 1 : Math.min(1, n.birthProgress + dt * 2.5);
      }
      const driftScale = n.birthProgress;
      const driftX = reducedMotion ? 0 : Math.sin(elapsed * n.driftSpeed + n.phase) * n.driftAmpX * driftScale;
      const driftY = reducedMotion
        ? 0
        : Math.cos(elapsed * n.driftSpeed * 0.86 + n.phase * 1.3) * n.driftAmpY * driftScale;

      const pxOff = -parCurX * 14 * n.depth;
      const pyOff = -parCurY * 9 * n.depth;

      let anchorX = n.bx + driftX + pxOff;
      let anchorY = n.by + driftY + pyOff;
      let targetHover = 0;

      if (magStamp[i] === frameStamp) {
        anchorX += magPullX[i];
        anchorY += magPullY[i];
        targetHover = magHover[i];
      }

      anchorsX[i] = anchorX;
      anchorsY[i] = anchorY;

      // Determine spring equilibrium offset (targetOx, targetOy) & spring stiffness/damping
      let targetOx = 0;
      let targetOy = 0;
      let stiffness = 82; // Architectural underdamped rebound spring
      let damping = 7.2;

      if (i === draggedIdx) {
        const rawDx = pointerX - dragGrabOffX - anchorX;
        const rawDy = pointerY - dragGrabOffY - anchorY;
        const tethered = applyElasticTether(rawDx, rawDy, 68, 148);
        targetOx = tethered.dx;
        targetOy = tethered.dy;
        stiffness = 260;
        damping = 26;
        targetHover = 1;

        // Fire quiet haptic synaptic spark as node crosses stretch tension detents
        const stretchNow = Math.hypot(tethered.dx, tethered.dy);
        const bucket = Math.floor(stretchNow / 30);
        if (bucket > dragDetentBucket && bucket <= 4) {
          dragDetentBucket = bucket;
          launchPulseFromNode(i, 0.78, 1);
          triggerHapticTick(4);
        } else if (bucket < dragDetentBucket) {
          dragDetentBucket = bucket;
        }
      } else if (draggedIdx >= 0 && dragHop1.has(i)) {
        // Direct connected neighbors stretch elastically toward the pulled node
        targetOx = draggedOx * 0.42;
        targetOy = draggedOy * 0.42;
        stiffness = 118;
        damping = 11.5;
        targetHover = Math.max(targetHover, 0.55);
      } else if (draggedIdx >= 0 && dragHop2.has(i)) {
        // 2-hop neighbors subtly lean into the elastic tension wave
        targetOx = draggedOx * 0.16;
        targetOy = draggedOy * 0.16;
        stiffness = 95;
        damping = 9.5;
      }

      if (subSteps > 0) {
        for (let s = 0; s < subSteps; s++) {
          const ax = (targetOx - n.ox) * stiffness - n.vx * damping;
          const ay = (targetOy - n.oy) * stiffness - n.vy * damping;
          n.vx += ax * subDt;
          n.vy += ay * subDt;
          n.ox += n.vx * subDt;
          n.oy += n.vy * subDt;
        }
        // Clamp micro-noise when settled
        if (
          draggedIdx < 0 &&
          Math.abs(n.ox) < 0.04 &&
          Math.abs(n.oy) < 0.04 &&
          Math.abs(n.vx) < 0.08 &&
          Math.abs(n.vy) < 0.08
        ) {
          n.ox = 0;
          n.oy = 0;
          n.vx = 0;
          n.vy = 0;
        }
      } else {
        n.ox = targetOx;
        n.oy = targetOy;
      }

      n.x = anchorX + n.ox;
      n.y = anchorY + n.oy;

      const targetGrab = i === draggedIdx ? 1 : i === hoveredNodeIdx ? 0.65 : 0;
      if (dt > 0) {
        n.hoverBoost = damp(n.hoverBoost, targetHover, 8.0);
        n.grabBoost = damp(n.grabBoost, targetGrab, 12.0);
        n.activation = Math.max(0, n.activation - dt * 0.44);
      } else {
        n.hoverBoost = targetHover;
        n.grabBoost = targetGrab;
      }
    }

    // Rebuild flat spatial hash grid with updated frame positions in O(N)
    spatialGrid.rebuild(nodes);

    // 2. Advance expanding ripple waves using annular spatial-grid ring queries
    for (let r = ripples.length - 1; r >= 0; r--) {
      const rw = ripples[r];
      rw.radius += dt * 235;
      const fade = 1 - rw.radius / rw.maxRadius;
      if (fade <= 0) {
        ripples.splice(r, 1);
        continue;
      }
      const bandInner = Math.max(0, rw.radius - 22);
      const bandOuter = rw.radius + 22;
      spatialGrid.queryRing(rw.x, rw.y, bandInner, bandOuter, (i) => {
        const d = Math.hypot(nodes[i].x - rw.x, nodes[i].y - rw.y);
        if (Math.abs(d - rw.radius) < 22) {
          nodes[i].activation = Math.min(1, nodes[i].activation + fade * 0.24 * rw.strength);
        }
      });
    }

    // 3. Spawn calm, whisper-light ambient synaptic pulses periodically across the 24 backdrop hubs
    if (!reducedMotion && draggedIdx < 0 && elapsed >= nextAmbientPulse) {
      const hubIdx = Math.floor(Math.random() * HUB_COUNT);
      nodes[hubIdx].activation = Math.max(nodes[hubIdx].activation, 0.34);
      launchPulseFromNode(hubIdx, 0.48, 1);
      nextAmbientPulse = elapsed + 1.85 + Math.random() * 1.45;
    }

    // 4. Decay edge wave afterglow, advance dynamic edge growth & concentric node activation rings
    for (let i = 0; i < edges.length; i++) {
      if (edges[i].waveGlow > 0) {
        edges[i].waveGlow = Math.max(0, edges[i].waveGlow - dt * 0.92);
      }
      if (edges[i].growProgress < 1) {
        edges[i].growProgress = reducedMotion ? 1 : Math.min(1, edges[i].growProgress + dt * 3.0);
      }
    }

    for (let r = nodeRings.length - 1; r >= 0; r--) {
      nodeRings[r].progress += dt * 1.65;
      if (nodeRings[r].progress >= 1) {
        nodeRings.splice(r, 1);
      }
    }

    // 5. Advance travelling synaptic pulses & multi-hop BFS activation waves
    for (let p = pulses.length - 1; p >= 0; p--) {
      const pulse = pulses[p];
      const edge = edges[pulse.edgeIdx];
      pulse.t += dt * pulse.speed;

      if (pulse.isActivationWave) {
        edge.waveGlow = Math.max(edge.waveGlow, pulse.energy * 0.88);
      }

      if (pulse.t >= 1) {
        const destIdx = pulse.reverse ? edge.a : edge.b;
        if (pulse.isActivationWave) {
          nodes[destIdx].activation = Math.min(1, nodes[destIdx].activation + 0.86 * pulse.energy);
          spawnNodeRing(destIdx, nodes[destIdx].radius + 20 + pulse.energy * 10, pulse.energy * 0.9);
          if (pulse.hopsLeft > 0 && pulse.waveVisited) {
            dispatchActivationFanout(
              destIdx,
              pulse.energy * 0.76,
              pulse.hopsLeft - 1,
              pulse.waveVisited
            );
          }
        } else {
          nodes[destIdx].activation = Math.min(1, nodes[destIdx].activation + 0.62 * pulse.energy);
          if (pulse.hopsLeft > 0 && Math.random() < 0.55) {
            launchPulseFromNode(destIdx, pulse.energy * 0.72, pulse.hopsLeft - 1);
          }
        }
        pulses.splice(p, 1);
      }
    }

    // =========================================================================
    // RENDER — ULTRA-LIGHT, SUPER-TRANSPARENT FULL-BACKDROP MINIMAL NEURAL MESH
    // =========================================================================
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(dpr * viewScale, 0, 0, dpr * viewScale, dpr * viewOffX, dpr * viewOffY);

    const lineR = Math.round(lerp(56, 168, themeMix));
    const lineG = Math.round(lerp(66, 186, themeMix));
    const lineB = Math.round(lerp(88, 222, themeMix));

    const accR = Math.round(lerp(58, 114, themeMix));
    const accG = Math.round(lerp(94, 158, themeMix));
    const accB = Math.round(lerp(214, 255, themeMix));

    const nodeR = Math.round(lerp(48, 188, themeMix));
    const nodeG = Math.round(lerp(58, 204, themeMix));
    const nodeB = Math.round(lerp(78, 234, themeMix));

    // A. Barely-there atmospheric whisper across the full studio field
    const ambGrad = ctx.createRadialGradient(720, 405, 60, 720, 405, 760);
    ambGrad.addColorStop(0, `rgba(${accR},${accG},${accB},${lerp(0.012, 0.024, themeMix).toFixed(3)})`);
    ambGrad.addColorStop(0.65, `rgba(${accR},${accG},${accB},${lerp(0.004, 0.009, themeMix).toFixed(3)})`);
    ambGrad.addColorStop(1, `rgba(${accR},${accG},${accB},0)`);
    ctx.fillStyle = ambGrad;
    ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);

    // B. Whisper-soft expanding ripple rings
    for (let r = 0; r < ripples.length; r++) {
      const rw = ripples[r];
      const fade = 1 - rw.radius / rw.maxRadius;
      const alpha = fade * fade * lerp(0.075, 0.125, themeMix) * rw.strength;
      ctx.beginPath();
      ctx.arc(rw.x, rw.y, rw.radius, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${accR},${accG},${accB},${alpha.toFixed(3)})`;
      ctx.lineWidth = 0.75;
      ctx.stroke();
    }

    // C. Faint elastic anchor tether when a node is actively pulled from its home position
    if (draggedIdx >= 0) {
      const dn = nodes[draggedIdx];
      const homeX = anchorsX[draggedIdx];
      const homeY = anchorsY[draggedIdx];
      const pullDist = Math.hypot(dn.x - homeX, dn.y - homeY);
      if (pullDist > 6) {
        const pullNorm = Math.min(1, pullDist / 110);
        ctx.save();
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(homeX, homeY);
        ctx.lineTo(dn.x, dn.y);
        ctx.strokeStyle = `rgba(${accR},${accG},${accB},${(0.1 + pullNorm * 0.16).toFixed(3)})`;
        ctx.lineWidth = 0.7;
        ctx.stroke();
        ctx.restore();

        // Small resting origin anchor mark
        ctx.beginPath();
        ctx.arc(homeX, homeY, 1.8, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(${accR},${accG},${accB},${(0.16 + pullNorm * 0.16).toFixed(3)})`;
        ctx.lineWidth = 0.7;
        ctx.stroke();
      }
    }

    // D. Ultra-delicate minimal hairline mesh edges (batched into 3 quiescent draw calls + dynamic active pass)
    ctx.lineCap = 'round';
    qEdgeBuckets[0].length = 0;
    qEdgeBuckets[1].length = 0;
    qEdgeBuckets[2].length = 0;
    activeEdges.length = 0;

    for (let i = 0; i < edges.length; i++) {
      const edge = edges[i];
      const a = nodes[edge.a];
      const b = nodes[edge.b];
      const isDirectlyPulled =
        draggedIdx >= 0 && (edge.a === draggedIdx || edge.b === draggedIdx);

      if (
        edge.growProgress < 0.999 ||
        edge.waveGlow > 0.015 ||
        isDirectlyPulled ||
        a.hoverBoost > 0.02 ||
        b.hoverBoost > 0.02 ||
        a.activation > 0.02 ||
        b.activation > 0.02 ||
        Math.abs(a.ox) > 0.4 ||
        Math.abs(a.oy) > 0.4 ||
        Math.abs(b.ox) > 0.4 ||
        Math.abs(b.oy) > 0.4
      ) {
        activeEdges.push(i);
      } else {
        const bucket = edge.primary ? 2 : edge.baseAlpha >= 0.145 ? 1 : 0;
        qEdgeBuckets[bucket].push(i);
      }
    }

    // Batched pass for ~90%+ quiescent edges: ultra-light, super-transparent hairline lattice in 3 draw calls
    const qEdgeOpacities = [
      lerp(0.032, 0.044, themeMix),
      lerp(0.052, 0.068, themeMix),
      lerp(0.076, 0.098, themeMix),
    ];
    const qEdgeWidths = [0.42, 0.52, 0.66];

    for (let bIdx = 0; bIdx < 3; bIdx++) {
      const bucket = qEdgeBuckets[bIdx];
      if (bucket.length === 0) continue;
      ctx.beginPath();
      for (let k = 0; k < bucket.length; k++) {
        const edge = edges[bucket[k]];
        const a = nodes[edge.a];
        const b = nodes[edge.b];
        const mx = (a.x + b.x) * 0.5;
        const my = (a.y + b.y) * 0.5;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const len = Math.hypot(dx, dy) || 1;
        const cx = mx - (dy / len) * edge.curve;
        const cy = my + (dx / len) * edge.curve;
        ctx.moveTo(a.x, a.y);
        ctx.quadraticCurveTo(cx, cy, b.x, b.y);
      }
      ctx.strokeStyle = `rgba(${lineR},${lineG},${lineB},${qEdgeOpacities[bIdx].toFixed(3)})`;
      ctx.lineWidth = qEdgeWidths[bIdx];
      ctx.stroke();
    }

    // Per-edge dynamic pass strictly for active, hovered, dragged, pulsed, or growing connections
    for (let k = 0; k < activeEdges.length; k++) {
      const edge = edges[activeEdges[k]];
      const a = nodes[edge.a];
      const b = nodes[edge.b];
      const mask =
        Math.min(a.edgeFalloff, b.edgeFalloff) * 0.55 +
        Math.max(a.edgeFalloff, b.edgeFalloff) * 0.45;

      const curLen = Math.hypot(b.x - a.x, b.y - a.y);
      const strain = Math.max(0, Math.min(1, Math.abs(curLen - edge.restLen) / 68));
      const isDirectlyPulled =
        draggedIdx >= 0 && (edge.a === draggedIdx || edge.b === draggedIdx);

      const excitement = Math.min(
        1,
        Math.max(a.hoverBoost, b.hoverBoost) * 0.75 +
          (a.activation + b.activation) * 0.38 +
          strain * 0.72 +
          edge.waveGlow * 0.92 +
          (isDirectlyPulled ? 0.3 : 0)
      );

      const { cx, cy } = edgeControlPoint(edge, strain);

      const baseOp = edge.baseAlpha * mask * lerp(0.1, 0.13, themeMix);
      const rCol = Math.round(lerp(lineR, accR, excitement));
      const gCol = Math.round(lerp(lineG, accG, excitement));
      const bCol = Math.round(lerp(lineB, accB, excitement));
      const finalOp = Math.min(
        lerp(0.34, 0.44, themeMix),
        baseOp + excitement * mask * lerp(0.17, 0.23, themeMix) + edge.waveGlow * mask * 0.13
      );

      ctx.beginPath();
      if (edge.growProgress < 0.999) {
        // Exact De Casteljau quadratic Bezier subdivision so newly formed axons grow organically outward
        const gp = 1 - Math.pow(1 - edge.growProgress, 2.4);
        const startPt = edge.growFromB ? b : a;
        const endPt = edge.growFromB ? a : b;
        const ctrlX = startPt.x + (cx - startPt.x) * gp;
        const ctrlY = startPt.y + (cy - startPt.y) * gp;
        const tip = quadPoint(startPt.x, startPt.y, cx, cy, endPt.x, endPt.y, gp);
        ctx.moveTo(startPt.x, startPt.y);
        ctx.quadraticCurveTo(ctrlX, ctrlY, tip.x, tip.y);
        ctx.strokeStyle = `rgba(${rCol},${gCol},${bCol},${finalOp.toFixed(3)})`;
        ctx.lineWidth = (edge.primary ? 0.74 : 0.52) + excitement * 0.4 + edge.waveGlow * 0.42;
        ctx.stroke();

        // Delicate luminous growth tip as the axon extends toward its nearest neighbor
        if (gp > 0.04 && gp < 0.98) {
          ctx.beginPath();
          ctx.arc(tip.x, tip.y, 1.65, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${accR},${accG},${accB},${Math.min(0.52, finalOp + 0.2).toFixed(3)})`;
          ctx.fill();
        }
      } else {
        ctx.moveTo(a.x, a.y);
        ctx.quadraticCurveTo(cx, cy, b.x, b.y);
        ctx.strokeStyle = `rgba(${rCol},${gCol},${bCol},${finalOp.toFixed(3)})`;
        ctx.lineWidth = (edge.primary ? 0.68 : 0.46) + excitement * 0.36 + strain * 0.3 + edge.waveGlow * 0.42;
        ctx.stroke();
      }
    }

    // E. Whisper-faint dynamic pointer filaments (shown when gliding, hidden while dragging or charging synthesis)
    if (pointerActive && draggedIdx < 0 && !longPress.active && smoothPtrX > -400 && ptrNearNodes.length > 0) {
      ptrNearNodes.sort((u, v) => u.d - v.d);
      const count = Math.min(3, ptrNearNodes.length);
      for (let k = 0; k < count; k++) {
        const item = ptrNearNodes[k];
        const n = nodes[item.idx];
        const alpha = item.w * n.edgeFalloff * lerp(0.13, 0.18, themeMix);
        if (alpha < 0.008) continue;

        const mx = (n.x + smoothPtrX) * 0.5;
        const my = (n.y + smoothPtrY) * 0.5;
        const dx = smoothPtrX - n.x;
        const dy = smoothPtrY - n.y;
        const cpx = mx - dy * 0.05;
        const cpy = my + dx * 0.05;

        ctx.beginPath();
        ctx.moveTo(n.x, n.y);
        ctx.quadraticCurveTo(cpx, cpy, smoothPtrX, smoothPtrY);
        ctx.strokeStyle = `rgba(${accR},${accG},${accB},${alpha.toFixed(3)})`;
        ctx.lineWidth = 0.58;
        ctx.stroke();
      }

      const ptrMask = backdropMask(smoothPtrX, smoothPtrY);
      if (ptrMask > 0.08) {
        const haloR = 30;
        const pGrad = ctx.createRadialGradient(smoothPtrX, smoothPtrY, 1, smoothPtrX, smoothPtrY, haloR);
        pGrad.addColorStop(0, `rgba(${accR},${accG},${accB},${(ptrMask * lerp(0.055, 0.09, themeMix)).toFixed(3)})`);
        pGrad.addColorStop(1, `rgba(${accR},${accG},${accB},0)`);
        ctx.fillStyle = pGrad;
        ctx.beginPath();
        ctx.arc(smoothPtrX, smoothPtrY, haloR, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // E2. Swiss-editorial long-press node synthesis preview & charging reticle
    if (longPress.active && longPressProgress > 0.12) {
      const vis = Math.min(1, (longPressProgress - 0.12) / 0.18);
      const easeP = 1 - Math.pow(1 - longPressProgress, 2);
      const lx = longPress.x;
      const ly = longPress.y;

      // Delicate dashed preview axons reaching toward the 3 nearest nodes
      ctx.save();
      ctx.setLineDash([3, 4.5]);
      for (let k = 0; k < longPress.previewTargets.length; k++) {
        const nb = nodes[longPress.previewTargets[k]];
        const dx = nb.x - lx;
        const dy = nb.y - ly;
        const dist = Math.hypot(dx, dy) || 1;
        const bendSign = (longPress.previewTargets[k] + k) % 2 === 0 ? 1 : -1;
        const bend = bendSign * Math.min(16, dist * 0.06);
        const mx = (lx + nb.x) * 0.5 - (dy / dist) * bend;
        const my = (ly + nb.y) * 0.5 + (dx / dist) * bend;

        const reach = 0.28 + easeP * 0.72;
        const ctrlX = lx + (mx - lx) * reach;
        const ctrlY = ly + (my - ly) * reach;
        const tip = quadPoint(lx, ly, mx, my, nb.x, nb.y, reach);

        const lineAlpha = vis * (0.14 + longPressProgress * 0.24) * lerp(0.85, 1.0, themeMix);
        ctx.beginPath();
        ctx.moveTo(lx, ly);
        ctx.quadraticCurveTo(ctrlX, ctrlY, tip.x, tip.y);
        ctx.strokeStyle = `rgba(${accR},${accG},${accB},${lineAlpha.toFixed(3)})`;
        ctx.lineWidth = 0.75;
        ctx.stroke();

        // Subtle target acquisition ring on each of the 3 nearest candidate nodes
        ctx.save();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(nb.x, nb.y, nb.radius + 4.5 + (1 - easeP) * 3.5, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(${accR},${accG},${accB},${(vis * (0.16 + longPressProgress * 0.28)).toFixed(3)})`;
        ctx.lineWidth = 0.75;
        ctx.stroke();
        ctx.restore();
      }
      ctx.restore();

      // Soft cobalt condensation glow at synthesis point
      const chargeHaloR = 20 + easeP * 11;
      const cGrad = ctx.createRadialGradient(lx, ly, 1, lx, ly, chargeHaloR);
      cGrad.addColorStop(
        0,
        `rgba(${accR},${accG},${accB},${(vis * (0.09 + longPressProgress * 0.14) * lerp(0.85, 1.0, themeMix)).toFixed(3)})`
      );
      cGrad.addColorStop(1, `rgba(${accR},${accG},${accB},0)`);
      ctx.fillStyle = cGrad;
      ctx.beginPath();
      ctx.arc(lx, ly, chargeHaloR, 0, Math.PI * 2);
      ctx.fill();

      // Outer precision guide ring & sweeping progress arc
      const reticleR = 14.5 - easeP * 1.8;
      ctx.beginPath();
      ctx.arc(lx, ly, reticleR, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${lineR},${lineG},${lineB},${(vis * lerp(0.14, 0.2, themeMix)).toFixed(3)})`;
      ctx.lineWidth = 0.75;
      ctx.stroke();

      const startAng = -Math.PI * 0.5;
      const endAng = startAng + Math.PI * 2 * longPressProgress;
      ctx.beginPath();
      ctx.arc(lx, ly, reticleR, startAng, endAng);
      ctx.strokeStyle = `rgba(${accR},${accG},${accB},${(vis * lerp(0.5, 0.64, themeMix)).toFixed(3)})`;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Condensing inner neural seed
      const seedR = 1.2 + easeP * 1.6;
      ctx.beginPath();
      ctx.arc(lx, ly, seedR, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${accR},${accG},${accB},${(vis * (0.3 + longPressProgress * 0.36)).toFixed(3)})`;
      ctx.fill();
    }

    // F. Travelling translucent cobalt synaptic pulses & delicate activation light waves
    const tipR = Math.round(lerp(132, 224, themeMix));
    const tipG = Math.round(lerp(168, 236, themeMix));
    const tipB = 255;

    for (let p = 0; p < pulses.length; p++) {
      const pulse = pulses[p];
      const edge = edges[pulse.edgeIdx];
      const a = nodes[edge.a];
      const b = nodes[edge.b];
      const start = pulse.reverse ? b : a;
      const end = pulse.reverse ? a : b;
      const curLen = Math.hypot(b.x - a.x, b.y - a.y);
      const strain = Math.max(0, Math.min(1, Math.abs(curLen - edge.restLen) / 68));
      const { cx, cy } = edgeControlPoint(edge, strain);

      const isWave = Boolean(pulse.isActivationWave);
      const trailSpan = isWave ? 0.32 : 0.16;
      const headT = Math.min(1, pulse.t);
      const tailT = Math.max(0, headT - trailSpan);
      const pt = quadPoint(start.x, start.y, cx, cy, end.x, end.y, headT);
      const tail = quadPoint(start.x, start.y, cx, cy, end.x, end.y, tailT);

      const env = isWave
        ? Math.min(1, Math.sin(headT * Math.PI) * 1.25 + 0.14)
        : Math.sin(headT * Math.PI);
      const mask = (a.edgeFalloff + b.edgeFalloff) * 0.5;
      const alpha = env * pulse.energy * mask * lerp(isWave ? 0.48 : 0.26, isWave ? 0.6 : 0.34, themeMix);
      if (alpha < 0.012) continue;

      // Sample along the actual Bezier axon so the wave of light hugs the curve organically
      const segGrad = ctx.createLinearGradient(tail.x, tail.y, pt.x, pt.y);
      segGrad.addColorStop(0, `rgba(${accR},${accG},${accB},0)`);
      segGrad.addColorStop(0.62, `rgba(${accR},${accG},${accB},${(alpha * 0.7).toFixed(3)})`);
      segGrad.addColorStop(1, `rgba(${tipR},${tipG},${tipB},${alpha.toFixed(3)})`);

      ctx.beginPath();
      const steps = isWave ? 6 : 3;
      for (let s = 0; s <= steps; s++) {
        const st = tailT + ((headT - tailT) * s) / steps;
        const sp = quadPoint(start.x, start.y, cx, cy, end.x, end.y, st);
        if (s === 0) ctx.moveTo(sp.x, sp.y);
        else ctx.lineTo(sp.x, sp.y);
      }
      ctx.strokeStyle = segGrad;
      ctx.lineWidth = isWave ? 1.55 : 1.05;
      ctx.stroke();

      const glowR = isWave ? 9.5 : 5.8;
      const glow = ctx.createRadialGradient(pt.x, pt.y, 0.4, pt.x, pt.y, glowR);
      glow.addColorStop(0, `rgba(${tipR},${tipG},${tipB},${(alpha * 0.85).toFixed(3)})`);
      glow.addColorStop(0.4, `rgba(${accR},${accG},${accB},${(alpha * 0.36).toFixed(3)})`);
      glow.addColorStop(1, `rgba(${accR},${accG},${accB},0)`);
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, glowR, 0, Math.PI * 2);
      ctx.fill();
    }

    // F2. Whisper-soft expanding concentric activation rings around neurons
    for (let r = 0; r < nodeRings.length; r++) {
      const ring = nodeRings[r];
      const n = nodes[ring.nodeIdx];
      const easeOut = 1 - Math.pow(1 - ring.progress, 2.4);
      const rad = n.radius + 2 + easeOut * ring.maxRadius;
      const fade = (1 - ring.progress) * (1 - ring.progress);
      const alpha = fade * ring.strength * n.edgeFalloff * lerp(0.26, 0.38, themeMix);
      if (alpha < 0.01) continue;

      ctx.beginPath();
      ctx.arc(n.x, n.y, rad, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${tipR},${tipG},${tipB},${alpha.toFixed(3)})`;
      ctx.lineWidth = 0.85 * (1 - ring.progress * 0.45);
      ctx.stroke();
    }

    // G. Ultra-light minimal architectural neural nodes (batched quiescent pass + per-node active pass)
    qNodeBuckets[0].length = 0;
    qNodeBuckets[1].length = 0;
    qNodeBuckets[2].length = 0;
    qHubRings.length = 0;
    activeNodes.length = 0;

    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (
        n.birthProgress < 0.999 ||
        n.hoverBoost > 0.02 ||
        n.activation > 0.02 ||
        n.grabBoost > 0.02 ||
        Math.abs(n.ox) > 0.4 ||
        Math.abs(n.oy) > 0.4
      ) {
        activeNodes.push(i);
      } else {
        const bucket = n.tier === 'hub' ? 2 : n.tier === 'mid' ? 1 : 0;
        qNodeBuckets[bucket].push(i);
        if (n.tier === 'hub') qHubRings.push(i);
      }
    }

    // Batched whisper-faint hub rings (1 draw call)
    if (qHubRings.length > 0) {
      ctx.beginPath();
      for (let k = 0; k < qHubRings.length; k++) {
        const n = nodes[qHubRings[k]];
        const ringR = n.radius + 2.4;
        ctx.moveTo(n.x + ringR, n.y);
        ctx.arc(n.x, n.y, ringR, 0, Math.PI * 2);
      }
      ctx.strokeStyle = `rgba(${nodeR},${nodeG},${nodeB},${lerp(0.052, 0.074, themeMix).toFixed(3)})`;
      ctx.lineWidth = 0.55;
      ctx.stroke();
    }

    // Batched quiescent node cores in 3 depth-opacity buckets (3 draw calls total)
    const qNodeOpacities = [
      lerp(0.068, 0.095, themeMix),
      lerp(0.098, 0.132, themeMix),
      lerp(0.135, 0.178, themeMix),
    ];
    for (let bIdx = 0; bIdx < 3; bIdx++) {
      const bucket = qNodeBuckets[bIdx];
      if (bucket.length === 0) continue;
      ctx.beginPath();
      for (let k = 0; k < bucket.length; k++) {
        const n = nodes[bucket[k]];
        ctx.moveTo(n.x + n.radius, n.y);
        ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
      }
      ctx.fillStyle = `rgba(${nodeR},${nodeG},${nodeB},${qNodeOpacities[bIdx].toFixed(3)})`;
      ctx.fill();
    }

    // Per-node dynamic pass strictly for excited, hovered, dragged, or newly emerging nodes
    for (let k = 0; k < activeNodes.length; k++) {
      const n = nodes[activeNodes[k]];
      const bp = n.birthProgress;
      const birthScale =
        bp >= 1 ? 1 : Math.max(0.05, 1 + 1.55 * Math.pow(bp - 1, 3) + 0.55 * Math.pow(bp - 1, 2));
      const birthAlpha = bp >= 1 ? 1 : Math.min(1, bp * 1.45);
      const mask = n.edgeFalloff * birthAlpha;
      const dispNorm = Math.min(1, Math.hypot(n.ox, n.oy) / 85);
      const excite = Math.min(1, n.hoverBoost + n.activation * 0.8 + n.grabBoost * 0.85 + dispNorm * 0.55);
      const baseOp = mask * n.depth * lerp(0.11, 0.15, themeMix);

      const nr = Math.round(lerp(nodeR, accR, excite));
      const ng = Math.round(lerp(nodeG, accG, excite));
      const nb = Math.round(lerp(nodeB, accB, excite));

      // Subtle cobalt aura only when activated, hovered, or dragged
      if (excite > 0.06) {
        const haloR = (n.radius * 3.4 + excite * 7.2 + n.grabBoost * 4.5) * n.depth * birthScale;
        const hGrad = ctx.createRadialGradient(n.x, n.y, 0.4, n.x, n.y, haloR);
        hGrad.addColorStop(
          0,
          `rgba(${accR},${accG},${accB},${(excite * mask * lerp(0.1, 0.16, themeMix)).toFixed(3)})`
        );
        hGrad.addColorStop(1, `rgba(${accR},${accG},${accB},0)`);
        ctx.fillStyle = hGrad;
        ctx.beginPath();
        ctx.arc(n.x, n.y, haloR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Delicate precision ring for primary hubs, excited nodes, or grab affordance
      if (n.tier === 'hub' || excite > 0.28 || n.grabBoost > 0.06) {
        const ringR = (n.radius + 2.5 + excite * 1.8 + n.grabBoost * 3.2) * birthScale;
        const ringOp = Math.min(0.44, baseOp * 0.5 + excite * mask * 0.21 + n.grabBoost * 0.24);
        ctx.beginPath();
        ctx.arc(n.x, n.y, ringR, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(${nr},${ng},${nb},${ringOp.toFixed(3)})`;
        ctx.lineWidth = n.grabBoost > 0.4 ? 0.82 : 0.58;
        ctx.stroke();
      }

      // Secondary precision tension halo strictly on actively grabbed node
      if (n.grabBoost > 0.65) {
        const tensionR = (n.radius + 9.2 + dispNorm * 4.5) * birthScale;
        ctx.beginPath();
        ctx.arc(n.x, n.y, tensionR, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(${accR},${accG},${accB},${((n.grabBoost - 0.65) * 0.58).toFixed(3)})`;
        ctx.lineWidth = 0.68;
        ctx.stroke();
      }

      // Inner super-light translucent node core
      const bodyOp = Math.min(0.55, baseOp + excite * mask * 0.32 + n.grabBoost * 0.2);
      const drawR = n.radius * (1 + excite * 0.18 + n.grabBoost * 0.22) * birthScale;
      ctx.beginPath();
      ctx.arc(n.x, n.y, drawR, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${nr},${ng},${nb},${bodyOp.toFixed(3)})`;
      ctx.fill();
    }

    ctx.restore();
  }

  function stopLoop(): void {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    lastTs = 0;
  }

  function tick(ts: number): void {
    if (!isActive || document.hidden) {
      rafId = 0;
      lastTs = 0;
      return;
    }
    const dt = lastTs ? Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000)) : 0.016;
    lastTs = ts;
    render(dt);
    if (reducedMotion && !hasActivePhysics()) {
      rafId = 0;
      lastTs = 0;
      return;
    }
    rafId = requestAnimationFrame(tick);
  }

  function ensureLoopRunning(): void {
    if (rafId || !isActive || document.hidden) return;
    lastTs = 0;
    rafId = requestAnimationFrame(tick);
  }

  function startLoop(): void {
    if (rafId || !isActive || document.hidden) return;
    if (reducedMotion && !hasActivePhysics()) {
      render(0);
      return;
    }
    lastTs = 0;
    rafId = requestAnimationFrame(tick);
  }

  // Global pointer tracking for seamless hover magnetic field + direct click-and-drag physics
  window.addEventListener(
    'pointermove',
    (e) => {
      if (!isActive) return;
      if (draggedIdx >= 0 && e.pointerId === dragPointerId) {
        const pt = clientToLogical(e.clientX, e.clientY);
        const now = performance.now();
        const dtMs = Math.max(4, now - dragLastTime);
        const instVx = ((pt.x - dragLastPtrX) / dtMs) * 1000;
        const instVy = ((pt.y - dragLastPtrY) / dtMs) * 1000;
        dragVelX = dragVelX * 0.55 + instVx * 0.45;
        dragVelY = dragVelY * 0.55 + instVy * 0.45;
        dragLastPtrX = pt.x;
        dragLastPtrY = pt.y;
        dragLastTime = now;
        dragMovedDist = Math.max(dragMovedDist, Math.hypot(pt.x - dragStartPtrX, pt.y - dragStartPtrY));

        pointerActive = true;
        pointerX = pt.x;
        pointerY = pt.y;
        ensureLoopRunning();
        return;
      }

      if (longPress.active && e.pointerId === longPress.pointerId) {
        const pt = clientToLogical(e.clientX, e.clientY);
        if (Math.hypot(pt.x - longPress.x, pt.y - longPress.y) > LONG_PRESS_MOVE_TOLERANCE) {
          cancelLongPress(false);
        }
      }

      if (e.pointerType === 'touch') return;
      const pt = clientToLogical(e.clientX, e.clientY);
      pointerActive = pt.inside;
      if (pt.inside) {
        pointerX = pt.x;
        pointerY = pt.y;
        const target = e.target as HTMLElement | null;
        const overUi = Boolean(target && target.closest(INTERACTIVE_UI_SELECTOR));
        hoveredNodeIdx = overUi ? -1 : hitTestNode(pt.x, pt.y);
        setCursorState(hoveredNodeIdx >= 0 ? 'grab' : '');
        if (reducedMotion) render(0);
      } else {
        hoveredNodeIdx = -1;
        setCursorState('');
      }
    },
    { passive: true }
  );

  window.addEventListener('pointerdown', (e) => {
    if (!isActive || e.button !== 0 || document.body.classList.contains('busy')) return;
    const target = e.target as HTMLElement | null;
    if (target && target.closest(INTERACTIVE_UI_SELECTOR)) return;

    const pt = clientToLogical(e.clientX, e.clientY);
    if (!pt.inside) return;

    pointerActive = true;
    pointerX = pt.x;
    pointerY = pt.y;
    smoothPtrX = pt.x;
    smoothPtrY = pt.y;

    const hitIdx = hitTestNode(pt.x, pt.y);
    if (hitIdx >= 0) {
      cancelLongPress(false);
      e.preventDefault();
      startDrag(hitIdx, e.pointerId, pt.x, pt.y);
    } else if (pt.x >= 12 && pt.x <= LOGICAL_W - 12 && pt.y >= 12 && pt.y <= LOGICAL_H - 12) {
      startLongPress(e.pointerId, pt.x, pt.y);
    } else {
      triggerRippleAt(pt.x, pt.y, 0.85);
    }
  });

  window.addEventListener('pointerup', (e) => {
    if (draggedIdx >= 0 && e.pointerId === dragPointerId) {
      releaseDrag();
    }
    if (longPress.active && e.pointerId === longPress.pointerId) {
      cancelLongPress(true);
    }
  });

  window.addEventListener('pointercancel', (e) => {
    if (draggedIdx >= 0 && e.pointerId === dragPointerId) {
      releaseDrag();
    }
    if (longPress.active && e.pointerId === longPress.pointerId) {
      cancelLongPress(false);
    }
  });

  window.addEventListener('contextmenu', (e) => {
    if (longPress.active || performance.now() - lastLongPressSpawnTs < 450) {
      e.preventDefault();
    }
  });

  window.addEventListener('blur', () => {
    if (draggedIdx >= 0) releaseDrag();
    cancelLongPress(false);
    pointerActive = false;
    hoveredNodeIdx = -1;
    setCursorState('');
  });

  document.addEventListener('mouseleave', () => {
    if (draggedIdx < 0) {
      pointerActive = false;
      hoveredNodeIdx = -1;
      setCursorState('');
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (draggedIdx >= 0) releaseDrag();
      cancelLongPress(false);
      stopLoop();
    } else if (isActive) {
      startLoop();
    }
  });

  resize();
  render(0);
  startLoop();

  window.__heroNeuralField = {
    setTheme(dark: boolean) {
      isDarkTheme = dark;
      if (reducedMotion && !hasActivePhysics()) {
        themeMix = dark ? 1 : 0;
        render(0);
      }
    },
    setActive(active: boolean) {
      isActive = active;
      if (active) {
        resize();
        startLoop();
      } else {
        if (draggedIdx >= 0) releaseDrag();
        cancelLongPress(false);
        pointerActive = false;
        hoveredNodeIdx = -1;
        setCursorState('');
        stopLoop();
      }
    },
    setParallax(nx: number, ny: number) {
      parTargetX = nx;
      parTargetY = ny;
    },
    pulseAtClientPoint(clientX: number, clientY: number, strength = 0.72) {
      if (!isActive) return;
      const pt = clientToLogical(clientX, clientY);
      if (pt.inside) {
        triggerRippleAt(pt.x, pt.y, strength);
      }
    },
    resize,
  };
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initHeroNeuralField, { once: true });
} else {
  initHeroNeuralField();
}
