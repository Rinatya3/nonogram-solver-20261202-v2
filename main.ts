// Nonogram solver: complete line solving by block-placement DP, propagation,
// probing with common consequences, and depth-first search. Work is budgeted
// in line solves (a deterministic counter), never by the clock, so two runs
// of the same set write the same bytes. An instance the search cannot finish
// inside its budget is answered with its most constrained partial grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let WORK = 0;   // line solves spent on the current instance
let BUDGET = 0; // line solves allowed for the current instance

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => { const t = l.trim(); return t === '0' ? [] : t.split(' ').map(Number); };
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// One line solved exactly: every placement of the clue's blocks consistent
// with the known cells is weighed by forward/backward DP over block
// placements. Writes into `out` the value every placement agrees on (U when
// placements disagree). Returns false when no placement fits.
// Scratch buffers reused by every line solve (single-threaded, no re-entry).
const MAXW = 72, MAXK = 40;
const _eB = new Int32Array(MAXW), _fB = new Int32Array(MAXW);
const _fwd = new Uint8Array((MAXK + 1) * MAXW), _bwd = new Uint8Array((MAXK + 1) * MAXW);
const _canF = new Uint8Array(MAXW), _canE = new Uint8Array(MAXW);

function solveLine(line, clue, out) {
  WORK++;
  const L = line.length, k = clue.length, W = L + 1;
  const eB = _eB, fB = _fB;
  for (let i = 0; i < L; i++) {
    eB[i + 1] = eB[i] + (line[i] === E ? 1 : 0);
    fB[i + 1] = fB[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => eB[b] - eB[a] === 0;
  const noF = (a, b) => fB[b] - fB[a] === 0;
  const fwd = _fwd, bwd = _bwd;
  fwd.fill(0, 0, (k + 1) * W); bwd.fill(0, 0, (k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== F;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noE(s, i)) ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W + s - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = bwd[j * W + i + 1] === 1 && line[i] !== F;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) ok = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W + e + 1] === 1;
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }
  const canF = _canF, canE = _canE;
  canF.fill(0, 0, L); canE.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (!noE(s, e)) continue;
      const leftOk = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W + s - 1] === 1;
      if (!leftOk) continue;
      const rightOk = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W + e + 1] === 1;
      if (!rightOk) continue;
      for (let i = s; i < e; i++) canF[i] = 1;
    }
  }
  for (let i = 0; i < L; i++) {
    if (line[i] === F) continue;
    for (let j = 0; j <= k; j++) if (fwd[j * W + i] === 1 && bwd[j * W + i + 1] === 1) { canE[i] = 1; break; }
  }
  for (let i = 0; i < L; i++) {
    if (line[i] !== U) { out[i] = line[i]; continue; }
    if (canF[i] && !canE[i]) out[i] = F;
    else if (canE[i] && !canF[i]) out[i] = E;
    else if (!canF[i] && !canE[i]) return false;
    else out[i] = U;
  }
  return true;
}

// Line solving to a fixed point. `seed` lists the lines to start from
// (0..h-1 rows, h..h+w-1 columns); null means every line. Mutates grid.
// Returns 'solved', 'stuck', 'contradiction' or 'budget'.
function propagate(p, grid, seed) {
  const { w, h } = p;
  const total = w + h;
  const inq = new Uint8Array(total);
  const queue = [];
  const push = (id) => { if (!inq[id]) { inq[id] = 1; queue.push(id); } };
  if (seed === null) for (let id = 0; id < total; id++) push(id);
  else for (const id of seed) push(id);
  const line = new Uint8Array(Math.max(w, h));
  const out = new Uint8Array(Math.max(w, h));
  let head = 0;
  while (head < queue.length) {
    if (WORK > BUDGET) return 'budget';
    const id = queue[head++];
    inq[id] = 0;
    const isRow = id < h;
    const n = isRow ? w : h;
    const clue = isRow ? p.rows[id] : p.cols[id - h];
    for (let i = 0; i < n; i++) line[i] = isRow ? grid[id * w + i] : grid[i * w + (id - h)];
    if (!solveLine(line.subarray(0, n), clue, out)) return 'contradiction';
    for (let i = 0; i < n; i++) {
      if (out[i] === U || line[i] !== U) continue;
      const idx = isRow ? id * w + i : i * w + (id - h);
      grid[idx] = out[i];
      push(isRow ? h + i : i);
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return 'solved';
}

function unknownCounts(p, grid) {
  const { w, h } = p;
  const rowU = new Int32Array(h), colU = new Int32Array(w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (grid[y * w + x] === U) { rowU[y]++; colU[x]++; }
  return { rowU, colU };
}

// Probing: every unknown cell is tried both ways on a copy, tightest lines
// first; a value whose propagation contradicts is ruled out, and cells both
// copies settle alike are settled in the real grid. Rounds repeat until
// nothing moves, the grid solves, or the probing work cap is spent.
function probe(p, grid, cap) {
  const { w, h } = p;
  let st = propagate(p, grid, null);
  if (st !== 'stuck') return st;
  while (WORK <= cap) {
    const { rowU, colU } = unknownCounts(p, grid);
    const cells = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== U) continue;
      const y = (i / w) | 0, x = i % w;
      cells.push([Math.min(rowU[y], colU[x]), i]);
    }
    cells.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let moved = false;
    const common = new Map();
    for (const [, idx] of cells) {
      if (WORK > cap) break;
      if (grid[idx] !== U) continue;
      const y = (idx / w) | 0, x = idx % w;
      const seed = [y, h + x];
      const gF = grid.slice(); gF[idx] = F;
      const sF = propagate(p, gF, seed);
      if (sF === 'solved') { grid.set(gF); return 'solved'; }
      const gE = grid.slice(); gE[idx] = E;
      const sE = propagate(p, gE, seed);
      if (sE === 'solved') { grid.set(gE); return 'solved'; }
      if (sF === 'contradiction' && sE === 'contradiction') return 'contradiction';
      if (sF === 'contradiction' || sE === 'contradiction') {
        grid[idx] = sF === 'contradiction' ? E : F;
        st = propagate(p, grid, seed);
        if (st !== 'stuck') return st;
        moved = true;
        continue;
      }
      if (sF === 'budget' || sE === 'budget') break;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === U && gF[i] !== U && gF[i] === gE[i]) common.set(i, gF[i]);
      }
    }
    if (common.size > 0) {
      const seedSet = new Set();
      for (const [i, v] of common) {
        if (grid[i] !== U) continue;
        grid[i] = v;
        seedSet.add((i / w) | 0); seedSet.add(h + (i % w));
        moved = true;
      }
      if (moved) {
        st = propagate(p, grid, [...seedSet]);
        if (st !== 'stuck') return st;
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

// Depth-first search over propagation, branching on the first unknown cell
// of the line with the fewest unknowns. Returns a solved grid or null.
function dfs(p, grid, seed) {
  const st = propagate(p, grid, seed);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  const { w, h } = p;
  const { rowU, colU } = unknownCounts(p, grid);
  let bestLine = -1, bestU = Infinity;
  for (let y = 0; y < h; y++) if (rowU[y] >= 2 && rowU[y] < bestU) { bestU = rowU[y]; bestLine = y; }
  for (let x = 0; x < w; x++) if (colU[x] >= 2 && colU[x] < bestU) { bestU = colU[x]; bestLine = h + x; }
  if (bestLine < 0) return null;
  let cell = -1;
  if (bestLine < h) { for (let x = 0; x < w; x++) if (grid[bestLine * w + x] === U) { cell = bestLine * w + x; break; } }
  else { const x = bestLine - h; for (let y = 0; y < h; y++) if (grid[y * w + x] === U) { cell = y * w + x; break; } }
  const y = (cell / w) | 0, x = cell % w;
  for (const v of [F, E]) {
    if (WORK > BUDGET) return null;
    const g2 = grid.slice();
    g2[cell] = v;
    const r = dfs(p, g2, [y, h + x]);
    if (r) return r;
  }
  return null;
}

function solveInstance(p, budget) {
  WORK = 0;
  BUDGET = budget;
  const grid = new Int8Array(p.w * p.h);
  const st = probe(p, grid, Math.floor(budget * 0.7));
  if (st !== 'stuck') return grid;
  const solved = dfs(p, grid.slice(), null);
  return solved ?? grid;
}

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === F ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// The whole set shares one work pool, split by puzzle area; whatever an
// instance does not spend carries to the next. Budgets are line solves.
const TOTAL_WORK = 700000;
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
let pool = TOTAL_WORK;
let areaLeft = puzzles.reduce((a, q) => a + q.p.w * q.p.h, 0);
for (const { id, p } of puzzles) {
  const area = p.w * p.h;
  let budget = Math.max(20000, Math.floor((pool * area * 1.7) / areaLeft));
  if (area > 2500) budget = Math.min(budget, 60000);
  const grid = solveInstance(p, budget);
  pool -= WORK;
  areaLeft -= area;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
