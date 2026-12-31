//! What is close to what: nearest points of triangles and edges, a tree of boxes to find them by, and the checks of a
//! finished garment (cloth through cloth, cloth in the body).

pub(crate) type V = [f64; 3];

#[inline(always)]
pub(crate) fn sub(a: V, b: V) -> V { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline(always)]
pub(crate) fn add(a: V, b: V) -> V { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline(always)]
pub(crate) fn mul(a: V, s: f64) -> V { [a[0] * s, a[1] * s, a[2] * s] }
/// ``a + s b``
#[inline(always)]
pub(crate) fn step(a: V, s: f64, b: V) -> V { [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]] }
#[inline(always)]
pub(crate) fn dot(a: V, b: V) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline(always)]
pub(crate) fn cross(a: V, b: V) -> V { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
#[inline(always)]
pub(crate) fn length(a: V) -> f64 { dot(a, a).sqrt() }

/// The shares of the corners in the point of a triangle nearest to ``p``: the foot on its plane if that lies inside,
/// else the nearest point of the three sides.
#[inline]
pub(crate) fn on_triangle(p: V, a: V, b: V, c: V) -> V {
    let (u, v, w) = (sub(b, a), sub(c, a), sub(p, a));
    let (uu, uv, vv, wu, wv) = (dot(u, u), dot(u, v), dot(v, v), dot(w, u), dot(w, v));
    let den = uu * vv - uv * uv;
    if den > 1e-12 * uu * vv {
        let (s, t) = ((vv * wu - uv * wv) / den, (uu * wv - uv * wu) / den);
        if s >= 0.0 && t >= 0.0 && s + t <= 1.0 {
            return [1.0 - s - t, s, t];
        }
    }
    let mut best = (f64::INFINITY, [1.0, 0.0, 0.0]);
    for (k, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
        let way = sub(to, from);
        let s = (dot(sub(p, from), way) / dot(way, way).max(1e-300)).clamp(0.0, 1.0);
        let d = sub(p, step(from, s, way));
        let far = dot(d, d);
        if far < best.0 {
            let mut share = [0.0; 3];
            share[k] = 1.0 - s;
            share[(k + 1) % 3] = s;
            best = (far, share);
        }
    }
    best.1
}

/// How far along each of two edges their nearest points lie, 0 to 1.
#[inline]
pub(crate) fn between_edges(a: V, b: V, c: V, d: V) -> (f64, f64) {
    let (u, v, w) = (sub(b, a), sub(d, c), sub(a, c));
    let (uu, uv, vv, uw, vw) = (dot(u, u).max(1e-300), dot(u, v), dot(v, v).max(1e-300), dot(u, w), dot(v, w));
    let den = uu * vv - uv * uv;
    let s = if den > 1e-10 * uu * vv { ((uv * vw - vv * uw) / den).clamp(0.0, 1.0) } else { 0.5 };
    let t = (uv * s + vw) / vv;
    if (0.0..=1.0).contains(&t) && den > 1e-10 * uu * vv {
        return (s, t);
    }
    let t = t.clamp(0.0, 1.0);
    let s = ((uv * t - uw) / uu).clamp(0.0, 1.0);
    (s, ((uv * s + vw) / vv).clamp(0.0, 1.0))
}

#[derive(Clone, Copy)]
pub(crate) struct Around { pub lo: V, pub hi: V }

impl Around {
    pub const NOTHING: Around = Around { lo: [f64::INFINITY; 3], hi: [f64::NEG_INFINITY; 3] };
    #[inline(always)]
    pub fn point(p: V) -> Self { Around { lo: p, hi: p } }
    #[inline(always)]
    pub fn with(mut self, p: V) -> Self {
        for k in 0..3 { self.lo[k] = self.lo[k].min(p[k]); self.hi[k] = self.hi[k].max(p[k]); }
        self
    }
    #[inline(always)]
    pub fn and(self, o: Around) -> Self { self.with(o.lo).with(o.hi) }
    #[inline(always)]
    pub fn wider(mut self, by: f64) -> Self {
        for k in 0..3 { self.lo[k] -= by; self.hi[k] += by; }
        self
    }
    #[inline(always)]
    pub fn meets(&self, o: &Around) -> bool {
        self.lo[0] <= o.hi[0] && o.lo[0] <= self.hi[0] && self.lo[1] <= o.hi[1] && o.lo[1] <= self.hi[1] && self.lo[2] <= o.hi[2] && o.lo[2] <= self.hi[2]
    }
    /// Squared distance from a point.
    #[inline(always)]
    fn away(&self, p: V) -> f64 {
        let mut d = 0.0;
        for k in 0..3 { let x = (self.lo[k] - p[k]).max(p[k] - self.hi[k]).max(0.0); d += x * x; }
        d
    }
}

const LEAF: usize = 4;

#[derive(Clone, Copy)]
struct Node { around: Around, right: u32, from: u32, to: u32 }

/// Boxes in boxes. The tree is made once; when things move, ``refit`` makes the boxes anew and keeps the tree.
#[derive(Clone)]
pub(crate) struct Tree { nodes: Vec<Node>, order: Vec<u32>, boxes: Vec<Around> }

impl Tree {
    pub fn new(boxes: &[Around]) -> Self {
        let mut t = Tree { nodes: Vec::with_capacity(boxes.len()), order: (0..boxes.len() as u32).collect(), boxes: Vec::new() };
        if !boxes.is_empty() {
            t.split(boxes, 0, boxes.len());
        }
        t.boxes = t.order.iter().map(|&i| boxes[i as usize]).collect();
        t
    }

    fn split(&mut self, boxes: &[Around], from: usize, to: usize) {
        let around = self.order[from..to].iter().fold(Around::NOTHING, |a, &i| a.and(boxes[i as usize]));
        let me = self.nodes.len();
        self.nodes.push(Node { around, right: 0, from: from as u32, to: to as u32 });
        if to - from <= LEAF {
            return;
        }
        let mid = |i: u32, k: usize| boxes[i as usize].lo[k] + boxes[i as usize].hi[k];
        let spread = self.order[from..to].iter().fold(Around::NOTHING, |a, &i| a.with([mid(i, 0), mid(i, 1), mid(i, 2)]));
        let k = (0..3).fold(0, |b, k| if spread.hi[k] - spread.lo[k] > spread.hi[b] - spread.lo[b] { k } else { b });
        let half = (from + to) / 2;
        self.order[from..to].select_nth_unstable_by(half - from, |&a, &b| mid(a, k).total_cmp(&mid(b, k)).then(a.cmp(&b)));
        self.split(boxes, from, half);
        self.nodes[me].right = self.nodes.len() as u32;
        self.split(boxes, half, to);
    }

    pub fn refit(&mut self, box_of: impl Fn(usize) -> Around) {
        self.boxes.iter_mut().zip(&self.order).for_each(|(b, &i)| *b = box_of(i as usize));
        for i in (0..self.nodes.len()).rev() {
            let n = self.nodes[i];
            self.nodes[i].around = if n.right == 0 {
                self.boxes[n.from as usize..n.to as usize].iter().fold(Around::NOTHING, |a, &b| a.and(b))
            } else {
                self.nodes[i + 1].around.and(self.nodes[n.right as usize].around)
            };
        }
    }

    /// Calls ``found`` for everything whose box meets ``o``.
    #[inline]
    pub fn meet(&self, o: &Around, mut found: impl FnMut(usize)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut open = [0u32; 64];
        let mut left = 1;
        while left > 0 {
            left -= 1;
            let i = open[left] as usize;
            let n = &self.nodes[i];
            if !n.around.meets(o) {
                continue;
            }
            if n.right == 0 {
                (n.from as usize..n.to as usize).filter(|&j| self.boxes[j].meets(o)).for_each(|j| found(self.order[j] as usize));
            } else {
                open[left] = n.right;
                open[left + 1] = i as u32 + 1;
                left += 2;
            }
        }
    }

    /// The nearest thing to ``p``, by a function that gives squared distances: (which, how far squared).
    pub fn nearest(&self, p: V, far: impl Fn(usize) -> f64) -> (usize, f64) {
        let mut best = (usize::MAX, f64::INFINITY);
        if self.nodes.is_empty() {
            return best;
        }
        let mut open = [(0u32, 0f64); 64];
        let mut left = 1;
        while left > 0 {
            left -= 1;
            let (i, d) = open[left];
            if d >= best.1 {
                continue;
            }
            let n = &self.nodes[i as usize];
            if n.right == 0 {
                for &j in &self.order[n.from as usize..n.to as usize] {
                    let d = far(j as usize);
                    if d < best.1 {
                        best = (j as usize, d);
                    }
                }
                continue;
            }
            let (a, b) = (i + 1, n.right);
            let (da, db) = (self.nodes[a as usize].around.away(p), self.nodes[b as usize].around.away(p));
            let (first, last) = if da <= db { ((a, da), (b, db)) } else { ((b, db), (a, da)) };
            open[left] = last;
            open[left + 1] = first;
            left += 2;
        }
        best
    }
}

/// The normals at the vertices of a mesh, each face counted by its angle there.
pub(crate) fn vertex_normals(v: &[V], tri: &[[u32; 3]]) -> Vec<V> {
    let mut out = vec![[0.0; 3]; v.len()];
    for t in tri {
        let p = t.map(|i| v[i as usize]);
        let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let l = length(n);
        if l < 1e-14 {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (sub(p[(k + 1) % 3], p[k]), sub(p[(k + 2) % 3], p[k]));
            let angle = length(cross(a, b)).atan2(dot(a, b));
            let i = t[k] as usize;
            out[i] = step(out[i], angle / l, n);
        }
    }
    for n in &mut out {
        *n = mul(*n, 1.0 / length(*n).max(1e-300));
    }
    out
}

/// Whether the edge from ``p`` to ``q`` passes through the triangle.
pub(crate) fn passes(p: V, q: V, a: V, b: V, c: V) -> bool {
    let n = cross(sub(b, a), sub(c, a));
    let (dp, dq) = (dot(sub(p, a), n), dot(sub(q, a), n));
    if (dp > 0.0) == (dq > 0.0) || dp == dq {
        return false;
    }
    let x = step(p, dp / (dp - dq), sub(q, p));
    dot(cross(sub(b, a), sub(x, a)), n) >= 0.0 && dot(cross(sub(c, b), sub(x, b)), n) >= 0.0 && dot(cross(sub(a, c), sub(x, c)), n) >= 0.0
}
