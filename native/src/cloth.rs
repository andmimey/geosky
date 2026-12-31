//! Cloth on a moving body: sewing, falling, coming to rest. The compiled side of geosky/people/cloth.py; it has no
//! NumPy twin, because NumPy would take hours.
//!
//! The method is position based dynamics with compliance (Macklin, Mueller, Chentanez 2016, "XPBD") in very small steps
//! with one pass over all constraints in each (Macklin and others 2019, "Small steps in physics simulation"):
//!
//! * stretch of each triangle along warp and weft, and shear between them (the measures of Baraff and Witkin 1998);
//! * bending as the squared mean curvature at each pair of triangles, linear in the positions (Bergou and others 2006),
//!   scaled so that a sheet of stiffness B on a cylinder of radius r holds B / 2r^2 for each square meter;
//! * the body as nearest points on its triangles, which push out and rub (Coulomb). Between two walls of skin too close
//!   for all the layers, each keeps less distance;
//! * cloth on cloth by nearest points of vertex and triangle and of edge and edge. No vertex goes further in a step than
//!   0.45 of its distance to the nearest other cloth, so cloth that starts free of crossings stays free of them (the
//!   displacement bound of Chen and others 2025, "Offset geometric contact").
//!
//! What stretch and bending pushed with in one step they push with first in the next. So the cloth at rest is as stiff as
//! its material says, though one pass would not get there. Vertices of cloth that is stiff for its weight get more inertia
//! and keep their weight. Both change how the cloth moves and not where it comes to rest, and only that is asked here.
//!
//! Two things would feed a tremble where the body leaves too little room for the layers, until the cloth flies off, and
//! are cut short. What is carried on never exceeds twice the force of the cloth as it is stretched and bent, however long
//! something holds it back. And a push that only ends an overlap moves the cloth but gives it no speed.
//!
//! Seams are pairs of vertices whose distance shrinks to nothing. Pairs that are sewn together are left out of the
//! contact, and nothing else is: a wider gap in it at the underarm, where four pieces meet, let them grow through each other.
//! Corners like that close first and the seams from there on, or a corner is tucked under its neighbor and holds them open.
//!
//! Constraints are solved in colors, contacts by means in a fixed order: the result does not depend on the number of
//! threads, bit for bit.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;

use crate::crew::{Crew, Shared};
use crate::near::*;
use crate::{check, flat};

/// The number of this solver. Goes up with every change here or in geosky/people/cloth.py after which a job comes out
/// differently, if only in the last bit: finished garments are kept by it.
pub(crate) const CLOTH: u32 = 2;

/// Steps between two searches for the skin near each vertex, and between two looks at which point of it is nearest.
const SKIN_SEARCH: usize = 16;
const SKIN_LOOK: usize = 4;
const SKIN_NEAR: usize = 8;
/// Meters beyond the clearance within which skin is looked for.
const SKIN_REACH: f64 = 0.006;
/// Meters within which pairs of cloth are listed. The list is made anew when something has moved this share of it.
const CLOTH_REACH: f64 = 0.007;
const LOOSE: f64 = 0.4;
/// Every so many searches also look for cloth that is crossed; while there is some, all do.
const DOUBT: usize = 8;
const CHUNK: usize = 128;
/// Share of the room between two walls of skin that cloth keeps from each, and the least it keeps, meters.
const SHARE: f64 = 0.3;
const LEAST_CLEAR: f64 = 0.0005;
/// Share of its speed that a pinched vertex keeps from step to step.
const PINCHED: f64 = 0.7;
/// Passes over the seams in each step: up to four vertices meet in one place.
const SEWING: usize = 3;
/// What stretch and bending push with is not carried on beyond this many times the force of the cloth as it is: where
/// something holds the cloth back it would grow from step to step and then let go all at once.
const OVER: f64 = 2.0;
/// Passes over the triangles that are near their largest stretch.
const LIMITING: usize = 8;
/// Rows of vertices around a crossing that are let through as well, or they would hold it as it is.
const AROUND: usize = 1;
/// Two layers never come closer than this, meters: nearer, rounding could no longer tell which is above.
const LEAST: f64 = 0.00005;
/// How often layers that would meet are moved apart in a step before the last means, not to move them at all.
const PARTINGS: usize = 6;

#[derive(Clone, Copy)]
struct Face { i: [u32; 3], garment: u32, u: [f64; 2], v: [f64; 2], soft: [f64; 3], limit: f64 }

#[derive(Clone, Copy)]
struct Hinge { i: [u32; 4], k: [f64; 4], stiff: f64, garment: u32 }

/// Two pieces of cloth near each other: vertex and triangle, or edge and edge.
#[derive(Clone, Copy)]
struct Pair { i: [u32; 4], edges: bool, thick: f64 }

impl Pair {
    /// Whether its ``k``-th vertex belongs to the first of the two.
    #[inline(always)]
    fn first(&self, k: usize) -> bool { k == 0 || (self.edges && k == 1) }
}

/// The state of a pair in this step: the shares of its four vertices, the way from the second to the first, how far.
#[derive(Clone, Copy)]
struct Touch { w: [f64; 4], n: V, far: f64, push: V, apart: [f64; 4], pushes: bool, late: f64 }

#[derive(Clone, Copy)]
struct Skin { tri: u32, w: [f64; 3], n: V, clear: f64 }

const NO_TOUCH: Touch = Touch { w: [0.0; 4], n: [0.0; 3], far: f64::INFINITY, push: [0.0; 3], apart: [0.0; 4], pushes: false, late: 0.0 };
const NO_SKIN: Skin = Skin { tri: u32::MAX, w: [0.0; 3], n: [0.0; 3], clear: 0.0 };

/// Puts constraints in groups in which no vertex occurs twice; returns them sorted by group and where each begins.
fn in_colors<T: Copy>(all: &[T], n: usize, users: impl Fn(&T) -> Vec<u32>) -> (Vec<T>, Vec<usize>) {
    let mut taken = vec![0u128; n];
    let mut groups: Vec<Vec<T>> = Vec::new();
    for c in all {
        let who = users(c);
        let used = who.iter().fold(0, |m, &i| m | taken[i as usize]);
        let color = ((!used).trailing_zeros() as usize).min(127);
        if groups.len() <= color {
            groups.resize_with(color + 1, Vec::new);
        }
        groups[color].push(*c);
        who.iter().for_each(|&i| taken[i as usize] |= 1 << color);
    }
    let mut start = vec![0];
    groups.iter().for_each(|g| start.push(start.last().unwrap() + g.len()));
    (groups.concat(), start)
}

struct Body { frames: Vec<f32>, normals: Vec<f32>, count: usize, tri: Vec<[u32; 3]>, times: Vec<f64>, rub: Vec<f64>, moves: Vec<bool> }

/// Where in the body's frames a moment lies.
#[derive(Clone, Copy)]
struct Moment { k: usize, s: f64 }

impl Body {
    fn at(&self, t: f64) -> Moment {
        let last = self.times.len() - 1;
        if last == 0 || t <= self.times[0] {
            return Moment { k: 0, s: 0.0 };
        }
        if t >= self.times[last] {
            return Moment { k: last - 1, s: 1.0 };
        }
        let k = self.times.partition_point(|&x| x <= t) - 1;
        Moment { k, s: (t - self.times[k]) / (self.times[k + 1] - self.times[k]) }
    }
    #[inline(always)]
    fn blend(&self, from: &[f32], m: Moment, i: usize) -> V {
        let a = 3 * (m.k * self.count + i);
        let p = [from[a] as f64, from[a + 1] as f64, from[a + 2] as f64];
        if m.s == 0.0 || !self.moves[m.k] {
            return p;
        }
        let b = a + 3 * self.count;
        let q = [from[b] as f64, from[b + 1] as f64, from[b + 2] as f64];
        step(p, m.s, sub(q, p))
    }
    #[inline(always)]
    fn corners(&self, m: Moment, t: usize) -> [V; 3] {
        self.tri[t].map(|i| self.blend(&self.frames, m, i as usize))
    }
    #[inline(always)]
    fn point(&self, m: Moment, t: usize, w: [f64; 3]) -> V {
        let c = self.corners(m, t);
        add(add(mul(c[0], w[0]), mul(c[1], w[1])), mul(c[2], w[2]))
    }
    #[inline(always)]
    fn normal(&self, m: Moment, t: usize, w: [f64; 3]) -> V {
        let c = self.tri[t].map(|i| self.blend(&self.normals, m, i as usize));
        add(add(mul(c[0], w[0]), mul(c[1], w[1])), mul(c[2], w[2]))
    }
}

/// A table of numbers over time, straight between its rows.
struct Table { times: Vec<f64>, rows: Vec<f64>, width: usize }

impl Table {
    fn at(&self, t: f64, out: &mut Vec<f64>) {
        out.clear();
        let last = self.times.len() - 1;
        let row = |k: usize| &self.rows[k * self.width..(k + 1) * self.width];
        let k = self.times.partition_point(|&x| x <= t);
        if k == 0 || k > last {
            return out.extend_from_slice(row(k.saturating_sub(1).min(last)));
        }
        let s = (t - self.times[k - 1]) / (self.times[k] - self.times[k - 1]);
        out.extend(row(k - 1).iter().zip(row(k)).map(|(a, b)| a + s * (b - a)));
    }
}

struct Cloth {
    n: usize,
    lift: Vec<f64>,                                                  // one over the inertia, 0 for a pinned vertex
    fall: Vec<f64>,                                                  // weight over inertia, see ``inert``
    kin: Vec<u32>,                                                   // vertices sewn or to be sewn together share a number
    garment: Vec<u32>,
    grip: Vec<f64>,
    half: Vec<f64>,
    clear: Vec<f64>,
    tri: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    wings: Vec<[u32; 2]>,                                            // the third corners of the triangles at each edge
    faces: (Vec<Face>, Vec<usize>),
    hinges: (Vec<Hinge>, Vec<usize>),
    ties: (Vec<([u32; 2], f64, f64)>, Vec<usize>),
}

/// Numbers that hold for the whole run.
struct Plan { t0: f64, dt: f64, steps: usize, fastest: f64, calm_stretch: f64, calm_bend: f64, contact: bool, out_speed: f64, carry: f64, untangle: f64, keep: Vec<usize> }

#[derive(Default, Clone, Copy)]
struct Count { searches: usize, pairs: usize, touching: usize, held: usize, nearest: f64, speed: f64, crossed: usize, spent: [f64; 8] }

fn cot(at: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (p, q) = ([a[0] - at[0], a[1] - at[1]], [b[0] - at[0], b[1] - at[1]]);
    (p[0] * q[0] + p[1] * q[1]) / (p[0] * q[1] - p[1] * q[0]).abs().max(1e-12)
}

#[allow(clippy::needless_range_loop)]
fn run(cloth: &Cloth, body: &Body, table: &Table, plan: &Plan, x: Vec<V>, v: Vec<V>, threads: usize) -> (Vec<V>, Vec<V>, Vec<Vec<V>>, Count) {
    let n = cloth.n;
    let dt = plan.dt;
    let (x, v) = (Shared::new(x), Shared::new(v));
    let before = Shared::new(x.all().to_vec());
    let skins = Shared::new(vec![[u32::MAX; SKIN_NEAR]; n]);
    let hits = Shared::new(vec![[NO_SKIN; 2]; n]);
    let held_by: Shared<[f64; 3]> = Shared::new(vec![[0.0; 3]; cloth.faces.0.len()]);   // what stretch and shear pulled with in the last step
    let boxes = Shared::new(vec![Around::NOTHING; body.tri.len().max(cloth.tri.len()).max(cloth.edges.len())]);
    let has_body = !body.tri.is_empty();
    let box_of_skin = |m: Moment, t: usize| { let c = body.corners(m, t); Around::point(c[0]).with(c[1]).with(c[2]) };
    let start = body.at(plan.t0);
    let skin_tree = Shared::new(vec![Tree::new(&(0..body.tri.len()).map(|t| box_of_skin(start, t)).collect::<Vec<_>>())]);
    let box_of_tri = |t: usize| { let c = cloth.tri[t]; Around::point(x.at(c[0] as usize)).with(x.at(c[1] as usize)).with(x.at(c[2] as usize)) };
    let box_of_edge = |e: usize| { let c = cloth.edges[e]; Around::point(x.at(c[0] as usize)).with(x.at(c[1] as usize)) };
    let tri_tree = Shared::new(vec![Tree::new(&(0..cloth.tri.len()).map(box_of_tri).collect::<Vec<_>>())]);
    let edge_tree = Shared::new(vec![Tree::new(&(0..cloth.edges.len()).map(box_of_edge).collect::<Vec<_>>())]);
    let chunks_v = n.div_ceil(CHUNK);
    let chunks = chunks_v + cloth.edges.len().div_ceil(CHUNK);
    let found: Shared<Vec<Pair>> = Shared::new(vec![Vec::new(); chunks]);
    let pairs: Shared<Pair> = Shared::new(Vec::new());
    let touch: Shared<Touch> = Shared::new(Vec::new());
    let first: Shared<u32> = Shared::new(vec![0; n + 1]);            // where the pairs of each vertex begin in ``uses``
    let uses: Shared<(u32, u8)> = Shared::new(Vec::new());
    let searched = Shared::new(x.all().to_vec());                    // positions when the list of pairs was made
    let eased: Shared<V> = Shared::new(vec![[0.0; 3]; n]);                             // moved only to end an overlap: gives no speed
    let taut: Shared<bool> = Shared::new(vec![false; cloth.faces.0.len()]);            // which triangles are near their limit
    let bent_by: Shared<V> = Shared::new(vec![[0.0; 3]; cloth.hinges.0.len()]);       // and what bending pushed with
    let held = Shared::new(vec![false; n]);
    let caught: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let crossing = Shared::new(vec![false; n]);                      // vertices of cloth that passes through cloth
    let mut crossed = false;
    let mut tangles: Vec<(u32, u32)> = Vec::new();                   // which edge passes through which triangle
    let count = Shared::new(vec![Count { nearest: f64::INFINITY, ..Count::default() }]);
    let kept: Shared<Vec<V>> = Shared::new(Vec::new());

    Crew::run(threads, |crew| {
        let mut now = Vec::new();
        let mut skin_seen: Option<Moment> = None;
        let mut spent = [0f64; 8];
        let mut clock = std::time::Instant::now();
        let mut lap = |k: usize, spent: &mut [f64; 8]| { let c = std::time::Instant::now(); spent[k] += (c - clock).as_secs_f64(); clock = c; };
        for i in 0..plan.steps {
            let t = plan.t0 + (i + 1) as f64 * dt;
            table.at(t, &mut now);
            let (gravity, closing, drag, fastest) = (now[0], now[1], now[2], now[3] * plan.fastest);
            let garments = (now.len() - 4) / 3;
            let (rub, bend, wide) = (&now[4..4 + garments], &now[4 + garments..4 + 2 * garments], &now[4 + 2 * garments..]);
            let (m, m0) = (body.at(t), body.at(t - dt));

            // ------------------------------------------------------ which skin is near
            if has_body && i % SKIN_SEARCH == 0 {
                let ahead = body.at(t + 0.5 * SKIN_SEARCH as f64 * dt);
                let same = skin_seen.is_some_and(|o| (o.k, o.s) == (ahead.k, ahead.s) || (o.k == ahead.k && !body.moves[o.k]));
                if !same {
                    crew.each(body.tri.len(), 1024, |piece| piece.for_each(|t| boxes.put(t, box_of_skin(ahead, t))));
                    skin_tree.alone()[0].refit(|t| boxes.at(t));
                }
                skin_seen = Some(ahead);
                let tree = &skin_tree.all()[0];
                crew.each(n, CHUNK, |piece| {
                    for i in piece {
                        let (p, reach) = (x.at(i), cloth.clear[i] + SKIN_REACH);
                        let mut list = [(f64::INFINITY, u32::MAX); SKIN_NEAR];
                        tree.meet(&Around::point(p).wider(reach), |t| {
                            let c = body.corners(ahead, t);
                            let w = on_triangle(p, c[0], c[1], c[2]);
                            let d = sub(p, body.point(ahead, t, w));
                            let mut new = (dot(d, d), t as u32);
                            if new.0 < reach * reach && (new.0, new.1) < list[SKIN_NEAR - 1] {
                                for old in &mut list {
                                    if new < *old {
                                        std::mem::swap(old, &mut new);
                                    }
                                }
                            }
                        });
                        skins.put(i, list.map(|l| l.1));
                    }
                });
            }
            if has_body && i % SKIN_LOOK == 0 {
                crew.each(n, CHUNK, |piece| for i in piece {
                    let near = skins.at(i);
                    let mut out = [NO_SKIN; 2];
                    if near[0] != u32::MAX {
                        let p = x.at(i);
                        let mut looked = [(f64::INFINITY, NO_SKIN); SKIN_NEAR];
                        let mut best = 0;
                        for (k, &t) in near.iter().enumerate().take_while(|(_, &t)| t != u32::MAX) {
                            let c = body.corners(m0, t as usize);
                            let w = on_triangle(p, c[0], c[1], c[2]);
                            let d = sub(p, add(add(mul(c[0], w[0]), mul(c[1], w[1])), mul(c[2], w[2])));
                            let far = length(d);
                            let up = body.normal(m0, t as usize, w);
                            let s = if dot(d, up) >= 0.0 { 1.0 } else { -1.0 };
                            let n = if far > 1e-5 { mul(d, s / far) } else { mul(up, 1.0 / length(up).max(1e-12)) };
                            looked[k] = (far, Skin { tri: t, w, n, clear: cloth.clear[i] });
                            if far < looked[best].0 {
                                best = k;
                            }
                        }
                        out[0] = looked[best].1;
                        let mut other = f64::INFINITY;
                        for (far, s) in looked {
                            if far < other && dot(s.n, out[0].n) < 0.3 {
                                (other, out[1]) = (far, s);
                            }
                        }
                        // between two walls of skin that face each other, all layers of cloth have to share the room
                        if other < f64::INFINITY && dot(out[1].n, out[0].n) < -0.5 {
                            let room: f64 = out.iter().map(|s| dot(sub(p, body.point(m0, s.tri as usize, s.w)), s.n)).sum();
                            out.iter_mut().for_each(|s| s.clear = s.clear.min((SHARE * room).max(LEAST_CLEAR)));
                        }
                    }
                    hits.put(i, out);
                });
            }

            lap(0, &mut spent);
            // ------------------------------------------------------ which cloth is near
            if plan.contact {
                let far = crew.most(n, 1024, |piece| piece.map(|i| { let d = sub(x.at(i), searched.at(i)); dot(d, d) }).fold(0f64, f64::max));
                if i == 0 || far.sqrt() > LOOSE * CLOTH_REACH || (crossed && i % 32 == 0) {
                    searched.alone().copy_from_slice(x.all());
                    crew.each(2, 1, |piece| piece.for_each(|k| if k == 0 {
                        tri_tree.alone()[0].refit(box_of_tri);
                    } else {
                        edge_tree.alone()[0].refit(box_of_edge);
                    }));
                    let (tris, edges) = (&tri_tree.all()[0], &edge_tree.all()[0]);
                    let kin = &cloth.kin;
                    if crossed || count.all()[0].searches % DOUBT == 0 {
                        // Should cloth be crossed all the same, it is let through and drawn apart until it is not.
                        let seen = Mutex::new(Vec::new());
                        crossed = crew.most(cloth.edges.len(), CHUNK, |piece| {
                            let mut any = 0.0;
                            for e in piece {
                                let a = cloth.edges[e];
                                let (p, q) = (x.at(a[0] as usize), x.at(a[1] as usize));
                                tris.meet(&Around::point(p).with(q), |t| {
                                    let c = cloth.tri[t];
                                    if c.iter().any(|&j| a.iter().any(|&i| kin[i as usize] == kin[j as usize])) {
                                        return;
                                    }
                                    if passes(p, q, x.at(c[0] as usize), x.at(c[1] as usize), x.at(c[2] as usize)) {
                                        any = 1.0;
                                        seen.lock().unwrap().push((e as u32, t as u32));
                                        a.iter().chain(&c).for_each(|&i| caught[i as usize].store(true, Ordering::Relaxed));
                                    }
                                });
                            }
                            any
                        }) > 0.0;
                        tangles = seen.into_inner().unwrap();
                        tangles.sort_unstable();                         // threads find them in any order
                        for i in 0..n {
                            crossing.put(i, caught[i].swap(false, Ordering::Relaxed));
                        }
                        for _ in 0..if crossed { AROUND } else { 0 } {
                            let ring: Vec<u32> = cloth.edges.iter().filter(|e| crossing.at(e[0] as usize) != crossing.at(e[1] as usize)).flatten().copied().collect();
                            ring.iter().for_each(|&i| crossing.put(i as usize, true));
                        }
                    }
                    crew.each(chunks, 1, |piece| {
                        let c = piece.start;
                        let mut out = Vec::new();
                        if c < chunks_v {
                            for i in c * CHUNK..((c + 1) * CHUNK).min(n) {
                                let p = x.at(i);
                                tris.meet(&Around::point(p).wider(CLOTH_REACH), |t| {
                                    let q = cloth.tri[t];
                                    if q.iter().any(|&j| kin[i] == kin[j as usize]) {
                                        return;
                                    }
                                    let c = q.map(|j| x.at(j as usize));
                                    let w = on_triangle(p, c[0], c[1], c[2]);
                                    let d = sub(p, add(add(mul(c[0], w[0]), mul(c[1], w[1])), mul(c[2], w[2])));
                                    if dot(d, d) < CLOTH_REACH * CLOTH_REACH {
                                        out.push(Pair { i: [i as u32, q[0], q[1], q[2]], edges: false, thick: cloth.half[i] + cloth.half[q[0] as usize] });
                                    }
                                });
                            }
                        } else {
                            let c = c - chunks_v;
                            for e in c * CHUNK..((c + 1) * CHUNK).min(cloth.edges.len()) {
                                let a = cloth.edges[e];
                                let p = a.map(|j| x.at(j as usize));
                                edges.meet(&Around::point(p[0]).with(p[1]).wider(CLOTH_REACH), |f| {
                                    if f <= e {
                                        return;
                                    }
                                    let b = cloth.edges[f];
                                    if a.iter().any(|&i| b.iter().any(|&j| kin[i as usize] == kin[j as usize])) {
                                        return;
                                    }
                                    let q = b.map(|j| x.at(j as usize));
                                    let (s, t) = between_edges(p[0], p[1], q[0], q[1]);
                                    let d = sub(step(p[0], s, sub(p[1], p[0])), step(q[0], t, sub(q[1], q[0])));
                                    if dot(d, d) < CLOTH_REACH * CLOTH_REACH {
                                        out.push(Pair { i: [a[0], a[1], b[0], b[1]], edges: true, thick: cloth.half[a[0] as usize] + cloth.half[b[0] as usize] });
                                    }
                                });
                            }
                        }
                        found.put(c, out);
                    });
                    {
                        let (pairs, uses, first) = (pairs.alone(), uses.alone(), first.alone());
                        pairs.clear();
                        found.all().iter().for_each(|f| pairs.extend_from_slice(f));
                        touch.alone().clear();
                        touch.alone().resize(pairs.len(), NO_TOUCH);
                        first.fill(0);
                        pairs.iter().for_each(|p| p.i.iter().for_each(|&i| first[i as usize + 1] += 1));
                        for i in 0..n {
                            first[i + 1] += first[i];
                        }
                        uses.clear();
                        uses.resize(4 * pairs.len(), (0, 0));
                        let mut at = first[..n].to_vec();
                        for (c, p) in pairs.iter().enumerate() {
                            for (k, &i) in p.i.iter().enumerate() {
                                uses[at[i as usize] as usize] = (c as u32, k as u8);
                                at[i as usize] += 1;
                            }
                        }
                        let c = &mut count.alone()[0];
                        c.searches += 1;
                        c.pairs = c.pairs.max(pairs.len());
                    }
                }
            lap(1, &mut spent);
                let list = pairs.all();
                crew.each(list.len(), 256, |piece| for c in piece {
                    let p = &list[c];
                    let q = p.i.map(|i| x.at(i as usize));
                    let (w, inside) = if p.edges {
                        let (s, t) = between_edges(q[0], q[1], q[2], q[3]);
                        ([1.0 - s, s, t - 1.0, -t], s > 0.0 && s < 1.0 && t > 0.0 && t < 1.0)
                    } else {
                        let w = on_triangle(q[0], q[1], q[2], q[3]);
                        ([1.0, -w[0], -w[1], -w[2]], true)
                    };
                    let d = add(add(mul(q[0], w[0]), mul(q[1], w[1])), add(mul(q[2], w[2]), mul(q[3], w[3])));
                    let far = length(d);
                    let crossed = (0..4).any(|k| p.first(k) && crossing.at(p.i[k] as usize)) && (0..4).any(|k| !p.first(k) && crossing.at(p.i[k] as usize));
                    let n = if far > 1e-12 { mul(d, 1.0 / far) } else { [0.0; 3] };
                    // two edges that are nearest at an end of one are the business of that vertex: they only bound the step
                    touch.put(c, Touch { w, n, far: if crossed { f64::INFINITY } else { far }, pushes: inside, ..NO_TOUCH });
                });
            }

            lap(2, &mut spent);
            // ------------------------------------------------------ weight and air
            let keep = (-drag * dt).exp();
            crew.each(n, 1024, |piece| for i in piece {
                let p = x.at(i);
                before.put(i, p);
                if cloth.lift[i] == 0.0 {
                    continue;
                }
                let mut a = v.at(i);
                a[2] += gravity * cloth.fall[i] * dt;
                a = mul(a, keep);
                let speed = length(a);
                if speed > fastest {
                    a = mul(a, fastest / speed);
                }
                x.put(i, step(p, dt, a));
            });

            // The cloth first pulls as it did in the last step, all of it at once, and is then corrected: so its stretch at
            // rest is that of the material, though there is only one pass.
            for g in cloth.faces.1.windows(2) {
                crew.each(g[1] - g[0], 256, |piece| for c in piece {
                    let c = g[0] + c;
                    let f = &cloth.faces.0[c];
                    let l = held_by.at(c);
                    let id = f.i.map(|i| i as usize);
                    let old = id.map(|i| before.at(i));
                    let a = add(mul(sub(old[1], old[0]), f.u[0]), mul(sub(old[2], old[0]), f.u[1]));
                    let b = add(mul(sub(old[1], old[0]), f.v[0]), mul(sub(old[2], old[0]), f.v[1]));
                    let (p, q) = (l[0] / length(a).max(1e-9), l[1] / length(b).max(1e-9));
                    let g1 = add(add(mul(a, p * f.u[0]), mul(b, q * f.v[0])), mul(add(mul(b, f.u[0]), mul(a, f.v[0])), l[2]));
                    let g2 = add(add(mul(a, p * f.u[1]), mul(b, q * f.v[1])), mul(add(mul(b, f.u[1]), mul(a, f.v[1])), l[2]));
                    x.put(id[0], step(x.at(id[0]), -cloth.lift[id[0]], add(g1, g2)));
                    x.put(id[1], step(x.at(id[1]), cloth.lift[id[1]], g1));
                    x.put(id[2], step(x.at(id[2]), cloth.lift[id[2]], g2));
                });
            }
            for g in cloth.hinges.1.windows(2) {
                crew.each(g[1] - g[0], 256, |piece| for c in piece {
                    let (h, l) = (&cloth.hinges.0[g[0] + c], bent_by.at(g[0] + c));
                    for j in 0..4 {
                        let i = h.i[j] as usize;
                        x.put(i, step(x.at(i), cloth.lift[i] * h.k[j], l));
                    }
                });
            }
            lap(3, &mut spent);
            // ------------------------------------------------------ stretch and shear
            let calm = plan.calm_stretch / dt;
            for g in cloth.faces.1.windows(2) {
                crew.each(g[1] - g[0], 128, |piece| for c in piece {
                    let f = &cloth.faces.0[g[0] + c];
                    let mut held = held_by.at(g[0] + c);
                    let id = f.i.map(|i| i as usize);
                    let mut p = id.map(|i| x.at(i));
                    let old = id.map(|i| before.at(i));
                    let w = id.map(|i| cloth.lift[i]);
                    let mut near = false;
                    for (k, d) in [f.u, f.v].into_iter().enumerate() {
                        let s = [-(d[0] + d[1]), d[0], d[1]];
                        let along = |p: &[V; 3]| add(add(mul(p[0], s[0]), mul(p[1], s[1])), mul(p[2], s[2]));
                        let a = along(&p);
                        let l = length(a);
                        let weight = w[0] * s[0] * s[0] + w[1] * s[1] * s[1] + w[2] * s[2] * s[2];
                        if l < 1e-9 || weight == 0.0 {
                            continue;
                        }
                        let n = mul(a, 1.0 / l);
                        let rate = dot(n, sub(a, along(&old)));
                        let l = if k == 0 { l + 1.0 - wide[f.garment as usize] } else { l };
                        let mut push = -(l - 1.0 + calm * rate + f.soft[k] * held[k]) / ((1.0 + calm) * weight + f.soft[k]);
                        let most = OVER * (l - 1.0).abs().max((length(along(&old)) + l - length(a) - 1.0).abs()).max(1e-4) / f.soft[k];
                        held[k] = (held[k] + push).clamp(-most, most);
                        near |= l - 1.0 > 0.85 * f.limit;
                        if l - 1.0 > f.limit {                       // a hard stop, not a pull to carry over
                            push = push.min(-(l - 1.0 - f.limit) / weight);
                        }
                        for j in 0..3 {
                            p[j] = step(p[j], push * w[j] * s[j], n);
                        }
                    }
                    let a = add(mul(sub(p[1], p[0]), f.u[0]), mul(sub(p[2], p[0]), f.u[1]));
                    let b = add(mul(sub(p[1], p[0]), f.v[0]), mul(sub(p[2], p[0]), f.v[1]));
                    let g1 = add(mul(b, f.u[0]), mul(a, f.v[0]));
                    let g2 = add(mul(b, f.u[1]), mul(a, f.v[1]));
                    let g0 = mul(add(g1, g2), -1.0);
                    let weight = w[0] * dot(g0, g0) + w[1] * dot(g1, g1) + w[2] * dot(g2, g2);
                    if weight > 0.0 {
                        let rate = dot(g0, sub(p[0], old[0])) + dot(g1, sub(p[1], old[1])) + dot(g2, sub(p[2], old[2]));
                        let push = -(dot(a, b) + calm * rate + f.soft[2] * held[2]) / ((1.0 + calm) * weight + f.soft[2]);
                        let (a0, b0) = (add(mul(sub(old[1], old[0]), f.u[0]), mul(sub(old[2], old[0]), f.u[1])), add(mul(sub(old[1], old[0]), f.v[0]), mul(sub(old[2], old[0]), f.v[1])));
                        let most = OVER * dot(a, b).abs().max(dot(a0, b0).abs()).max(1e-4) / f.soft[2];
                        held[2] = (held[2] + push).clamp(-most, most);
                        p = [step(p[0], push * w[0], g0), step(p[1], push * w[1], g1), step(p[2], push * w[2], g2)];
                    }
                    held_by.put(g[0] + c, held.map(|h| h * plan.carry));
                    taut.put(g[0] + c, near);
                    for j in 0..3 {
                        x.put(id[j], p[j]);
                    }
                });
            }

            lap(4, &mut spent);
            // ------------------------------------------------------ bending
            let calm = plan.calm_bend / dt;
            for g in cloth.hinges.1.windows(2) {
                crew.each(g[1] - g[0], 256, |piece| for c in piece {
                    let h = &cloth.hinges.0[g[0] + c];
                    let id = h.i.map(|i| i as usize);
                    let (mut l, mut was, mut weight) = ([0.0; 3], [0.0; 3], 0.0);
                    for j in 0..4 {
                        l = step(l, h.k[j], x.at(id[j]));
                        was = step(was, h.k[j], before.at(id[j]));
                        weight += cloth.lift[id[j]] * h.k[j] * h.k[j];
                    }
                    let soft = 1.0 / (h.stiff * bend[h.garment as usize] * dt * dt);
                    let held = bent_by.at(g[0] + c);
                    let push = mul(add(add(l, mul(sub(l, was), calm)), mul(held, soft)), -1.0 / ((1.0 + calm) * weight + soft));
                    let (now, most) = (add(held, push), OVER * length(l).max(length(was)) / soft);
                    bent_by.put(g[0] + c, mul(now, plan.carry * (most / length(now).max(1e-300)).min(1.0)));
                    for j in 0..4 {
                        x.put(id[j], step(x.at(id[j]), cloth.lift[id[j]] * h.k[j], push));
                    }
                });
            }

            // ------------------------------------------------------ no further than the limit: the few triangles near it, in turn
            let few: Vec<&Face> = cloth.faces.0.iter().zip(taut.all()).filter(|(_, &t)| t).map(|(f, _)| f).collect();
            for _ in 0..LIMITING {
                for f in &few {
                    let id = f.i.map(|i| i as usize);
                    for (k, d) in [f.u, f.v].into_iter().enumerate() {
                        let s = [-(d[0] + d[1]), d[0], d[1]];
                        let a = add(add(mul(x.at(id[0]), s[0]), mul(x.at(id[1]), s[1])), mul(x.at(id[2]), s[2]));
                        let most = 0.95 * f.limit + if k == 0 { wide[f.garment as usize] } else { 1.0 };
                        let (l, weight) = (length(a), (0..3).map(|j| cloth.lift[id[j]] * s[j] * s[j]).sum::<f64>());
                        if l > most && weight > 0.0 {
                            for j in 0..3 {
                                x.put(id[j], step(x.at(id[j]), -(l - most) / (weight * l) * cloth.lift[id[j]] * s[j], a));
                            }
                        }
                    }
                }
            }

            // ------------------------------------------------------ seams, after all that could pull them open again
            for _ in 0..SEWING {
                for g in cloth.ties.1.windows(2) {
                    crew.each(g[1] - g[0], 256, |piece| for c in piece {
                        let ([a, b], long, lead) = cloth.ties.0[g[0] + c];
                        let (a, b) = (a as usize, b as usize);
                        let (p, q) = (x.at(a), x.at(b));
                        let d = sub(q, p);
                        let (far, w) = (length(d), cloth.lift[a] + cloth.lift[b]);
                        let over = far - long * ((closing - lead) / (1.0 - lead)).max(0.0);
                        if over > 0.0 && w > 0.0 {
                            let s = over / (far * w);
                            x.put(a, step(p, s * cloth.lift[a], d));
                            x.put(b, step(q, -s * cloth.lift[b], d));
                        }
                    });
                }
            }
            lap(5, &mut spent);
            let off_skin = |again: bool| {
                crew.each(n, CHUNK, |piece| for i in piece {
                    if cloth.lift[i] == 0.0 {
                        continue;
                    }
                    let [one, other] = hits.at(i);
                    // in a crease, between two walls of skin, a few turns bring the cloth out of it
                    let both = [one, other, one, other, one, other, one, other];
                    for s in &both[..if one.tri == u32::MAX { 0 } else if other.tri == u32::MAX { 1 } else { 8 }] {
                        let (p, q) = (x.at(i), body.point(m, s.tri as usize, s.w));
                        let deep = s.clear - dot(sub(p, q), s.n);
                        if deep <= 0.0 {
                            continue;
                        }
                        // cloth that was too close already comes out slowly; what it came nearer in this step it goes back
                        let was = dot(sub(before.at(i), body.point(m0, s.tri as usize, s.w)), s.n);
                        let new = (was - dot(sub(p, q), s.n)).max(0.0);
                        let deep = deep.min(plan.out_speed * dt + new);
                        eased.put(i, step(eased.at(i), (deep - new).max(0.0), s.n));
                        let mut p = step(p, deep, s.n);
                        let slip = sub(sub(p, before.at(i)), sub(q, body.point(m0, s.tri as usize, s.w)));
                        let slip = step(slip, -dot(slip, s.n), s.n);
                        let far = length(slip);
                        let hold = if again { 0.0 } else { deep * (rub[cloth.garment[i] as usize] * cloth.grip[i]).min(body.rub[s.tri as usize]) };
                        if far > 0.0 {
                            p = step(p, -(hold / far).min(1.0), slip);
                        }
                        x.put(i, p);
                    }
                });
            };
            // ------------------------------------------------------ the body pushes out and rubs
            if has_body {
                off_skin(false);
            }

            lap(6, &mut spent);
            // ------------------------------------------------------ cloth on cloth, and no step longer than is safe
            if plan.contact {
                let list = pairs.all();
                crew.each(list.len(), 512, |piece| for c in piece {
                    let mut o = touch.at(c);
                    let p = &list[c];
                    if o.far > 2.0 * p.thick {
                        continue;
                    }
                    let id = p.i.map(|i| i as usize);
                    let (mut d, mut was, mut weight) = ([0.0; 3], [0.0; 3], 0.0);
                    for j in 0..4 {
                        d = step(d, o.w[j], x.at(id[j]));
                        was = step(was, o.w[j], before.at(id[j]));
                        weight += o.w[j] * o.w[j] * cloth.lift[id[j]];
                    }
                    let deep = p.thick - dot(d, o.n);
                    if deep <= 0.0 || weight == 0.0 || !o.pushes {
                        continue;
                    }
                    let new = dot(sub(was, d), o.n).max(0.0);
                    let deep = deep.min(plan.out_speed * dt + new);
                    o.late = (deep - new).max(0.0) / weight;
                    let slip = sub(d, was);
                    let slip = step(slip, -dot(slip, o.n), o.n);
                    let far = length(slip);
                    let hold = |i: usize| rub[cloth.garment[i] as usize] * cloth.grip[i];
                    let hold = deep * hold(id[0]).min(hold(id[3]));
                    let mut push = mul(o.n, deep / weight);
                    if far > 0.0 {
                        push = step(push, -(hold / far).min(1.0) / weight, slip);
                    }
                    o.push = push;
                    touch.put(c, o);
                });
                crew.each(n, CHUNK, |piece| for i in piece {
                    let (mut sum, mut late, mut parts) = ([0.0; 3], [0.0; 3], 0.0);
                    for &(c, k) in &uses.all()[first.at(i) as usize..first.at(i + 1) as usize] {
                        let o = &touch.all()[c as usize];
                        if o.push != [0.0; 3] && o.w[k as usize] != 0.0 {
                            sum = step(sum, o.w[k as usize] * cloth.lift[i], o.push);
                            late = step(late, o.w[k as usize] * cloth.lift[i] * o.late, o.n);
                            parts += 1.0;
                        }
                    }
                    if parts > 0.0 {
                        x.put(i, step(x.at(i), 1.0 / parts, sum));
                        eased.put(i, step(eased.at(i), 1.0 / parts, late));
                    }
                });
            }
            // Where an edge passes through a triangle, the two go the way that shortens the line along which they cross.
            for &(e, t) in &tangles {
                let (a, b) = (cloth.edges[e as usize].map(|i| i as usize), cloth.tri[t as usize].map(|i| i as usize));
                let (p, q, c) = (x.at(a[0]), x.at(a[1]), b.map(|i| x.at(i)));
                if !passes(p, q, c[0], c[1], c[2]) {
                    continue;
                }
                let unit = |v: V| mul(v, 1.0 / length(v).max(1e-12));
                let (along, up) = (unit(sub(q, p)), unit(cross(sub(c[1], c[0]), sub(c[2], c[0]))));
                let steep = dot(along, up);
                let steep = if steep.abs() < 0.1 { 0.1f64.copysign(steep) } else { steep };
                let mut way = [0.0; 3];
                for w in cloth.wings[e as usize].into_iter().filter(|&w| w != u32::MAX) {
                    let out = sub(x.at(w as usize), p);
                    let line = unit(cross(cross(sub(q, p), out), up));
                    let into = step(out, -dot(out, along), along);
                    let line = if dot(line, into) < 0.0 { mul(line, -1.0) } else { line };
                    way = add(way, step(line, -2.0 * dot(along, line) / steep, up));
                }
                let push = mul(way, plan.untangle * dt / length(way).max(0.2));
                let s = (dot(sub(c[0], p), up) / dot(sub(q, p), up)).clamp(0.0, 1.0);
                let w = on_triangle(step(p, s, sub(q, p)), c[0], c[1], c[2]);
                for (i, w) in [(a[0], s - 1.0), (a[1], -s), (b[0], w[0]), (b[1], w[1]), (b[2], w[2])] {
                    if cloth.lift[i] > 0.0 {
                        x.put(i, step(x.at(i), -w, push));
                    }
                }
            }
            // Where layers are pinched between two walls of skin, they must not have pushed each other into it.
            if has_body && plan.contact {
                off_skin(true);
            }
            crew.each(n, 1024, |piece| for i in piece {
                let (from, mut way) = (before.at(i), sub(x.at(i), before.at(i)));
                let long = length(way);
                if long > fastest * dt {
                    way = mul(way, fastest * dt / long);
                    x.put(i, add(from, way));
                }
            });
            if plan.contact {
                // The nearest points of two pieces of cloth span two planes that keep them apart. They cannot cross while no
                // vertex of one goes further toward the other, along that direction, than there is room.
                let list = pairs.all();
                let near = 2.0 * plan.fastest * dt + LEAST;
                let room = |o: &Touch| 0.8 * (o.far - LEAST).max(0.0);
                let ways = |p: &Pair, o: &Touch| {
                    let way: [f64; 4] = std::array::from_fn(|k| { let i = p.i[k] as usize; dot(sub(x.at(i), before.at(i)), o.n) });
                    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
                    for k in 0..4 {
                        if p.first(k) { low = low.min(way[k]) } else { high = high.max(way[k]) }
                    }
                    (way, low, high)
                };
                for _ in 0..PARTINGS {
                    let any = crew.most(list.len(), 512, |piece| {
                        let mut any = 0.0;
                        for c in piece {
                            let (p, mut o) = (&list[c], touch.at(c));
                            if o.far > near {
                                continue;
                            }
                            let (way, low, high) = ways(p, &o);
                            let mut apart = [0.0; 4];
                            if high - low > room(&o) * (1.0 + 1e-9) + 1e-12 {
                                any = 1.0;
                                let (mid, half) = (0.5 * (low + high), 0.45 * room(&o));
                                for k in 0..4 {
                                    apart[k] = if p.first(k) { (mid - half - way[k]).max(0.0) } else { (mid + half - way[k]).min(0.0) };
                                }
                            }
                            if apart != o.apart {
                                o.apart = apart;
                                touch.put(c, o);
                            }
                        }
                        any
                    });
                    if any == 0.0 {
                        break;
                    }
                    crew.each(n, CHUNK, |piece| for i in piece {
                        let (mut sum, mut parts) = ([0.0; 3], 0.0);
                        for &(c, k) in &uses.all()[first.at(i) as usize..first.at(i + 1) as usize] {
                            let o = &touch.all()[c as usize];
                            if o.apart[k as usize] != 0.0 {
                                sum = step(sum, o.apart[k as usize], o.n);
                                parts += 1.0;
                            }
                        }
                        if parts > 0.0 && cloth.lift[i] > 0.0 {
                            x.put(i, step(x.at(i), 1.0 / parts, sum));
                        }
                    });
                }
                // What still would meet goes no further than 0.4 of its room, in any direction. That may bring it into the way
                // of something that counted on it to go on, which then is held as well.
                held.alone().fill(false);
                loop {
                    let found = crew.most(list.len(), 512, |piece| {
                        let mut any = 0.0;
                        for c in piece {
                            let (p, o) = (&list[c], &touch.all()[c]);
                            if o.far > near || p.i.iter().all(|&i| held.at(i as usize)) {
                                continue;
                            }
                            let (_, low, high) = ways(p, o);
                            if high - low > room(o) * (1.0 + 1e-6) + 1e-11 || o.n == [0.0; 3] {
                                any = 1.0;
                                p.i.iter().for_each(|&i| caught[i as usize].store(true, Ordering::Relaxed));
                            }
                        }
                        any
                    });
                    if found == 0.0 {
                        break;
                    }
                    let c = &mut count.alone()[0];
                    for i in 0..n {
                        if caught[i].swap(false, Ordering::Relaxed) && !held.at(i) {
                            held.put(i, true);
                            c.held += 1;
                            let most = uses.all()[first.at(i) as usize..first.at(i + 1) as usize].iter().map(|u| 0.5 * room(&touch.all()[u.0 as usize])).fold(f64::INFINITY, f64::min);
                            let way = sub(x.at(i), before.at(i));
                            let long = length(way);
                            if long > most {
                                x.put(i, step(before.at(i), most / long, way));
                            }
                        }
                    }
                }
                let c = &mut count.alone()[0];
                c.nearest = c.nearest.min(1.0 / crew.most(list.len(), 1024, |piece| piece.map(|c| 1.0 / touch.all()[c].far.max(1e-300)).fold(0.0, f64::max)).max(1e-300));
            }
            crew.each(n, 1024, |piece| for i in piece {
                // cloth pinched between two walls of skin does not swing: it hardly keeps any speed, or it would tremble there
                let [one, other] = hits.at(i);
                let pinched = other.tri != u32::MAX && one.clear < cloth.clear[i];
                // what only ended an overlap is no speed, as far as the vertex did move that way
                let (way, late) = (sub(x.at(i), before.at(i)), eased.at(i));
                let share = (dot(way, late) / dot(late, late).max(1e-300)).clamp(0.0, 1.0);
                v.put(i, mul(step(way, -share, late), if pinched { PINCHED } else { 1.0 } / dt));
                eased.put(i, [0.0; 3]);
            });
            if plan.keep.contains(&(i + 1)) {
                kept.alone().push(x.all().to_vec());
            }
            lap(7, &mut spent);
            if i + 1 == plan.steps {
                count.alone()[0].spent = spent;
                let c = &mut count.alone()[0];
                c.touching = touch.all().iter().filter(|o| o.push != [0.0; 3]).count();
                c.crossed = tangles.len();
                c.speed = v.all().iter().map(|&a| length(a)).fold(0.0, f64::max);
            }
        }
    });
    let count = count.all()[0];
    (x.into_inner(), v.into_inner(), kept.into_inner(), count)
}

fn points(a: &[f64]) -> Vec<V> {
    a.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect()
}

fn corners(a: &[i64], n: usize) -> PyResult<Vec<[u32; 3]>> {
    check(a.iter().all(|&i| i >= 0 && (i as usize) < n), "a corner is out of range")?;
    Ok(a.chunks_exact(3).map(|t| [t[0] as u32, t[1] as u32, t[2] as u32]).collect())
}

fn edges_of(tri: &[[u32; 3]]) -> Vec<([u32; 2], u32, u8)> {
    let mut all: Vec<_> = tri.iter().enumerate().flat_map(|(t, c)| (0..3u8).map(move |k| {
        let (a, b) = (c[k as usize], c[(k as usize + 1) % 3]);
        ([a.min(b), a.max(b)], t as u32, k)
    })).collect();
    all.sort_unstable();
    all
}

fn array<'py>(py: Python<'py>, x: &[V]) -> Bound<'py, PyArray2<f64>> {
    numpy::ndarray::Array2::from_shape_vec((x.len(), 3), x.concat()).expect("three numbers a point").into_pyarray(py)
}

/// One stretch of time of a cloth on a body, see geosky/people/cloth.py.
///
/// ``x``, ``v``: positions and velocities. ``vertex``: for each one [pinned, garment, friction factor, half the thickness,
/// clearance from the skin]. ``kin``: vertices with the same number belong together at a seam. ``tri`` with ``rest``, the
/// flat pattern of each triangle's corners (6 numbers), and ``fabric`` for each: [mass, warp, weft and shear stiffness,
/// bending stiffness, largest stretch], per square meter. ``ties``: pairs of vertices that close, and how much
/// earlier than the last ones, in thousandths of the time that closing takes. ``frames``, ``skin``,
/// ``times``, ``rub``: the body, its triangles, when each frame is reached, friction of each triangle. ``when``,
/// ``table``: rows of [gravity, share of the seam gaps still open, drag, share of the fastest speed allowed, then for each garment friction,
/// bending factor, and width of the pattern as a factor]. ``span``: [from, to, longest step]. ``keep``: moments to keep the positions of. ``rules``: [fastest speed,
/// damping time of stretch, of bending, 1 for cloth on cloth, speed at which contacts push out,
/// share of the pull in the cloth that is carried from step to step, largest stiffness times step squared over inertia, how fast
/// crossed cloth is drawn apart].
/// Returns positions, velocities, the kept positions, and counts.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn cloth_run<'py>(py: Python<'py>, x: PyReadonlyArray2<'py, f64>, v: PyReadonlyArray2<'py, f64>, vertex: PyReadonlyArray2<'py, f64>,
                      kin: PyReadonlyArray1<'py, i64>, tri: PyReadonlyArray2<'py, i64>, rest: PyReadonlyArray2<'py, f64>, fabric: PyReadonlyArray2<'py, f64>,
                      ties: PyReadonlyArray2<'py, i64>, frames: PyReadonlyArray3<'py, f32>, skin: PyReadonlyArray2<'py, i64>, times: PyReadonlyArray1<'py, f64>,
                      rub: PyReadonlyArray1<'py, f64>, when: PyReadonlyArray1<'py, f64>, table: PyReadonlyArray2<'py, f64>, span: [f64; 3],
                      keep: PyReadonlyArray1<'py, f64>, rules: [f64; 8], threads: usize)
    -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Vec<Bound<'py, PyArray2<f64>>>, Bound<'py, PyArray1<f64>>)> {
    let n = x.shape()[0];
    let width = table.shape()[1];
    check(x.shape()[1] == 3 && v.shape() == [n, 3] && vertex.shape() == [n, 5] && kin.shape()[0] == n, "the arrays of the vertices differ in length")?;
    check(tri.shape()[1] == 3 && rest.shape() == [tri.shape()[0], 6] && fabric.shape() == [tri.shape()[0], 6], "the arrays of the triangles differ in length")?;
    check(ties.shape()[1] == 3 && frames.shape()[2] == 3 && frames.shape()[0] == times.shape()[0] && skin.shape()[1] == 3 && rub.shape()[0] == skin.shape()[0], "the arrays of the body or the seams do not fit")?;
    check(when.shape()[0] == table.shape()[0] && when.shape()[0] > 0 && width >= 7 && width % 3 == 1 && !times.is_empty(), "the table over time does not fit")?;
    check(span[1] >= span[0] && span[2] > 0.0, "the span of time is empty")?;
    let garments = (width - 4) / 3;
    let (vertex, kin, tie) = (flat(&vertex), flat(&kin), flat(&ties));
    check(tie.chunks_exact(3).all(|t| t[..2].iter().all(|&i| i >= 0 && (i as usize) < n) && (0..1000).contains(&t[2])), "a seam names a vertex that is not there")?;
    check(vertex.chunks_exact(5).all(|p| p[1] >= 0.0 && (p[1] as usize) < garments), "a garment is out of range")?;
    let x = points(&flat(&x));
    let v = points(&flat(&v));
    check(x.iter().chain(&v).flatten().all(|a| a.is_finite()), "a position is not a number")?;
    let tri = corners(&flat(&tri), n)?;
    let (rest, fabric) = (flat(&rest), flat(&fabric));
    let bodies = frames.shape()[1];
    let body = Body { frames: flat(&frames).into_owned(), normals: Vec::new(), count: bodies, tri: corners(&flat(&skin), bodies)?, times: flat(&times).into_owned(),
                      rub: flat(&rub).into_owned(), moves: Vec::new() };
    let table = Table { times: flat(&when).into_owned(), rows: flat(&table).into_owned(), width };
    let keep = flat(&keep).into_owned();

    let steps = ((span[1] - span[0]) / span[2]).ceil() as usize;
    let dt = (span[1] - span[0]) / steps.max(1) as f64;
    let (x, v, kept, count) = py.detach(move || {
        let mut body = body;
        let frame = |k: usize| &body.frames[3 * k * bodies..3 * (k + 1) * bodies];
        body.moves = (0..body.times.len()).map(|k| k + 1 < body.times.len() && frame(k) != frame(k + 1)).collect();
        let mut normals: Vec<f32> = Vec::with_capacity(body.frames.len());
        for k in 0..body.times.len() {
            if k > 0 && !body.moves[k - 1] {
                normals.extend_from_within(3 * (k - 1) * bodies..);
                continue;
            }
            let p: Vec<V> = frame(k).chunks_exact(3).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
            normals.extend(vertex_normals(&p, &body.tri).iter().flatten().map(|&a| a as f32));
        }
        body.normals = normals;

        let flat_corner = |t: usize, k: usize| [rest[6 * t + 2 * k], rest[6 * t + 2 * k + 1]];
        let mut mass = vec![0f64; n];
        let mut area = Vec::with_capacity(tri.len());
        let mut faces = Vec::with_capacity(tri.len());
        for (t, c) in tri.iter().enumerate() {
            let (p, q, r) = (flat_corner(t, 0), flat_corner(t, 1), flat_corner(t, 2));
            let (a, b) = ([q[0] - p[0], q[1] - p[1]], [r[0] - p[0], r[1] - p[1]]);
            let det = a[0] * b[1] - a[1] * b[0];
            let s = 0.5 * det.abs().max(1e-12);
            let k = &fabric[6 * t..6 * t + 6];
            area.push(s);
            c.iter().for_each(|&i| mass[i as usize] += s * k[0] / 3.0);
            let det = if det.abs() < 1e-12 { 1e-12f64.copysign(det) } else { det };
            faces.push(Face { i: *c, garment: vertex[5 * c[0] as usize + 1] as u32, u: [b[1] / det, -a[1] / det], v: [-b[0] / det, a[0] / det],
                              soft: [k[1], k[2], k[3]].map(|e| 1.0 / (e.max(1e-9) * s * dt * dt)), limit: k[5] });
        }
        // Where cloth is stiff for its weight, a step would be too long for it. As only the state of rest matters, such
        // vertices get more inertia and keep their weight: they move more slowly, to the same place.
        let mut firm = vec![0f64; n];
        for f in &faces {
            for (k, &i) in f.i.iter().enumerate() {
                let g = |d: [f64; 2]| [-(d[0] + d[1]), d[0], d[1]][k].powi(2);
                firm[i as usize] += g(f.u) / f.soft[0] + g(f.v) / f.soft[1];
            }
        }
        let mut edges = Vec::new();
        let mut wings = Vec::new();
        let mut hinges = Vec::new();
        let sides = edges_of(&tri);
        let garment = |i: u32| vertex[5 * i as usize + 1] as u32;
        let mut at = 0;
        while at < sides.len() {
            let mut to = at + 1;
            while to < sides.len() && sides[to].0 == sides[at].0 { to += 1; }
            edges.push(sides[at].0);
            let third = |(_, t, k): ([u32; 2], u32, u8)| tri[t as usize][(k as usize + 2) % 3];
            wings.push([third(sides[at]), if to > at + 1 { third(sides[at + 1]) } else { u32::MAX }]);
            if to == at + 2 {
                // the edge's ends are counted from the lower number; in the flat each side has them in its own order
                let half = |(e, t, k): ([u32; 2], u32, u8)| {
                    let (t, k) = (t as usize, k as usize);
                    let (mut a, mut b) = (flat_corner(t, k), flat_corner(t, (k + 1) % 3));
                    if tri[t][k] != e[0] { std::mem::swap(&mut a, &mut b); }
                    let o = flat_corner(t, (k + 2) % 3);
                    (cot(a, b, o), cot(b, a, o), tri[t][(k + 2) % 3], t)
                };
                let ((a0, b0, c, s), (a1, b1, d, t)) = (half(sides[at]), half(sides[at + 1]));
                let e = sides[at].0;
                let stiff = 0.5 * (fabric[6 * s + 4] + fabric[6 * t + 4]) / (area[s] + area[t]);     // so that a sheet on a cylinder has the energy B/2r^2 of a plate
                if stiff > 0.0 && c != d {
                    hinges.push(Hinge { i: [e[0], e[1], c, d], k: [b0 + b1, a0 + a1, -a0 - b0, -a1 - b1], stiff, garment: garment(e[0]) });
                }
            }
            at = to;
        }
        let mut bent = vec![0f64; garments];                         // the most each garment resists bending in this span
        let mut row = vec![0.0; width];
        for t in table.times.iter().copied().chain([span[0], span[1]]).filter(|t| (span[0]..=span[1]).contains(t)) {
            table.at(t, &mut row);
            (0..garments).for_each(|g| bent[g] = bent[g].max(row[4 + garments + g]));
        }
        for h in &hinges {                                         // each pulls along with some twenty others, hence the factor
            for (&i, k) in h.i.iter().zip(h.k) {
                firm[i as usize] += 5.0 * k * k * h.stiff * bent[h.garment as usize] * dt * dt;
            }
        }
        let inert: Vec<f64> = mass.iter().zip(&firm).map(|(&m, &k)| if m > 0.0 { (k / (m * rules[6])).max(1.0) } else { 1.0 }).collect();
        let column = |k: usize| vertex.iter().skip(k).step_by(5).copied().collect::<Vec<f64>>();
        let ties: Vec<([u32; 2], f64, f64)> = tie.chunks_exact(3).map(|t| ([t[0] as u32, t[1] as u32], length(sub(x[t[0] as usize], x[t[1] as usize])), 0.001 * t[2] as f64)).filter(|t| t.0[0] != t.0[1]).collect();
        let cloth = Cloth {
            n,
            lift: (0..n).map(|i| if vertex[5 * i] != 0.0 || mass[i] <= 0.0 { 0.0 } else { 1.0 / (mass[i] * inert[i]) }).collect(),
            fall: inert.iter().map(|s| 1.0 / s).collect(),
            kin: kin.iter().map(|&k| k as u32).collect(),
            garment: (0..n as u32).map(garment).collect(),
            grip: column(2), half: column(3), clear: column(4),
            faces: in_colors(&faces, n, |f| f.i.to_vec()),
            hinges: in_colors(&hinges, n, |h| h.i.to_vec()),
            ties: in_colors(&ties, n, |t| t.0.to_vec()),
            tri, edges, wings,
        };
        let plan = Plan { t0: span[0], dt, steps, fastest: rules[0], calm_stretch: rules[1], calm_bend: rules[2], contact: rules[3] != 0.0, out_speed: rules[4], carry: rules[5], untangle: rules[7],
                          keep: keep.iter().filter(|&&t| t > span[0] && t <= span[1] + 1e-9).map(|&t| (((t - span[0]) / dt).round() as usize).max(1)).collect() };
        run(&cloth, &body, &table, &plan, x, v, threads.clamp(1, 64))
    });
    let kept = kept.iter().map(|k| array(py, k)).collect();
    let spent = count.spent;
    let mut count = vec![steps as f64, count.searches as f64, count.pairs as f64, count.touching as f64, count.held as f64, count.nearest, count.speed, count.crossed as f64];
    count.extend(spent);
    Ok((array(py, &x), array(py, &v), kept, count.into_pyarray(py)))
}

/// Pairs (edge, triangle) in which an edge of ``v``, ``tri`` passes through a triangle of ``other``, ``skin``; edges and
/// triangles that share a vertex number are left out if ``same``. Rows of [vertex, vertex, triangle].
#[pyfunction]
pub fn cloth_crossings<'py>(py: Python<'py>, v: PyReadonlyArray2<'py, f64>, tri: PyReadonlyArray2<'py, i64>, other: PyReadonlyArray2<'py, f64>,
                            skin: PyReadonlyArray2<'py, i64>, same: bool) -> PyResult<Bound<'py, PyArray2<i64>>> {
    check(v.shape()[1] == 3 && other.shape()[1] == 3 && tri.shape()[1] == 3 && skin.shape()[1] == 3, "points and triangles have three numbers")?;
    let (v, w) = (points(&flat(&v)), points(&flat(&other)));
    let (tri, skin) = (corners(&flat(&tri), v.len())?, corners(&flat(&skin), w.len())?);
    let out = py.detach(|| {
        let around = |t: &[u32; 3]| Around::point(w[t[0] as usize]).with(w[t[1] as usize]).with(w[t[2] as usize]);
        let tree = Tree::new(&skin.iter().map(around).collect::<Vec<_>>());
        let mut out = Vec::new();
        let mut edges: Vec<[u32; 2]> = edges_of(&tri).into_iter().map(|e| e.0).collect();
        edges.dedup();
        for [a, b] in edges {
            let (p, q) = (v[a as usize], v[b as usize]);
            let mut hit = Vec::new();
            tree.meet(&Around::point(p).with(q), |t| {
                let c = skin[t];
                if (!same || !(c.contains(&a) || c.contains(&b))) && passes(p, q, w[c[0] as usize], w[c[1] as usize], w[c[2] as usize]) {
                    hit.push(t as i64);
                }
            });
            hit.sort_unstable();
            hit.into_iter().for_each(|t| out.extend([a as i64, b as i64, t]));
        }
        out
    });
    Ok(numpy::ndarray::Array2::from_shape_vec((out.len() / 3, 3), out).expect("three numbers a row").into_pyarray(py))
}

/// How far each point is outside a closed surface, meters; below 0 it is inside.
#[pyfunction]
pub fn cloth_outside<'py>(py: Python<'py>, p: PyReadonlyArray2<'py, f64>, v: PyReadonlyArray2<'py, f64>, tri: PyReadonlyArray2<'py, i64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    check(p.shape()[1] == 3 && v.shape()[1] == 3 && tri.shape()[1] == 3 && tri.shape()[0] > 0, "points and triangles have three numbers")?;
    let (p, v) = (points(&flat(&p)), points(&flat(&v)));
    let tri = corners(&flat(&tri), v.len())?;
    let out: Vec<f64> = py.detach(|| {
        let normal = vertex_normals(&v, &tri);
        let c = |t: usize| tri[t].map(|i| v[i as usize]);
        let tree = Tree::new(&(0..tri.len()).map(|t| { let c = c(t); Around::point(c[0]).with(c[1]).with(c[2]) }).collect::<Vec<_>>());
        let foot = |p: V, t: usize| { let c = c(t); let w = on_triangle(p, c[0], c[1], c[2]); (w, add(add(mul(c[0], w[0]), mul(c[1], w[1])), mul(c[2], w[2]))) };
        p.iter().map(|&p| {
            let (t, far) = tree.nearest(p, |t| { let d = sub(p, foot(p, t).1); dot(d, d) });
            let (w, q) = foot(p, t);
            let m = tri[t].map(|i| normal[i as usize]);
            let up = add(add(mul(m[0], w[0]), mul(m[1], w[1])), mul(m[2], w[2]));
            if dot(sub(p, q), up) < 0.0 { -far.sqrt() } else { far.sqrt() }
        }).collect()
    });
    Ok(out.into_pyarray(py))
}
