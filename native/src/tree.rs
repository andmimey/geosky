//! Sums over a tree stored as a parent array, and the mechanics of its branches.
//! Twins of geosky/trees/topology.py, store.py and parts of sim.py.

use numpy::ndarray::{Array2, ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyReadwriteArray2,
            PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat};

type V3 = [f64; 3];

/// Nodes below which one thread is quicker than many.
const SMALL: usize = 24_000;
const TASK: usize = 8_192;

#[inline(always)]
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

#[inline(always)]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// ``_unit`` in sim.py.
#[inline(always)]
fn unit(v: V3) -> V3 {
    let n = norm(v).max(1e-12);
    [v[0] / n, v[1] / n, v[2] / n]
}

fn triples(s: &[f64]) -> &[V3] {
    s.as_chunks::<3>().0
}

fn triples_mut(s: &mut [f64]) -> &mut [V3] {
    s.as_chunks_mut::<3>().0
}

// ------------------------------------------------------------------------------ sums along paths

trait Item: Copy + Send + Sync {
    const ZERO: Self;
    fn plus(self, other: Self) -> Self;
}

impl Item for f64 {
    const ZERO: f64 = 0.0;
    #[inline(always)]
    fn plus(self, other: f64) -> f64 {
        self + other
    }
}

impl Item for V3 {
    const ZERO: V3 = [0.0; 3];
    #[inline(always)]
    fn plus(self, o: V3) -> V3 {
        [self[0] + o[0], self[1] + o[1], self[2] + o[2]]
    }
}

/// Every node's sum over itself and its ancestors, by pointer doubling. After k passes a node holds the sum
/// over its nearest 2^k ancestors, put together from two halves, and it is this order of adding that the
/// Python twin has.
fn doubled<T: Item>(parent: &[i64], acc: &mut Vec<T>) {
    let n = parent.len();
    let ordered = parent.iter().enumerate().all(|(i, &p)| p < i as i64);
    if ordered && n < SMALL {
        // Going from the last node to the first, an ancestor still holds what it held in the last pass.
        let mut anc: Vec<u32> = parent.iter().map(|&p| if p < 0 { u32::MAX } else { p as u32 }).collect();
        let mut live: Vec<u32> = (0..n as u32).rev().filter(|&i| anc[i as usize] != u32::MAX).collect();
        while !live.is_empty() {
            live.retain(|&i| {
                let i = i as usize;
                let a = anc[i] as usize;
                acc[i] = acc[i].plus(acc[a]);
                anc[i] = anc[a];
                anc[i] != u32::MAX
            });
        }
        return;
    }
    let mut anc: Vec<u32> = parent.iter().map(|&p| if p < 0 { n as u32 } else { p as u32 }).collect();
    anc.push(n as u32);
    acc.push(T::ZERO);
    let mut next = vec![T::ZERO; n + 1];
    let mut next_anc = vec![n as u32; n + 1];
    loop {
        let more = {
            let (from, from_anc) = (&acc[..], &anc[..]);
            next[..n].par_chunks_mut(TASK).zip(next_anc[..n].par_chunks_mut(TASK)).enumerate().map(|(c, (out, out_anc))| {
                let mut more = false;
                for (k, (o, oa)) in out.iter_mut().zip(out_anc.iter_mut()).enumerate() {
                    let i = c * TASK + k;
                    let a = from_anc[i] as usize;
                    if a == n {
                        *o = from[i];
                        *oa = n as u32;
                    } else {
                        *o = from[i].plus(from[a]);
                        *oa = from_anc[a];
                        more |= *oa != n as u32;
                    }
                }
                more
            }).reduce(|| false, |a, b| a | b)
        };
        std::mem::swap(acc, &mut next);
        std::mem::swap(&mut anc, &mut next_anc);
        if !more {
            break;
        }
    }
    acc.truncate(n);
}

/// ``path_sum`` in topology.py, for one number or a vector of three per node.
#[pyfunction]
pub fn path_sum<'py>(py: Python<'py>, parent: PyReadonlyArray1<'py, i64>, values: PyReadonlyArrayDyn<'py, f64>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = values.shape().to_vec();
    let (parent, values) = (flat(&parent), flat(&values));
    let n = parent.len();
    check(shape[0] == n && (shape.len() == 1 || shape[1..] == [3]), "path_sum takes one number or three per node")?;
    check(parent.iter().all(|&p| p < n as i64), "a parent is out of range")?;
    let out: Vec<f64> = py.detach(|| {
        if shape.len() == 1 {
            let mut acc = values.to_vec();
            doubled(&parent, &mut acc);
            acc
        } else {
            let mut acc = triples(&values).to_vec();
            doubled(&parent, &mut acc);
            acc.into_flattened()
        }
    });
    Ok(ArrayD::from_shape_vec(IxDyn(&shape), out).unwrap().into_pyarray(py))
}

// ---------------------------------------------------------------------------------- structure

type Ints<'py> = Bound<'py, PyArray1<i64>>;
type Flags<'py> = Bound<'py, PyArray1<bool>>;

/// The arrays of ``Topology``: depth, is_main, is_head, order, head, index, child_count, and the children of each
/// node one after another with the place where those of a node begin. None if a parent comes after its child,
/// which geosky's own trees never have.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn topology<'py>(py: Python<'py>, parent: PyReadonlyArray1<'py, i64>, main: PyReadonlyArray1<'py, i64>)
    -> PyResult<Option<(Ints<'py>, Flags<'py>, Flags<'py>, Ints<'py>, Ints<'py>, Ints<'py>, Ints<'py>, Ints<'py>, Ints<'py>)>> {
    let (parent, main) = (flat(&parent), flat(&main));
    let n = parent.len();
    check(main.len() == n, "parent and main differ in length")?;
    if !parent.iter().enumerate().all(|(i, &p)| p < i as i64) {
        return Ok(None);
    }
    let made = py.detach(|| {
        let mut depth = vec![0i64; n];
        let mut is_main = vec![false; n];
        let mut is_head = vec![false; n];
        let mut order = vec![0i64; n];
        let mut head = vec![0i64; n];
        let mut index = vec![0i64; n];
        let mut count = vec![0i64; n];
        for i in 0..n {
            if parent[i] < 0 {
                head[i] = i as i64;
                continue;
            }
            let p = parent[i] as usize;
            count[p] += 1;
            depth[i] = depth[p] + 1;
            is_main[i] = main[p] == i as i64;
            is_head[i] = !is_main[i];
            order[i] = order[p] + is_head[i] as i64;
            if is_main[i] {
                head[i] = head[p];
                index[i] = index[p] + 1;
            } else {
                head[i] = i as i64;
            }
        }
        let mut first = vec![0i64; n + 1];
        for i in 0..n {
            first[i + 1] = first[i] + count[i];
        }
        let mut place = first[..n].to_vec();
        let mut children = vec![0i64; first[n] as usize];
        for i in 0..n {
            if parent[i] >= 0 {
                let p = parent[i] as usize;
                children[place[p] as usize] = i as i64;
                place[p] += 1;
            }
        }
        (depth, is_main, is_head, order, head, index, count, first, children)
    });
    let (a, b, c, d, e, f, g, h, i) = made;
    Ok(Some((a.into_pyarray(py), b.into_pyarray(py), c.into_pyarray(py), d.into_pyarray(py), e.into_pyarray(py), f.into_pyarray(py),
             g.into_pyarray(py), h.into_pyarray(py), i.into_pyarray(py))))
}

/// Sums toward the root. A node takes its children in the order of their numbers, each with its own sum complete,
/// which is how the level by level sum of the Python twin adds them.
fn gather<T: Item>(first: &[i64], children: &[i64], acc: &mut [T]) {
    for p in (0..acc.len()).rev() {
        let mut sum = acc[p];
        for &c in &children[first[p] as usize..first[p + 1] as usize] {
            sum = sum.plus(acc[c as usize]);
        }
        acc[p] = sum;
    }
}

fn check_children(n: usize, first: &[i64], children: &[i64]) -> PyResult<()> {
    check(first.len() == n + 1 && first[n] as usize == children.len(), "the lists of children do not fit the nodes")
}

/// ``Topology.subtree_sum``.
#[pyfunction]
pub fn subtree_sum<'py>(py: Python<'py>, first: PyReadonlyArray1<'py, i64>, children: PyReadonlyArray1<'py, i64>,
                        values: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (first, children, values) = (flat(&first), flat(&children), flat(&values));
    check_children(values.len(), &first, &children)?;
    let out = py.detach(|| {
        let mut acc = values.to_vec();
        gather(&first, &children, &mut acc);
        acc
    });
    Ok(out.into_pyarray(py))
}

/// ``Topology.descendants_of`` for a tree whose parents come before their children.
#[pyfunction]
pub fn descendants<'py>(py: Python<'py>, parent: PyReadonlyArray1<'py, i64>, flags: PyReadonlyArray1<'py, bool>) -> PyResult<Flags<'py>> {
    let (parent, flags) = (flat(&parent), flat(&flags));
    check(parent.len() == flags.len() && parent.iter().enumerate().all(|(i, &p)| p < i as i64), "a parent comes after its child")?;
    let mut out = flags.to_vec();
    for i in 0..out.len() {
        if !out[i] && parent[i] >= 0 {
            out[i] = out[parent[i] as usize];
        }
    }
    Ok(out.into_pyarray(py))
}

/// ``Topology.choose_main``: of equal scores the later child wins, as in a stable sort.
#[pyfunction]
pub fn choose_main<'py>(py: Python<'py>, parent: PyReadonlyArray1<'py, i64>, score: PyReadonlyArray1<'py, f64>,
                        eligible: PyReadonlyArray1<'py, bool>) -> PyResult<Ints<'py>> {
    let (parent, score, eligible) = (flat(&parent), flat(&score), flat(&eligible));
    let n = parent.len();
    check(score.len() == n && eligible.len() == n && parent.iter().all(|&p| p < n as i64), "the arrays differ in length")?;
    let mut main = vec![-1i64; n];
    for i in 0..n {
        if parent[i] < 0 || !eligible[i] {
            continue;
        }
        let best = &mut main[parent[i] as usize];
        // a score that is not a number sorts last, so it wins
        if *best < 0 || score[i].is_nan() || score[i] >= score[*best as usize] {
            *best = i as i64;
        }
    }
    Ok(main.into_pyarray(py))
}

// ------------------------------------------------------------------------------------ storage

/// Close the gaps in several arrays: rows whose ``keep`` is false go, the others move up. Each array is given as rows
/// of bytes, and what is left over at its end is not touched. The inner loop of ``Store.compact``.
#[pyfunction]
pub fn compact(py: Python<'_>, mut arrays: Vec<PyReadwriteArray2<'_, u8>>, keep: PyReadonlyArray1<'_, bool>) -> PyResult<()> {
    let keep = flat(&keep);
    let mut all = Vec::with_capacity(arrays.len());
    for rows in &mut arrays {
        let width = rows.shape()[1];
        check(rows.shape()[0] == keep.len(), "keep needs one flag per row")?;
        all.push((width, rows.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("the rows must be contiguous"))?));
    }
    py.detach(|| {
        // stretches of rows that stay together: where they are and how many
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (i, _) in keep.iter().enumerate().filter(|(_, &k)| k) {
            match runs.last_mut() {
                Some((start, len)) if *start + *len == i => *len += 1,
                _ => runs.push((i, 1)),
            }
        }
        let close = |(width, data): &mut (usize, &mut [u8])| {
            let mut to = 0;
            for &(start, len) in &runs {
                if to != start {
                    data.copy_within(start * *width..(start + len) * *width, to * *width);
                }
                to += len;
            }
        };
        if keep.len() < SMALL {
            all.iter_mut().for_each(close);
        } else {
            all.par_iter_mut().for_each(close);
        }
    });
    Ok(())
}

// ---------------------------------------------------------------------------------- mechanics

#[inline(always)]
fn segment(parent: &[i64], pos: &[V3], i: usize) -> V3 {
    if parent[i] < 0 {
        return [0.0; 3];
    }
    let (a, b) = (pos[i], pos[parent[i] as usize]);
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The vector from each node's parent to the node, nothing at a root, and its length.
#[pyfunction]
pub fn segments<'py>(py: Python<'py>, parent: PyReadonlyArray1<'py, i64>, pos: PyReadonlyArray2<'py, f64>)
    -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (parent, pos) = (flat(&parent), flat(&pos));
    let n = parent.len();
    check(pos.len() == 3 * n && parent.iter().all(|&p| p < n as i64), "pos needs three numbers per node")?;
    let (s, length) = py.detach(|| {
        let pos = triples(&pos);
        let s: Vec<V3> = (0..n).map(|i| segment(&parent, pos, i)).collect();
        let length: Vec<f64> = s.iter().map(|&v| norm(v)).collect();
        (s.into_flattened(), length)
    });
    Ok((Array2::from_shape_vec((n, 3), s).unwrap().into_pyarray(py), length.into_pyarray(py)))
}

/// ``Tree._torque``. ``load`` holds, for every node, the weight of its foliage per meter and the least length that
/// counts for it.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn torque<'py>(py: Python<'py>, parent: PyReadonlyArray1<'py, i64>, first: PyReadonlyArray1<'py, i64>, children: PyReadonlyArray1<'py, i64>,
                   pos: PyReadonlyArray2<'py, f64>, radius: PyReadonlyArray1<'py, f64>, leafy: PyReadonlyArray1<'py, bool>,
                   tip: PyReadonlyArray1<'py, i8>, wood: f64, leaf_load: f64, node_spacing: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (parent, first, children) = (flat(&parent), flat(&first), flat(&children));
    let (pos, radius, leafy, tip) = (flat(&pos), flat(&radius), flat(&leafy), flat(&tip));
    let n = parent.len();
    check_children(n, &first, &children)?;
    check(pos.len() == 3 * n && radius.len() == n && leafy.len() == n && tip.len() == n && parent.iter().all(|&p| p < n as i64),
          "the arrays differ in length")?;
    let out = py.detach(|| {
        let pos = triples(&pos);
        let mut acc: Vec<[f64; 4]> = (0..n).map(|i| {
            let s = segment(&parent, pos, i);
            let length = norm(s);
            let mut mass = wood * (radius[i] * radius[i]) * length;
            let least = if tip[i] == 1 { node_spacing } else { 0.0 };
            mass += (leafy[i] as u8 as f64) * leaf_load * length.max(least);
            let p = pos[i];
            [mass, mass * (p[0] - 0.5 * s[0]), mass * (p[1] - 0.5 * s[1]), mass * (p[2] - 0.5 * s[2])]
        }).collect();
        for p in (0..n).rev() {
            let mut sum = acc[p];
            for &c in &children[first[p] as usize..first[p + 1] as usize] {
                let v = acc[c as usize];
                sum = [sum[0] + v[0], sum[1] + v[1], sum[2] + v[2], sum[3] + v[3]];
            }
            acc[p] = sum;
        }
        let out: Vec<V3> = (0..n).map(|i| {
            let p = pos[parent[i].max(0) as usize];
            let m = acc[i];
            cross([m[1] - m[0] * p[0], m[2] - m[0] * p[1], m[3] - m[0] * p[2]], [0.0, 0.0, -9.81])
        }).collect();
        out.into_flattened()
    });
    Ok(Array2::from_shape_vec((n, 3), out).unwrap().into_pyarray(py))
}

/// ``_rotate`` in sim.py, in place, once the angles and their cosines and sines are known. Row ``i`` of ``vectors``
/// turns by row ``at[i]`` of the others. With ``unit_length`` the result is scaled to length 1.
#[pyfunction]
#[pyo3(signature = (vectors, turn, angle, cos, sin, at=None, unit_length=false))]
#[allow(clippy::too_many_arguments)]
pub fn rotate(py: Python<'_>, mut vectors: PyReadwriteArray2<'_, f64>, turn: PyReadonlyArray2<'_, f64>, angle: PyReadonlyArray1<'_, f64>,
              cos: PyReadonlyArray1<'_, f64>, sin: PyReadonlyArray1<'_, f64>, at: Option<PyReadonlyArray1<'_, i64>>, unit_length: bool) -> PyResult<()> {
    let (turn, angle, cos, sin) = (flat(&turn), flat(&angle), flat(&cos), flat(&sin));
    let at = at.as_ref().map(|a| flat(a));
    let (m, n) = (vectors.shape()[0], angle.len());
    check(vectors.shape()[1] == 3 && turn.len() == 3 * n && cos.len() == n && sin.len() == n, "the arrays differ in length")?;
    match &at {
        Some(at) => check(at.len() == m && at.iter().all(|&i| i >= 0 && (i as usize) < n), "a row is out of range")?,
        None => check(m == n, "the arrays differ in length")?,
    }
    let data = vectors.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("the vectors must be contiguous"))?;
    py.detach(|| {
        let turn = triples(&turn);
        let one = |k: usize, v: &mut V3| {
            let i = at.as_ref().map_or(k, |a| a[k] as usize);
            let d = angle[i].max(1e-12);
            let axis = [turn[i][0] / d, turn[i][1] / d, turn[i][2] / d];
            let (c, s) = (cos[i], sin[i]);
            let side = cross(axis, *v);
            let along = dot(axis, *v);
            let mut out = [0.0; 3];
            for x in 0..3 {
                out[x] = v[x] * c + side[x] * s + axis[x] * along * (1.0 - c);
            }
            *v = if unit_length { unit(out) } else { out };
        };
        let rows = triples_mut(data);
        if rows.len() < SMALL {
            rows.iter_mut().enumerate().for_each(|(k, v)| one(k, v));
        } else {
            rows.par_iter_mut().with_min_len(TASK).enumerate().for_each(|(k, v)| one(k, v));
        }
    });
    Ok(())
}

/// The bending step in ``Tree._bend``: how far each segment turns under what its load has gained since it last
/// settled. ``tset``, the load it is settled under, moves part of the way to the new one.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn settle<'py>(py: Python<'py>, parent: PyReadonlyArray1<'py, i64>, pos: PyReadonlyArray2<'py, f64>, torque: PyReadonlyArray2<'py, f64>,
                   mut tset: PyReadwriteArray2<'py, f64>, inertia: PyReadonlyArray1<'py, f64>, leader: PyReadonlyArray1<'py, bool>, give: f64,
                   stiffness: f64, trunk_sag: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (parent, pos, torque, inertia, leader) = (flat(&parent), flat(&pos), flat(&torque), flat(&inertia), flat(&leader));
    let n = parent.len();
    check(pos.len() == 3 * n && torque.len() == 3 * n && tset.shape() == [n, 3] && inertia.len() == n && leader.len() == n
          && parent.iter().all(|&p| p < n as i64), "the arrays differ in length")?;
    let tset = tset.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("tset must be contiguous"))?;
    let out = py.detach(|| {
        let (pos, torque) = (triples(&pos), triples(&torque));
        let mut out = vec![[0f64; 3]; n];
        let task = if n < SMALL { n.max(1) } else { TASK };
        out.par_iter_mut().zip(triples_mut(tset).par_iter_mut()).with_min_len(task).enumerate().for_each(|(i, (o, settled))| {
            let length = norm(segment(&parent, pos, i));
            let yields = length / (stiffness * inertia[i]);
            let (share, limit) = if leader[i] { (trunk_sag, 0.35 * trunk_sag) } else { (1.0, 0.35) };
            let mut omega = [0.0; 3];
            for x in 0..3 {
                omega[x] = give * (torque[i][x] - settled[x]) * yields * share;
            }
            let held = (limit / norm(omega).max(1e-12)).min(1.0);
            for x in 0..3 {
                o[x] = omega[x] * held;
                settled[x] += (torque[i][x] - settled[x]) * 0.6;
            }
        });
        out.into_flattened()
    });
    Ok(Array2::from_shape_vec((n, 3), out).unwrap().into_pyarray(py))
}

/// The length of each row of three numbers.
#[pyfunction]
pub fn lengths<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    check(vectors.shape()[1] == 3, "vectors need three numbers")?;
    let v = flat(&vectors);
    let out: Vec<f64> = triples(&v).iter().map(|&v| norm(v)).collect();
    Ok(out.into_pyarray(py))
}

/// ``_unit`` in sim.py for rows of three.
#[pyfunction]
pub fn units<'py>(py: Python<'py>, vectors: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    check(vectors.shape()[1] == 3, "vectors need three numbers")?;
    let v = flat(&vectors);
    let out: Vec<V3> = triples(&v).iter().map(|&v| unit(v)).collect();
    Ok(Array2::from_shape_vec((out.len(), 3), out.into_flattened()).unwrap().into_pyarray(py))
}

/// ``_perp`` in sim.py for rows of three.
#[pyfunction]
pub fn perps<'py>(py: Python<'py>, target: PyReadonlyArray2<'py, f64>, heading: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    check(target.shape() == heading.shape() && target.shape()[1] == 3, "the arrays differ in shape")?;
    let (target, heading) = (flat(&target), flat(&heading));
    let out: Vec<V3> = triples(&target).iter().zip(triples(&heading)).map(|(&t, &h)| {
        let along = dot(t, h);
        [t[0] - along * h[0], t[1] - along * h[1], t[2] - along * h[2]]
    }).collect();
    Ok(Array2::from_shape_vec((out.len(), 3), out.into_flattened()).unwrap().into_pyarray(py))
}
