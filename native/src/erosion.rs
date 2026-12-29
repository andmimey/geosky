//! Erosion of heightfields. Twins of the functions of the same names in geosky/ground/terrain_erosion.py.
//!
//! Heights are single precision. Slopes along the grid are too, but the Python twin divides and multiplies
//! diagonal ones by a double precision distance, so those are worked out in double precision here as well.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat, rows_per_task};

type Grid<'py> = Bound<'py, PyArray2<f32>>;

/// Cells per task for work that touches each cell a few times.
const CELLS: usize = 16_384;

fn grid(py: Python<'_>, ny: usize, nx: usize, data: Vec<f32>) -> Grid<'_> {
    Array2::from_shape_vec((ny, nx), data).unwrap().into_pyarray(py)
}

const NEIGHBORS: [(isize, isize); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)];

/// ``receivers``. ``cell`` is the distance along the grid and ``across`` the one along a diagonal; ``jitter`` comes with
/// its random numbers, one layer per direction.
#[pyfunction]
#[pyo3(signature = (h, cell, across, jitter=0.0, noise=None, bias=None))]
#[allow(clippy::type_complexity)]
pub fn receivers<'py>(py: Python<'py>, h: PyReadonlyArray2<'py, f32>, cell: f64, across: f64, jitter: f64,
                      noise: Option<PyReadonlyArray3<'py, f32>>, bias: Option<PyReadonlyArray3<'py, f32>>)
    -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f32>>)> {
    let (ny, nx) = (h.shape()[0], h.shape()[1]);
    let h = flat(&h);
    let noise = noise.as_ref().map(|a| flat(a));
    let bias = bias.as_ref().map(|a| flat(a));
    let n = ny * nx;
    for layers in [&noise, &bias].into_iter().flatten() {
        check(layers.len() == 8 * n, "noise and bias need one layer for each of the eight directions")?;
    }
    let out = py.detach(|| {
        let mut to = vec![0i64; n];
        let mut dist = vec![0f32; n];
        let rows = rows_per_task(nx, CELLS / 4);
        to.par_chunks_mut(rows * nx).zip(dist.par_chunks_mut(rows * nx)).enumerate().for_each(|(c, (to, dist))| {
            let mut best = vec![0f32; nx];
            let mut step = vec![0i32; nx];
            let mut factor = vec![1f32; nx];
            for (r, (to, dist)) in to.chunks_mut(nx).zip(dist.chunks_mut(nx)).enumerate() {
                let y = c * rows + r;
                best.fill(0.0);
                step.fill(0);
                dist.fill(cell as f32);
                let here = &h[y * nx..(y + 1) * nx];
                for (k, &(dy, dx)) in NEIGHBORS.iter().enumerate() {
                    // beyond the edge the land counts as infinitely high, so no water goes there
                    if y as isize + dy < 0 || y as isize + dy >= ny as isize {
                        continue;
                    }
                    let (x0, x1) = ((-dx).max(0) as usize, (nx as isize - dx.max(0)) as usize);
                    let from = (((y as isize + dy) * nx as isize) + x0 as isize + dx) as usize;
                    let len = x1 - x0;
                    let there = &h[from..from + len];
                    let layer = k * n + y * nx + x0;
                    let offset = (dy * nx as isize + dx) as i32;
                    let (here, best, step, dist) = (&here[x0..x1], &mut best[x0..x1], &mut step[x0..x1], &mut dist[x0..x1]);
                    // the slope takes the two factors one after the other
                    let first = &mut factor[..len];
                    if let Some(noise) = &noise {
                        let j = jitter as f32;
                        for (f, r) in first.iter_mut().zip(&noise[layer..layer + len]) {
                            *f = 1.0 - j * r;
                        }
                    }
                    let second = bias.as_ref().map(|b| &b[layer..layer + len]);
                    if dy != 0 && dx != 0 {
                        for i in 0..len {
                            let mut slope = (here[i] - there[i]) as f64 / across;
                            slope *= first[i] as f64;
                            slope *= second.map_or(1.0, |b| b[i]) as f64;
                            let better = slope > best[i] as f64;
                            best[i] = if better { slope as f32 } else { best[i] };
                            step[i] = if better { offset } else { step[i] };
                            dist[i] = if better { across as f32 } else { dist[i] };
                        }
                    } else {
                        let d = cell as f32;
                        for i in 0..len {
                            let mut slope = (here[i] - there[i]) / d;
                            slope *= first[i];
                            slope *= second.map_or(1.0, |b| b[i]);
                            let better = slope > best[i];
                            best[i] = if better { slope } else { best[i] };
                            step[i] = if better { offset } else { step[i] };
                            dist[i] = if better { d } else { dist[i] };
                        }
                    }
                }
                for (x, (t, s)) in to.iter_mut().zip(&step).enumerate() {
                    *t = (y * nx + x) as i64 + *s as i64;
                }
            }
        });
        (to, dist)
    });
    Ok((out.0.into_pyarray(py), out.1.into_pyarray(py)))
}

fn check_receivers(rcv: &[i64], n: usize) -> PyResult<()> {
    check(rcv.len() == n && rcv.iter().all(|&r| r >= 0 && (r as usize) < n), "a receiver is out of range")
}

/// Where a cell's water goes on to, while sums double their reach. NONE once the end of its river is reached.
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Way {
    arrived: f64,
    to: u32,
    next: u32,
}

/// ``accumulate``. The sums double their reach with each pass, and within a pass they add up in the order of the cells.
#[pyfunction]
pub fn accumulate<'py>(py: Python<'py>, rcv: PyReadonlyArray1<'py, i64>, weight: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (rcv, weight) = (flat(&rcv), flat(&weight));
    let n = rcv.len();
    check_receivers(&rcv, weight.len())?;
    let total = py.detach(|| {
        let mut total = weight.to_vec();
        let mut ways: Vec<Way> = rcv.iter().enumerate()
            .map(|(i, &r)| Way { arrived: 0.0, to: if r as usize == i { NONE } else { r as u32 }, next: NONE }).collect();
        let mut index: Vec<u32> = (0..n as u32).filter(|&i| ways[i as usize].to != NONE).collect();
        while !index.is_empty() {
            for &i in &index {
                let target = ways[i as usize].to as usize;
                ways[target].arrived += total[i as usize];
                ways[i as usize].next = ways[target].to;
            }
            if index.len() > n / 8 {
                for (t, w) in total.iter_mut().zip(ways.iter_mut()) {
                    *t += w.arrived;
                    w.arrived = 0.0;
                }
            } else {
                for &i in &index {
                    let target = ways[i as usize].to as usize;
                    total[target] += ways[target].arrived;
                    ways[target].arrived = 0.0;
                }
            }
            // A cell goes on only while its target still had somewhere to send water.
            index.retain(|&i| {
                let w = &mut ways[i as usize];
                w.to = w.next;
                w.to != NONE
            });
        }
        total
    });
    Ok(total.into_pyarray(py))
}

/// ``h = a + b * h[to]`` for all cells at once by pointer doubling, with ``b`` zero at the ends of the rivers.
fn doubled(state: &mut [(f64, f64, u32)]) {
    let mut index: Vec<u32> = (0..state.len() as u32).filter(|&i| state[i as usize].1 > 0.0).collect();
    let mut made = vec![(0f64, 0f64, 0u32); index.len()];
    while !index.is_empty() {
        let size = index.len();
        {
            let from = &*state;
            made[..size].par_iter_mut().zip(index.par_iter()).with_min_len(8192).for_each(|(m, &i)| {
                let (a, b, p) = from[i as usize];
                let (ap, bp, pp) = from[p as usize];
                *m = (a + b * ap, b * bp, pp);
            });
        }
        let mut k = 0;
        index.retain(|&i| {
            state[i as usize] = made[k];
            k += 1;
            made[k - 1].1 > 1e-12
        });
    }
}

/// ``solve_upstream``.
#[pyfunction]
pub fn solve_upstream<'py>(py: Python<'py>, rcv: PyReadonlyArray1<'py, i64>, a: PyReadonlyArray1<'py, f64>, b: PyReadonlyArray1<'py, f64>)
    -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (rcv, a, b) = (flat(&rcv), flat(&a), flat(&b));
    let n = rcv.len();
    check(a.len() == n && b.len() == n, "a and b need one number per cell")?;
    check_receivers(&rcv, n)?;
    let out = py.detach(|| {
        let mut state: Vec<(f64, f64, u32)> = (0..n).map(|i| (a[i], b[i], rcv[i] as u32)).collect();
        doubled(&mut state);
        state.iter().map(|s| s.0).collect::<Vec<f64>>()
    });
    Ok(out.into_pyarray(py))
}

/// ``cut_down``: the heights after one step of uplift and river incision.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn cut_down<'py>(py: Python<'py>, h: PyReadonlyArray2<'py, f32>, lift: PyReadonlyArray2<'py, f32>, ratio: PyReadonlyArray1<'py, f64>,
                     rcv: PyReadonlyArray1<'py, i64>, fixed: PyReadonlyArray1<'py, bool>, target: PyReadonlyArray1<'py, f32>) -> PyResult<Grid<'py>> {
    let (ny, nx) = (h.shape()[0], h.shape()[1]);
    let n = ny * nx;
    let (h, lift, ratio, rcv, fixed, target) = (flat(&h), flat(&lift), flat(&ratio), flat(&rcv), flat(&fixed), flat(&target));
    check(lift.len() == n && ratio.len() == n && fixed.len() == n && target.len() == n, "the arrays need one number per cell")?;
    check_receivers(&rcv, n)?;
    let out = py.detach(|| {
        let mut state: Vec<(f64, f64, u32)> = (0..n).map(|i| {
            let to = rcv[i] as u32;
            if fixed[i] {
                (target[i] as f64, 0.0, to)
            } else if rcv[i] as usize == i {
                ((h[i] + lift[i]) as f64, 0.0, to)
            } else {
                let share = 1.0 + ratio[i];
                ((h[i] + lift[i]) as f64 / share, ratio[i] / share, to)
            }
        }).collect();
        doubled(&mut state);
        state.iter().map(|s| s.0 as f32).collect::<Vec<f32>>()
    });
    Ok(grid(py, ny, nx, out))
}

/// The mean of each block of ``factor`` by ``factor`` cells, added up as NumPy does it: rows by halves, eight numbers
/// at a time, and then row after row. Cells beyond the last whole block are left out.
#[pyfunction]
pub fn block_means<'py>(py: Python<'py>, h: PyReadonlyArray2<'py, f32>, factor: usize) -> PyResult<Grid<'py>> {
    let nx = h.shape()[1];
    let h = flat(&h);
    check(factor > 1 && factor <= 128 && factor.is_power_of_two() && nx >= factor && h.len() / nx >= factor, "blocks have 2, 4, 8 up to 128 cells")?;
    let (my, mx) = (h.len() / nx / factor, nx / factor);
    let out = py.detach(|| {
        let mut out = vec![0f32; my * mx];
        out.par_chunks_mut(mx).with_min_len(rows_per_task(nx * factor, CELLS)).enumerate().for_each(|(y, out)| {
            for r in 0..factor {
                let row = &h[(y * factor + r) * nx..][..mx * factor];
                for (o, v) in out.iter_mut().zip(row.chunks_exact(factor)) {
                    *o += if factor < 8 {
                        v.iter().fold(0.0, |a, b| a + b)
                    } else {
                        let mut s = [0f32; 8];
                        s.copy_from_slice(&v[..8]);
                        for w in v[8..].chunks_exact(8) {
                            for k in 0..8 {
                                s[k] += w[k];
                            }
                        }
                        ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
                    };
                }
            }
            let count = (factor * factor) as f32;
            for o in out.iter_mut() {
                *o /= count;
            }
        });
        out
    });
    Ok(grid(py, my, mx, out))
}

/// For each place, the first of the points ``(x, y)`` that is nearest to it and the distance. The search in ``Course.locate``.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn nearest<'py>(py: Python<'py>, at_x: PyReadonlyArray1<'py, f64>, at_y: PyReadonlyArray1<'py, f64>, x: PyReadonlyArray1<'py, f64>,
                    y: PyReadonlyArray1<'py, f64>) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let (at_x, at_y, x, y) = (flat(&at_x), flat(&at_y), flat(&x), flat(&y));
    check(at_x.len() == at_y.len() && x.len() == y.len() && !x.is_empty(), "the arrays differ in length")?;
    let (first, gap): (Vec<i64>, Vec<f64>) = py.detach(|| {
        at_x.par_iter().zip(at_y.par_iter()).with_min_len((262_144 / x.len()).max(1)).map(|(&px, &py)| {
            let far = |(x, y): (&f64, &f64)| (px - x) * (px - x) + (py - y) * (py - y);
            let mut least = [f64::INFINITY; 8];
            for (xs, ys) in x.chunks(8).zip(y.chunks(8)) {
                for ((l, x), y) in least.iter_mut().zip(xs).zip(ys) {
                    let d = far((x, y));
                    *l = if d < *l { d } else { *l };
                }
            }
            let least = least.into_iter().fold(f64::INFINITY, f64::min);
            (x.iter().zip(y.iter()).position(|p| far(p) == least).unwrap_or(0) as i64, least.sqrt())
        }).unzip()
    });
    Ok((first.into_pyarray(py), gap.into_pyarray(py)))
}

/// ``slump`` with single precision distances along the grid and double precision ones across it.
#[pyfunction]
pub fn slump<'py>(py: Python<'py>, h: PyReadonlyArray2<'py, f32>, cell: f64, across: f64, tangent: PyReadonlyArray2<'py, f32>, passes: usize,
                  share: f64) -> PyResult<Grid<'py>> {
    let (ny, nx) = (h.shape()[0], h.shape()[1]);
    let (h, tan) = (flat(&h), flat(&tangent));
    check(tan.len() == ny * nx, "tangent needs one number per cell")?;
    let out = py.detach(|| {
        let mut now = h.to_vec();
        let mut next = vec![0f32; ny * nx];
        let rows = rows_per_task(nx, CELLS / 2);
        for _ in 0..passes {
            let from = &now;
            next.par_chunks_mut(rows * nx).enumerate().for_each(|(c, out)| {
                // What moves from each cell of a row to its right, lower, lower right and lower left neighbor.
                let mut flow = vec![Flow::new(nx); 2];
                let y0 = c * rows;
                if y0 > 0 {
                    flow[0].work_out(from, &tan, y0 - 1, ny, nx, cell, across, share);
                }
                for (r, out) in out.chunks_mut(nx).enumerate() {
                    let y = y0 + r;
                    let (above, here) = flow.split_at_mut(1);
                    let (above, here) = (&mut above[0], &mut here[0]);
                    here.work_out(from, &tan, y, ny, nx, cell, across, share);
                    let change = &mut here.change;
                    change.fill(0.0);
                    for x in 0..nx - 1 {
                        change[x] -= here.right[x];
                    }
                    for x in 1..nx {
                        change[x] += here.right[x - 1];
                    }
                    let (down, up) = (y + 1 < ny, y > 0);
                    if down {
                        for x in 0..nx {
                            change[x] -= here.down[x];
                        }
                    }
                    if up {
                        for x in 0..nx {
                            change[x] += above.down[x];
                        }
                    }
                    if down {
                        for x in 0..nx - 1 {
                            change[x] = (change[x] as f64 - here.down_right[x]) as f32;
                        }
                    }
                    if up {
                        for x in 1..nx {
                            change[x] = (change[x] as f64 + above.down_right[x - 1]) as f32;
                        }
                    }
                    if down {
                        for x in 1..nx {
                            change[x] = (change[x] as f64 - here.down_left[x]) as f32;
                        }
                    }
                    if up {
                        for x in 0..nx - 1 {
                            change[x] = (change[x] as f64 + above.down_left[x + 1]) as f32;
                        }
                    }
                    let row = &from[y * nx..(y + 1) * nx];
                    for x in 0..nx {
                        out[x] = row[x] + change[x];
                    }
                    flow.swap(0, 1);
                }
            });
            std::mem::swap(&mut now, &mut next);
        }
        now
    });
    Ok(grid(py, ny, nx, out))
}

#[derive(Clone)]
struct Flow {
    right: Vec<f32>,
    down: Vec<f32>,
    down_right: Vec<f64>,
    down_left: Vec<f64>,
    change: Vec<f32>,
}

#[inline(always)]
fn sign32(v: f32) -> f32 {
    if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 }
}

impl Flow {
    fn new(nx: usize) -> Self {
        Flow { right: vec![0.0; nx], down: vec![0.0; nx], down_right: vec![0.0; nx], down_left: vec![0.0; nx], change: vec![0.0; nx] }
    }

    #[allow(clippy::too_many_arguments)]
    fn work_out(&mut self, h: &[f32], tan: &[f32], y: usize, ny: usize, nx: usize, cell: f64, across: f64, share: f64) {
        let along = |a: &[f32], b: &[f32], ta: &[f32], tb: &[f32], out: &mut [f32]| {
            let (d, share) = (cell as f32, share as f32);
            let n = out.len();
            let (a, b, ta, tb) = (&a[..n], &b[..n], &ta[..n], &tb[..n]);
            for i in 0..n {
                let diff = a[i] - b[i];
                let limit = 0.5 * (ta[i] + tb[i]) * d;
                let over = diff.abs() - limit;
                out[i] = sign32(diff) * (if over > 0.0 { over } else { 0.0 }) * share;
            }
        };
        let diagonal = |a: &[f32], b: &[f32], ta: &[f32], tb: &[f32], out: &mut [f64]| {
            let n = out.len();
            let (a, b, ta, tb) = (&a[..n], &b[..n], &ta[..n], &tb[..n]);
            for i in 0..n {
                let diff = a[i] - b[i];
                let limit = (0.5 * (ta[i] + tb[i])) as f64 * across;
                let over = diff.abs() as f64 - limit;
                out[i] = sign32(diff) as f64 * (if over > 0.0 { over } else { 0.0 }) * share;
            }
        };
        let (a, ta) = (&h[y * nx..(y + 1) * nx], &tan[y * nx..(y + 1) * nx]);
        along(a, &a[1..], ta, &ta[1..], &mut self.right[..nx - 1]);
        if y + 1 < ny {
            let (b, tb) = (&h[(y + 1) * nx..(y + 2) * nx], &tan[(y + 1) * nx..(y + 2) * nx]);
            along(a, b, ta, tb, &mut self.down);
            diagonal(a, &b[1..], ta, &tb[1..], &mut self.down_right[..nx - 1]);
            diagonal(&a[1..], b, &ta[1..], tb, &mut self.down_left[1..]);
        }
    }
}

/// The two passes of ``blur``, along columns and then along rows, with ``weights`` from ``-radius`` to ``radius``.
#[pyfunction]
pub fn blur<'py>(py: Python<'py>, h: PyReadonlyArray2<'py, f32>, weights: PyReadonlyArray1<'py, f32>) -> PyResult<Grid<'py>> {
    let (ny, nx) = (h.shape()[0], h.shape()[1]);
    let (h, weights) = (flat(&h), flat(&weights));
    let radius = weights.len() / 2;
    check(weights.len() % 2 == 1 && radius < ny.min(nx), "the blur is wider than the grid")?;
    let out = py.detach(|| {
        let mut out = vec![0f32; ny * nx];
        let rows = rows_per_task(nx, CELLS / 4);
        out.par_chunks_mut(rows * nx).enumerate().for_each(|(c, out)| {
            let mut line = vec![0f32; nx + 2 * radius];
            for (r, out) in out.chunks_mut(nx).enumerate() {
                let y = (c * rows + r) as isize;
                let middle = &mut line[radius..radius + nx];
                middle.fill(0.0);
                for (k, &w) in weights.iter().enumerate() {
                    let j = y + k as isize - radius as isize;
                    // slopes are carried on past the edges: a reflection turned upside down
                    let edge = if j < 0 { Some((0usize, (-j) as usize)) }
                               else if j >= ny as isize { Some((ny - 1, 2 * (ny - 1) - j as usize)) } else { None };
                    match edge {
                        None => {
                            let row = &h[j as usize * nx..(j as usize + 1) * nx];
                            for (m, v) in middle.iter_mut().zip(row) {
                                *m += w * v;
                            }
                        }
                        Some((e, i)) => {
                            let (e, row) = (&h[e * nx..(e + 1) * nx], &h[i * nx..(i + 1) * nx]);
                            for ((m, v), e) in middle.iter_mut().zip(row).zip(e) {
                                *m += w * (2.0 * e - v);
                            }
                        }
                    }
                }
                for i in 1..=radius {
                    line[radius - i] = 2.0 * line[radius] - line[radius + i];
                    line[radius + nx - 1 + i] = 2.0 * line[radius + nx - 1] - line[radius + nx - 1 - i];
                }
                out.fill(0.0);
                for (k, &w) in weights.iter().enumerate() {
                    for (o, v) in out.iter_mut().zip(&line[k..k + nx]) {
                        *o += w * v;
                    }
                }
            }
        });
        out
    });
    Ok(grid(py, ny, nx, out))
}

/// Linear interpolation of a grid at rows ``i + t`` and columns ``j + u``: rows first, then columns.
#[pyfunction]
pub fn interpolate<'py>(py: Python<'py>, h: PyReadonlyArray2<'py, f32>, i: PyReadonlyArray1<'py, i64>, t: PyReadonlyArray1<'py, f32>,
                        j: PyReadonlyArray1<'py, i64>, u: PyReadonlyArray1<'py, f32>) -> PyResult<Grid<'py>> {
    let (my, mx) = (h.shape()[0], h.shape()[1]);
    let (h, i, t, j, u) = (flat(&h), flat(&i), flat(&t), flat(&j), flat(&u));
    let (ny, nx) = (i.len(), j.len());
    check(t.len() == ny && u.len() == nx && i.iter().all(|&v| v >= 0 && v as usize + 1 < my) && j.iter().all(|&v| v >= 0 && v as usize + 1 < mx),
          "a place lies outside the grid")?;
    let out = py.detach(|| {
        let mut out = vec![0f32; ny * nx];
        let rows = rows_per_task(nx, CELLS);
        out.par_chunks_mut(rows * nx).enumerate().for_each(|(c, out)| {
            let mut line = vec![0f32; mx];
            for (r, out) in out.chunks_mut(nx).enumerate() {
                let y = c * rows + r;
                let (k, t) = (i[y] as usize * mx, t[y]);
                let (low, high) = (&h[k..k + mx], &h[k + mx..k + 2 * mx]);
                for x in 0..mx {
                    line[x] = low[x] * (1.0 - t) + high[x] * t;
                }
                for x in 0..nx {
                    let (k, u) = (j[x] as usize, u[x]);
                    out[x] = line[k] * (1.0 - u) + line[k + 1] * u;
                }
            }
        });
        out
    });
    Ok(grid(py, ny, nx, out))
}

/// The relaxation in ``fill_pits``: ``water`` sinks until each cell touches the ground ``h`` or stands ``step`` above
/// its lowest neighbor, for at most ``max_passes`` passes over the grid.
#[pyfunction]
pub fn fill_pits<'py>(py: Python<'py>, h: PyReadonlyArray2<'py, f32>, water: PyReadonlyArray2<'py, f32>, step: f64, max_passes: usize) -> PyResult<Grid<'py>> {
    let (ny, nx) = (h.shape()[0], h.shape()[1]);
    let (h, water) = (flat(&h), flat(&water));
    check(water.len() == ny * nx && nx > 1, "water and ground differ in size")?;
    let out = py.detach(|| {
        let step = step as f32;
        let mut now = water.to_vec();
        let mut next = vec![0f32; ny * nx];
        let rows = rows_per_task(nx, CELLS / 2);
        for _ in 0..max_passes {
            let from = &now;
            let changed = next.par_chunks_mut(rows * nx).enumerate().map(|(c, out)| {
                let mut lowest = vec![0f32; nx + 2];
                let mut changed = false;
                for (r, out) in out.chunks_mut(nx).enumerate() {
                    let y = c * rows + r;
                    let row = |y: usize| &from[y * nx..(y + 1) * nx];
                    let (above, here, below) = (row(y.saturating_sub(1)), row(y), row((y + 1).min(ny - 1)));
                    // lowest of three rows, then of three columns; the cell itself may count, since it ends no lower
                    for x in 0..nx {
                        lowest[x + 1] = above[x].min(here[x]).min(below[x]);
                    }
                    lowest[0] = lowest[1];
                    lowest[nx + 1] = lowest[nx];
                    let ground = &h[y * nx..(y + 1) * nx];
                    let mut same = true;
                    for x in 0..nx {
                        let low = lowest[x].min(lowest[x + 1]).min(lowest[x + 2]);
                        let new = here[x].min(ground[x].max(low + step));
                        same &= new == here[x];
                        out[x] = new;
                    }
                    changed |= !same;
                }
                changed
            }).reduce(|| false, |a, b| a | b);
            if !changed {
                break;
            }
            std::mem::swap(&mut now, &mut next);
        }
        now
    });
    Ok(grid(py, ny, nx, out))
}
