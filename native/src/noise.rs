//! Gradient noise and the layered sums built from it. Twins of geosky/ground/terrain_noise.py.
//!
//! The permutation and gradient tables are made in Python, from its random generator, and passed in.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat};

const SIZE: usize = 4096;
const MASK: i64 = SIZE as i64 - 1;
/// Points worked on together, so that each step of the sum runs over a short array.
const RUN: usize = 256;
const TASK: usize = 4096;

type Perm = [i32; SIZE];

fn table(perm: &[i32]) -> PyResult<&Perm> {
    let perm: &Perm = perm.try_into().map_err(|_| PyValueError::new_err("the table needs 4096 entries"))?;
    check(perm.iter().all(|&p| (0..SIZE as i32).contains(&p)), "the table is not a permutation")?;
    Ok(perm)
}

/// Gradients split into one array per axis.
fn axes<const D: usize>(grad: &[f32]) -> PyResult<[Box<[f32; SIZE]>; D]> {
    check(grad.len() == D * SIZE, "the gradients do not fit the table")?;
    Ok(std::array::from_fn(|a| {
        let mut out = Box::new([0f32; SIZE]);
        for i in 0..SIZE {
            out[i] = grad[D * i + a];
        }
        out
    }))
}

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn pick(perm: &Perm, i: i64) -> i64 {
    perm[(i & MASK) as usize] as i64
}

struct Noise2 {
    perm: Box<Perm>,
    grad: [Box<[f32; SIZE]>; 2],
}

impl Noise2 {
    fn new(perm: &[i32], grad: &[f32]) -> PyResult<Self> {
        Ok(Noise2 { perm: Box::new(*table(perm)?), grad: axes(grad)? })
    }

    #[inline(always)]
    fn at(&self, x: f64, y: f64) -> f32 {
        let (xf, yf) = (x.floor(), y.floor());
        let (fx, fy) = ((x - xf) as f32, (y - yf) as f32);
        let (xi, yi) = (xf as i64, yf as i64);
        let (u, v) = (fade(fx), fade(fy));
        let (row0, row1) = (pick(&self.perm, xi), pick(&self.perm, xi + 1));
        let corner = |row: i64, dy: i64, fx: f32, fy: f32| {
            let i = pick(&self.perm, row + yi + dy) as usize & (SIZE - 1);
            self.grad[0][i] * fx + self.grad[1][i] * fy
        };
        let n00 = corner(row0, 0, fx, fy);
        let n01 = corner(row0, 1, fx, fy - 1.0);
        let n10 = corner(row1, 0, fx - 1.0, fy);
        let n11 = corner(row1, 1, fx - 1.0, fy - 1.0);
        let left = n00 + v * (n01 - n00);
        let right = n10 + v * (n11 - n10);
        (left + u * (right - left)) * 1.5
    }
}

fn shaped<'py, T: numpy::Element>(py: Python<'py>, shape: &[usize], data: Vec<T>) -> Bound<'py, PyArrayDyn<T>> {
    ArrayD::from_shape_vec(IxDyn(shape), data).unwrap().into_pyarray(py)
}

/// ``noise2`` at points whose coordinates come in two arrays of one shape.
#[pyfunction]
pub fn noise2<'py>(py: Python<'py>, x: PyReadonlyArrayDyn<'py, f64>, y: PyReadonlyArrayDyn<'py, f64>, perm: PyReadonlyArray1<'py, i32>,
                   grad: PyReadonlyArray2<'py, f32>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = x.shape().to_vec();
    check(y.shape() == shape, "x and y differ in shape")?;
    let (x, y) = (flat(&x), flat(&y));
    let noise = Noise2::new(&flat(&perm), &flat(&grad))?;
    let out = py.detach(|| {
        let mut out = vec![0f32; x.len()];
        out.par_iter_mut().with_min_len(TASK).zip(x.par_iter().zip(y.par_iter())).for_each(|(o, (&x, &y))| *o = noise.at(x, y));
        out
    });
    Ok(shaped(py, &shape, out))
}

/// ``fbm2`` (kind 0), ``ridged2`` (1) and ``billow2`` (2).
///
/// ``octaves`` holds a row for each: the cosine and sine of its turn, its frequency, its shift in x and in y, and its
/// weight. ``perms`` and ``grads`` hold its tables one after the other.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn layered2<'py>(py: Python<'py>, kind: u8, x: PyReadonlyArrayDyn<'py, f64>, y: PyReadonlyArrayDyn<'py, f64>, octaves: PyReadonlyArray2<'py, f64>,
                     perms: Vec<PyReadonlyArray1<'py, i32>>, grads: Vec<PyReadonlyArray2<'py, f32>>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = x.shape().to_vec();
    let count = octaves.shape()[0];
    check(y.shape() == shape && octaves.shape()[1] == 6 && perms.len() == count && grads.len() == count && kind < 3, "the arrays do not fit together")?;
    let (x, y, octaves) = (flat(&x), flat(&y), flat(&octaves));
    let layers: Vec<Noise2> = perms.iter().zip(&grads).map(|(p, g)| Noise2::new(&flat(p), &flat(g))).collect::<PyResult<_>>()?;
    let out = py.detach(|| {
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(RUN).with_min_len(TASK / RUN / 2).enumerate().for_each(|(c, out)| {
            let at = c * RUN;
            let (x, y) = (&x[at..at + out.len()], &y[at..at + out.len()]);
            let mut weight = [1f32; RUN];
            for (row, noise) in octaves.as_chunks::<6>().0.iter().zip(&layers) {
                let [cos, sin, freq, shift_x, shift_y, amp] = *row;
                let amp = amp as f32;
                for (i, o) in out.iter_mut().enumerate() {
                    let n = noise.at((cos * x[i] - sin * y[i]) * freq + shift_x, (sin * x[i] + cos * y[i]) * freq + shift_y);
                    match kind {
                        0 => *o += amp * n,
                        1 => {
                            let crest = (1.0 - n.abs() * 1.6).clamp(0.0, 1.0);
                            let crest = crest * crest;
                            *o += amp * crest * weight[i];
                            weight[i] = (crest * 1.6).clamp(0.0, 1.0);
                        }
                        _ => *o += amp * (n * n + 0.0025).sqrt(),
                    }
                }
            }
        });
        out
    });
    Ok(shaped(py, &shape, out))
}

/// ``noise3`` at rows of three coordinates. The result has one value per point, or a last axis of ``channels``.
#[pyfunction]
pub fn noise3<'py>(py: Python<'py>, p: PyReadonlyArrayDyn<'py, f32>, perm: PyReadonlyArray1<'py, i32>, grad: PyReadonlyArray2<'py, f32>, channels: usize)
    -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let mut shape = p.shape().to_vec();
    check(shape.pop() == Some(3), "points need three coordinates")?;
    if channels > 0 {
        shape.push(channels);
    }
    let count = channels.max(1);
    let p = flat(&p);
    let perm = flat(&perm);
    let perm = table(&perm)?;
    let grad = axes::<3>(&flat(&grad))?;
    let out = py.detach(|| {
        let mut out = vec![0f32; p.len() / 3 * count];
        out.par_chunks_mut(count * RUN).with_min_len((TASK / RUN / 2).max(1)).enumerate().for_each(|(c, out)| {
            let points = &p.as_chunks::<3>().0[c * RUN..];
            for (out, q) in out.chunks_mut(count).zip(points) {
                let cell = [q[0].floor(), q[1].floor(), q[2].floor()];
                let f = [q[0] - cell[0], q[1] - cell[1], q[2] - cell[2]];
                let (u, v, w) = (fade(f[0]), fade(f[1]), fade(f[2]));
                let c = [cell[0] as i64, cell[1] as i64, cell[2] as i64];
                let mut index = [0i64; 8];
                for dx in 0..2 {
                    let px = pick(perm, c[0] + dx);
                    for dy in 0..2 {
                        let pxy = pick(perm, px + c[1] + dy);
                        for dz in 0..2 {
                            index[(4 * dx + 2 * dy + dz) as usize] = pick(perm, pxy + c[2] + dz);
                        }
                    }
                }
                let near = [f, [f[0] - 1.0, f[1] - 1.0, f[2] - 1.0]];
                for (k, o) in out.iter_mut().enumerate() {
                    let dot = |i: usize| {
                        let g = ((index[i] + 977 * k as i64) & MASK) as usize;
                        grad[0][g] * near[i >> 2][0] + grad[1][g] * near[(i >> 1) & 1][1] + grad[2][g] * near[i & 1][2]
                    };
                    let along = |i: usize| {
                        let (a, b) = (dot(i), dot(i + 1));
                        a + w * (b - a)
                    };
                    let plane = |i: usize| {
                        let (a, b) = (along(i), along(i + 2));
                        a + v * (b - a)
                    };
                    let (a, b) = (plane(0), plane(4));
                    *o = (a + u * (b - a)) * 1.5;
                }
            }
        });
        out
    });
    Ok(shaped(py, &shape, out))
}

/// ``scars3`` at rows of three coordinates.
#[pyfunction]
pub fn scars3<'py>(py: Python<'py>, p: PyReadonlyArrayDyn<'py, f32>, perm: PyReadonlyArray1<'py, i32>, grad: PyReadonlyArray2<'py, f32>, tilt: f64)
    -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let mut shape = p.shape().to_vec();
    check(shape.pop() == Some(3), "points need three coordinates")?;
    let p = flat(&p);
    let perm = flat(&perm);
    let perm = table(&perm)?;
    let grad = axes::<3>(&flat(&grad))?;
    let out = py.detach(|| {
        let tilt = tilt as f32;
        let mut out = vec![0f32; p.len() / 3];
        out.par_iter_mut().with_min_len(TASK / 2).zip(p.as_chunks::<3>().0.par_iter()).for_each(|(o, q)| {
            let base = [(q[0] - 0.5).floor(), (q[1] - 0.5).floor(), (q[2] - 0.5).floor()];
            let c = [base[0] as i64, base[1] as i64, base[2] as i64];
            let mut best = f32::INFINITY;
            for dx in 0..2i64 {
                let px = pick(perm, c[0] + dx);
                for dy in 0..2i64 {
                    let pxy = pick(perm, px + c[1] + dy);
                    for dz in 0..2i64 {
                        let index = pick(perm, pxy + c[2] + dz);
                        let other = ((index + 1531) & MASK) as usize;
                        let index = index as usize & (SIZE - 1);
                        let mut total = 0.55 * (grad[0][(index + 331) & (SIZE - 1)] * 0.34);
                        for (k, step) in [dx, dy, dz].into_iter().enumerate() {
                            let r = q[k] - base[k] - step as f32 - 0.5 - grad[k][index] * 0.34;
                            total += r * (r + tilt * grad[k][other]);
                        }
                        best = best.min(total);
                    }
                }
            }
            *o = best;
        });
        out
    });
    Ok(shaped(py, &shape, out))
}
