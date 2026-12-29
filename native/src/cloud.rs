//! Reading and enlarging the noise tiles and fields that clouds are made of. Twins of geosky/sky/density.py.
//!
//! Tiles and fields are single precision. Places come in single or double precision, as in the Python twins, and the
//! interpolation is worked out in the precision of the place.

use numpy::ndarray::{Array2, Array3, ArrayD, IxDyn};
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
            PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat};

const TASK: usize = 8192;

/// A coordinate of a place in a tile.
trait Real: Element + Copy + Send + Sync + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self> {
    const ONE: Self;
    fn of(v: f32) -> Self;
    fn floor(self) -> Self;
    fn index(self) -> i64;
    /// ``sum + self`` for a sum that is kept in single precision
    fn onto(self, sum: f32) -> f32;
    /// ``self * v`` rounded to single precision
    fn times(self, v: f32) -> f32;
}

impl Real for f32 {
    const ONE: f32 = 1.0;
    #[inline(always)]
    fn of(v: f32) -> f32 { v }
    #[inline(always)]
    fn floor(self) -> f32 { f32::floor(self) }
    #[inline(always)]
    fn index(self) -> i64 { self as i64 }
    #[inline(always)]
    fn onto(self, sum: f32) -> f32 { sum + self }
    #[inline(always)]
    fn times(self, v: f32) -> f32 { v * self }
}

impl Real for f64 {
    const ONE: f64 = 1.0;
    #[inline(always)]
    fn of(v: f32) -> f64 { v as f64 }
    #[inline(always)]
    fn floor(self) -> f64 { f64::floor(self) }
    #[inline(always)]
    fn index(self) -> i64 { self as i64 }
    #[inline(always)]
    fn onto(self, sum: f32) -> f32 { (sum as f64 + self) as f32 }
    #[inline(always)]
    fn times(self, v: f32) -> f32 { (v as f64 * self) as f32 }
}

struct Tile<'a> {
    data: &'a [f32],
    size: [i64; 3],
}

/// The two cells around a coordinate, wrapping around at the edges, and the way from the first to the second.
#[inline(always)]
fn split<R: Real>(c: R, n: i64) -> (usize, usize, R) {
    let floor = c.floor();
    let i = floor.index().rem_euclid(n);
    let j = if i + 1 == n { 0 } else { i + 1 };
    (i as usize, j as usize, c - floor)
}

/// Fill ``out`` place by place, in parallel where there is enough to do. Small arrays stay on the calling thread,
/// which is often one of several that Python has started.
fn fill<T: Send>(out: &mut [T], one: impl Fn(usize) -> T + Sync + Send) {
    if out.len() <= TASK {
        for (i, o) in out.iter_mut().enumerate() {
            *o = one(i);
        }
    } else {
        out.par_iter_mut().with_min_len(TASK).enumerate().for_each(|(i, o)| *o = one(i));
    }
}

impl Tile<'_> {
    /// ``_trilinear`` of density.py at one place.
    #[inline(always)]
    fn at<R: Real>(&self, x: R, y: R, z: R) -> f32 {
        let [nx, ny, nz] = self.size;
        let ((ix, jx, fx), (iy, jy, fy), (iz, jz, fz)) = (split(x, nx), split(y, ny), split(z, nz));
        let mut out = 0f32;
        for (ax, wx) in [(ix, R::ONE - fx), (jx, fx)] {
            for (ay, wy) in [(iy, R::ONE - fy), (jy, fy)] {
                let row = (ax * ny as usize + ay) * nz as usize;
                let line = R::of(self.data[row + iz]) * (R::ONE - fz) + R::of(self.data[row + jz]) * fz;
                out = (line * wx * wy).onto(out);
            }
        }
        out
    }

    /// ``_read`` of evolution.py at one place: the same blend, worked out edge by edge, which rounds differently.
    #[inline(always)]
    fn blend<R: Real>(&self, x: R, y: R, z: R) -> f32 {
        #[inline(always)]
        fn mix<R: Real>(a: f32, b: f32, f: R) -> f32 { a + f.times(b - a) }
        let [nx, ny, nz] = self.size;
        let ((ix, jx, fx), (iy, jy, fy), (iz, jz, fz)) = (split(x, nx), split(y, ny), split(z, nz));
        let edge = |a: usize, b: usize| {
            let row = (a * ny as usize + b) * nz as usize;
            mix(self.data[row + iz], self.data[row + jz], fz)
        };
        mix(mix(edge(ix, iy), edge(ix, jy), fy), mix(edge(jx, iy), edge(jx, jy), fy), fx)
    }
}

/// Places given as single or double precision numbers.
#[derive(FromPyObject)]
pub enum Line<'py> {
    Single(PyReadonlyArray1<'py, f32>),
    Double(PyReadonlyArray1<'py, f64>),
}

#[derive(FromPyObject)]
pub enum Points<'py> {
    Single(PyReadonlyArray2<'py, f32>),
    Double(PyReadonlyArray2<'py, f64>),
}

fn sizes(field: &PyReadonlyArray3<'_, f32>) -> [i64; 3] {
    [field.shape()[0] as i64, field.shape()[1] as i64, field.shape()[2] as i64]
}

/// ``_trilinear`` of density.py, or with ``blend`` the ``_read`` of evolution.py: a field read at fractional index
/// positions, given in one precision.
#[pyfunction]
pub fn trilinear<'py>(py: Python<'py>, field: PyReadonlyArray3<'py, f32>, x: Line<'py>, y: Line<'py>, z: Line<'py>, blend: bool) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let size = sizes(&field);
    let field = flat(&field);
    check(!field.is_empty(), "the field is empty")?;
    fn run<R: Real>(py: Python<'_>, tile: Tile<'_>, x: &[R], y: &[R], z: &[R], blend: bool) -> PyResult<Vec<f32>> {
        check(x.len() == y.len() && y.len() == z.len(), "x, y and z differ in length")?;
        Ok(py.detach(|| {
            let mut out = vec![0f32; x.len()];
            if blend {
                fill(&mut out, |i| tile.blend(x[i], y[i], z[i]));
            } else {
                fill(&mut out, |i| tile.at(x[i], y[i], z[i]));
            }
            out
        }))
    }
    let tile = Tile { data: &field, size };
    let out = match (&x, &y, &z) {
        (Line::Single(x), Line::Single(y), Line::Single(z)) => run(py, tile, &flat(x), &flat(y), &flat(z), blend)?,
        (Line::Double(x), Line::Double(y), Line::Double(z)) => run(py, tile, &flat(x), &flat(y), &flat(z), blend)?,
        _ => return Err(pyo3::exceptions::PyTypeError::new_err("x, y and z differ in precision")),
    };
    Ok(out.into_pyarray(py))
}

/// The reading in ``sample_tile``: points turned by the rows of ``turn``, shifted, and looked up in the tile.
#[pyfunction]
pub fn sample_tile<'py>(py: Python<'py>, tile: PyReadonlyArray3<'py, f32>, points: Points<'py>, turn: [[f32; 3]; 3], shift: [f32; 3])
    -> PyResult<Bound<'py, PyArray1<f32>>> {
    let size = sizes(&tile);
    let tile = flat(&tile);
    check(!tile.is_empty(), "the tile is empty")?;
    fn run<R: Real>(py: Python<'_>, tile: Tile<'_>, points: &[R], turn: [[f32; 3]; 3], shift: [f32; 3]) -> Vec<f32> {
        py.detach(|| {
            let mut out = vec![0f32; points.len() / 3];
            let points = points.as_chunks::<3>().0;
            fill(&mut out, |i| {
                let p = points[i];
                let place = |a: usize| R::of(turn[a][0]) * p[0] + R::of(turn[a][1]) * p[1] + R::of(turn[a][2]) * p[2] + R::of(shift[a]);
                tile.at(place(0), place(1), place(2))
            });
            out
        })
    }
    let tile = Tile { data: &tile, size };
    let three = match &points {
        Points::Single(p) => p.shape()[1],
        Points::Double(p) => p.shape()[1],
    };
    check(three == 3, "points need three coordinates")?;
    let out = match &points {
        Points::Single(p) => run(py, tile, &flat(p), turn, shift),
        Points::Double(p) => run(py, tile, &flat(p), turn, shift),
    };
    Ok(out.into_pyarray(py))
}

/// ``Grid.enlarge``: linear interpolation onto a lattice ``factor`` times finer, one axis after the other. The Python twin
/// subtracts whole numbers from single precision ones, which gives double precision, and so does this.
#[pyfunction]
pub fn enlarge<'py>(py: Python<'py>, field: PyReadonlyArray3<'py, f32>, shape: [usize; 3], factor: usize) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let [mx, my, mz] = [field.shape()[0], field.shape()[1], field.shape()[2]];
    let [nx, ny, nz] = shape;
    let field = flat(&field);
    check(factor > 0 && [(nx, mx), (ny, my), (nz, mz)].iter().all(|&(n, m)| n > 0 && (n - 1) / factor + 1 < m), "the field does not cover the lattice")?;
    let out = py.detach(|| {
        let place = |i: usize| {
            let pos = i as f32 / factor as f32;
            let k = pos as usize;
            (k, pos as f64 - k as f64)
        };
        let columns: Vec<(usize, f64)> = (0..nz).map(place).collect();
        let mut out = vec![0f64; nx * ny * nz];
        out.par_chunks_mut(ny * nz).enumerate().for_each(|(x, out)| {
            let (i, f) = place(x);
            let (low, high) = (&field[i * my * mz..(i + 1) * my * mz], &field[(i + 1) * my * mz..(i + 2) * my * mz]);
            let slab: Vec<f64> = low.iter().zip(high).map(|(a, b)| *a as f64 + (b - a) as f64 * f).collect();
            let mut line = vec![0f64; mz];
            for (y, out) in out.chunks_mut(nz).enumerate() {
                let (j, g) = place(y);
                let (low, high) = (&slab[j * mz..(j + 1) * mz], &slab[(j + 1) * mz..(j + 2) * mz]);
                for ((l, a), b) in line.iter_mut().zip(low).zip(high) {
                    *l = a + (b - a) * g;
                }
                for (o, &(k, t)) in out.iter_mut().zip(&columns) {
                    *o = line[k] + (line[k + 1] - line[k]) * t;
                }
            }
        });
        out
    });
    Ok(Array3::from_shape_vec((nx, ny, nz), out).unwrap().into_pyarray(py))
}

/// The body of ``worley_tile`` and ``moving_worley``: squared distance to the nearest feature point. ``cell`` and ``frac``
/// say where each of the ``size`` voxels of a side lies.
#[pyfunction]
pub fn worley<'py>(py: Python<'py>, points: PyReadonlyArray4<'py, f32>, cell: PyReadonlyArray1<'py, i32>, frac: PyReadonlyArray1<'py, f64>)
    -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (cells, size) = (points.shape()[0], cell.shape()[0]);
    check(points.shape() == [cells, cells, cells, 3] && frac.shape()[0] == size, "the arrays differ in size")?;
    let (points, cell, frac) = (flat(&points), flat(&cell), flat(&frac));
    check(cell.iter().all(|&c| c >= 0 && (c as usize) < cells), "a voxel lies in no cell")?;
    let out = py.detach(|| {
        // the cells before, at and after each voxel, and how far their corners are away
        let around: Vec<[(usize, f32); 3]> = cell.iter().map(|&c| [-1i64, 0, 1].map(|d| ((c as i64 + d).rem_euclid(cells as i64) as usize, d as f32))).collect();
        let mut out = vec![0f32; size * size * size];
        out.par_chunks_mut(size).enumerate().for_each(|(row, out)| {
            let (x, y) = (row / size, row % size);
            for (z, o) in out.iter_mut().enumerate() {
                let mut best = 9f64;
                for (ix, dx) in around[x] {
                    for (iy, dy) in around[y] {
                        for (iz, dz) in around[z] {
                            let p = &points[3 * ((ix * cells + iy) * cells + iz)..][..3];
                            let (a, b, c) = ((p[0] + dx) as f64 - frac[x], (p[1] + dy) as f64 - frac[y], (p[2] + dz) as f64 - frac[z]);
                            let d = a * a + b * b + c * c;
                            best = if d < best { d } else { best };
                        }
                    }
                }
                *o = best as f32;
            }
        });
        out
    });
    Ok(Array3::from_shape_vec((size, size, size), out).unwrap().into_pyarray(py))
}

/// The body of ``perlin_tile`` and ``moving_perlin``: gradient noise before it is scaled. ``fade`` is the quintic of ``frac``.
#[pyfunction]
pub fn perlin<'py>(py: Python<'py>, gradients: PyReadonlyArray4<'py, f32>, cell: PyReadonlyArray1<'py, i32>, frac: PyReadonlyArray1<'py, f64>,
                   fade: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (cells, size) = (gradients.shape()[0], cell.shape()[0]);
    check(gradients.shape() == [cells, cells, cells, 3] && frac.shape()[0] == size && fade.shape()[0] == size, "the arrays differ in size")?;
    let (gradients, cell, frac, fade) = (flat(&gradients), flat(&cell), flat(&frac), flat(&fade));
    check(cell.iter().all(|&c| c >= 0 && (c as usize) < cells), "a voxel lies in no cell")?;
    let out = py.detach(|| {
        // for both corners of a cell along one axis: its index, its weight and the way to it
        let ends: Vec<[(usize, f64, f64); 2]> = (0..size).map(|i| {
            let c = cell[i] as usize;
            [(c, 1.0 - fade[i], frac[i]), ((c + 1) % cells, fade[i], frac[i] - 1.0)]
        }).collect();
        let mut out = vec![0f32; size * size * size];
        out.par_chunks_mut(size).enumerate().for_each(|(row, out)| {
            let (x, y) = (row / size, row % size);
            for (z, o) in out.iter_mut().enumerate() {
                let mut sum = 0f32;
                for (ix, wx, fx) in ends[x] {
                    for (iy, wy, fy) in ends[y] {
                        for (iz, wz, fz) in ends[z] {
                            let g = &gradients[3 * ((ix * cells + iy) * cells + iz)..][..3];
                            let dot = g[0] as f64 * fx + g[1] as f64 * fy + g[2] as f64 * fz;
                            sum = (sum as f64 + dot * (wx * wy * wz)) as f32;
                        }
                    }
                }
                *o = sum;
            }
        });
        out
    });
    Ok(Array3::from_shape_vec((size, size, size), out).unwrap().into_pyarray(py))
}

/// ``sphere_distance``. Every slice of the grid takes the spheres in their order, since each rounds off what is there.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sphere_distance<'py>(py: Python<'py>, spheres: PyReadonlyArray2<'py, f32>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>,
                            z: PyReadonlyArray1<'py, f32>, reach: f32, blend: f32) -> PyResult<Bound<'py, PyArray3<f32>>> {
    check(spheres.shape()[1] == 4, "a sphere has four numbers")?;
    let (spheres, x, y, z) = (flat(&spheres), flat(&x), flat(&y), flat(&z));
    let (nx, ny, nz) = (x.len(), y.len(), z.len());
    let out = py.detach(|| {
        let cut = |axis: &[f32], c: f32, lim: f32| (axis.partition_point(|&a| a < c - lim), axis.partition_point(|&a| a < c + lim));
        let boxes: Vec<_> = spheres.as_chunks::<4>().0.iter().filter_map(|&[cx, cy, cz, r]| {
            let lim = r + reach;
            let (a, b, c) = (cut(&x, cx, lim), cut(&y, cy, lim), cut(&z, cz, lim));
            let k = { let k = if 0.5 * r < blend { 0.5 * r } else { blend }; if 1e-6 > k { 1e-6 } else { k } };
            (a.0 < a.1 && b.0 < b.1 && c.0 < c.1).then_some(([cx, cy, cz, r], k, a, b, c))
        }).collect();
        let mut out = vec![reach; nx * ny * nz];
        out.par_chunks_mut((ny * nz).max(1)).enumerate().for_each(|(i, slice)| {
            for &([cx, cy, cz, r], k, a, b, c) in &boxes {
                if i < a.0 || i >= a.1 {
                    continue;
                }
                let dx = (x[i] - cx) * (x[i] - cx);
                for j in b.0..b.1 {
                    let dxy = dx + (y[j] - cy) * (y[j] - cy);
                    for (view, z) in slice[j * nz + c.0..j * nz + c.1].iter_mut().zip(&z[c.0..c.1]) {
                        let d = (dxy + (z - cz) * (z - cz)).sqrt() - r;
                        let t = (0.5 + 0.5 * (*view - d) / k).clamp(0.0, 1.0);
                        *view += (d - *view) * t - k * t * (1.0 - t);
                    }
                }
            }
        });
        out
    });
    Ok(Array3::from_shape_vec((nx, ny, nz), out).unwrap().into_pyarray(py))
}

/// ``ellipsoid_distance`` for points in single precision.
#[pyfunction]
pub fn ellipsoid_distance<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f32>, center: [f32; 3], radii: [f32; 3]) -> PyResult<Bound<'py, PyArray1<f32>>> {
    check(points.shape()[1] == 3, "points need three coordinates")?;
    let points = flat(&points);
    let out = py.detach(|| {
        let points = points.as_chunks::<3>().0;
        let square = radii.map(|r| r * r);
        let larger = |a: f32, b: f32| if a > b { a } else { b };
        let near = |k0: f32, slope: f32| k0 * (k0 - 1.0) / larger(slope, 1e-9);
        let mut out = vec![0f32; points.len()];
        fill(&mut out, |i| {
            let p: [f32; 3] = std::array::from_fn(|a| points[i][a] - center[a]);
            let (u, v): ([f32; 3], [f32; 3]) = (std::array::from_fn(|a| p[a] / radii[a]), std::array::from_fn(|a| p[a] / square[a]));
            let (flat_u, flat_v) = (u[0] * u[0] + u[1] * u[1], v[0] * v[0] + v[1] * v[1]);
            let body = near((flat_u + u[2] * u[2]).sqrt(), (flat_v + v[2] * v[2]).sqrt());
            let footprint = near(flat_u.sqrt(), flat_v.sqrt());
            larger(body, larger(footprint, p[2].abs() - radii[2]))
        });
        out
    });
    Ok(out.into_pyarray(py))
}

/// ``Grid.points``: the centers of voxels given by flat index.
#[pyfunction]
pub fn voxel_centers<'py>(py: Python<'py>, index: PyReadonlyArray1<'py, i64>, shape: [usize; 3], origin: [f32; 3], voxel: f32) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let index = flat(&index);
    let [nx, ny, nz] = shape;
    check(index.iter().all(|&i| i >= 0 && (i as usize) < nx * ny * nz), "an index lies outside the grid")?;
    let out = py.detach(|| {
        let mut out = vec![0f32; 3 * index.len()];
        out.par_chunks_exact_mut(3).with_min_len(TASK).zip(index.par_iter()).for_each(|(o, &i)| {
            let i = i as usize;
            let (row, k) = (i / nz, i % nz);
            for (o, (at, c)) in o.iter_mut().zip([row / ny, row % ny, k].into_iter().zip(origin)) {
                *o = c + voxel * at as f32;
            }
        });
        out
    });
    Ok(Array2::from_shape_vec((index.len(), 3), out).unwrap().into_pyarray(py))
}

/// Numbers of any shape in single or double precision.
#[derive(FromPyObject)]
pub enum Numbers<'py> {
    Single(PyReadonlyArrayDyn<'py, f32>),
    Double(PyReadonlyArrayDyn<'py, f64>),
}

/// ``smoothstep``: the rise from 0 at ``lo`` to 1. ``by`` divides (density.py) or multiplies (evolution.py) the way from ``lo``.
#[pyfunction]
pub fn smoothstep<'py>(py: Python<'py>, x: Numbers<'py>, lo: f64, by: f64, divide: bool) -> PyResult<Py<PyAny>> {
    macro_rules! run {
        ($x:expr, $t:ty) => {{
            let shape = IxDyn($x.shape());
            let (x, lo, by) = (flat($x), lo as $t, by as $t);
            let out = py.detach(|| {
                let mut out = vec![0 as $t; x.len()];
                let rise = |t: $t| { let t = t.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
                if divide {
                    fill(&mut out, |i| rise((x[i] - lo) / by));
                } else {
                    fill(&mut out, |i| rise((x[i] - lo) * by));
                }
                out
            });
            let out: Bound<'py, PyArrayDyn<$t>> = ArrayD::from_shape_vec(shape, out).unwrap().into_pyarray(py);
            Ok(out.into_any().unbind())
        }};
    }
    match &x {
        Numbers::Single(x) => run!(x, f32),
        Numbers::Double(x) => run!(x, f64),
    }
}
