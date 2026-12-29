//! Reading and enlarging the noise tiles and fields that clouds are made of. Twins of geosky/sky/density.py.
//!
//! Tiles and fields are single precision. Places come in single or double precision, as in the Python twins, and the
//! interpolation is worked out in the precision of the place.

use numpy::ndarray::Array3;
use numpy::{Element, IntoPyArray, PyArray1, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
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
}

struct Tile<'a> {
    data: &'a [f32],
    size: [i64; 3],
}

impl Tile<'_> {
    /// ``_trilinear`` at one place, wrapping around at the edges.
    #[inline(always)]
    fn at<R: Real>(&self, x: R, y: R, z: R) -> f32 {
        #[inline(always)]
        fn split<R: Real>(c: R, n: i64) -> (usize, usize, R) {
            let floor = c.floor();
            let i = floor.index().rem_euclid(n);
            let j = if i + 1 == n { 0 } else { i + 1 };
            (i as usize, j as usize, c - floor)
        }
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

/// ``_trilinear``: a field read at fractional index positions, given in one precision.
#[pyfunction]
pub fn trilinear<'py>(py: Python<'py>, field: PyReadonlyArray3<'py, f32>, x: Line<'py>, y: Line<'py>, z: Line<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let size = sizes(&field);
    let field = flat(&field);
    check(!field.is_empty(), "the field is empty")?;
    fn run<R: Real>(py: Python<'_>, tile: Tile<'_>, x: &[R], y: &[R], z: &[R]) -> PyResult<Vec<f32>> {
        check(x.len() == y.len() && y.len() == z.len(), "x, y and z differ in length")?;
        Ok(py.detach(|| {
            let mut out = vec![0f32; x.len()];
            out.par_iter_mut().with_min_len(TASK).enumerate().for_each(|(i, o)| *o = tile.at(x[i], y[i], z[i]));
            out
        }))
    }
    let tile = Tile { data: &field, size };
    let out = match (&x, &y, &z) {
        (Line::Single(x), Line::Single(y), Line::Single(z)) => run(py, tile, &flat(x), &flat(y), &flat(z))?,
        (Line::Double(x), Line::Double(y), Line::Double(z)) => run(py, tile, &flat(x), &flat(y), &flat(z))?,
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
            out.par_iter_mut().with_min_len(TASK).zip(points.as_chunks::<3>().0.par_iter()).for_each(|(o, p)| {
                let place = |a: usize| R::of(turn[a][0]) * p[0] + R::of(turn[a][1]) * p[1] + R::of(turn[a][2]) * p[2] + R::of(shift[a]);
                *o = tile.at(place(0), place(1), place(2));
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
