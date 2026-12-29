//! Light through a voxel grid of leaves. Twin of ``LightField`` in geosky/trees/light.py.

use numpy::ndarray::{Array3, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
            PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat, rows_per_task};

/// One sky direction on its way down through the layers.
struct Ray {
    fx: isize,
    fy: isize,
    px: usize,
    py: usize,
    corner: [f64; 4],
    through: usize,
    /// what arrives at each cell of the present layer
    arriving: Vec<f64>,
    /// the same after passing the layer, inside a border of open sky
    padded: Vec<f64>,
}

/// The loop over directions and layers in ``LightField.build``.
///
/// ``cells`` are the flat indices, rising, of the cells that hold anything; row ``g`` of ``passed`` is the share of light
/// that gets through each of them along the directions ``i`` with ``group[i] == g``. All directions go down
/// together, layer by layer, so no volume is held but the result.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn light_sweep<'py>(py: Python<'py>, shape: (usize, usize, usize), cells: PyReadonlyArray1<'py, i64>, passed: PyReadonlyArray2<'py, f64>,
                        group: PyReadonlyArray1<'py, i64>, dirs: PyReadonlyArray2<'py, f64>, weights: PyReadonlyArray1<'py, f64>)
    -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray4<f32>>)> {
    let (nz, ny, nx) = shape;
    let (groups, m) = (passed.shape()[0], passed.shape()[1]);
    let (cells, passed, group, dirs, weights) = (flat(&cells), flat(&passed), flat(&group), flat(&dirs), flat(&weights));
    let count = weights.len();
    check(cells.len() == m && dirs.len() == 3 * count && group.len() == count && group.iter().all(|&g| g >= 0 && (g as usize) < groups),
          "the directions do not fit together")?;
    check(nz * ny * nx > 0 && cells.windows(2).all(|w| w[0] < w[1]) && cells.first().is_none_or(|&c| c >= 0)
          && cells.last().is_none_or(|&c| (c as usize) < nz * ny * nx), "the cells are out of range or not in order")?;
    let (exposure, direction) = py.detach(|| {
        let layer = ny * nx;
        let mut exposure = vec![0f32; nz * layer];
        let mut direction = vec![0f32; 3 * nz * layer];
        let mut rays: Vec<Ray> = (0..count).map(|i| {
            let d = &dirs[3 * i..3 * i + 3];
            let (sx, sy) = (d[0] / d[2], d[1] / d[2]);
            let (fx, fy) = (sx.floor(), sy.floor());
            let (ax, ay) = (sx - fx, sy - fy);
            let (px, py) = (fx.abs() as usize + 2, fy.abs() as usize + 2);
            Ray {
                fx: fx as isize, fy: fy as isize, px, py, through: group[i] as usize,
                corner: [(1.0 - ay) * (1.0 - ax), (1.0 - ay) * ax, ay * (1.0 - ax), ay * ax],
                arriving: vec![1.0; layer], padded: vec![1.0; (ny + 2 * py) * (nx + 2 * px)],
            }
        }).collect();
        let rows = rows_per_task(nx, 2048);
        let mut top = m;
        for k in (0..nz).rev() {
            exposure[k * layer..(k + 1) * layer].par_chunks_mut(rows * nx)
                .zip(direction[3 * k * layer..3 * (k + 1) * layer].par_chunks_mut(3 * rows * nx)).enumerate().for_each(|(c, (e_out, d_out))| {
                let at = c * rows * nx;
                let size = e_out.len();
                let mut sums = vec![0f64; 4 * size];
                let (e, rest) = sums.split_at_mut(size);
                let (dx, rest) = rest.split_at_mut(size);
                let (dy, dz) = rest.split_at_mut(size);
                for (i, ray) in rays.iter().enumerate() {
                    let (w, d) = (weights[i], &dirs[3 * i..3 * i + 3]);
                    let from = &ray.arriving[at..at + size];
                    for j in 0..size {
                        let share = w * from[j];
                        e[j] += share;
                        dx[j] += share * d[0];
                        dy[j] += share * d[1];
                        dz[j] += share * d[2];
                    }
                }
                for j in 0..size {
                    e_out[j] = e[j] as f32;
                    d_out[3 * j] = dx[j] as f32;
                    d_out[3 * j + 1] = dy[j] as f32;
                    d_out[3 * j + 2] = dz[j] as f32;
                }
            });
            if k == 0 {
                break;
            }
            let from = cells[..top].partition_point(|&c| (c as usize) < k * layer);
            let here = from..top;
            top = from;
            rays.par_iter_mut().for_each(|ray| {
                for j in here.clone() {
                    ray.arriving[cells[j] as usize - k * layer] *= passed[ray.through * m + j];
                }
                let stride = nx + 2 * ray.px;
                for y in 0..ny {
                    let to = (y + ray.py) * stride + ray.px;
                    ray.padded[to..to + nx].copy_from_slice(&ray.arriving[y * nx..(y + 1) * nx]);
                }
                let [a, b, c, d] = ray.corner;
                for y in 0..ny {
                    let row = (y as isize + ray.py as isize + ray.fy) as usize * stride + (ray.px as isize + ray.fx) as usize;
                    let (low, high) = (&ray.padded[row..row + nx + 1], &ray.padded[row + stride..row + stride + nx + 1]);
                    let out = &mut ray.arriving[y * nx..(y + 1) * nx];
                    for x in 0..nx {
                        out[x] = a * low[x] + b * low[x + 1] + c * high[x] + d * high[x + 1];
                    }
                }
            });
        }
        (exposure, direction)
    });
    Ok((Array3::from_shape_vec((nz, ny, nx), exposure).unwrap().into_pyarray(py),
        Array4::from_shape_vec((nz, ny, nx, 3), direction).unwrap().into_pyarray(py)))
}

/// ``LightField.sample`` for a grid of more than one cell.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn light_sample<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f64>, origin: [f64; 3], h: f64, exposure: PyReadonlyArray3<'py, f32>,
                         direction: PyReadonlyArray4<'py, f32>, open_exposure: f64, open_direction: [f64; 3])
    -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
    let (nz, ny, nx) = (exposure.shape()[0], exposure.shape()[1], exposure.shape()[2]);
    check(points.shape()[1] == 3 && direction.shape() == [nz, ny, nx, 3], "the fields do not fit together")?;
    let (points, exposure, direction) = (flat(&points), flat(&exposure), flat(&direction));
    let n = points.len() / 3;
    let (light, toward) = py.detach(|| {
        let mut light = vec![0f64; n];
        let mut toward = vec![[0f64; 3]; n];
        light.par_iter_mut().zip(toward.par_iter_mut()).with_min_len(16_384).enumerate().for_each(|(i, (q, t))| {
            let g = [(points[3 * i] - origin[0]) / h, (points[3 * i + 1] - origin[1]) / h, (points[3 * i + 2] - origin[2]) / h];
            let c = [g[0] as i64, g[1] as i64, g[2] as i64];
            if g.iter().all(|&v| v >= 0.0) && c[0] < nx as i64 && c[1] < ny as i64 && c[2] < nz as i64 {
                let at = (c[2] as usize * ny + c[1] as usize) * nx + c[0] as usize;
                *q = exposure[at] as f64;
                *t = [direction[3 * at] as f64, direction[3 * at + 1] as f64, direction[3 * at + 2] as f64];
            } else {
                *q = open_exposure;
                *t = open_direction;
            }
        });
        (light, toward.into_flattened())
    });
    Ok((light.into_pyarray(py), numpy::ndarray::Array2::from_shape_vec((n, 3), toward).unwrap().into_pyarray(py)))
}
