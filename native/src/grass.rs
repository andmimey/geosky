//! The small parts of grass and flowers, made many thousand times over. Twins of geosky/ground/grass_geometry.py.

use numpy::ndarray::{Array1, Array2, Array3, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;

use crate::{check, flat};

type V = [f64; 3];

fn unit(v: V) -> V {
    let size = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let size = if size < 1e-12 { 1e-12 } else { size };
    v.map(|c| c / size)
}

fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The axis of space that is most square to ``v``.
fn reference(v: V) -> V {
    let v = v.map(f64::abs);
    let mut least = 0;
    for a in 1..3 {
        if v[a] < v[least] {
            least = a;
        }
    }
    std::array::from_fn(|a| if a == least { 1.0 } else { 0.0 })
}

/// The vertices (n, k, sides, 3) and quads in ``add_tubes``. ``cos`` and ``sin`` are those of the angles around a stem.
#[pyfunction]
pub fn tubes<'py>(py: Python<'py>, paths: PyReadonlyArray3<'py, f64>, radii: PyReadonlyArray2<'py, f64>, cos: PyReadonlyArray1<'py, f64>,
                  sin: PyReadonlyArray1<'py, f64>) -> PyResult<(Bound<'py, PyArray4<f64>>, Bound<'py, PyArray2<i64>>)> {
    let (n, k, sides) = (paths.shape()[0], paths.shape()[1], cos.shape()[0]);
    check(k > 1 && paths.shape()[2] == 3 && radii.shape() == [n, k] && sin.shape()[0] == sides, "the arrays differ in size")?;
    let (paths, radii, cos, sin) = (flat(&paths), flat(&radii), flat(&cos), flat(&sin));
    let mut verts = Vec::with_capacity(3 * n * k * sides);
    let mut quads = Vec::with_capacity(4 * n * (k - 1) * sides);
    let mut tangent = vec![[0f64; 3]; k];
    for (t, path) in paths.as_chunks::<3>().0.chunks_exact(k).enumerate() {
        let mut mean = [0f64; 3];
        for (i, tangent) in tangent.iter_mut().enumerate() {
            let way: V = if i == 0 {
                std::array::from_fn(|a| path[1][a] - path[0][a])
            } else if i == k - 1 {
                std::array::from_fn(|a| path[i][a] - path[i - 1][a])
            } else {
                std::array::from_fn(|a| (path[i + 1][a] - path[i - 1][a]) / 2.0)
            };
            *tangent = unit(way);
            for a in 0..3 {
                mean[a] += tangent[a];
            }
        }
        let reference = reference(unit(mean.map(|m| m / k as f64)));
        for (i, &tangent) in tangent.iter().enumerate() {
            let side = unit(cross(tangent, reference));
            let other = cross(tangent, side);
            let r = radii[t * k + i];
            for (c, s) in cos.iter().zip(sin.iter()) {
                verts.extend((0..3).map(|a| path[i][a] + (side[a] * c + other[a] * s) * r));
            }
        }
        let first = t * k * sides;
        for i in 0..k - 1 {
            for j in 0..sides {
                let next = (j + 1) % sides;
                quads.extend([i * sides + j, i * sides + next, (i + 1) * sides + next, (i + 1) * sides + j].map(|v| (first + v) as i64));
            }
        }
    }
    Ok((Array4::from_shape_vec((n, k, sides, 3), verts).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n * (k - 1) * sides, 4), quads).unwrap().into_pyarray(py)))
}

/// The vertices (n, 6, 3) in ``add_spindles``.
#[pyfunction]
pub fn spindles<'py>(py: Python<'py>, base: PyReadonlyArray2<'py, f64>, direction: PyReadonlyArray2<'py, f64>, length: PyReadonlyArray1<'py, f64>,
                     width: PyReadonlyArray1<'py, f64>, belly: f64, flatten: f64) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let n = base.shape()[0];
    check(base.shape() == [n, 3] && direction.shape() == [n, 3] && length.shape()[0] == n && width.shape()[0] == n, "the arrays differ in size")?;
    let (base, direction, length, width) = (flat(&base), flat(&direction), flat(&length), flat(&width));
    let mut verts = Vec::with_capacity(18 * n);
    for (i, (&base, &direction)) in base.as_chunks::<3>().0.iter().zip(direction.as_chunks::<3>().0).enumerate() {
        let d = unit(direction);
        let side = unit(cross(d, reference(d)));
        let other = cross(d, side);
        let (length, w) = (length[i], width[i] / 2.0);
        let mid: V = std::array::from_fn(|a| base[a] + d[a] * length * belly);
        verts.extend(base);
        verts.extend((0..3).map(|a| mid[a] + side[a] * w));
        verts.extend((0..3).map(|a| mid[a] + other[a] * w * flatten));
        verts.extend((0..3).map(|a| mid[a] - side[a] * w));
        verts.extend((0..3).map(|a| mid[a] - other[a] * w * flatten));
        verts.extend((0..3).map(|a| base[a] + d[a] * length));
    }
    Ok(Array3::from_shape_vec((n, 6, 3), verts).unwrap().into_pyarray(py))
}

/// ``MeshData.place_on``: the nearest place, 0 to 1, of each point on its center line. ``lines`` is (m, k, 3).
#[pyfunction]
pub fn place_on<'py>(py: Python<'py>, lines: PyReadonlyArray3<'py, f64>, axis: PyReadonlyArray1<'py, i64>, points: PyReadonlyArray2<'py, f64>)
    -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (m, k, n) = (lines.shape()[0], lines.shape()[1], points.shape()[0]);
    check(lines.shape()[2] == 3 && k > 1 && points.shape()[1] == 3 && axis.shape()[0] == n, "the arrays differ in size")?;
    let (lines, axis, points) = (flat(&lines), flat(&axis), flat(&points));
    // a negative number counts from the end, as in NumPy
    check(axis.iter().all(|&a| a < m as i64 && a >= -(m as i64)), "there is no such center line")?;
    let lines = lines.as_chunks::<3>().0;
    let sum = |v: V| v[0] + v[1] + v[2];
    let out: Vec<f64> = points.as_chunks::<3>().0.iter().zip(axis.iter()).map(|(p, &a)| {
        let line = &lines[a.rem_euclid(m as i64) as usize * k..][..k];
        let (mut least, mut place) = (f64::INFINITY, 0.0);
        for j in 0..k - 1 {
            let ab: V = std::array::from_fn(|c| line[j + 1][c] - line[j][c]);
            let to: V = std::array::from_fn(|c| p[c] - line[j][c]);
            let size = sum(ab.map(|c| c * c));
            let t = (sum(std::array::from_fn(|c| to[c] * ab[c])) / if size < 1e-18 { 1e-18 } else { size }).clamp(0.0, 1.0);
            let gap = sum(std::array::from_fn(|c| { let d = to[c] - ab[c] * t; d * d }));
            if gap < least {
                (least, place) = (gap, j as f64 + t);
            }
        }
        place / (k - 1) as f64
    }).collect();
    Ok(Array1::from_vec(out).into_pyarray(py))
}
