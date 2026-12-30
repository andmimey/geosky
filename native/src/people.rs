//! The body: skinning and the smoothing behind the joint fix. Twin of geosky/people/model.py and deform.py.

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat};

const TASK: usize = 1_024;

/// ``Model.skin``: every vertex taken along by the joints that move it. ``moves`` holds, for each joint, the
/// three rows of its rotation and offset (12 numbers); ``weight`` and ``joint`` list the influences of all
/// vertices one after the other, and ``start`` says where those of each vertex begin.
#[pyfunction]
pub fn skin<'py>(py: Python<'py>, v: PyReadonlyArray2<'py, f32>, moves: PyReadonlyArray2<'py, f32>, weight: PyReadonlyArray1<'py, f32>,
                 joint: PyReadonlyArray1<'py, i64>, start: PyReadonlyArray1<'py, i64>) -> PyResult<Bound<'py, PyArray2<f32>>> {
    check(v.shape()[1] == 3 && moves.shape()[1] == 12, "vertices need three numbers and joints twelve")?;
    let (n, joints) = (v.shape()[0], moves.shape()[0]);
    let (v, moves, weight, joint, start) = (flat(&v), flat(&moves), flat(&weight), flat(&joint), flat(&start));
    check(start.len() == n && weight.len() == joint.len(), "the arrays differ in length")?;
    check(joint.iter().all(|&j| j >= 0 && (j as usize) < joints), "a joint is out of range")?;
    let total = weight.len();
    check(start.windows(2).all(|s| s[0] < s[1]) && start.first().is_none_or(|&s| s == 0) && start.last().is_none_or(|&s| (s as usize) < total),
          "every vertex needs at least one joint")?;
    let out = py.detach(|| {
        let mut out = vec![0f32; 3 * n];
        out.par_chunks_mut(3 * TASK).enumerate().for_each(|(c, rows)| {
            for (k, row) in rows.chunks_exact_mut(3).enumerate() {
                let i = c * TASK + k;
                let (from, to) = (start[i] as usize, if i + 1 < n { start[i + 1] as usize } else { total });
                // NumPy's reduceat adds up all influences after the first, then adds that to the first
                let part = |at: usize, x: usize| weight[at] * moves[12 * joint[at] as usize + x];
                let mut a = [0f32; 12];
                for (x, value) in a.iter_mut().enumerate() {
                    *value = part(from, x);
                    if to > from + 1 {
                        let mut rest = part(from + 1, x);
                        for at in from + 2..to {
                            rest += part(at, x);
                        }
                        *value += rest;
                    }
                }
                let p = &v[3 * i..3 * i + 3];
                for r in 0..3 {
                    row[r] = a[4 * r + 3] + ((a[4 * r] * p[0] + a[4 * r + 1] * p[1]) + a[4 * r + 2] * p[2]);
                }
            }
        });
        out
    });
    Ok(numpy::ndarray::Array2::from_shape_vec((n, 3), out).expect("three numbers a vertex").into_pyarray(py))
}

/// ``deform.smooth``: each vertex to the mean of its neighbors, ``steps`` times. ``table`` names the neighbors of
/// every vertex, padded with the vertex itself; with ``only`` the other vertices stay where they are.
#[pyfunction]
#[pyo3(signature = (v, table, steps, only=None))]
pub fn smooth<'py>(py: Python<'py>, v: PyReadonlyArray2<'py, f32>, table: PyReadonlyArray2<'py, i64>, steps: usize,
                   only: Option<PyReadonlyArray1<'py, i64>>) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, width, wide) = (v.shape()[0], v.shape()[1], table.shape()[1]);
    check(table.shape()[0] == n && wide > 0 && wide <= 128, "the table needs a row for every vertex, of at most 128 neighbors")?;
    let (start, table) = (flat(&v), flat(&table));
    check(table.iter().all(|&j| j >= 0 && (j as usize) < n), "a neighbor is out of range")?;
    let only: Vec<usize> = match &only {
        Some(o) => {
            let o = flat(o);
            check(o.iter().all(|&i| i >= 0 && (i as usize) < n), "a vertex is out of range")?;
            o.iter().map(|&i| i as usize).collect()
        }
        None => (0..n).collect(),
    };
    let out = py.detach(|| {
        let mut now = start.to_vec();
        let mut fresh = vec![0f32; only.len() * width];
        let count = wide as f32;
        for _ in 0..steps {
            fresh.par_chunks_mut(width * TASK).enumerate().for_each(|(c, rows)| {
                for (k, row) in rows.chunks_exact_mut(width).enumerate() {
                    let near = &table[only[c * TASK + k] * wide..(only[c * TASK + k] + 1) * wide];
                    for (x, value) in row.iter_mut().enumerate() {
                        let at = |k: usize| now[near[k] as usize * width + x];
                        // NumPy adds a single column eight at a time and the rest after; several columns one by one
                        let mut sum;
                        let mut k;
                        if width == 1 && wide >= 8 {
                            let mut r: [f32; 8] = std::array::from_fn(at);
                            k = 8;
                            while k + 8 <= wide {
                                for (j, part) in r.iter_mut().enumerate() {
                                    *part += at(k + j);
                                }
                                k += 8;
                            }
                            sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                        } else {
                            sum = at(0);
                            k = 1;
                        }
                        while k < wide {
                            sum += at(k);
                            k += 1;
                        }
                        *value = sum / count;
                    }
                }
            });
            for (row, &i) in fresh.chunks_exact(width).zip(&only) {
                now[i * width..(i + 1) * width].copy_from_slice(row);
            }
        }
        now
    });
    Ok(numpy::ndarray::Array2::from_shape_vec((n, width), out).expect("as many numbers as came in").into_pyarray(py))
}

/// The sum in ``deform.normals``: the vector of every face added onto its four corners, corner by corner in
/// the order of the faces, as ``np.add.at`` does it.
#[pyfunction]
pub fn corner_sum<'py>(py: Python<'py>, faces: PyReadonlyArray2<'py, i64>, vectors: PyReadonlyArray2<'py, f64>, n: usize)
    -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (count, corners) = (faces.shape()[0], faces.shape()[1]);
    check(vectors.shape()[0] == count && vectors.shape()[1] == 3, "one vector of three numbers for every face")?;
    let (faces, vectors) = (flat(&faces), flat(&vectors));
    check(faces.iter().all(|&i| i >= 0 && (i as usize) < n), "a corner is out of range")?;
    let mut out = vec![0f64; 3 * n];
    for k in 0..corners {
        for f in 0..count {
            let at = 3 * faces[f * corners + k] as usize;
            for x in 0..3 {
                out[at + x] += vectors[3 * f + x];
            }
        }
    }
    Ok(numpy::ndarray::Array2::from_shape_vec((n, 3), out).expect("three numbers a vertex").into_pyarray(py))
}
