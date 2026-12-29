//! Which twigs of a stand come within reach of another tree's twigs. Twin of geosky/trees/contact.py.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat};

const TASK: usize = 2_048;

/// The search in ``within_reach``. ``key`` is the number of the cell each point lies in, in a grid ``nx`` cells wide
/// and ``ny`` deep, and ``order`` lists the points that others can run into, sorted by that number.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn within_reach<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f64>, owner: PyReadonlyArray1<'py, i64>, reach: PyReadonlyArray1<'py, f64>,
                         key: PyReadonlyArray1<'py, i64>, order: PyReadonlyArray1<'py, i64>, nx: i64, ny: i64)
    -> PyResult<Bound<'py, PyArray1<bool>>> {
    check(points.shape()[1] == 3, "points need three coordinates")?;
    let (points, owner, reach, key, order) = (flat(&points), flat(&owner), flat(&reach), flat(&key), flat(&order));
    let n = owner.len();
    check(points.len() == 3 * n && reach.len() == n && key.len() == n, "the arrays differ in length")?;
    check(order.iter().all(|&i| i >= 0 && (i as usize) < n), "a point is out of range")?;
    let found = py.detach(|| {
        let keys: Vec<i64> = order.iter().map(|&i| key[i as usize]).collect();
        let twigs: Vec<([f64; 3], i64)> = order.iter().map(|&i| {
            let i = i as usize;
            ([points[3 * i], points[3 * i + 1], points[3 * i + 2]], owner[i])
        }).collect();
        // where the next twig of another tree is, so that a tree passes over its own in one step
        let mut next: Vec<usize> = (1..=twigs.len()).collect();
        for j in (1..twigs.len()).rev() {
            if twigs[j].1 == twigs[j - 1].1 {
                next[j - 1] = next[j];
            }
        }
        let mut found = vec![false; n];
        found.par_chunks_mut(TASK).enumerate().for_each(|(c, hits)| {
            // nodes that follow each other are often in one cell, and then the search starts at the same places
            let mut cell = i64::MIN;
            let mut starts = [0usize; 9];
            for (k, hit) in hits.iter_mut().enumerate() {
                let i = c * TASK + k;
                if reach[i] <= 0.0 {
                    continue;
                }
                let rows = std::array::from_fn::<i64, 9, _>(|r| key[i] + ((r as i64 / 3 - 1) * ny + r as i64 % 3 - 1) * nx);
                if key[i] != cell {
                    cell = key[i];
                    starts = rows.map(|row| keys.partition_point(|&k| k < row - 1));
                }
                let (p, far) = (&points[3 * i..3 * i + 3], reach[i] * reach[i]);
                *hit = rows.iter().zip(starts).any(|(&row, start)| {
                    let mut j = start;
                    while j < keys.len() && keys[j] <= row + 1 {
                        let (q, own) = &twigs[j];
                        if *own == owner[i] {
                            j = next[j];
                            continue;
                        }
                        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < far {
                            return true;
                        }
                        j += 1;
                    }
                    false
                });
            }
        });
        found
    });
    Ok(found.into_pyarray(py))
}
