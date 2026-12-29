//! Distances inside rocks. Twins of geosky/ground/rock_shape.py and island_shape.py.
//!
//! Matrix products stay with NumPy, whose library adds them up in an order of its own.

use numpy::ndarray::ArrayD;
use numpy::{IntoPyArray, PyArray1, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{check, flat};

const TASK: usize = 8192;

/// ``_smooth_max`` of two distances over a width ``k``.
#[inline(always)]
fn rounded(a: f64, b: f64, k: f64) -> f64 {
    let h = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0);
    b + (a - b) * h + k * h * (1.0 - h)
}

/// The width of a rounded crease: one for all places or one for each.
#[derive(FromPyObject)]
pub enum Width<'py> {
    Each(PyReadonlyArrayDyn<'py, f32>),
    One(f64),
}

/// ``_smooth_max`` for distances in double precision.
#[pyfunction]
pub fn smooth_max<'py>(py: Python<'py>, a: PyReadonlyArrayDyn<'py, f64>, b: PyReadonlyArrayDyn<'py, f64>, k: Width<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    check(a.shape() == b.shape(), "a and b differ in shape")?;
    let shape = a.shape().to_vec();
    let (a, b) = (flat(&a), flat(&b));
    let mut out = vec![0f64; a.len()];
    match &k {
        Width::One(k) => py.detach(|| out.par_iter_mut().with_min_len(TASK).enumerate().for_each(|(i, o)| *o = rounded(a[i], b[i], *k))),
        Width::Each(k) => {
            check(k.shape() == shape, "k differs in shape")?;
            let k = flat(k);
            py.detach(|| out.par_iter_mut().with_min_len(TASK).enumerate().for_each(|(i, o)| *o = rounded(a[i], b[i], k[i] as f64)));
        }
    }
    Ok(ArrayD::from_shape_vec(shape, out).unwrap().into_pyarray(py))
}

/// ``_add_face``: the distance to one curved face of a block, joined to those before it.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn add_face<'py>(py: Python<'py>, before: Option<PyReadonlyArray1<'py, f64>>, along: PyReadonlyArray1<'py, f32>, r2: PyReadonlyArray1<'py, f32>,
                     offset: f64, curve: f64, relief: Option<PyReadonlyArray1<'py, f64>>, rounding: PyReadonlyArray1<'py, f32>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n = along.shape()[0];
    let (along, r2, rounding) = (flat(&along), flat(&r2), flat(&rounding));
    let (before, relief) = (before.as_ref().map(flat), relief.as_ref().map(flat));
    check(r2.len() == n && rounding.len() == n && before.as_ref().is_none_or(|b| b.len() == n) && relief.as_ref().is_none_or(|r| r.len() == n),
          "the arrays differ in length")?;
    let mut out = vec![0f64; n];
    py.detach(|| out.par_iter_mut().with_min_len(TASK).enumerate().for_each(|(i, o)| {
        let mut face = along[i] as f64 - offset + curve * (r2[i] - along[i] * along[i]) as f64;
        if let Some(relief) = &relief {
            face += relief[i];
        }
        *o = match &before {
            Some(before) => rounded(face, before[i], rounding[i] as f64),
            None => face,
        };
    }));
    Ok(out.into_pyarray(py))
}

/// ``_Lattice._nearest``: the nearest kept block, the second kept one and the nearest lost one for each point,
/// as three rows of squared distances and three rows of block numbers.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn blocks<'py>(py: Python<'py>, u: PyReadonlyArray2<'py, f32>, place: PyReadonlyArray2<'py, f32>, kept: PyReadonlyArray1<'py, bool>, first: [i64; 3], count: [i64; 3])
    -> PyResult<(Vec<Bound<'py, PyArray1<f32>>>, Vec<Bound<'py, PyArray1<i64>>>)> {
    let total = kept.shape()[0];
    check(u.shape()[1] == 3 && place.shape() == [total, 3] && count.iter().all(|&c| c > 0) && count.iter().product::<i64>() == total as i64,
          "the arrays differ in size")?;
    let (u, place, kept) = (flat(&u), flat(&place), flat(&kept));
    let n = u.len() / 3;
    let (mut best, mut who) = (vec![[1e6f32; 3]; n], vec![[0i64; 3]; n]);
    py.detach(|| {
        let place = place.as_chunks::<3>().0;
        best.par_iter_mut().zip(who.par_iter_mut()).zip(u.as_chunks::<3>().0.par_iter()).with_min_len(1024).for_each(|((best, who), u)| {
            let near: [[i64; 3]; 3] = std::array::from_fn(|a| {
                let base = u[a].floor() as i64 - first[a];
                [-1, 0, 1].map(|d| (base + d).max(0).min(count[a] - 1))
            });
            for x in near[0] {
                for y in near[1] {
                    for z in near[2] {
                        let i = (x * count[1] * count[2] + y * count[2] + z) as usize;
                        let d: [f32; 3] = std::array::from_fn(|a| u[a] - place[i][a]);
                        let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if !kept[i] {
                            if d2 < best[2] {
                                (best[2], who[2]) = (d2, i as i64);
                            }
                        } else if d2 < best[0] {
                            (best[1], who[1]) = (best[0], who[0]);
                            (best[0], who[0]) = (d2, i as i64);
                        } else if d2 < best[1] {
                            (best[1], who[1]) = (d2, i as i64);
                        }
                    }
                }
            }
        });
    });
    Ok(((0..3).map(|k| best.iter().map(|b| b[k]).collect::<Vec<f32>>().into_pyarray(py)).collect(),
        (0..3).map(|k| who.iter().map(|w| w[k]).collect::<Vec<i64>>().into_pyarray(py)).collect()))
}
