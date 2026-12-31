//! The compiled core of geosky.
//!
//! Each function here is the twin of a Python function in the package, named in its comment, and gives
//! the same numbers to the last bit. That is why
//!
//! * sums are taken in the order NumPy takes them, also where another order would be faster;
//! * mixed single and double precision is followed operation by operation;
//! * powers, exponentials, sines and cosines are left to NumPy, whose versions of them differ in the
//!   last bit from those of other libraries: the Python side works them out and passes them in;
//! * random numbers are drawn in Python and passed in.
//!
//! One module has no such twin: cloth.rs, which would take hours in NumPy.
//!
//! Rust never merges a product and a sum into one rounding by itself, so these rules are enough.

use std::borrow::Cow;

use numpy::ndarray::Dimension;
use numpy::{Element, PyReadonlyArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyImportError, PyValueError};
use pyo3::prelude::*;

mod cloth;
mod cloud;
mod contact;
mod crew;
mod erosion;
mod grass;
mod keep;
mod light;
mod near;
mod noise;
mod people;
mod rock;
mod tree;

#[global_allocator]
static MEMORY: keep::Keep = keep::Keep::new();

/// Counts up whenever a function changes its arguments or its meaning, so that geosky/native.py can tell a
/// library built from older source and leave it alone.
const INTERFACE: u32 = 4;

/// A NumPy array as a plain slice in row order: borrowed where its memory allows, copied otherwise.
pub(crate) fn flat<'a, T: Element + Copy, D: Dimension>(a: &'a PyReadonlyArray<'_, T, D>) -> Cow<'a, [T]> {
    if a.is_c_contiguous() {
        if let Ok(s) = a.as_slice() {
            return Cow::Borrowed(s);
        }
    }
    Cow::Owned(a.as_array().iter().copied().collect())
}

pub(crate) fn check(ok: bool, message: &str) -> PyResult<()> {
    if ok { Ok(()) } else { Err(PyValueError::new_err(message.to_string())) }
}

/// Rows of a grid that one task should take, so that a task is worth starting.
pub(crate) fn rows_per_task(width: usize, cells: usize) -> usize {
    (cells / width.max(1)).max(1)
}

/// The instruction sets this file was compiled for that this processor lacks.
fn missing_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut missing = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! need {
            ($($name:tt),*) => { $(
                #[cfg(target_feature = $name)]
                if !std::arch::is_x86_feature_detected!($name) { missing.push($name); }
            )* };
        }
        need!("avx", "avx2", "fma", "bmi1", "bmi2", "avx512f", "avx512bw", "avx512dq", "avx512vl");
    }
    missing
}

#[pymodule]
mod _core {
    use super::*;

    #[pymodule_export]
    use super::cloth::{cloth_crossings, cloth_outside, cloth_run};
    #[pymodule_export]
    use super::cloud::{ellipsoid_distance, enlarge, perlin, sample_tile, smoothstep, sphere_distance, trilinear, voxel_centers, worley};
    #[pymodule_export]
    use super::contact::within_reach;
    #[pymodule_export]
    use super::erosion::{accumulate, block_means, blur, cut_down, fill_pits, interpolate, nearest, receivers, slump, solve_upstream};
    #[pymodule_export]
    use super::grass::{place_on, spindles, tubes};
    #[pymodule_export]
    use super::light::{light_sample, light_sweep};
    #[pymodule_export]
    use super::noise::{layered2, noise2, noise3, scars3};
    #[pymodule_export]
    use super::people::{corner_sum, skin, smooth};
    #[pymodule_export]
    use super::rock::{add_face, blocks, smooth_max};
    #[pymodule_export]
    use super::tree::{choose_main, compact, descendants, lengths, path_sum, perps, rotate, segments, settle, subtree_sum, topology, torque, units};

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let missing = missing_features();
        if !missing.is_empty() {
            return Err(PyImportError::new_err(format!("built for a processor with {}, which this one lacks", missing.join(", "))));
        }
        m.add("INTERFACE", INTERFACE)?;
        m.add("CLOTH", cloth::CLOTH)?;
        m.add("VERSION", env!("CARGO_PKG_VERSION"))
    }

    /// How many threads the parallel functions use.
    #[pyfunction]
    fn threads() -> usize {
        rayon::current_num_threads()
    }
}
