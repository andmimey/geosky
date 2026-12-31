//! A crew of threads for very short parallel loops. The cloth solver passes some thirty of them in a third of a
//! millisecond, too short to hand each to a pool that sleeps in between: here the helpers stay awake and take small
//! pieces of work as they come. A loop is over when its pieces are done, not when every helper has turned up, so it does
//! not stand still when the computer gives a helper's processor to another program.

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

type Work<'a> = &'a (dyn Fn(Range<usize>) + Sync);

pub(crate) struct Crew {
    /// Which loop it is (upper half) and the next piece to take (lower half). To take a piece is to count this up, which
    /// fails if the loop is no longer the one that was looked at.
    next: AtomicU64,
    pieces: AtomicUsize,
    done: AtomicUsize,
    items: AtomicUsize,
    grain: AtomicUsize,
    work: AtomicPtr<Work<'static>>,
    over: AtomicBool,
    broken: AtomicBool,
    helpers: usize,
}

/// Ends the helpers, also when the leader fails.
struct End<'a>(&'a Crew);

impl Drop for End<'_> {
    fn drop(&mut self) {
        self.0.over.store(true, Ordering::Release);
    }
}

impl Crew {
    /// Runs ``lead`` with ``size`` - 1 helpers standing by for the loops it starts with [`Crew::each`].
    pub fn run<R>(size: usize, lead: impl FnOnce(&Crew) -> R) -> R {
        let crew = Crew { next: AtomicU64::new(0), pieces: AtomicUsize::new(0), done: AtomicUsize::new(0), items: AtomicUsize::new(0), grain: AtomicUsize::new(1),
                          work: AtomicPtr::new(std::ptr::null_mut()), over: AtomicBool::new(false), broken: AtomicBool::new(false), helpers: size.max(1) - 1 };
        std::thread::scope(|s| {
            for _ in 1..size {
                s.spawn(|| crew.help());
            }
            let _end = End(&crew);
            lead(&crew)
        })
    }

    fn help(&self) {
        let mut idle = 0u32;
        while !self.over.load(Ordering::Acquire) {
            if self.take() {
                idle = 0;
            } else {
                idle += 1;
                match idle {
                    0..2_000 => std::hint::spin_loop(),
                    2_000..2_050 => std::thread::yield_now(),
                    _ => std::thread::sleep(std::time::Duration::from_micros(50)),   // leave the processor to others
                }
            }
        }
    }

    /// Takes one piece of the present loop and does it. False if there is none left.
    fn take(&self) -> bool {
        let next = self.next.load(Ordering::Acquire);
        let piece = (next & 0xffff_ffff) as usize;
        let (pieces, items, grain, work) = (self.pieces.load(Ordering::Acquire), self.items.load(Ordering::Acquire), self.grain.load(Ordering::Acquire), self.work.load(Ordering::Acquire));
        if piece >= pieces || self.next.compare_exchange(next, next + 1, Ordering::AcqRel, Ordering::Relaxed).is_err() {
            return false;
        }
        // The piece is ours, so its loop is not over: ``each`` waits for it, and what was read above belongs to that loop.
        let work = unsafe { *work };
        let run = std::panic::AssertUnwindSafe(|| work(piece * grain..((piece + 1) * grain).min(items)));
        if std::panic::catch_unwind(run).is_err() {
            self.broken.store(true, Ordering::Release);
        }
        self.done.fetch_add(1, Ordering::AcqRel);
        true
    }

    /// Does ``work`` for ``0..items``, ``grain`` at a time, on all threads, in any order. For the leader only.
    pub fn each(&self, items: usize, grain: usize, work: impl Fn(Range<usize>) + Sync) {
        let pieces = items.div_ceil(grain);
        if pieces <= 1 || self.helpers == 0 {
            (0..pieces).for_each(|p| work(p * grain..((p + 1) * grain).min(items)));
            return;
        }
        let work: Work = &work;
        // The pointer outlives its use: this function returns only when every piece is done.
        let work: *const Work = &work;
        let turn = (self.next.load(Ordering::Acquire) >> 32) + 1;
        self.pieces.store(0, Ordering::Release);
        self.next.store(turn << 32, Ordering::Release);
        self.done.store(0, Ordering::Release);
        self.items.store(items, Ordering::Release);
        self.grain.store(grain, Ordering::Release);
        self.work.store(work as *mut Work<'static>, Ordering::Release);
        self.pieces.store(pieces, Ordering::Release);
        while self.next.load(Ordering::Acquire) & 0xffff_ffff < pieces as u64 {
            self.take();
        }
        let mut idle = 0u32;
        while self.done.load(Ordering::Acquire) < pieces {
            idle += 1;
            if idle < 5_000 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
        assert!(!self.broken.load(Ordering::Acquire), "a thread of the cloth solver failed");
    }

    /// The largest of the numbers, 0 or more, that ``work`` gives for each piece.
    pub fn most(&self, items: usize, grain: usize, work: impl Fn(Range<usize>) -> f64 + Sync) -> f64 {
        let most = AtomicU64::new(0);                                // numbers from 0 up sort like their bits
        self.each(items, grain, |r| { most.fetch_max(work(r).max(0.0).to_bits(), Ordering::AcqRel); });
        f64::from_bits(most.into_inner())
    }
}

/// A list that the threads of a crew write to at the same time. Within one loop no element may be written by
/// one piece and touched by another; the solver keeps to that by giving each piece its own elements, and by colors where
/// elements have several users.
pub(crate) struct Shared<T>(UnsafeCell<Vec<T>>);

unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(v: Vec<T>) -> Self {
        Shared(UnsafeCell::new(v))
    }
    pub fn into_inner(self) -> Vec<T> {
        self.0.into_inner()
    }
    /// To read, while nobody writes to the elements that are read.
    #[inline(always)]
    pub fn all(&self) -> &[T] {
        unsafe { &*self.0.get() }
    }
    /// The whole list, to change its length too: for one thread while the others wait.
    #[allow(clippy::mut_from_ref)]
    pub fn alone(&self) -> &mut Vec<T> {
        unsafe { &mut *self.0.get() }
    }
    #[inline(always)]
    pub fn put(&self, i: usize, value: T) {
        let v = unsafe { &*self.0.get() };
        assert!(i < v.len());
        unsafe { *(v.as_ptr() as *mut T).add(i) = value }
    }
}

impl<T: Copy> Shared<T> {
    #[inline(always)]
    pub fn at(&self, i: usize) -> T {
        self.all()[i]
    }
}
