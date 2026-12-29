//! An allocator that keeps large blocks for the next caller.
//!
//! The simulations make and drop the same large arrays hundreds of times. The system gives such a block back to
//! the kernel at once and hands out a fresh one, whose every page must then be mapped and cleared again, and that
//! took a third of the time of a growing tree. Here a dropped block waits in a list for the next request of its
//! size. Arrays that went to Python come back the same way, because they are freed here too.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;

/// Blocks from this size on are kept; below it the system is quick enough.
const LEAST: usize = 1 << 16;
/// Larger ones are rare and too costly to hold on to.
const MOST: usize = 1 << 26;
/// How much may wait in the lists, in bytes.
const HELD: usize = 192 << 20;
const ALIGN: usize = 64;
/// Four sizes to each doubling.
const LISTS: usize = 4 * 11;
const SLOTS: usize = 12;

struct Lists {
    blocks: [[usize; SLOTS]; LISTS],
    count: [usize; LISTS],
    held: usize,
}

pub struct Keep {
    lists: Mutex<Lists>,
}

/// The list a size belongs to, and the size its blocks really have.
fn class(size: usize) -> Option<(usize, usize)> {
    if !(LEAST..=MOST).contains(&size) {
        return None;
    }
    let power = usize::BITS as usize - 1 - (size - 1).leading_zeros() as usize;
    let quarter = 1usize << (power - 2);
    let steps = (size - 1 - (1 << power)) / quarter + 1;
    let whole = (1usize << power) + steps * quarter;
    Some((4 * (power - 15) + steps - 1, whole))
}

impl Keep {
    pub const fn new() -> Self {
        Keep { lists: Mutex::new(Lists { blocks: [[0; SLOTS]; LISTS], count: [0; LISTS], held: 0 }) }
    }

    fn take(&self, list: usize, whole: usize) -> Option<*mut u8> {
        let mut lists = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        let n = lists.count[list];
        if n == 0 {
            return None;
        }
        lists.count[list] = n - 1;
        lists.held -= whole;
        Some(lists.blocks[list][n - 1] as *mut u8)
    }

    fn put(&self, list: usize, whole: usize, block: *mut u8) -> bool {
        let mut lists = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        let n = lists.count[list];
        if n == SLOTS || lists.held + whole > HELD {
            return false;
        }
        lists.blocks[list][n] = block as usize;
        lists.count[list] = n + 1;
        lists.held += whole;
        true
    }
}

fn whole_layout(whole: usize) -> Layout {
    // SAFETY: the alignment is a power of two and the size is far below the limit
    unsafe { Layout::from_size_align_unchecked(whole, ALIGN) }
}

unsafe impl GlobalAlloc for Keep {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        match class(layout.size()) {
            Some((list, whole)) if layout.align() <= ALIGN => {
                self.take(list, whole).unwrap_or_else(|| System.alloc(whole_layout(whole)))
            }
            _ => System.alloc(layout),
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        match class(layout.size()) {
            Some((list, whole)) if layout.align() <= ALIGN => match self.take(list, whole) {
                Some(block) => {
                    std::ptr::write_bytes(block, 0, layout.size());
                    block
                }
                None => System.alloc_zeroed(whole_layout(whole)),
            },
            _ => System.alloc_zeroed(layout),
        }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        match class(layout.size()) {
            Some((list, whole)) if layout.align() <= ALIGN => {
                if !self.put(list, whole, block) {
                    System.dealloc(block, whole_layout(whole));
                }
            }
            _ => System.dealloc(block, layout),
        }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let (old, new) = (class(layout.size()), class(size));
        if layout.align() > ALIGN || (old.is_none() && new.is_none()) {
            return System.realloc(block, layout, size);
        }
        if old.is_some() && old == new {
            return block;
        }
        let to = self.alloc(Layout::from_size_align_unchecked(size, layout.align()));
        if !to.is_null() {
            std::ptr::copy_nonoverlapping(block, to, layout.size().min(size));
            self.dealloc(block, layout);
        }
        to
    }
}
