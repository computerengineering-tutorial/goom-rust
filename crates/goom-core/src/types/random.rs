//! Deterministic pseudo-random number generators matching Goom 2k4's C implementation.
//!
//! Two complementary PRNGs are provided:
//! 1. [`GoomRandom`]: A 65,536-entry (`2^16`) precomputed lookup table indexed by a wrapping
//!    `u16` cursor `pos`, giving O(1) table-lookup randomness for per-frame visual decisions.
//! 2. [`GlibcRandom`]: A bit-for-bit emulator of GNU libc's `TYPE_3` additive lagged-Fibonacci
//!    PRNG (`x^31 + x^3 + 1`), used by Goom 2k4's zoom/noise filters (`filters.c:noisify`).

/// Authentic Goom 2k4 Random Number Generator (`goom_tools.h` / `goom_tools.c`).
///
/// Pre-generates 65,536 integers into a heap-allocated table using C's `goom_random_init`
/// (on native targets) or a 32-bit LCG fallback (on `wasm32`), and iterates through the
/// table using an advancing 16-bit wrapping index `pos`.
#[derive(Clone)]
pub struct GoomRandom {
    /// Precomputed ring buffer of 65,536 pseudo-random `i32` values.
    array: Box<[i32; 65536]>,
    /// Current 16-bit wrapping cursor into `array` (incremented before each read).
    pub pos: u16,
    /// When `true`, prints `[RUST_IRAND max=...] pos=...` to stdout on each `irand` call.
    pub trace: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// Allocates and initializes a C `GoomRandom` struct (whose first field is the `i32[65536]`
    /// `array`) seeded with `i`.
    fn goom_random_init(i: i32) -> *mut std::ffi::c_void;
    /// Frees the C `GoomRandom` struct allocated by [`goom_random_init`].
    fn goom_random_free(grandom: *mut std::ffi::c_void);
}

impl GoomRandom {
    /// Initialize `GoomRandom` with a seed, matching C `goom_random_init`.
    ///
    /// On native targets, delegates to the static `goom2k4` C library to guarantee exact
    /// table parity, copies the 65,536 `i32` entries into Rust memory, and frees the C struct.
    /// On `wasm32`, populates the table using a standard 32-bit LCG (`1103515245 * s + 12345`).
    /// Starts with `pos = 1` (so the first call increments `pos` to `2` before reading).
    pub fn new(seed: i32) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let gr = unsafe { goom_random_init(seed) };
            assert!(!gr.is_null(), "goom_random_init returned null");
            let mut array = Box::new([0i32; 65536]);
            unsafe {
                // `GoomRandom` in C has `gint32 array[65536]` as its first struct member,
                // so `gr` points directly to the start of the 65,536-element array.
                let src_array = gr as *const i32;
                std::ptr::copy_nonoverlapping(src_array, array.as_mut_ptr(), 65536);
                goom_random_free(gr);
            }
            Self { array, pos: 1, trace: false }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut array = Box::new([0i32; 65536]);
            let mut s = (seed as u64) & 0xffffffff;
            for i in 0..65536 {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                array[i] = ((s >> 16) & 0x7fff) as i32;
            }
            Self { array, pos: 1, trace: false }
        }
    }

    /// Advance `pos` and return next random integer in `[0, max)`.
    ///
    /// Returns `0` if `max <= 0`. Matches C `goom_irand(grandom, max)`.
    #[inline(always)]
    pub fn irand(&mut self, max: i32) -> i32 {
        if max <= 0 {
            return 0;
        }
        self.pos = self.pos.wrapping_add(1);
        if self.trace {
            println!("[RUST_IRAND max={}] pos={}", max, self.pos);
        }
        let val = self.array[self.pos as usize];
        (val % max).abs()
    }

    /// Advance `pos` and return next raw random integer from the table.
    ///
    /// Matches C `goom_random(grandom)`.
    #[inline(always)]
    pub fn random(&mut self) -> i32 {
        self.pos = self.pos.wrapping_add(1);
        self.array[self.pos as usize]
    }
}

/// Bit-for-bit exact emulator of GNU libc's `random()` / `srandom()` (TYPE_3 additive lagged
/// Fibonacci PRNG with degree 31, separation 3).
///
/// Used by Goom 2k4 filters and noise effects (`filters.c:noisify`).
///
/// # Algorithm
/// - State array `r[0..31]` is seeded with a Park-Miller LCG (`16807 * x mod 2147483647`).
/// - Initialized with `fptr = 3`, `rptr = 0`, then warmed up for `310` (`10 * 31`) iterations.
/// - Each step computes `r[fptr] = r[fptr].wrapping_add(r[rptr])`, advances both pointers mod 31,
///   and returns `(val >> 1) & 0x7fffffff` (dropping the low bit, which has shorter period).
#[derive(Debug, Clone)]
pub struct GlibcRandom {
    /// Circular state buffer of 31 `u32` words.
    r: [u32; 31],
    /// Front tap index (`(rptr + 3) mod 31`).
    fptr: usize,
    /// Rear tap index.
    rptr: usize,
}

impl GlibcRandom {
    /// Construct a new `GlibcRandom` seeded with `seed` (matching GNU libc `srandom(seed)`).
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 31];
        state[0] = seed;
        // Populate state using Park-Miller minimal standard LCG: 7^5 = 16807, M = 2^31 - 1.
        for i in 1..31 {
            let v = (16807u64 * (state[i - 1] as u64)) % 2147483647;
            state[i] = v as u32;
        }
        let mut rng = Self {
            r: state,
            fptr: 3,
            rptr: 0,
        };
        // Warm up the lagged-Fibonacci generator for 10 * 31 = 310 steps.
        for _ in 0..310 {
            let val = rng.r[rng.fptr].wrapping_add(rng.r[rng.rptr]);
            rng.r[rng.fptr] = val;
            rng.fptr = (rng.fptr + 1) % 31;
            rng.rptr = (rng.rptr + 1) % 31;
        }
        rng
    }

    /// Creates `GlibcRandom` synchronized for Goom zoom filter initialization.
    ///
    /// In C Goom, `goom_random_init` consumes 65,536 `random()` calls to populate the lookup table,
    /// and `init_ifs` consumes 1 `rand()` call for initial color selection, before the zoom filter
    /// initializes — so this advances the state by `65,537` calls to match.
    pub fn new_for_zoom(seed: u32) -> Self {
        let mut rng = Self::new(seed);
        for _ in 0..65537 {
            rng.random();
        }
        rng
    }

    /// Generate the next 31-bit non-negative pseudo-random `i32` in `[0, 2^31 - 1]`.
    #[inline(always)]
    pub fn random(&mut self) -> i32 {
        let val = self.r[self.fptr].wrapping_add(self.r[self.rptr]);
        self.r[self.fptr] = val;
        self.fptr = (self.fptr + 1) % 31;
        self.rptr = (self.rptr + 1) % 31;
        // Shift right by 1 to discard the least-significant bit and mask to 31 bits.
        ((val >> 1) & 0x7fffffff) as i32
    }
}


