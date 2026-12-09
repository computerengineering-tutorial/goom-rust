/// Authentic Goom 2k4 Random Number Generator (`goom_tools.h` / `goom_tools.c`).
///
/// Pre-generates 65,536 integers into a table using C's `goom_random_init`,
/// and iterates through using an advancing 16-bit wrapping index `pos`.
#[derive(Clone)]
pub struct GoomRandom {
    array: Box<[i32; 65536]>,
    pub pos: u16,
    pub trace: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[link(name = "goom2k4", kind = "static")]
extern "C" {
    fn goom_random_init(i: i32) -> *mut std::ffi::c_void;
    fn goom_random_free(grandom: *mut std::ffi::c_void);
}

impl GoomRandom {
    /// Initialize GoomRandom with a seed, matching C `goom_random_init`.
    pub fn new(seed: i32) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let gr = unsafe { goom_random_init(seed) };
            assert!(!gr.is_null(), "goom_random_init returned null");
            let mut array = Box::new([0i32; 65536]);
            unsafe {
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
    /// Matches C `goom_irand(grandom, max)`.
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

    /// Advance `pos` and return next raw random integer.
    /// Matches C `goom_random(grandom)`.
    #[inline(always)]
    pub fn random(&mut self) -> i32 {
        self.pos = self.pos.wrapping_add(1);
        self.array[self.pos as usize]
    }
}

/// Bit-for-bit exact emulator of GNU libc's `random()` / `srandom()` (TYPE_3 additive lagged Fibonacci PRNG).
/// Used by Goom 2k4 filters and noise effects (`filters.c:noisify`).
#[derive(Debug, Clone)]
pub struct GlibcRandom {
    r: [u32; 31],
    fptr: usize,
    rptr: usize,
}

impl GlibcRandom {
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 31];
        state[0] = seed;
        for i in 1..31 {
            let v = (16807u64 * (state[i - 1] as u64)) % 2147483647;
            state[i] = v as u32;
        }
        let mut rng = Self {
            r: state,
            fptr: 3,
            rptr: 0,
        };
        for _ in 0..310 {
            let val = rng.r[rng.fptr].wrapping_add(rng.r[rng.rptr]);
            rng.r[rng.fptr] = val;
            rng.fptr = (rng.fptr + 1) % 31;
            rng.rptr = (rng.rptr + 1) % 31;
        }
        rng
    }

    /// Creates GlibcRandom synchronized for Goom zoom filter initialization.
    /// In C Goom, `goom_random_init` consumes 65,536 random() calls to populate the lookup table,
    /// and `init_ifs` consumes 1 rand() call for initial color selection, before the zoom filter initializes.
    pub fn new_for_zoom(seed: u32) -> Self {
        let mut rng = Self::new(seed);
        for _ in 0..65537 {
            rng.random();
        }
        rng
    }

    #[inline(always)]
    pub fn random(&mut self) -> i32 {
        let val = self.r[self.fptr].wrapping_add(self.r[self.rptr]);
        self.r[self.fptr] = val;
        self.fptr = (self.fptr + 1) % 31;
        self.rptr = (self.rptr + 1) % 31;
        ((val >> 1) & 0x7fffffff) as i32
    }
}


