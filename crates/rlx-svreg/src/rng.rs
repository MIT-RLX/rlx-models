//! Seedable SplitMix64 RNG for data, initialization, slice directions and CEM
//! sampling — deterministic across platforms, no `rand` dependency.

/// SplitMix64 PRNG.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    #[inline]
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Uniform integer in `[0, n)`.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }

    /// Standard normal (Box–Muller).
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// `k` directions drawn uniformly on the unit sphere `S^{r-1}`, laid out as
    /// the columns of an `[r, k]` row-major matrix — the `dirs` input of the
    /// sliced regularizer.
    pub fn sphere_columns(&mut self, r: usize, k: usize) -> Vec<f32> {
        let mut m = vec![0f32; r * k];
        for j in 0..k {
            let col: Vec<f64> = (0..r).map(|_| self.normal()).collect();
            let n = col.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            for i in 0..r {
                m[i * k + j] = (col[i] / n) as f32;
            }
        }
        m
    }

    /// A `[d, k]` matrix with orthonormal columns (Gram–Schmidt on Gaussian
    /// columns), `k ≤ d` — the random observation map of the linear worlds.
    pub fn orthonormal_columns(&mut self, d: usize, k: usize) -> Vec<f64> {
        assert!(k <= d, "orthonormal_columns: k = {k} > d = {d}");
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
        while cols.len() < k {
            let mut v: Vec<f64> = (0..d).map(|_| self.normal()).collect();
            for c in &cols {
                let dot: f64 = v.iter().zip(c).map(|(a, b)| a * b).sum();
                for (vi, ci) in v.iter_mut().zip(c) {
                    *vi -= dot * ci;
                }
            }
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 1e-8 {
                v.iter_mut().for_each(|x| *x /= n);
                cols.push(v);
            }
        }
        let mut m = vec![0.0; d * k];
        for (j, c) in cols.iter().enumerate() {
            for i in 0..d {
                m[i * k + j] = c[i];
            }
        }
        m
    }
}
