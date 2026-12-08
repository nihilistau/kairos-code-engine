//! Token sampling, in llama.cpp's default order: top-k, top-p, min-p on the untempered
//! distribution, then temperature over what is left. Temperature 0 is greedy.

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    rng: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32, seed: u64) -> Sampler {
        Sampler {
            temperature,
            top_k,
            top_p,
            min_p,
            rng: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn uniform(&mut self) -> f64 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        (self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let argmax = || {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        };
        if self.temperature <= 0.0 {
            return argmax();
        }
        // top-k (0: all; capped at 1000 candidates, whose tail carries no measurable mass)
        let k = if self.top_k == 0 { 1000 } else { self.top_k }.min(logits.len());
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        if k < idx.len() {
            idx.select_nth_unstable_by(k - 1, |a, b| {
                logits[*b as usize].total_cmp(&logits[*a as usize])
            });
            idx.truncate(k);
        }
        idx.sort_unstable_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
        // softmax at temperature 1 for the filters
        let mx = logits[idx[0] as usize];
        let p: Vec<f64> = idx
            .iter()
            .map(|&i| ((logits[i as usize] - mx) as f64).exp())
            .collect();
        let total: f64 = p.iter().sum();
        let mut keep = idx.len();
        if self.top_p < 1.0 {
            let mut cum = 0.0;
            for (j, q) in p.iter().enumerate() {
                cum += q / total;
                if cum >= self.top_p as f64 {
                    keep = j + 1;
                    break;
                }
            }
        }
        if self.min_p > 0.0 {
            let floor = self.min_p as f64 * p[0];
            keep = keep.min(p.iter().take_while(|q| **q >= floor).count().max(1));
        }
        // temperature over the survivors
        let t = self.temperature as f64;
        let w: Vec<f64> = idx[..keep]
            .iter()
            .map(|&i| ((logits[i as usize] - mx) as f64 / t).exp())
            .collect();
        let sum: f64 = w.iter().sum();
        let mut r = self.uniform() * sum;
        for (j, x) in w.iter().enumerate() {
            r -= x;
            if r <= 0.0 {
                return idx[j];
            }
        }
        idx[keep - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_filters() {
        let logits = vec![0.0, 5.0, 4.9, -3.0, 1.0];
        assert_eq!(Sampler::new(0.0, 40, 0.95, 0.05, 1).sample(&logits), 1);
        // top-k 1 is greedy at any temperature
        let mut s = Sampler::new(1.5, 1, 1.0, 0.0, 7);
        assert!((0..50).all(|_| s.sample(&logits) == 1));
        // min-p 0.5 keeps the two near-equal tokens only
        let mut s = Sampler::new(1.0, 0, 1.0, 0.5, 3);
        let got: std::collections::HashSet<u32> = (0..200).map(|_| s.sample(&logits)).collect();
        assert_eq!(got, [1, 2].into_iter().collect());
    }
}
