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
        let idx = top_k(logits, k);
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

/// The k highest logits' indices, best first (equal ones by index). Runs over the whole vocabulary for
/// every sampled token, so it reads the logits in order and skips blocks with nothing above the k-th
/// best so far, instead of partitioning an index list.
fn top_k(logits: &[f32], k: usize) -> Vec<u32> {
    let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let room = 2 * k.max(32);
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(room + 16);
    let mut floor = f32::NEG_INFINITY;
    for (b, block) in logits.chunks(16).enumerate() {
        let hit = block.iter().fold(false, |h, &v| h | (v >= floor));
        if !hit {
            continue;
        }
        for (j, &v) in block.iter().enumerate() {
            if v >= floor {
                best.push((v, (b * 16 + j) as u32));
            }
        }
        if best.len() >= room {
            best.select_nth_unstable_by(k - 1, order);
            best.truncate(k);
            floor = best[k - 1].0;
        }
    }
    best.sort_unstable_by(order);
    best.truncate(k);
    best.into_iter().map(|(_, i)| i).collect()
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

    #[test]
    fn top_k_matches_a_full_sort() {
        let mut r = Sampler::new(1.0, 0, 1.0, 0.0, 11);
        // coarse values, so there are ties
        let l: Vec<f32> = (0..50_003)
            .map(|_| (r.uniform() * 9000.0).floor() as f32 / 100.0)
            .collect();
        let mut all: Vec<u32> = (0..l.len() as u32).collect();
        all.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b)));
        for k in [1, 40, 1000, l.len()] {
            assert_eq!(top_k(&l, k), all[..k]);
        }
        // rising logits, where every block beats the last
        let up: Vec<f32> = (0..5000).map(|i| i as f32).collect();
        assert_eq!(top_k(&up, 3), [4999, 4998, 4997]);
    }

    #[test]
    #[ignore = "timing"]
    fn bench_sample() {
        let mut r = Sampler::new(0.7, 40, 0.95, 0.05, 11);
        let l: Vec<f32> = (0..248_320).map(|_| (r.uniform() * 20.0) as f32).collect();
        for k in [40, 0] {
            r.top_k = k;
            let t = std::time::Instant::now();
            let s: u32 = (0..200).map(|_| r.sample(&l) & 1).sum();
            println!("top_k {k}: {:.3} ms ({s})", t.elapsed().as_secs_f64() * 5.0);
        }
    }
}
