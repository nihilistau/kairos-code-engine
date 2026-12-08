//! Just enough GGUF: metadata values and tensor views over a memory map.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;

#[derive(Debug, Clone)]
pub enum Val {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    Arr(Vec<Val>),
}

impl Val {
    pub fn u(&self) -> u64 {
        match self {
            Val::U(v) => *v,
            Val::I(v) => *v as u64,
            Val::B(b) => *b as u64,
            Val::F(f) => *f as u64,
            _ => panic!("not a number: {self:?}"),
        }
    }
    pub fn f(&self) -> f64 {
        match self {
            Val::F(v) => *v,
            Val::U(v) => *v as f64,
            Val::I(v) => *v as f64,
            _ => panic!("not a number: {self:?}"),
        }
    }
    pub fn arr(&self) -> &[Val] {
        match self {
            Val::Arr(a) => a,
            _ => panic!("not an array: {self:?}"),
        }
    }
}

/// ggml type ids used by this model
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    F32,
    F16,
    Q4_1,
    Q8_0,
    Q4K,
    Q5K,
    Iq4Xs,
    Bf16,
}

impl Ty {
    fn from_id(id: u32) -> Ty {
        match id {
            0 => Ty::F32,
            1 => Ty::F16,
            3 => Ty::Q4_1,
            8 => Ty::Q8_0,
            12 => Ty::Q4K,
            13 => Ty::Q5K,
            23 => Ty::Iq4Xs,
            30 => Ty::Bf16,
            _ => panic!("ggml type {id} not supported"),
        }
    }
    /// (elements per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        match self {
            Ty::F32 => (1, 4),
            Ty::F16 | Ty::Bf16 => (1, 2),
            Ty::Q4_1 => (32, 20),
            Ty::Q8_0 => (32, 34),
            Ty::Q4K => (256, 144),
            Ty::Q5K => (256, 176),
            Ty::Iq4Xs => (256, 136),
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        let (b, s) = self.block();
        assert!(
            n.is_multiple_of(b),
            "{n} not a multiple of the block size {b}"
        );
        n / b * s
    }
}

#[derive(Clone, Copy)]
pub struct Tensor {
    pub ty: Ty,
    pub ne: [usize; 4],
    pub data: &'static [u8],
}

impl Tensor {
    pub fn n_in(&self) -> usize {
        self.ne[0]
    }
    pub fn n_out(&self) -> usize {
        self.ne[1]
    }
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.ne[0])
    }
}

pub struct Gguf {
    pub kv: HashMap<String, Val>,
    pub tensors: HashMap<String, Tensor>,
    /// the file, and where its mapping starts, so a tensor's file offset is ptr - base
    pub path: String,
    pub base: usize,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        s
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn str(&mut self) -> String {
        let n = self.u64() as usize;
        String::from_utf8_lossy(self.take(n)).into_owned()
    }
    fn val(&mut self, ty: u32) -> Val {
        match ty {
            0 => Val::U(self.take(1)[0] as u64),
            1 => Val::I(self.take(1)[0] as i8 as i64),
            2 => Val::U(u16::from_le_bytes(self.take(2).try_into().unwrap()) as u64),
            3 => Val::I(i16::from_le_bytes(self.take(2).try_into().unwrap()) as i64),
            4 => Val::U(self.u32() as u64),
            5 => Val::I(self.u32() as i32 as i64),
            6 => Val::F(f32::from_le_bytes(self.take(4).try_into().unwrap()) as f64),
            7 => Val::B(self.take(1)[0] != 0),
            8 => Val::S(self.str()),
            9 => {
                let et = self.u32();
                let n = self.u64() as usize;
                Val::Arr((0..n).map(|_| self.val(et)).collect())
            }
            10 => Val::U(self.u64()),
            11 => Val::I(self.u64() as i64),
            12 => Val::F(f64::from_le_bytes(self.take(8).try_into().unwrap())),
            _ => panic!("gguf value type {ty}"),
        }
    }
}

impl Gguf {
    pub fn open(path: &str) -> Gguf {
        let f = File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let map: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&f).unwrap() }));
        let b: &'static [u8] = &map[..];
        let mut r = Rd { b, p: 0 };
        assert_eq!(r.take(4), b"GGUF", "{path} is not a GGUF");
        let _version = r.u32();
        let n_t = r.u64() as usize;
        let n_kv = r.u64() as usize;
        let mut kv = HashMap::new();
        for _ in 0..n_kv {
            let k = r.str();
            let ty = r.u32();
            let v = r.val(ty);
            kv.insert(k, v);
        }
        let mut infos = Vec::with_capacity(n_t);
        for _ in 0..n_t {
            let name = r.str();
            let nd = r.u32() as usize;
            let mut ne = [1usize; 4];
            for d in ne.iter_mut().take(nd) {
                *d = r.u64() as usize;
            }
            let ty = Ty::from_id(r.u32());
            let off = r.u64() as usize;
            infos.push((name, ne, ty, off));
        }
        let align = kv
            .get("general.alignment")
            .map(|v| v.u() as usize)
            .unwrap_or(32);
        let base = r.p.div_ceil(align) * align;
        let mut tensors = HashMap::new();
        for (name, ne, ty, off) in infos {
            let rows: usize = ne[1] * ne[2] * ne[3];
            let len = ty.row_bytes(ne[0]) * rows;
            let data = &b[base + off..base + off + len];
            tensors.insert(name, Tensor { ty, ne, data });
        }
        Gguf {
            kv,
            tensors,
            path: path.to_string(),
            base: b.as_ptr() as usize,
        }
    }
}
