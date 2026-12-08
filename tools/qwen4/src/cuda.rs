//! The few CUDA driver API calls this needs, and safe-ish wrappers. Kernels come from PTX that
//! build.rs makes with nvcc, loaded at run time, so the binary needs only the driver (nvcuda.dll /
//! libcuda.so), not the toolkit.

use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::ptr::null_mut;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type DevPtr = u64;

#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "cuda"))]
extern "C" {
    fn cuInit(flags: c_uint) -> CuResult;
    fn cuDeviceGet(dev: *mut CuDevice, ordinal: c_int) -> CuResult;
    #[link_name = "cuCtxCreate_v2"]
    fn cuCtxCreate(ctx: *mut CuContext, flags: c_uint, dev: CuDevice) -> CuResult;
    fn cuModuleLoadData(module: *mut CuModule, image: *const c_void) -> CuResult;
    fn cuModuleGetFunction(f: *mut CuFunction, m: CuModule, name: *const c_char) -> CuResult;
    #[link_name = "cuMemAlloc_v2"]
    fn cuMemAlloc(p: *mut DevPtr, bytes: usize) -> CuResult;
    #[link_name = "cuMemFree_v2"]
    fn cuMemFree(p: DevPtr) -> CuResult;
    #[link_name = "cuMemcpyHtoDAsync_v2"]
    fn cuMemcpyHtoDAsync(dst: DevPtr, src: *const c_void, bytes: usize, s: CuStream) -> CuResult;
    #[link_name = "cuMemcpyDtoHAsync_v2"]
    fn cuMemcpyDtoHAsync(dst: *mut c_void, src: DevPtr, bytes: usize, s: CuStream) -> CuResult;
    #[link_name = "cuMemsetD8Async"]
    fn cuMemsetD8Async(dst: DevPtr, v: u8, n: usize, s: CuStream) -> CuResult;
    #[link_name = "cuMemHostAlloc"]
    fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CuResult;
    fn cuMemFreeHost(p: *mut c_void) -> CuResult;
    #[link_name = "cuMemGetInfo_v2"]
    fn cuMemGetInfo(free: *mut usize, total: *mut usize) -> CuResult;
    fn cuStreamCreate(s: *mut CuStream, flags: c_uint) -> CuResult;
    fn cuStreamSynchronize(s: CuStream) -> CuResult;
    fn cuLaunchKernel(
        f: CuFunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        shared: c_uint,
        s: CuStream,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CuResult;
}

fn check(r: CuResult, what: &str) {
    if r != 0 {
        panic!("CUDA error {r} in {what}");
    }
}

pub struct Gpu {
    _ctx: CuContext,
    module: CuModule,
    pub stream: CuStream,
    funcs: std::sync::Mutex<std::collections::HashMap<String, usize>>,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// A device allocation; freed on drop.
pub struct Buf {
    pub ptr: DevPtr,
    pub bytes: usize,
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe { cuMemFree(self.ptr) };
        }
    }
}

/// Page-locked host memory, for copies that overlap compute.
pub struct Pinned {
    pub ptr: *mut u8,
    pub bytes: usize,
}

unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr as *mut T,
                self.bytes / std::mem::size_of::<T>(),
            )
        }
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe {
            std::slice::from_raw_parts(self.ptr as *const T, self.bytes / std::mem::size_of::<T>())
        }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { cuMemFreeHost(self.ptr as *mut c_void) };
    }
}

/// A kernel argument: what cuLaunchKernel's parameter array points at.
pub enum Arg {
    P(DevPtr),
    I(i32),
    F(f32),
}

impl Gpu {
    pub fn new(ptx: &str) -> Gpu {
        unsafe {
            check(cuInit(0), "cuInit");
            let mut dev = 0;
            check(cuDeviceGet(&mut dev, 0), "cuDeviceGet");
            let mut ctx = null_mut();
            check(cuCtxCreate(&mut ctx, 0, dev), "cuCtxCreate");
            let img = CString::new(ptx).unwrap();
            let mut module = null_mut();
            check(
                cuModuleLoadData(&mut module, img.as_ptr() as *const c_void),
                "cuModuleLoadData",
            );
            let mut stream = null_mut();
            check(cuStreamCreate(&mut stream, 1), "cuStreamCreate");
            Gpu {
                _ctx: ctx,
                module,
                stream,
                funcs: Default::default(),
            }
        }
    }

    pub fn mem_info(&self) -> (usize, usize) {
        let (mut f, mut t) = (0, 0);
        unsafe { check(cuMemGetInfo(&mut f, &mut t), "cuMemGetInfo") };
        (f, t)
    }

    pub fn alloc(&self, bytes: usize) -> Buf {
        let mut p = 0;
        unsafe {
            check(
                cuMemAlloc(&mut p, bytes.max(4)),
                &format!("cuMemAlloc({bytes})"),
            )
        };
        Buf { ptr: p, bytes }
    }

    pub fn try_alloc(&self, bytes: usize) -> Option<Buf> {
        let mut p = 0;
        let r = unsafe { cuMemAlloc(&mut p, bytes.max(4)) };
        (r == 0).then_some(Buf { ptr: p, bytes })
    }

    pub fn pinned(&self, bytes: usize) -> Pinned {
        let mut p = null_mut();
        unsafe { check(cuMemHostAlloc(&mut p, bytes.max(4), 0), "cuMemHostAlloc") };
        Pinned {
            ptr: p as *mut u8,
            bytes,
        }
    }

    pub fn try_pinned(&self, bytes: usize) -> Option<Pinned> {
        let mut p = null_mut();
        let r = unsafe { cuMemHostAlloc(&mut p, bytes.max(4), 0) };
        (r == 0).then_some(Pinned {
            ptr: p as *mut u8,
            bytes,
        })
    }

    pub fn upload<T: Copy>(&self, dst: DevPtr, src: &[T]) {
        let n = std::mem::size_of_val(src);
        unsafe {
            check(
                cuMemcpyHtoDAsync(dst, src.as_ptr() as *const c_void, n, self.stream),
                "HtoD",
            )
        };
    }

    pub fn buf_from<T: Copy>(&self, src: &[T]) -> Buf {
        let b = self.alloc(std::mem::size_of_val(src));
        self.upload(b.ptr, src);
        b
    }

    /// Copy back and wait.
    pub fn download<T: Copy + Default>(&self, src: DevPtr, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        unsafe {
            check(
                cuMemcpyDtoHAsync(
                    v.as_mut_ptr() as *mut c_void,
                    src,
                    n * std::mem::size_of::<T>(),
                    self.stream,
                ),
                "DtoH",
            );
        }
        self.sync();
        v
    }

    pub fn zero(&self, dst: DevPtr, bytes: usize) {
        unsafe { check(cuMemsetD8Async(dst, 0, bytes, self.stream), "memset") };
    }

    pub fn sync(&self) {
        unsafe { check(cuStreamSynchronize(self.stream), "cuStreamSynchronize") };
    }

    fn func(&self, name: &str) -> CuFunction {
        let mut m = self.funcs.lock().unwrap();
        if let Some(f) = m.get(name) {
            return *f as CuFunction;
        }
        let mut f = null_mut();
        let cname = CString::new(name).unwrap();
        unsafe {
            check(
                cuModuleGetFunction(&mut f, self.module, cname.as_ptr()),
                &format!("kernel {name}"),
            )
        };
        m.insert(name.to_string(), f as usize);
        f
    }

    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &[Arg],
    ) {
        let f = self.func(name);
        // each parameter needs its own address, kept alive for the call
        let mut vals: Vec<[u8; 8]> = args
            .iter()
            .map(|a| {
                let mut b = [0u8; 8];
                match a {
                    Arg::P(p) => b.copy_from_slice(&p.to_le_bytes()),
                    Arg::I(i) => b[..4].copy_from_slice(&i.to_le_bytes()),
                    Arg::F(x) => b[..4].copy_from_slice(&x.to_le_bytes()),
                }
                b
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = vals
            .iter_mut()
            .map(|v| v.as_mut_ptr() as *mut c_void)
            .collect();
        unsafe {
            check(
                cuLaunchKernel(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared,
                    self.stream,
                    ptrs.as_mut_ptr(),
                    null_mut(),
                ),
                &format!("launch {name}"),
            );
        }
    }
}
