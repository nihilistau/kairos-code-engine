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
pub type CuGraph = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraphExec = *mut c_void;

#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "cuda"))]
extern "C" {
    fn cuInit(flags: c_uint) -> CuResult;
    fn cuDeviceGet(dev: *mut CuDevice, ordinal: c_int) -> CuResult;
    #[link_name = "cuCtxCreate_v2"]
    fn cuCtxCreate(ctx: *mut CuContext, flags: c_uint, dev: CuDevice) -> CuResult;
    #[link_name = "cuCtxDestroy_v2"]
    fn cuCtxDestroy(ctx: CuContext) -> CuResult;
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
    #[link_name = "cuMemcpyDtoDAsync_v2"]
    fn cuMemcpyDtoDAsync(dst: DevPtr, src: DevPtr, bytes: usize, s: CuStream) -> CuResult;
    #[link_name = "cuMemsetD8Async"]
    fn cuMemsetD8Async(dst: DevPtr, v: u8, n: usize, s: CuStream) -> CuResult;
    #[link_name = "cuMemHostAlloc"]
    fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CuResult;
    fn cuMemFreeHost(p: *mut c_void) -> CuResult;
    #[link_name = "cuMemHostGetDevicePointer_v2"]
    fn cuMemHostGetDevicePointer(d: *mut DevPtr, p: *mut c_void, flags: c_uint) -> CuResult;
    #[link_name = "cuMemGetInfo_v2"]
    fn cuMemGetInfo(free: *mut usize, total: *mut usize) -> CuResult;
    fn cuStreamCreate(s: *mut CuStream, flags: c_uint) -> CuResult;
    fn cuStreamSynchronize(s: CuStream) -> CuResult;
    fn cuStreamQuery(s: CuStream) -> CuResult;
    #[link_name = "cuStreamBeginCapture_v2"]
    fn cuStreamBeginCapture(s: CuStream, mode: c_int) -> CuResult;
    fn cuStreamEndCapture(s: CuStream, g: *mut CuGraph) -> CuResult;
    fn cuGraphInstantiateWithFlags(e: *mut CuGraphExec, g: CuGraph, flags: u64) -> CuResult;
    fn cuEventCreate(e: *mut CuEvent, flags: c_uint) -> CuResult;
    #[link_name = "cuEventDestroy_v2"]
    fn cuEventDestroy(e: CuEvent) -> CuResult;
    fn cuEventRecord(e: CuEvent, s: CuStream) -> CuResult;
    #[link_name = "cuEventElapsedTime_v2"]
    fn cuEventElapsedTime(ms: *mut f32, from: CuEvent, to: CuEvent) -> CuResult;
    fn cuEventQuery(e: CuEvent) -> CuResult;
    fn cuStreamWaitEvent(s: CuStream, e: CuEvent, flags: c_uint) -> CuResult;
    fn cuGraphLaunch(e: CuGraphExec, s: CuStream) -> CuResult;
    fn cuGraphDestroy(g: CuGraph) -> CuResult;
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
    /// a second stream, for work that can overlap the main one (joined back with events)
    pub side: CuStream,
    /// a third one, for copies to host memory while `side` copies from it
    pub out: CuStream,
    funcs: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    /// QWEN4_KERNEL_TIMES: a time stamp after every kernel on the main stream, with its name
    stamps: Option<std::sync::Mutex<Vec<(String, usize)>>>,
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

/// An instantiated graph (kept for the life of the model).
pub struct Graph(CuGraphExec);

/// A kernel argument: what cuLaunchKernel's parameter array points at.
pub enum Arg {
    P(DevPtr),
    I(i32),
    L(i64),
    F(f32),
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // frees whatever is still allocated in the context
        unsafe { cuCtxDestroy(self._ctx) };
    }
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
            let mut side = null_mut();
            check(cuStreamCreate(&mut side, 1), "cuStreamCreate");
            let mut out = null_mut();
            check(cuStreamCreate(&mut out, 1), "cuStreamCreate");
            Gpu {
                _ctx: ctx,
                module,
                stream,
                side,
                out,
                funcs: Default::default(),
                stamps: std::env::var_os("QWEN4_KERNEL_TIMES").map(|_| Default::default()),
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

    /// Page-locked host memory that kernels can read and write over PCIe, and its device address.
    pub fn try_pinned_mapped(&self, bytes: usize) -> Option<(Pinned, DevPtr)> {
        let mut p = null_mut();
        // CU_MEMHOSTALLOC_DEVICEMAP
        if unsafe { cuMemHostAlloc(&mut p, bytes.max(4), 2) } != 0 {
            return None;
        }
        let mut d = 0;
        unsafe {
            check(
                cuMemHostGetDevicePointer(&mut d, p, 0),
                "cuMemHostGetDevicePointer",
            )
        };
        Some((
            Pinned {
                ptr: p as *mut u8,
                bytes,
            },
            d,
        ))
    }

    /// Copy to the device after the work queued so far, and wait: a copy from pageable memory may
    /// read the source after cuMemcpyHtoDAsync has returned (seen under WDDM while the copy engine
    /// was busy), so `src` has to outlive the copy.
    pub fn upload<T: Copy>(&self, dst: DevPtr, src: &[T]) {
        let n = std::mem::size_of_val(src);
        unsafe {
            check(
                cuMemcpyHtoDAsync(dst, src.as_ptr() as *const c_void, n, self.stream),
                "HtoD",
            )
        };
        self.sync();
    }

    /// Copy from page-locked host memory on stream s (by the copy engine, asynchronously).
    ///
    /// # Safety
    /// `src` must point at `bytes` of page-locked memory that stays valid until the copy is done.
    pub unsafe fn upload_pinned_on(&self, s: CuStream, dst: DevPtr, src: usize, bytes: usize) {
        check(
            cuMemcpyHtoDAsync(dst, src as *const c_void, bytes, s),
            "HtoD (pinned)",
        );
    }

    /// Copy to page-locked host memory on stream s (by the copy engine, asynchronously).
    ///
    /// # Safety
    /// `dst` must point at `bytes` of page-locked memory that nothing else uses until the copy is done.
    pub unsafe fn download_pinned_on(&self, s: CuStream, dst: usize, src: DevPtr, bytes: usize) {
        check(
            cuMemcpyDtoHAsync(dst as *mut c_void, src, bytes, s),
            "DtoH (pinned)",
        );
    }

    /// Whether everything on the stream is done. Asking also makes the driver submit what it has queued.
    pub fn stream_done(&self, s: CuStream) -> bool {
        // CUDA_ERROR_NOT_READY
        match unsafe { cuStreamQuery(s) } {
            600 => false,
            r => {
                check(r, "cuStreamQuery");
                true
            }
        }
    }

    /// Whether the event's last record is done.
    pub fn event_done(&self, e: CuEvent) -> bool {
        match unsafe { cuEventQuery(e) } {
            600 => false,
            r => {
                check(r, "cuEventQuery");
                true
            }
        }
    }

    pub fn buf_from<T: Copy>(&self, src: &[T]) -> Buf {
        let b = self.alloc(std::mem::size_of_val(src));
        self.upload(b.ptr, src);
        b
    }

    /// Copy back after the work queued so far, and wait. The stream is drained before the copy is
    /// issued (as `upload` waits after its copy): copies between the device and pageable memory are
    /// not trusted to keep stream order under WDDM.
    pub fn download<T: Copy + Default>(&self, src: DevPtr, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        self.sync();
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

    pub fn copy(&self, dst: DevPtr, src: DevPtr, bytes: usize) {
        unsafe { check(cuMemcpyDtoDAsync(dst, src, bytes, self.stream), "DtoD") };
    }

    pub fn sync(&self) {
        unsafe { check(cuStreamSynchronize(self.stream), "cuStreamSynchronize") };
    }

    /// Record what is queued on the stream from here until `end_capture` into a graph, instead of
    /// running it.
    pub fn begin_capture(&self) {
        // CU_STREAM_CAPTURE_MODE_RELAXED
        unsafe { check(cuStreamBeginCapture(self.stream, 2), "cuStreamBeginCapture") };
    }

    pub fn end_capture(&self) -> Graph {
        let mut g = null_mut();
        let mut e = null_mut();
        unsafe {
            check(
                cuStreamEndCapture(self.stream, &mut g),
                "cuStreamEndCapture",
            );
            check(
                cuGraphInstantiateWithFlags(&mut e, g, 0),
                "cuGraphInstantiate",
            );
            cuGraphDestroy(g);
        }
        Graph(e)
    }

    pub fn launch_graph(&self, g: &Graph) {
        unsafe { check(cuGraphLaunch(g.0, self.stream), "cuGraphLaunch") };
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

    /// An event, for ordering work between the two streams.
    pub fn event(&self) -> CuEvent {
        let mut e = null_mut();
        // CU_EVENT_DISABLE_TIMING
        unsafe { check(cuEventCreate(&mut e, 2), "cuEventCreate") };
        e
    }

    pub fn record(&self, e: CuEvent, s: CuStream) {
        unsafe { check(cuEventRecord(e, s), "cuEventRecord") };
    }

    /// Work queued on `s` after this waits for the work before the last `record` of `e`.
    pub fn wait(&self, s: CuStream, e: CuEvent) {
        unsafe { check(cuStreamWaitEvent(s, e, 0), "cuStreamWaitEvent") };
    }

    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &[Arg],
    ) {
        self.launch_on(self.stream, name, grid, block, shared, args);
    }

    pub fn launch_on(
        &self,
        stream: CuStream,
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
                    Arg::L(l) => b.copy_from_slice(&l.to_le_bytes()),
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
                    stream,
                    ptrs.as_mut_ptr(),
                    null_mut(),
                ),
                &format!("launch {name}"),
            );
        }
        if stream == self.stream {
            self.stamp(name);
        }
    }

    /// QWEN4_KERNEL_TIMES: mark this point of the main stream as the end of `name`.
    pub fn stamp(&self, name: &str) {
        let Some(st) = &self.stamps else { return };
        let mut e = null_mut();
        unsafe { check(cuEventCreate(&mut e, 0), "cuEventCreate") };
        self.record(e, self.stream);
        st.lock().unwrap().push((name.to_string(), e as usize));
    }

    /// QWEN4_KERNEL_TIMES: wait, and return each kernel name's (launches, total ms) since the last call,
    /// longest first. A kernel's time runs from the end of the one before it, so it includes the gap
    /// between them; "-" is anything before the first kernel after a `stamp("-")`.
    pub fn kernel_times(&self) -> Vec<(String, usize, f64)> {
        let Some(st) = &self.stamps else {
            return vec![];
        };
        self.sync();
        let st = std::mem::take(&mut *st.lock().unwrap());
        let mut sum = std::collections::HashMap::<String, (usize, f64)>::new();
        for w in st.windows(2) {
            let mut ms = 0f32;
            let (a, b) = (w[0].1 as CuEvent, w[1].1 as CuEvent);
            unsafe { check(cuEventElapsedTime(&mut ms, a, b), "cuEventElapsedTime") };
            let t = sum.entry(w[1].0.clone()).or_default();
            *t = (t.0 + 1, t.1 + ms as f64);
        }
        for (_, e) in st {
            unsafe { check(cuEventDestroy(e as CuEvent), "cuEventDestroy") };
        }
        let mut v: Vec<_> = sum.into_iter().map(|(k, (n, t))| (k, n, t)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }
}
