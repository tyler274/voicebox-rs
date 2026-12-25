//! Minimal, safe dynamic loader for the CUDA Driver API (`/run/opengl-driver/lib/libcuda.so.1`)
//! and optional NVRTC runtime compiler (`libnvrtc.so`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;

use anyhow::{bail, Context, Result};
use libloading::Library;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUstream = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

const CUDA_LIB_CANDIDATES: &[&str] = &[
    "/run/opengl-driver/lib/libcuda.so.1",
    "/run/opengl-driver/lib/libcuda.so",
    "libcuda.so.1",
    "libcuda.so",
];

const NVRTC_LIB_CANDIDATES: &[&str] = &[
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libnvrtc.so",
    "/run/opengl-driver/lib/libnvrtc.so",
];

#[derive(Clone, Copy)]
pub struct CudaFns {
    pub cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cu_device_total_mem_v2: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_ctx_create_v2: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cu_ctx_destroy_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cu_module_load_data_ex: unsafe extern "C" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cu_module_get_function:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_mem_alloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cu_memcpy_htod_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cu_memcpy_dtoh_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_get_error_string: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,
}

pub struct CudaDriver {
    // Keep library loaded for the lifetime of the driver handle.
    _lib: Library,
    pub fns: CudaFns,
    pub lib_path: String,
    pub nvrtc_available: bool,
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    let sym = unsafe { lib.get::<T>(name) }
        .with_context(|| format!("missing CUDA symbol {}", String::from_utf8_lossy(name)))?;
    Ok(*sym)
}

impl CudaDriver {
    pub fn load() -> Result<Self> {
        let mut last_err = None;
        let mut loaded = None;
        for &path in CUDA_LIB_CANDIDATES {
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    loaded = Some((path.to_string(), lib));
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let (lib_path, lib) = loaded.ok_or_else(|| {
            anyhow::anyhow!(
                "failed to load libcuda.so.1 from {:?}: {:?}",
                CUDA_LIB_CANDIDATES,
                last_err
            )
        })?;

        let fns = unsafe {
            CudaFns {
                cu_init: load_sym(&lib, b"cuInit\0")?,
                cu_device_get: load_sym(&lib, b"cuDeviceGet\0")?,
                cu_device_get_name: load_sym(&lib, b"cuDeviceGetName\0")?,
                cu_device_total_mem_v2: load_sym(&lib, b"cuDeviceTotalMem_v2\0")?,
                cu_device_get_attribute: load_sym(&lib, b"cuDeviceGetAttribute\0")?,
                cu_ctx_create_v2: load_sym(&lib, b"cuCtxCreate_v2\0")?,
                cu_ctx_set_current: load_sym(&lib, b"cuCtxSetCurrent\0")?,
                cu_ctx_destroy_v2: load_sym(&lib, b"cuCtxDestroy_v2\0")?,
                cu_ctx_synchronize: load_sym(&lib, b"cuCtxSynchronize\0")?,
                cu_module_load_data: load_sym(&lib, b"cuModuleLoadData\0")?,
                cu_module_load_data_ex: load_sym(&lib, b"cuModuleLoadDataEx\0")?,
                cu_module_unload: load_sym(&lib, b"cuModuleUnload\0")?,
                cu_module_get_function: load_sym(&lib, b"cuModuleGetFunction\0")?,
                cu_mem_alloc_v2: load_sym(&lib, b"cuMemAlloc_v2\0")?,
                cu_mem_free_v2: load_sym(&lib, b"cuMemFree_v2\0")?,
                cu_memcpy_htod_v2: load_sym(&lib, b"cuMemcpyHtoD_v2\0")?,
                cu_memcpy_dtoh_v2: load_sym(&lib, b"cuMemcpyDtoH_v2\0")?,
                cu_launch_kernel: load_sym(&lib, b"cuLaunchKernel\0")?,
                cu_get_error_string: load_sym(&lib, b"cuGetErrorString\0")?,
            }
        };

        let nvrtc_available = NVRTC_LIB_CANDIDATES
            .iter()
            .any(|p| unsafe { Library::new(*p) }.is_ok());

        let drv = Self {
            _lib: lib,
            fns,
            lib_path,
            nvrtc_available,
        };
        drv.check(unsafe { (drv.fns.cu_init)(0) }, "cuInit")?;
        Ok(drv)
    }

    pub fn check(&self, res: CUresult, op: &str) -> Result<()> {
        if res == CUDA_SUCCESS {
            return Ok(());
        }
        let mut s_ptr: *const c_char = ptr::null();
        let msg = unsafe {
            if (self.fns.cu_get_error_string)(res, &mut s_ptr) == CUDA_SUCCESS && !s_ptr.is_null() {
                CStr::from_ptr(s_ptr).to_string_lossy().into_owned()
            } else {
                format!("CUDA error code {res}")
            }
        };
        bail!("{op} failed: {msg} (code {res})");
    }

    pub fn device_info(&self, dev: CUdevice) -> Result<(String, u64, (u32, u32))> {
        let mut buf = [0u8; 256];
        self.check(
            unsafe {
                (self.fns.cu_device_get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev)
            },
            "cuDeviceGetName",
        )?;
        let name = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();

        let mut total_mem: usize = 0;
        self.check(
            unsafe { (self.fns.cu_device_total_mem_v2)(&mut total_mem, dev) },
            "cuDeviceTotalMem_v2",
        )?;

        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        self.check(
            unsafe {
                (self.fns.cu_device_get_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                )
            },
            "cuDeviceGetAttribute(major)",
        )?;
        self.check(
            unsafe {
                (self.fns.cu_device_get_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                )
            },
            "cuDeviceGetAttribute(minor)",
        )?;
        Ok((name, total_mem as u64, (major as u32, minor as u32)))
    }

    pub fn load_ptx_module(&self, ptx: &str) -> Result<CUmodule> {
        let c_ptx = CString::new(ptx).context("PTX source contains interior NUL byte")?;
        let mut module: CUmodule = ptr::null_mut();
        let mut err_buf = vec![0u8; 8192];
        let mut err_size: usize = err_buf.len();
        // CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
        let mut opts: [c_int; 2] = [5, 6];
        let mut opt_vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_size as *mut c_void,
        ];
        let rc = unsafe {
            (self.fns.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            err_size = (opt_vals[1] as usize).min(err_buf.len());
            let log = String::from_utf8_lossy(&err_buf[..err_size])
                .trim_end_matches('\0')
                .to_string();
            bail!("cuModuleLoadDataEx failed (code {rc}):\n{log}");
        }
        Ok(module)
    }

    pub fn get_function(&self, module: CUmodule, name: &str) -> Result<CUfunction> {
        let c_name = CString::new(name)?;
        let mut func: CUfunction = ptr::null_mut();
        self.check(
            unsafe { (self.fns.cu_module_get_function)(&mut func, module, c_name.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(func)
    }
}

/// Optional runtime CUDA C -> PTX compilation via NVRTC when `libnvrtc.so` is installed.
pub fn try_compile_nvrtc(src: &str, name: &str, arch: &str) -> Result<String> {
    let mut lib = None;
    for &p in NVRTC_LIB_CANDIDATES {
        if let Ok(l) = unsafe { Library::new(p) } {
            lib = Some(l);
            break;
        }
    }
    let Some(lib) = lib else {
        bail!("libnvrtc.so is not installed on this host; falling back to embedded PTX");
    };

    type NvrtcProg = *mut c_void;
    type FnCreate = unsafe extern "C" fn(
        *mut NvrtcProg,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int;
    type FnCompile = unsafe extern "C" fn(NvrtcProg, c_int, *const *const c_char) -> c_int;
    type FnGetSize = unsafe extern "C" fn(NvrtcProg, *mut usize) -> c_int;
    type FnGetPtx = unsafe extern "C" fn(NvrtcProg, *mut c_char) -> c_int;
    type FnDestroy = unsafe extern "C" fn(*mut NvrtcProg) -> c_int;

    let create: FnCreate = unsafe { load_sym(&lib, b"nvrtcCreateProgram\0")? };
    let compile: FnCompile = unsafe { load_sym(&lib, b"nvrtcCompileProgram\0")? };
    let get_size: FnGetSize = unsafe { load_sym(&lib, b"nvrtcGetPTXSize\0")? };
    let get_ptx: FnGetPtx = unsafe { load_sym(&lib, b"nvrtcGetPTX\0")? };
    let destroy: FnDestroy = unsafe { load_sym(&lib, b"nvrtcDestroyProgram\0")? };

    let c_src = CString::new(src)?;
    let c_name = CString::new(name)?;
    let c_arch = CString::new(format!("--gpu-architecture={arch}"))?;
    let opts = [c_arch.as_ptr()];

    let mut prog: NvrtcProg = ptr::null_mut();
    if unsafe { create(&mut prog, c_src.as_ptr(), c_name.as_ptr(), 0, ptr::null(), ptr::null()) } != 0
    {
        bail!("nvrtcCreateProgram failed");
    }
    let compile_rc = unsafe { compile(prog, opts.len() as c_int, opts.as_ptr()) };
    if compile_rc != 0 {
        unsafe {
            let _ = destroy(&mut prog);
        }
        bail!("nvrtcCompileProgram failed (code {compile_rc})");
    }
    let mut size: usize = 0;
    let _ = unsafe { get_size(prog, &mut size) };
    let mut buf = vec![0u8; size];
    let _ = unsafe { get_ptx(prog, buf.as_mut_ptr() as *mut c_char) };
    unsafe {
        let _ = destroy(&mut prog);
    }
    let ptx = CStr::from_bytes_until_nul(&buf)?.to_string_lossy().into_owned();
    Ok(ptx)
}

/// RAII device memory buffer allocated via `cuMemAlloc_v2`.
pub struct DeviceBuf<'a> {
    drv: &'a CudaDriver,
    pub ptr: CUdeviceptr,
    pub bytes: usize,
}

impl<'a> DeviceBuf<'a> {
    pub fn alloc(drv: &'a CudaDriver, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(4);
        let mut ptr: CUdeviceptr = 0;
        drv.check(
            unsafe { (drv.fns.cu_mem_alloc_v2)(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(Self {
            drv,
            ptr,
            bytes: alloc_bytes,
        })
    }

    pub fn from_slice<T: Copy>(drv: &'a CudaDriver, data: &[T]) -> Result<Self> {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::alloc(drv, bytes)?;
        if bytes > 0 {
            drv.check(
                unsafe {
                    (drv.fns.cu_memcpy_htod_v2)(buf.ptr, data.as_ptr() as *const c_void, bytes)
                },
                "cuMemcpyHtoD_v2",
            )?;
        }
        Ok(buf)
    }

    pub fn to_vec<T: Copy + Default>(&self, len: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); len];
        let bytes = std::mem::size_of_val(out.as_slice());
        if bytes > 0 {
            self.drv.check(
                unsafe {
                    (self.drv.fns.cu_memcpy_dtoh_v2)(out.as_mut_ptr() as *mut c_void, self.ptr, bytes)
                },
                "cuMemcpyDtoH_v2",
            )?;
        }
        Ok(out)
    }
}

impl Drop for DeviceBuf<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.drv.fns.cu_mem_free_v2)(self.ptr);
            }
        }
    }
}
