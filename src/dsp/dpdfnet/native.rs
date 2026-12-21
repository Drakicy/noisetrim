use std::{ffi::c_char, io::Read, ptr::NonNull, sync::OnceLock};

use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use ring::digest::{self, SHA256};

use super::{HOP, RATE, SPECTRUM_SIZE, onnx_model};

const MODEL_ID: i32 = 2;
const MODEL_HASH: &str = "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b";
const WEIGHTS_HASH: &str = "cb7248b8fccbff7b32f254ec2ed0061e604514b2ccd98d997cd081a876424e7b";
static MODEL_MATCHES_WEIGHTS: OnceLock<bool> = OnceLock::new();

#[repr(C)]
struct ContextHandle {
    _opaque: [u8; 0],
}

#[repr(C)]
struct ModelInfo {
    abi_version: u32,
    name: *const c_char,
    weights_sha256: *const c_char,
    sample_rate: u32,
    hop_samples: u32,
    spectrum_floats: usize,
    state_floats: usize,
    weight_floats: usize,
}

unsafe extern "C" {
    fn dpdfnet_cpu_supported() -> i32;
    fn dpdfnet_get_model_info(id: i32) -> *const ModelInfo;
    fn dpdfnet_create(id: i32, weights: *const f32, count: usize) -> *mut ContextHandle;
    fn dpdfnet_init_state(id: i32, state: *mut f32) -> i32;
    fn dpdfnet_process(
        model: *mut ContextHandle,
        spectrum: *const f32,
        state: *const f32,
        output: *mut f32,
        next_state: *mut f32,
    ) -> i32;
    fn dpdfnet_destroy(model: *mut ContextHandle);
}

pub(super) struct NativeModel {
    model: NonNull<ContextHandle>,
    state_size: usize,
}

// The C context has no thread affinity. Inference requires an exclusive borrow.
unsafe impl Send for NativeModel {}

impl NativeModel {
    pub(super) fn is_supported() -> bool {
        // The native feature query checks CPU features and OS support for AVX registers.
        unsafe { dpdfnet_cpu_supported() != 0 }
    }

    pub(super) fn new() -> Result<(Self, Vec<f32>)> {
        let info = unsafe { dpdfnet_get_model_info(MODEL_ID).as_ref() }
            .context("Missing native DPDFNet-2 model")?;
        ensure!(
            info.abi_version == 1
                && info.sample_rate as usize == RATE
                && info.hop_samples as usize == HOP
                && info.spectrum_floats == SPECTRUM_SIZE
                && info.state_floats > 0,
            "Unexpected native DPDFNet-2 model dimensions"
        );
        if MODEL_MATCHES_WEIGHTS.get().is_none() {
            let _ = MODEL_MATCHES_WEIGHTS.set(hash(onnx_model()?)? == MODEL_HASH);
        }
        ensure!(
            MODEL_MATCHES_WEIGHTS.get() == Some(&true),
            "Native weights target a different model"
        );
        let weights = read_weights(info.weight_floats)?;
        let mut native_seeds = vec![0.0; info.state_floats];
        // Both buffers were allocated using the lengths from the native metadata.
        ensure!(
            unsafe { dpdfnet_init_state(MODEL_ID, native_seeds.as_mut_ptr()) } == 0,
            "Read native DPDFNet-2 initial state"
        );
        let model =
            NonNull::new(unsafe { dpdfnet_create(MODEL_ID, weights.as_ptr(), weights.len()) })
                .context("Create native DPDFNet-2 model")?;
        Ok((
            Self {
                model,
                state_size: info.state_floats,
            },
            native_seeds,
        ))
    }

    pub(super) fn run(
        &mut self,
        spectrum: &[f32; SPECTRUM_SIZE],
        state: &[f32],
        output: &mut [f32; SPECTRUM_SIZE],
        next_state: &mut [f32],
    ) -> Result<()> {
        ensure!(
            state.len() == self.state_size && next_state.len() == self.state_size,
            "Invalid DPDFNet-2 state length"
        );
        // The buffers have the checked sizes and the mutable outputs cannot alias the inputs.
        let status = unsafe {
            dpdfnet_process(
                self.model.as_ptr(),
                spectrum.as_ptr(),
                state.as_ptr(),
                output.as_mut_ptr(),
                next_state.as_mut_ptr(),
            )
        };
        ensure!(status == 0, "Native DPDFNet-2 inference failed");
        Ok(())
    }
}

impl Drop for NativeModel {
    fn drop(&mut self) {
        // Creation transfers sole ownership of the context to this value.
        unsafe { dpdfnet_destroy(self.model.as_ptr()) };
    }
}

fn read_weights(count: usize) -> Result<Vec<f32>> {
    let mut weights = vec![0.0f32; count];
    // This backend only builds on little-endian x86-64. The initialized floats
    // are contiguous, any f32 bit pattern is valid, and the byte slice borrows
    // the buffer exclusively until decompression and validation are complete.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(weights.as_mut_ptr().cast(), size_of_val(weights.as_slice()))
    };
    #[cfg(noisetrim_external_models)]
    let compressed = super::super::open_model_resource("dpdfnet2-weights.f32.gz")?;
    #[cfg(not(noisetrim_external_models))]
    let compressed = include_bytes!("native/weights.f32.gz").as_slice();
    let mut decoder = GzDecoder::new(compressed);
    decoder
        .read_exact(bytes)
        .context("Decompress DPDFNet-2 weights")?;
    // Read through the gzip trailer, including its checksum.
    ensure!(
        decoder.read(&mut [0])? == 0,
        "Unexpected DPDFNet-2 weight length"
    );
    ensure!(
        hash(&*bytes)? == WEIGHTS_HASH,
        "Check native DPDFNet-2 weights"
    );
    Ok(weights)
}

fn hash(mut source: impl Read) -> Result<String> {
    let mut digest = digest::Context::new(&SHA256);
    let mut buffer = [0; 32 * 1024];
    loop {
        let count = source.read(&mut buffer)?;
        if count == 0 {
            return Ok(digest
                .finish()
                .as_ref()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect());
        }
        digest.update(&buffer[..count]);
    }
}
