// SPDX-License-Identifier: MPL-2.0
use fast_tiff_lib::{units::Stored, ByteOrder, DecodeScratch, SampleFormat, TiffStack};
use std::{
    ffi::{c_char, CStr},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
};
use tiff_reader::TiffFile;

// One slot per traversal. Boxing TiffStack would add a heap allocation per slice.
#[allow(clippy::large_enum_variant)]
enum Input {
    Mapped(TiffStack),
    File(TiffFile),
    Into(tiff_reader_into::TiffFile),
}

#[derive(Default)]
struct Reader {
    input: Option<Input>,
    scratch: DecodeScratch,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Registry and checkout have identical APIs but distinct Rust types.
macro_rules! file_layout {
    ($file:expr, $page:expr) => {{
        let f = $file.ifd($page)?;
        (
            f.width(),
            f.height(),
            f.samples_per_pixel(),
            f.bits_per_sample()?[0],
            f.sample_format()?[0],
            $file.ifd_count(),
        )
    }};
}

impl Input {
    // Limit this experiment to scalar u8, u16 and f32. No display conversion.
    fn layout(&self, page: usize) -> Result<[u32; 4]> {
        let (w, h, channels, bits, format, depth) = match self {
            Self::Mapped(stack) => {
                let frame = stack.frame(page)?;
                let f = frame.info();
                let format = match f.sample_format {
                    SampleFormat::UnsignedInt => 1,
                    SampleFormat::Float => 3,
                    _ => return Err("unsupported sample format".into()),
                };
                (
                    f.width,
                    f.height,
                    f.samples_per_pixel,
                    f.bits_per_sample,
                    format,
                    stack.frame_count(),
                )
            }
            Self::File(file) => file_layout!(file, page),
            Self::Into(file) => file_layout!(file, page),
        };
        if w == 0
            || h == 0
            || channels != 1
            || !matches!((bits, format), (8, 1) | (16, 1) | (32, 3))
        {
            return Err("expected scalar UInt8, UInt16 or Float32".into());
        }
        Ok([w, h, u32::from(bits / 8), depth.try_into()?])
    }
}

fn guard(f: impl FnOnce() -> Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            eprintln!("TIFF: {e}");
            -1
        }
        Err(_) => -2,
    }
}

// Private ABI. One sequential reader per run, released in F# finally.
// Input files must remain immutable for the lifetime of a mapping.
#[no_mangle]
extern "C" fn probe_new() -> *mut Reader {
    Box::into_raw(Box::new(Reader::default()))
}

#[no_mangle]
unsafe extern "C" fn probe_drop(reader: *mut Reader) {
    drop(Box::from_raw(reader));
}

// layout points to four writable u32s. Discard the previous mapping before opening.
#[no_mangle]
unsafe extern "C" fn probe_open_v2(
    reader: *mut Reader,
    path: *const c_char,
    backend: i32,
    layout: *mut u32,
) -> i32 {
    guard(|| {
        let reader = &mut *reader;
        reader.input = None;
        let path = CStr::from_ptr(path).to_str()?;
        let input = match backend {
            0 => Input::File(TiffFile::open(path)?),
            1 => Input::Mapped(TiffStack::open(path)?),
            2 => Input::File(TiffFile::open_with_options(
                path,
                tiff_reader::OpenOptions {
                    block_cache_bytes: 0,
                    block_cache_slots: 0,
                    ..Default::default()
                },
            )?),
            3 => Input::Into(tiff_reader_into::TiffFile::open_with_options(
                path,
                tiff_reader_into::OpenOptions {
                    block_cache_bytes: 0,
                    block_cache_slots: 0,
                    ..Default::default()
                },
            )?),
            _ => return Err("unknown reader".into()),
        };
        let shape = input.layout(0)?;
        ptr::copy_nonoverlapping(shape.as_ptr(), layout, shape.len());
        reader.input = Some(input);
        Ok(())
    })
}

// Matching sequential layout in Readers.fs. Accumulate over one traversal.
#[repr(C)]
struct Metrics {
    scratch: u64,
    copied: u64,
    into_pages: u64,
    tile_fallback_bytes: u64,
}

// dst is an exclusive pinned subspan of exactly one active plane.
#[no_mangle]
unsafe extern "C" fn probe_read_v2(
    reader: *mut Reader,
    page: u32,
    width: u32,
    height: u32,
    dst: *mut u8,
    len: u32,
    metrics: *mut Metrics,
) -> i32 {
    guard(|| {
        let reader = &mut *reader;
        let input = reader.input.as_ref().ok_or("no open TIFF")?;
        let index = page as usize;
        let [w, h, b, _] = input.layout(index)?;
        if w != width || h != height || w.checked_mul(h).and_then(|n| n.checked_mul(b)) != Some(len)
        {
            return Err("TIFF shape/type mismatch".into());
        }
        let out = slice::from_raw_parts_mut(dst, len as usize);
        let stats = &mut *metrics;
        match input {
            Input::Mapped(stack) => {
                stack.frame(index)?.read_into(
                    Stored(ByteOrder::host()),
                    0,
                    &mut [out],
                    &mut reader.scratch,
                )?;
                stats.scratch = stats.scratch.max(reader.scratch.held_bytes() as u64);
            }
            Input::File(file) => {
                let plane = file.read_image_bytes(index)?;
                stats.scratch = stats.scratch.max(plane.capacity() as u64);
                out.copy_from_slice(&plane);
                stats.copied += u64::from(len);
            }
            Input::Into(file) => {
                file.read_image_bytes_into(index, out)?;
                stats.into_pages += 1;
                if file.ifd(index)?.is_tiled() {
                    stats.tile_fallback_bytes += u64::from(len);
                }
            }
        }
        Ok(())
    })
}
