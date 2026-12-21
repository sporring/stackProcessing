// SPDX-License-Identifier: MPL-2.0
//! Private stand-in for a synchronous ChunkProcessing storage binding.
use std::{
    ffi::{c_char, CStr},
    fs,
    panic::{catch_unwind, AssertUnwindSafe},
    path::PathBuf,
    sync::Arc,
};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::{
    array::{
        codec::api::CodecOptions, data_type, Array, ArrayBytes, ArrayBytesDecodeIntoTarget,
        ArrayBytesFixedDisjointView, ArraySubset,
    },
    filesystem::FilesystemStore,
    storage::{
        Bytes, OffsetBytesIterator, StorageError, StoreKey, StorePrefix, WritableStorageTraits,
    },
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Control only: no sync_all, only fresh full chunks at v3 default keys.
struct CloseStore(PathBuf);
impl WritableStorageTraits for CloseStore {
    fn set(&self, key: &StoreKey, value: Bytes) -> std::result::Result<(), StorageError> {
        let name = key.as_str();
        if !name
            .strip_prefix("0/c/")
            .is_some_and(|s| s.split('/').all(|part| part.parse::<u64>().is_ok()))
        {
            return Err(StorageError::Other("not a chunk".into()));
        }
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, value)?;
        Ok(())
    }
    fn set_partial_many(
        &self,
        _: &StoreKey,
        _: OffsetBytesIterator,
    ) -> std::result::Result<(), StorageError> {
        Err(StorageError::Other("partial write".into()))
    }
    fn erase(&self, _: &StoreKey) -> std::result::Result<(), StorageError> {
        Err(StorageError::Other("erase".into()))
    }
    fn erase_prefix(&self, _: &StorePrefix) -> std::result::Result<(), StorageError> {
        Err(StorageError::Other("erase".into()))
    }
    fn supports_set_partial(&self) -> bool {
        false
    }
}
enum Access {
    Read(Array<FilesystemStore>),
    Write(Array<dyn WritableStorageTraits>),
}
struct Handle {
    access: Access,
    dims: [u64; 5],
    len: usize,
    opts: CodecOptions,
}

fn guard<T>(failure: T, f: impl FnOnce() -> Result<T>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => value,
        Ok(Err(err)) => {
            eprintln!("zarrs: {err}");
            failure
        }
        Err(_) => failure,
    }
}

// SAFETY contract: NUL-terminated UTF-8 path and six positive i64 dimensions.
#[no_mangle]
unsafe extern "C" fn probe_open(
    path: *const c_char,
    layout: *const u64,
    size: u32,
    mode: i32,
) -> *mut Handle {
    guard(std::ptr::null_mut(), || {
        let path = CStr::from_ptr(path).to_str()?;
        let layout = std::slice::from_raw_parts(layout, 6);
        let dims = [1, 1, layout[3], layout[4], layout[5]];
        let store = Arc::new(FilesystemStore::new(path)?);
        let a = Array::open(store.clone(), "/0")?;
        let dtype = match size {
            1 => data_type::uint8(),
            2 => data_type::uint16(),
            _ => return Err("unexpected dtype".into()),
        };
        if a.shape() != [1, 1, layout[0], layout[1], layout[2]]
            || a.chunk_shape_usize(&[0; 5])? != dims.map(|v| v as usize)
            || a.data_type() != &dtype
        {
            return Err("unexpected layout".into());
        }
        let len = dims
            .iter()
            .try_fold(size as usize, |n, &d| n.checked_mul(d as usize))
            .ok_or("size overflow")?;
        let access = match mode {
            0 => Access::Read(a),
            1 => Access::Write(a.with_storage(store as Arc<dyn WritableStorageTraits>)),
            2 => Access::Write(
                a.with_storage(Arc::new(CloseStore(path.into())) as Arc<dyn WritableStorageTraits>),
            ),
            _ => return Err("unexpected mode".into()),
        };
        let opts = CodecOptions::default()
            .with_concurrent_target(1)
            .with_store_empty_chunks(true);
        Ok(Box::into_raw(Box::new(Handle {
            access,
            dims,
            len,
            opts,
        })))
    })
}

// Caller holds the live handle, five indices and an exclusive pin for this call only.
#[no_mangle]
unsafe extern "C" fn probe_transfer(
    handle: *const Handle,
    key: *const u64,
    ptr: *mut u8,
    len: usize,
) -> i32 {
    guard(-1, || {
        let h = &*handle;
        if len != h.len || ptr.is_null() {
            return Err("bad active length".into());
        }
        let coord = std::slice::from_raw_parts(key, 5);
        let buf = std::slice::from_raw_parts_mut(ptr, len);
        match &h.access {
            Access::Read(a) => {
                let local = ArraySubset::new_with_shape(h.dims.to_vec());
                // Only one disjoint view borrows the full destination, including edge padding.
                let mut view =
                    ArrayBytesFixedDisjointView::new(UnsafeCellSlice::new(buf), 2, &h.dims, local)?;
                a.retrieve_array_subset_into_opt(
                    &a.chunk_subset(coord)?,
                    ArrayBytesDecodeIntoTarget::Fixed(&mut view),
                    &h.opts,
                )?;
            }
            Access::Write(a) => {
                a.store_chunk_opt(coord, ArrayBytes::new_flen(&buf[..]), &h.opts)?
            }
        }
        Ok(0)
    })
}

#[no_mangle]
unsafe extern "C" fn probe_drop(handle: *mut Handle) {
    drop(Box::from_raw(handle));
}
