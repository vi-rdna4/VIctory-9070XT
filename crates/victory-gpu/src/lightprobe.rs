//! What the title's ray-traced indirect light holds, pass by pass, to find
//! the pass that makes black (`VICTORY_LIGHT_PROBE`, diagnostics builds
//! only).
//!
//! In the frames listed in `VICTORY_CAPTURE_FRAMES`, right after a dispatch
//! (plain or indirect) of a compute program whose name holds one of the
//! patterns of `VICTORY_LIGHT_PROBE` (separated by commas; `1`: [`DEFAULT`]),
//! every texture the program writes through an unordered access view is
//! copied, in the title's own list, to a buffer the processor can read. At
//! the frame's present each copy gets:
//!
//! - a line in the log and in `frame-<n>-light.txt` of the capture folder:
//!   pass, view, format, size, then per channel how many values are exactly
//!   zero, not a number, infinite, negative, and the mean and the highest
//!   of the finite ones;
//! - a picture `frame-<n>-light-<k>-<pass>.png` in false colours
//!   ([`false_colour`]): luminance as grey, not-a-number red, infinite
//!   magenta, negative blue, exactly zero dark green.
//!
//! A texture is read once a frame, after the first listed pass that writes
//! it, and at most [`MOST`] textures a frame. Buffers a pass writes have no
//! format: they get a line only (zero words, words that are not a number or
//! infinite as floats), from title memory as it is at the frame's present.
//!
//! The copy reads the host's texture, which is laid out in rows whatever the
//! console's layout of the title's texture is.
//!
//! With `VICTORY_LIGHT_PROBE_RAW=1` as well:
//!
//! - what is read is also written as it is: a texture's rows without their
//!   padding in `frame-<n>-light-<k>-<pass>.bin`, a buffer's bytes in
//!   `frame-<n>-buf-<k>-<pass>-<view>.bin`, each with a `.bin.txt` beside it
//!   (format, width, height, pitch);
//! - a buffer is copied on the card right after the pass, in the title's
//!   list, as a texture is (its host copy is where a pass's stores are;
//!   title memory may never get them, `VICTORY_WC_NO_BACK`), and at most
//!   [`MOST_RAW`] buffers a frame are read;
//! - the top-level ray-tracing structures a pass reads are copied too, as
//!   shaders find them by address (`frame-<n>-top-<k>.bin`), and at the
//!   present the objects the screen probes' rays hit are counted
//!   (`frame-<n>-objets.txt`, [`objects`]) from the buffers of the passes
//!   [`HITS_PASS`] and [`LIGHT_PASS`], which the patterns must name.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::HostList;
use crate::object::This;

mod objects;

/// The passes `VICTORY_LIGHT_PROBE=1` reads: the end of the diffuse chain.
/// In the title's frames (trace of frame 2900, the house in sunlight) the
/// indirect diffuse light goes: screen probes traced
/// (`CS_ScreenProbes_TraceRays_*`), their hits shaded (`CS_RaytracingResolve_*`,
/// some 300 programs run 3 or 4 times each, into buffers and one shared
/// half-size image), the probes' atlas filled and filtered
/// (`CS_ScreenProbes_Inject`, `_RadianceSpatialFilter`,
/// `_PrefilterRadianceMips`), then per pixel `CS_FinalGather_*` (two full-size
/// R11G11B10 images and one packed) and `CS_ScreenProbes_TemporalResolve_*`
/// (the diffuse light the lighting pass reads, packed in R32_UINT, with its
/// history). These two write eight images this module reads: black there and
/// not before is the gather's or the resolve's doing; black before is the
/// probes' (name the passes above to see them).
pub(crate) const DEFAULT: &[&str] = &["ScreenProbes_TemporalResolve", "FinalGather"];

/// The most textures read in a frame, and the most buffers.
const MOST: usize = 8;
/// The most bytes of a buffer looked at.
const BUFFER_BYTES: u64 = 32 << 20;
/// Presents a copy is waited for before it is given up (its list was
/// recorded for a later frame).
const PRESENTS: u32 = 4;

/// What a readback buffer holds until the copy into it has run.
const NOT_RUN: [u8; 16] = *b"VIctoryLightPrb\x01";

/// With [`raw`]: the most buffers read in a frame, and the most top-level
/// structures.
const MOST_RAW: usize = 16;
const TOPS: usize = 4;
/// What is read of a top-level structure, at most: 32,768 instances of 128
/// bytes are 4 MiB, with the boxes above them.
const TOP_BYTES: u64 = 16 << 20;
/// A page of title memory by address (`crate::memory`).
const PAGE: u64 = 1 << 16;
/// The most bottom-level structures looked at for a frame's objects.
const BOTTOMS: usize = 16384;
/// The pass whose biggest buffer holds the screen probes' rays' records
/// ([`objects`]), and the one after which a buffer holds their light.
const HITS_PASS: &str = "ScreenProbes_TraceRays";
const LIGHT_PASS: &str = "ScreenProbe_RayMiss";

/// `VICTORY_LIGHT_PROBE_RAW=1`, with `VICTORY_LIGHT_PROBE` set: what is
/// read is written raw too, buffers are read on the card, and the objects
/// rays hit are counted (see the file).
pub(crate) fn raw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| patterns().is_some() && std::env::var("VICTORY_LIGHT_PROBE_RAW").is_ok_and(|v| v.trim() == "1"))
}

/// The patterns, if the switch is set.
fn patterns() -> Option<&'static Vec<String>> {
    static SET: OnceLock<Option<Vec<String>>> = OnceLock::new();
    SET.get_or_init(|| parse(&std::env::var("VICTORY_LIGHT_PROBE").ok()?))
        .as_ref()
}

fn parse(set: &str) -> Option<Vec<String>> {
    let set = set.trim();
    match set {
        "" | "0" | "off" => None,
        "1" | "on" => Some(DEFAULT.iter().map(|p| (*p).to_owned()).collect()),
        list => {
            let list: Vec<String> = list.split(',').map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()).collect();
            (!list.is_empty()).then_some(list)
        }
    }
}

/// Whether passes of frame `frame` are read: the switch is set, there is a
/// capture folder and the frame is listed.
pub(crate) fn wanted(frame: u64) -> bool {
    patterns().is_some() && crate::capture::folder().is_some() && crate::capture::listed(frame)
}

/// The program's name in its container (`CS_..._<hash>_Wrapped`, without
/// the last part), if it has one.
fn name_in(container: &[u8]) -> Option<String> {
    const END: &[u8] = b"_Wrapped";
    let at = container.windows(END.len()).position(|w| w == END)?;
    let start = container[..at]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |p| p + 1);
    let name = std::str::from_utf8(&container[start..at]).ok()?;
    (!name.is_empty()).then(|| name.to_owned())
}

/// The name of `shader`'s program if a pattern is in it (asked once a
/// program).
pub(crate) fn pass(shader: &crate::pipeline::Shader) -> Option<String> {
    static NAMES: Mutex<Option<HashMap<String, Option<String>>>> = Mutex::new(None);
    let patterns = patterns()?;
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    names
        .get_or_insert_with(HashMap::new)
        .entry(shader.hash.clone())
        .or_insert_with(|| {
            name_in(shader.container()).filter(|name| patterns.iter().any(|p| name.contains(p.as_str())))
        })
        .clone()
}

/// A copy recorded, waiting for its frame's present.
struct Copied {
    frame: u64,
    k: usize,
    pass: String,
    view: String,
    resource: usize,
    mip: u32,
    slice: u32,
    buffer: ID3D12Resource,
    footprint: D3D12_SUBRESOURCE_FOOTPRINT,
    presents: u32,
}

/// A buffer a pass writes, waiting for its frame's present.
struct Buffer {
    frame: u64,
    k: usize,
    pass: String,
    view: String,
    address: u64,
    len: u64,
    /// With [`raw`]: its bytes as its host copy held them right after the
    /// pass (how many), once the list has run.
    card: Option<(ID3D12Resource, usize)>,
    presents: u32,
}

/// A top-level structure a pass reads, copied in its list.
struct Structure {
    frame: u64,
    k: usize,
    pass: String,
    view: String,
    address: u64,
    buffer: ID3D12Resource,
    /// Of the pages [`TOP_BYTES`] from `address` lie in: how many, how
    /// many the directory had.
    pages: [u64; 2],
    presents: u32,
}

/// A buffer read, kept for the frame's objects.
struct Kept {
    frame: u64,
    pass: String,
    view: String,
    address: u64,
    file: String,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct State {
    /// The frame `seen` and the counts are of.
    frame: u64,
    seen: HashSet<usize>,
    textures: usize,
    buffers: usize,
    tops: usize,
    full_said: bool,
    copied: Vec<Copied>,
    noted: Vec<Buffer>,
    structures: Vec<Structure>,
    /// With [`raw`]: what was read of frames whose objects are not written
    /// yet.
    kept: Vec<Kept>,
    read_tops: Vec<(u64, objects::Top)>,
    /// Those frames.
    owed: Vec<u64>,
}

// SAFETY: the buffers are only used by the thread that holds the lock.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Whether `key` (a texture or a buffer's address) is met for the first
/// time in `frame`.
fn first(state: &mut State, frame: u64, key: usize) -> bool {
    if state.frame != frame {
        state.frame = frame;
        state.seen.clear();
        state.textures = 0;
        state.buffers = 0;
        state.tops = 0;
        state.full_said = false;
    }
    state.seen.insert(key)
}

/// A line for the log and for the frame's `frame-<n>-light.txt`.
fn say(frame: u64, line: &str) {
    use std::io::Write;
    tracing::info!("light probe: {line}");
    if let Some(folder) = crate::capture::folder()
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(folder.join(format!("frame-{frame}-light.txt")))
    {
        let _ = writeln!(file, "{line}");
    }
}

/// After a dispatch of `pass` recorded in `list` for `frame`: the program
/// writes title texture `resource` through the view `view` (`desc`: the
/// view's description, if it has one). Its host copy is copied to a buffer
/// the processor reads at the frame's present ([`present`]).
pub(crate) fn texture(
    list: &HostList,
    frame: u64,
    pass: &str,
    view: &str,
    resource: This,
    desc: Option<&[u32; 10]>,
) {
    const COPY_SOURCE: u32 = 0x800;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    if !first(state, frame, resource as usize) {
        return;
    }
    let head = format!("frame {frame} pass {pass} view {view} texture {resource:?}");
    let Some(copy) = crate::resource::host_copy(resource) else {
        return say(frame, &format!("{head}: not read, no host texture"));
    };
    // SAFETY: a live resource.
    let d = unsafe { copy.texture.GetDesc() };
    let size = format!("format {} size {}x{}", d.Format.0, d.Width, d.Height);
    if Kind::of(d.Format.0).is_none() {
        return say(frame, &format!("{head} {size}: not read, format not handled"));
    }
    if d.SampleDesc.Count > 1 {
        return say(frame, &format!("{head} {size}: not read, multisampled"));
    }
    if crate::resource::twin(resource).is_some() {
        return say(frame, &format!("{head} {size}: not read, written through a twin"));
    }
    if state.textures >= MOST {
        if !std::mem::replace(&mut state.full_said, true) {
            say(frame, &format!("{head} {size}: not read, {MOST} textures read this frame already (others not listed)"));
        }
        return;
    }
    let Some(before) = list.state_now(&copy) else {
        return say(frame, &format!("{head} {size}: not read, its state in this list is not known"));
    };
    let Some(host) = crate::host::host() else { return };
    // Which level and which slice the view writes.
    const TEXTURE2DARRAY: u32 = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
    const TEXTURE3D: u32 = D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32;
    let volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let (mip, slice) = desc.map_or((0, 0), |v| {
        (v[2].saturating_sub(copy.base), if matches!(v[1], TEXTURE2DARRAY | TEXTURE3D) { v[3] } else { 0 })
    });
    let levels = u32::from(d.MipLevels.max(1));
    let slices = if volume { (u32::from(d.DepthOrArraySize) >> mip).max(1) } else { u32::from(d.DepthOrArraySize) };
    if mip >= levels || slice >= slices {
        return say(frame, &format!("{head} {size}: not read, the view's level {mip} or slice {slice} is not in the host texture"));
    }
    let sub = if volume { mip } else { mip + slice * levels };
    let mut placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    // SAFETY: a live device; outputs for one subresource.
    unsafe { host.device.GetCopyableFootprints(&d, sub, 1, 0, Some(&mut placed), None, None, None) };
    // One slice of a volume.
    placed.Footprint.Depth = 1;
    let f = placed.Footprint;
    let bytes = u64::from(f.RowPitch) * u64::from(f.Height);
    if bytes < NOT_RUN.len() as u64 || f.Width == 0 {
        return say(frame, &format!("{head} {size}: not read, no footprint"));
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut buffer,
        )
    };
    let Some(buffer) = buffer.filter(|_| made.is_ok()) else {
        return say(frame, &format!("{head} {size}: not read, no buffer of {bytes} bytes"));
    };
    // Marked: a copy that has not run by the present is told from one that
    // wrote zeros.
    let mut data = std::ptr::null_mut();
    // SAFETY: a new buffer of `bytes` bytes no list has been given yet.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return say(frame, &format!("{head} {size}: not read, its buffer does not map"));
        }
        std::ptr::copy_nonoverlapping(NOT_RUN.as_ptr(), data.cast::<u8>(), NOT_RUN.len());
        buffer.Unmap(0, None);
    }
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let was = D3D12_RESOURCE_STATES(before as i32);
    let front = if volume { slice } else { 0 };
    let slab = D3D12_BOX { left: 0, top: 0, front, right: f.Width, bottom: f.Height, back: front + 1 };
    // SAFETY: an open list; the program just recorded wrote the texture
    // through a view, so it is in the state the list has for it; the list
    // keeps the buffer, and holds the texture since it took its state.
    unsafe {
        if before != COPY_SOURCE {
            list.list.ResourceBarrier(&[crate::host::transition(&copy.texture, was, source)]);
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: f },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&copy.texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, volume.then_some(&slab as *const D3D12_BOX));
        if before != COPY_SOURCE {
            list.list.ResourceBarrier(&[crate::host::transition(&copy.texture, source, was)]);
        }
    }
    list.keep(&buffer);
    list.keep(&copy.texture);
    let k = state.textures;
    state.textures += 1;
    state.copied.push(Copied {
        frame,
        k,
        pass: pass.to_owned(),
        view: view.to_owned(),
        resource: resource as usize,
        mip,
        slice,
        buffer,
        footprint: f,
        presents: 0,
    });
}

/// A buffer of `bytes` bytes the processor reads once a list has copied
/// into it, zeroed, with [`NOT_RUN`] at its start if `marked`.
fn readback(host: &crate::host::Host, bytes: u64, marked: bool) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(NOT_RUN.len() as u64),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    let made = unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buffer)
    };
    let buffer = buffer.filter(|_| made.is_ok())?;
    if marked {
        let mut data = std::ptr::null_mut();
        // SAFETY: a new buffer of at least the mark's bytes no list has been
        // given yet.
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                return None;
            }
            std::ptr::copy_nonoverlapping(NOT_RUN.as_ptr(), data.cast::<u8>(), NOT_RUN.len());
            buffer.Unmap(0, None);
        }
    }
    Some(buffer)
}

/// The first `len` bytes of a readback buffer; `None` if it does not map,
/// or with `marked` if the copy into it has not run.
fn held(buffer: &ID3D12Resource, len: usize, marked: bool) -> Option<Vec<u8>> {
    let mut data = std::ptr::null_mut();
    // SAFETY: a buffer of at least `len` bytes; what was sent to the card
    // has run.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return None;
        }
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), len);
        let out = (!(marked && bytes.len() >= NOT_RUN.len() && bytes[..NOT_RUN.len()] == NOT_RUN)).then(|| bytes.to_vec());
        buffer.Unmap(0, None);
        out
    }
}

/// What shaders recorded in `list` so far stored is done before what
/// follows.
///
/// # Safety
/// An open list.
unsafe fn stores_done(list: &HostList) {
    let all = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    };
    // SAFETY: the caller's.
    unsafe { list.list.ResourceBarrier(&[all]) };
}

/// Copies the first bytes of title buffer `[address, address + len)` out of
/// its host copy at this place of `list`: the buffer to read at the present
/// and how many bytes. `None` without a host copy (or a buffer).
///
/// The host copy is not moved to another state: buffers are used in a list
/// as they come, as the title's own copies between buffers are
/// (`HostList::place_copy`).
fn carded(list: &HostList, address: u64, len: u64) -> Option<(ID3D12Resource, usize)> {
    let copy = crate::shadow::peek(address, len)?;
    let take = len.min(BUFFER_BYTES) & !3;
    let at = copy.offset(address);
    if take < NOT_RUN.len() as u64 || at + take > copy.width() {
        return None;
    }
    let to = readback(crate::host::host()?, take, true)?;
    // SAFETY: an open list; live buffers (the list keeps both), the range
    // inside the copy.
    unsafe {
        stores_done(list);
        list.list.CopyBufferRegion(&to, 0, &copy.buffer, at, take);
    }
    list.keep(&to);
    list.keep(&copy.buffer);
    Some((to, take as usize))
}

/// After a dispatch of `pass` recorded in `list` for `frame`: the program
/// writes the `len` bytes of title memory at `address` through the buffer
/// view `view`. With [`raw`] its host copy is copied here, for the present.
pub(crate) fn buffer(list: &HostList, frame: u64, pass: &str, view: &str, address: u64, len: u64) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    let most = if raw() { MOST_RAW } else { MOST };
    if address == 0 || len == 0 || !first(state, frame, address as usize) {
        return;
    }
    if state.buffers >= most {
        if raw() {
            say(frame, &format!("frame {frame} pass {pass} view {view} buffer {address:#x}+{len:#x}: not read, {most} buffers read this frame already"));
        }
        return;
    }
    let k = state.buffers;
    state.buffers += 1;
    let card = if raw() { carded(list, address, len) } else { None };
    state.noted.push(Buffer { frame, k, pass: pass.to_owned(), view: view.to_owned(), address, len, card, presents: 0 });
}

/// With [`raw`], after a dispatch of `pass` recorded in `list` for `frame`:
/// the program reads the top-level ray-tracing structure at title address
/// `address` through the view `view`. Its first [`TOP_BYTES`] bytes are
/// copied here page by page, out of the copies shaders find them in by
/// address (`crate::memory`); a page the directory has not is left zero,
/// which is what a shader reads there.
pub(crate) fn structure(list: &HostList, frame: u64, pass: &str, view: &str, address: u64) {
    if !raw() || address == 0 {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    // (Structures lie at multiples of 256: the key is no buffer's.)
    if !first(state, frame, address as usize | 1) || state.tops >= TOPS {
        return;
    }
    let head = format!("frame {frame} pass {pass} view {view} top-level structure {address:#x}");
    if crate::memory::place(address / PAGE).is_none() {
        return say(frame, &format!("{head}: not read, shaders have no page for its header (they read zeros)"));
    }
    let Some(to) = crate::host::host().and_then(|host| readback(host, TOP_BYTES, true)) else {
        return say(frame, &format!("{head}: not read, no buffer"));
    };
    let mut pages = [0u64; 2];
    let mut header = false;
    // SAFETY: an open list.
    unsafe { stores_done(list) };
    for page in address / PAGE..=(address + TOP_BYTES - 1) / PAGE {
        pages[0] += 1;
        let (from, end) = ((page * PAGE).max(address), ((page + 1) * PAGE).min(address + TOP_BYTES));
        let Some((copy, at, _)) = crate::memory::place(page) else { continue };
        let at = at + (from - page * PAGE);
        if at + (end - from) > copy.width() {
            continue;
        }
        pages[1] += 1;
        header |= from == address;
        // SAFETY: an open list; live buffers (the list keeps both), the
        // ranges inside them.
        unsafe { list.list.CopyBufferRegion(&to, from - address, &copy.buffer, at, end - from) };
        list.keep(&copy.buffer);
    }
    list.keep(&to);
    if !header {
        // (Nothing would go over the buffer's mark.)
        return say(frame, &format!("{head}: not read, the page of its header is not whole in its copy"));
    }
    let k = state.tops;
    state.tops += 1;
    let (pass, view) = (pass.to_owned(), view.to_owned());
    state.structures.push(Structure { frame, k, pass, view, address, buffer: to, pages, presents: 0 });
}

/// At the present of `frame`: what the copies of its passes hold.
pub(crate) fn present(frame: u64) {
    if patterns().is_none() {
        return;
    }
    let (copied, noted, structures) = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = state.as_mut() else { return };
        let (now, later): (Vec<Copied>, Vec<Copied>) = std::mem::take(&mut state.copied).into_iter().partition(|c| c.frame <= frame);
        state.copied = later;
        let (noted, later): (Vec<Buffer>, Vec<Buffer>) = std::mem::take(&mut state.noted).into_iter().partition(|b| b.frame <= frame);
        state.noted = later;
        let (structures, later): (Vec<Structure>, Vec<Structure>) =
            std::mem::take(&mut state.structures).into_iter().partition(|t| t.frame <= frame);
        state.structures = later;
        (now, noted, structures)
    };
    if copied.is_empty() && noted.is_empty() && structures.is_empty() {
        return;
    }
    // Everything given to the card so far has run before anything is read
    // (the lock is not held: lists being recorded go on).
    let Some(host) = crate::host::host() else { return };
    if let Ok(list) = host.new_list() {
        list.close();
        host.execute(&[&list]);
    }
    let mut again = Vec::new();
    for mut c in copied {
        if read(&c) {
            continue;
        }
        c.presents += 1;
        if c.presents < PRESENTS {
            again.push(c);
        } else {
            say(c.frame, &format!(
                "frame {} pass {} view {} texture {:#x}: not read, its copy had not run {PRESENTS} presents later",
                c.frame, c.pass, c.view, c.resource
            ));
        }
    }
    let (mut later, mut kept) = (Vec::new(), Vec::new());
    for mut b in noted {
        let head = format!("frame {} pass {} view {} buffer {:#x}+{:#x}", b.frame, b.pass, b.view, b.address, b.len);
        let (bytes, from) = match &b.card {
            Some((buffer, take)) => match held(buffer, *take, true) {
                Some(bytes) => (bytes, "on the card right after the pass"),
                None => {
                    b.presents += 1;
                    if b.presents < PRESENTS {
                        later.push(b);
                    } else {
                        say(b.frame, &format!("{head}: not read, its copy had not run {PRESENTS} presents later"));
                    }
                    continue;
                }
            },
            None => {
                let take = b.len.min(BUFFER_BYTES) as usize & !3;
                let mut bytes = vec![0u8; take];
                if take == 0 || !crate::host::read_into(b.address as *const u8, &mut bytes) {
                    say(b.frame, &format!("{head}: not read, title memory there is not readable"));
                    continue;
                }
                (bytes, "of title memory at the present")
            }
        };
        let words = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        let (mut zero, mut nan, mut infinite) = (0u64, 0u64, 0u64);
        for w in words {
            let v = f32::from_bits(w);
            zero += u64::from(w == 0);
            nan += u64::from(v.is_nan());
            infinite += u64::from(v.is_infinite());
        }
        let mut line = format!(
            "{head}: no format, {} words {from} (of {} bytes): zero {zero}, not a number as floats {nan}, infinite as floats {infinite}",
            bytes.len() / 4,
            b.len
        );
        if raw() {
            let file = format!("frame-{}-buf-{:02}-{}-{}.bin", b.frame, b.k, plain(&b.pass), plain(&b.view));
            let about = format!(
                "kind=buffer\nframe={}\npass={}\nview={}\naddress={:#x}\nview-bytes={}\nfrom={}\nformat=0\nformat-name=none (bytes as stored)\nwidth={}\nheight=1\npitch={}\ntexel-bytes=1\n",
                b.frame,
                b.pass,
                b.view,
                b.address,
                b.len,
                if b.card.is_some() { "card-after-pass" } else { "title-memory-at-present" },
                bytes.len(),
                bytes.len(),
            );
            line += &format!(" | raw {}", save(&file, &bytes, &about));
            if b.pass.contains(HITS_PASS) || b.pass.contains(LIGHT_PASS) {
                let from = if b.card.is_some() { "card" } else { "title-memory" };
                kept.push(Kept { frame: b.frame, pass: b.pass.clone(), view: b.view.clone(), address: b.address, file: format!("{file} from={from}"), bytes });
            }
        }
        say(b.frame, &line);
    }
    let (mut waiting, mut tops) = (Vec::new(), Vec::new());
    for mut t in structures {
        let head = format!("frame {} pass {} view {} top-level structure {:#x}", t.frame, t.pass, t.view, t.address);
        let Some(bytes) = held(&t.buffer, TOP_BYTES as usize, true) else {
            t.presents += 1;
            if t.presents < PRESENTS {
                waiting.push(t);
            } else {
                say(t.frame, &format!("{head}: not read, its copy had not run {PRESENTS} presents later"));
            }
            continue;
        };
        let top = objects::Top { view: t.view.clone(), address: t.address, bytes, pages: t.pages };
        // Written: what its header says it is long, by 64 KiB.
        let said = objects::bytes_of(objects::header(&top.bytes).as_ref()) as usize;
        let len = said.next_multiple_of(PAGE as usize).min(top.bytes.len());
        let file = format!("frame-{}-top-{}.bin", t.frame, t.k);
        let about = format!(
            "kind=top-level-structure\nframe={}\npass={}\nview={}\naddress={:#x}\nformat=0\nformat-name=none (bytes as shaders read them by address; zeros where they have no page)\nwidth={len}\nheight=1\npitch={len}\ntexel-bytes=1\nbytes-its-header-says={said}\npages-looked-at={}\npages-held={}\n",
            t.frame, t.pass, t.view, t.address, t.pages[0], t.pages[1],
        );
        say(t.frame, &format!(
            "{head}: {} of the {} pages from it are held, its header says {} and {said} bytes | raw {}",
            t.pages[1],
            t.pages[0],
            objects::state(objects::header(&top.bytes).map_or(0, |h| h[0])),
            save(&file, &top.bytes[..len], &about),
        ));
        tops.push((t.frame, top));
    }
    // The frames nothing is waited for any more: their objects.
    let ready = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = state.as_mut() else { return };
        state.copied.extend(again);
        state.noted.extend(later);
        state.structures.extend(waiting);
        for f in kept.iter().map(|k| k.frame).chain(tops.iter().map(|t| t.0)) {
            if !state.owed.contains(&f) {
                state.owed.push(f);
            }
        }
        state.kept.extend(kept);
        state.read_tops.extend(tops);
        let (noted, structures) = (&state.noted, &state.structures);
        let (ready, owed): (Vec<u64>, Vec<u64>) =
            state.owed.iter().partition(|f| !noted.iter().any(|b| b.frame == **f) && !structures.iter().any(|t| t.frame == **f));
        state.owed = owed;
        let mut out = Vec::new();
        for f in ready {
            let (kept, rest): (Vec<Kept>, Vec<Kept>) = std::mem::take(&mut state.kept).into_iter().partition(|k| k.frame == f);
            state.kept = rest;
            let (tops, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut state.read_tops).into_iter().partition(|t| t.0 == f);
            state.read_tops = rest;
            out.push((f, kept, tops.into_iter().map(|t| t.1).collect::<Vec<_>>()));
        }
        out
    };
    for (f, kept, tops) in ready {
        objects_of(f, &kept, tops);
    }
}

/// A pass's or a view's name as part of a file's.
fn plain(name: &str) -> String {
    name.chars().map(|ch| if ch.is_ascii_alphanumeric() || ch == '_' { ch } else { '-' }).collect()
}

/// Writes `bytes` to `file` of the capture folder and `about` to
/// `<file>.txt`: the file's name, or why it is not there.
fn save(file: &str, bytes: &[u8], about: &str) -> String {
    let Some(folder) = crate::capture::folder() else {
        return "not saved (no folder)".to_owned();
    };
    match std::fs::write(folder.join(file), bytes).and_then(|()| std::fs::write(folder.join(format!("{file}.txt")), about)) {
        Ok(()) => file.to_owned(),
        Err(e) => format!("not saved ({e})"),
    }
}

/// The headers of the bottom-level structures at `addresses` as the card
/// holds them now, and what `crate::memory` knows of each. Runs a list of
/// its own and waits for it.
fn bottoms(addresses: &[u64]) -> HashMap<u64, objects::Bottom> {
    let mut out = HashMap::new();
    if addresses.is_empty() {
        return out;
    }
    let Some(host) = crate::host::host() else { return out };
    let Some(to) = readback(host, addresses.len() as u64 * 64, false) else { return out };
    let Ok(list) = host.new_list() else { return out };
    let mut there = vec![false; addresses.len()];
    for (i, &address) in addresses.iter().enumerate() {
        let Some((copy, at, _)) = crate::memory::place(address / PAGE) else { continue };
        // (A header does not cross a page: structures lie at multiples of
        // 256.)
        let at = at + address % PAGE;
        if address % 64 != 0 || at + 64 > copy.width() {
            continue;
        }
        // SAFETY: an open list of ours; live buffers (the list keeps the
        // copy), the ranges inside them.
        unsafe { list.list.CopyBufferRegion(&to, i as u64 * 64, &copy.buffer, at, 64) };
        list.keep(&copy.buffer);
        there[i] = true;
    }
    list.close();
    host.execute(&[&list]);
    let Some(bytes) = held(&to, addresses.len() * 64, false) else { return out };
    for (i, &address) in addresses.iter().enumerate() {
        let header = there[i].then(|| objects::header(&bytes[i * 64..])).flatten();
        let len = objects::bytes_of(header.as_ref());
        out.insert(address, objects::Bottom { header, pages: crate::memory::held(address, len), packed: crate::memory::packed_at(address) });
    }
    out
}

/// Writes `frame-<frame>-objets.txt` from what was read of the frame
/// ([`objects`]).
fn objects_of(frame: u64, kept: &[Kept], tops: Vec<objects::Top>) {
    let hits = kept.iter().filter(|k| k.pass.contains(HITS_PASS) && k.bytes.len() % objects::RECORD == 0).max_by_key(|k| k.bytes.len());
    let Some(hits) = hits else {
        return say(frame, &format!("frame {frame} objects: not written, no buffer of a pass {HITS_PASS} was read (VICTORY_LIGHT_PROBE must name it)"));
    };
    let rays = hits.bytes.len() / objects::RECORD;
    let light = kept.iter().find(|k| k.pass.contains(LIGHT_PASS) && k.bytes.len() == rays * 4);
    let mut sources = vec![format!("hits pass={} view={} address={:#x} bytes={} file={}", hits.pass, hits.view, hits.address, hits.bytes.len(), hits.file)];
    match light {
        Some(l) => sources.push(format!("light pass={} view={} address={:#x} bytes={} file={}", l.pass, l.view, l.address, l.bytes.len(), l.file)),
        None => sources.push(format!("light none (no buffer of {} bytes of a pass {LIGHT_PASS} was read)", rays * 4)),
    }
    let mut tally = objects::tally(&hits.bytes, light.map(|l| &l.bytes[..]));
    let tops: Vec<(objects::Top, Result<objects::Found, String>)> = tops
        .into_iter()
        .enumerate()
        .map(|(n, top)| {
            let found = objects::instances(&top, n);
            (top, found)
        })
        .collect();
    // The bottom levels of the instances that were hit.
    let numbers: HashSet<u16> = tally.objects.keys().map(|k| k.instance).collect();
    let mut addresses: Vec<u64> = tops
        .iter()
        .filter_map(|(_, found)| found.as_ref().ok())
        .flat_map(|found| &found.all)
        .filter(|i| numbers.contains(&(i.number & 0x7fff)))
        .map(|i| i.bottom)
        .collect();
    addresses.sort_unstable();
    addresses.dedup();
    let all = addresses.len();
    addresses.truncate(BOTTOMS);
    let bottoms = bottoms(&addresses);
    let text = objects::text(frame, &sources, &mut tally, &tops, &bottoms);
    let file = format!("frame-{frame}-objets.txt");
    let saved = match crate::capture::folder() {
        Some(folder) => match std::fs::write(folder.join(&file), text) {
            Ok(()) => file,
            Err(e) => format!("not saved ({e})"),
        },
        None => "not saved (no folder)".to_owned(),
    };
    say(frame, &format!(
        "frame {frame} objects: {} rays, {} hits on {} objects, {} top-level structures, {} of {all} bottom-level headers read | {saved}",
        tally.slots,
        tally.hits,
        tally.objects.len(),
        tops.len(),
        bottoms.len(),
    ));
}

/// Reads one copy: its line and its picture. False if the copy has not run.
fn read(c: &Copied) -> bool {
    let f = c.footprint;
    let (w, h, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let Some(kind) = Kind::of(f.Format.0) else { return true };
    let mut data = std::ptr::null_mut();
    // SAFETY: everything sent to the card has run; the buffer holds
    // `RowPitch * Height` bytes.
    let (stats, picture, texels) = unsafe {
        if c.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            say(c.frame, &format!("frame {} pass {} view {}: not read, its buffer does not map", c.frame, c.pass, c.view));
            return true;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * h);
        if rows[..NOT_RUN.len()] == NOT_RUN {
            c.buffer.Unmap(0, None);
            return false;
        }
        let values = decode(kind, w, h, pitch, rows);
        let texels = raw().then(|| unpadded(w * kind.shape().0, h, pitch, rows));
        c.buffer.Unmap(0, None);
        (Stats::of(kind, &values), false_colour(kind, &values), texels)
    };
    let name = plain(&c.pass);
    let file = format!("frame-{}-light-{:02}-{name}.png", c.frame, c.k);
    let saved = match crate::capture::folder() {
        Some(folder) => match std::fs::write(folder.join(&file), crate::capture::png(f.Width, f.Height, &picture.0)) {
            Ok(()) => file,
            Err(e) => format!("not saved ({e})"),
        },
        None => "not saved (no folder)".to_owned(),
    };
    let mut line = format!(
        "{:02} frame {} pass {} view {} texture {:#x} format {} ({}) size {}x{} level {} slice {} | {} | white at luminance {:e} | {saved}",
        c.k, c.frame, c.pass, c.view, c.resource, f.Format.0, kind.name(), f.Width, f.Height, c.mip, c.slice,
        stats.text(kind),
        picture.1,
    );
    if let Some(texels) = texels {
        let about = format!(
            "kind=texture\nframe={}\npass={}\nview={}\nformat={}\nformat-name={}\nwidth={}\nheight={}\npitch={}\ntexel-bytes={}\nlevel={}\nslice={}\n",
            c.frame,
            c.pass,
            c.view,
            f.Format.0,
            kind.name(),
            f.Width,
            f.Height,
            w * kind.shape().0,
            kind.shape().0,
            c.mip,
            c.slice,
        );
        line += &format!(" | raw {}", save(&format!("frame-{}-light-{:02}-{name}.bin", c.frame, c.k), &texels, &about));
    }
    say(c.frame, &line);
    true
}

/// `h` rows of `row` bytes, out of rows `pitch` bytes apart.
fn unpadded(row: usize, h: usize, pitch: usize, rows: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row * h);
    for y in 0..h {
        out.extend_from_slice(&rows[y * pitch..][..row]);
    }
    out
}

/// How a host format's texels are read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Rgba32F,
    Rgb32F,
    Rgba16F,
    Rg32F,
    R11G11B10F,
    Rg16F,
    R32F,
    /// R32_UINT: the title packs light in it as R9G9B9E5 (`crate::ambient`).
    R32AsRgb9E5,
    Rgb9E5,
    R16F,
}

impl Kind {
    fn of(format: i32) -> Option<Kind> {
        Some(match format {
            1 | 2 => Kind::Rgba32F,
            5 | 6 => Kind::Rgb32F,
            9 | 10 => Kind::Rgba16F,
            15 | 16 => Kind::Rg32F,
            26 => Kind::R11G11B10F,
            33 | 34 => Kind::Rg16F,
            39 | 41 => Kind::R32F,
            42 => Kind::R32AsRgb9E5,
            67 => Kind::Rgb9E5,
            53 | 54 => Kind::R16F,
            _ => return None,
        })
    }

    /// Bytes a texel, channels.
    fn shape(self) -> (usize, usize) {
        match self {
            Kind::Rgba32F => (16, 4),
            Kind::Rgb32F => (12, 3),
            Kind::Rgba16F => (8, 4),
            Kind::Rg32F => (8, 2),
            Kind::R11G11B10F | Kind::R32AsRgb9E5 | Kind::Rgb9E5 => (4, 3),
            Kind::Rg16F => (4, 2),
            Kind::R32F => (4, 1),
            Kind::R16F => (2, 1),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kind::Rgba32F => "R32G32B32A32_FLOAT",
            Kind::Rgb32F => "R32G32B32_FLOAT",
            Kind::Rgba16F => "R16G16B16A16_FLOAT",
            Kind::Rg32F => "R32G32_FLOAT",
            Kind::R11G11B10F => "R11G11B10_FLOAT",
            Kind::Rg16F => "R16G16_FLOAT",
            Kind::R32F => "R32_FLOAT",
            Kind::R32AsRgb9E5 => "R32_UINT read as R9G9B9E5",
            Kind::Rgb9E5 => "R9G9B9E5",
            Kind::R16F => "R16_FLOAT",
        }
    }
}

/// A half float, with its infinities and its values that are not a number.
fn half(h: u16) -> f32 {
    let (negative, exp, man) = (h >> 15 != 0, i32::from(h >> 10 & 0x1f), f32::from(h & 0x3ff));
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if negative { -v } else { v }
}

/// A float without sign of a 5-bit exponent over `man` mantissa bits (the
/// 11- and 10-bit floats of R11G11B10).
fn small(bits: u32, man: u32) -> f32 {
    let (exp, m) = (bits >> man & 0x1f, bits & ((1 << man) - 1));
    let part = m as f32 / (1u32 << man) as f32;
    match exp {
        0 => part * 2f32.powi(-14),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + part) * 2f32.powi(e as i32 - 15),
    }
}

/// The three values of a R9G9B9E5 word.
fn shared_exponent(v: u32) -> [f32; 3] {
    let scale = 2f32.powi((v >> 27) as i32 - 24);
    [0, 9, 18].map(|at| (v >> at & 0x1ff) as f32 * scale)
}

/// One texel's channels (those the format has not are 0).
fn texel(kind: Kind, b: &[u8]) -> [f32; 4] {
    let h = |i: usize| half(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
    let w = |i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
    let f = |i: usize| f32::from_bits(w(i));
    match kind {
        Kind::Rgba32F => [f(0), f(1), f(2), f(3)],
        Kind::Rgb32F => [f(0), f(1), f(2), 0.0],
        Kind::Rgba16F => [h(0), h(1), h(2), h(3)],
        Kind::Rg32F => [f(0), f(1), 0.0, 0.0],
        Kind::R11G11B10F => {
            let v = w(0);
            [small(v & 0x7ff, 6), small(v >> 11 & 0x7ff, 6), small(v >> 22, 5), 0.0]
        }
        Kind::Rg16F => [h(0), h(1), 0.0, 0.0],
        Kind::R32F => [f(0), 0.0, 0.0, 0.0],
        Kind::R32AsRgb9E5 | Kind::Rgb9E5 => {
            let [r, g, b] = shared_exponent(w(0));
            [r, g, b, 0.0]
        }
        Kind::R16F => [h(0), 0.0, 0.0, 0.0],
    }
}

/// The texels of rows `pitch` bytes apart: width, height, values.
fn decode(kind: Kind, w: usize, h: usize, pitch: usize, rows: &[u8]) -> (usize, usize, Vec<[f32; 4]>) {
    let (bytes, _) = kind.shape();
    let mut values = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &rows[y * pitch..][..w * bytes];
        values.extend(row.chunks_exact(bytes).map(|b| texel(kind, b)));
    }
    (w, h, values)
}

/// What a texture's values are, per channel.
#[derive(Default, Debug, PartialEq)]
struct Stats {
    texels: u64,
    /// Texels whose channels are all exactly zero.
    black: u64,
    zero: [u64; 4],
    nan: [u64; 4],
    infinite: [u64; 4],
    negative: [u64; 4],
    /// Of the finite values.
    mean: [f64; 4],
    highest: [f32; 4],
}

impl Stats {
    fn of(kind: Kind, (_, _, values): &(usize, usize, Vec<[f32; 4]>)) -> Stats {
        let (_, channels) = kind.shape();
        let mut s = Stats { texels: values.len() as u64, highest: [f32::MIN; 4], ..Stats::default() };
        let mut finite = [0u64; 4];
        for v in values {
            s.black += u64::from(v[..channels].iter().all(|c| *c == 0.0));
            for (i, &c) in v[..channels].iter().enumerate() {
                if c.is_nan() {
                    s.nan[i] += 1;
                    continue;
                }
                s.negative[i] += u64::from(c < 0.0);
                if c.is_infinite() {
                    s.infinite[i] += 1;
                    continue;
                }
                s.zero[i] += u64::from(c == 0.0);
                s.mean[i] += f64::from(c);
                s.highest[i] = s.highest[i].max(c);
                finite[i] += 1;
            }
        }
        for i in 0..4 {
            if finite[i] == 0 {
                s.highest[i] = 0.0;
            } else {
                s.mean[i] /= finite[i] as f64;
            }
        }
        s
    }

    fn text(&self, kind: Kind) -> String {
        let (_, n) = kind.shape();
        let percent = self.black as f64 * 100.0 / self.texels.max(1) as f64;
        format!(
            "texels {} all-zero texels {} ({percent:.2}%) | per channel: zero {:?} nan {:?} infinite {:?} negative {:?} mean {:.6?} highest {:?}",
            self.texels,
            self.black,
            &self.zero[..n],
            &self.nan[..n],
            &self.infinite[..n],
            &self.negative[..n],
            &self.mean[..n],
            &self.highest[..n],
        )
    }
}

const RED: [u8; 3] = [255, 0, 0];
const MAGENTA: [u8; 3] = [255, 0, 255];
const BLUE: [u8; 3] = [0, 0, 255];
const DARK_GREEN: [u8; 3] = [0, 96, 0];

/// A texel's luminance (one channel: itself; two: their mean).
fn luminance(channels: usize, v: &[f32; 4]) -> f32 {
    match channels {
        1 => v[0],
        2 => (v[0] + v[1]) / 2.0,
        _ => 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2],
    }
}

/// The picture of a texture, 8-bit RGB, and the luminance shown white: a
/// channel that is not a number makes the texel red, an infinite one
/// magenta, a negative one blue; a texel exactly zero is dark green; any
/// other is grey by its luminance, from 16 (just above zero) to 255 (the
/// luminance 99 texels in 100 of the lit ones stay under, and above), along
/// a cube root so that the dark end shows.
fn false_colour(kind: Kind, (_, _, values): &(usize, usize, Vec<[f32; 4]>)) -> (Vec<u8>, f32) {
    let (_, channels) = kind.shape();
    let mut lit: Vec<f32> = values
        .iter()
        .filter(|v| v[..channels].iter().all(|c| c.is_finite() && *c >= 0.0))
        .map(|v| luminance(channels, v))
        .filter(|l| *l > 0.0)
        .collect();
    let white = if lit.is_empty() {
        1.0
    } else {
        let at = (lit.len() - 1) * 99 / 100;
        *lit.select_nth_unstable_by(at, f32::total_cmp).1
    };
    let mut out = Vec::with_capacity(values.len() * 3);
    for v in values {
        let c = &v[..channels];
        let colour = if c.iter().any(|c| c.is_nan()) {
            RED
        } else if c.iter().any(|c| c.is_infinite()) {
            MAGENTA
        } else if c.iter().any(|c| *c < 0.0) {
            BLUE
        } else if c.iter().all(|c| *c == 0.0) {
            DARK_GREEN
        } else {
            let t = (luminance(channels, v) / white).clamp(0.0, 1.0);
            [16 + (t.cbrt() * 239.0) as u8; 3]
        };
        out.extend(colour);
    }
    (out, white)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch() {
        assert_eq!(parse(""), None);
        assert_eq!(parse("0"), None);
        assert_eq!(parse("1"), Some(DEFAULT.iter().map(|p| (*p).to_owned()).collect()));
        assert_eq!(parse(" Inject , ,RayMiss"), Some(vec!["Inject".to_owned(), "RayMiss".to_owned()]));
    }

    #[test]
    fn a_program_is_named_by_its_container() {
        let container = b"\x00\x01DXBC..\x00CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c_Wrapped\x00..";
        assert_eq!(
            name_in(container).as_deref(),
            Some("CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c")
        );
        assert_eq!(name_in(b"no name here"), None);
        assert_eq!(name_in(b"_Wrapped"), None);
    }

    #[test]
    fn halves_tell_infinite_from_not_a_number() {
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0), 0.0);
        assert_eq!(half(0x7c00), f32::INFINITY);
        assert_eq!(half(0xfc00), f32::NEG_INFINITY);
        assert!(half(0x7e00).is_nan());
        assert!(half(0x0001) > 0.0);
    }

    #[test]
    fn small_floats_and_packed_light() {
        // 1.0 in 11 bits (exponent 15, mantissa 0) and in 10 bits.
        assert_eq!(small(15 << 6, 6), 1.0);
        assert_eq!(small(15 << 5 | 16, 5), 1.5);
        assert_eq!(small(31 << 6, 6), f32::INFINITY);
        assert!(small(31 << 6 | 1, 6).is_nan());
        assert_eq!(small(0, 6), 0.0);
        // R9G9B9E5: mantissas 256, 128, 0 with exponent 16 are 1, 0.5, 0.
        assert_eq!(shared_exponent(256 | 128 << 9 | 16 << 27), [1.0, 0.5, 0.0]);
        assert_eq!(shared_exponent(0), [0.0; 3]);
        let word = (256u32 | 128 << 9 | 16 << 27).to_le_bytes();
        assert_eq!(texel(Kind::R32AsRgb9E5, &word), [1.0, 0.5, 0.0, 0.0]);
        // R11G11B10: red 1, green infinite, blue not a number.
        let word = (15u32 << 6 | (31 << 6) << 11 | (31 << 5 | 1) << 22).to_le_bytes();
        let v = texel(Kind::R11G11B10F, &word);
        assert!(v[0] == 1.0 && v[1].is_infinite() && v[2].is_nan());
    }

    /// Rows with padding: four RGBA16F texels, two a row.
    fn four() -> (usize, usize, Vec<[f32; 4]>) {
        let texels: [[u16; 4]; 4] = [
            [0x3c00, 0x3c00, 0x3c00, 0x3c00], // 1, 1, 1, 1
            [0, 0, 0, 0],                     // exactly zero
            [0x7e00, 0, 0, 0],                // not a number
            [0xbc00, 0x7c00, 0x4000, 0],      // -1, infinite, 2
        ];
        let pitch = 24;
        let mut rows = vec![0xeeu8; pitch * 2];
        for (i, t) in texels.iter().enumerate() {
            for (c, v) in t.iter().enumerate() {
                let at = (i / 2) * pitch + (i % 2) * 8 + c * 2;
                rows[at..at + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        decode(Kind::Rgba16F, 2, 2, pitch, &rows)
    }

    #[test]
    fn values_are_counted_per_channel() {
        let values = four();
        assert_eq!(values.2.len(), 4);
        let s = Stats::of(Kind::Rgba16F, &values);
        assert_eq!(s.texels, 4);
        assert_eq!(s.black, 1);
        assert_eq!(s.nan, [1, 0, 0, 0]);
        assert_eq!(s.infinite, [0, 1, 0, 0]);
        assert_eq!(s.negative, [1, 0, 0, 0]);
        assert_eq!(s.zero, [1, 2, 2, 3]);
        // Red: 1, 0 and -1 are finite; green: 1, 0, 0; blue: 1, 0, 0, 2.
        assert_eq!(s.mean, [0.0, 1.0 / 3.0, 0.75, 0.25]);
        assert_eq!(s.highest, [1.0, 1.0, 2.0, 1.0]);
        assert!(s.text(Kind::Rgba16F).contains("all-zero texels 1 (25.00%)"));
    }

    #[test]
    fn false_colours() {
        let (picture, white) = false_colour(Kind::Rgba16F, &four());
        assert_eq!(white, 1.0);
        assert_eq!(&picture[0..3], &[255, 255, 255]);
        assert_eq!(&picture[3..6], &DARK_GREEN);
        assert_eq!(&picture[6..9], &RED);
        // Infinite comes before negative.
        assert_eq!(&picture[9..12], &MAGENTA);
        // Negative alone, and a value just above zero is grey, not green.
        let values = (2, 1, vec![[-1.0, 0.0, 0.0, 0.0], [1e-9, 0.0, 0.0, 0.0]]);
        let (picture, _) = false_colour(Kind::R32F, &values);
        assert_eq!(&picture[0..3], &BLUE);
        assert_eq!(&picture[3..6], &[255, 255, 255]);
        let values = (2, 1, vec![[1e-9, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
        let (picture, white) = false_colour(Kind::R32F, &values);
        assert_eq!(white, 1e-9);
        assert_eq!(&picture[0..3], &[255, 255, 255]);
        let values = (3, 1, vec![[1e-9, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
        let (picture, _) = false_colour(Kind::R32F, &values);
        assert_eq!(&picture[0..3], &[16, 16, 16]);
    }

    #[test]
    fn raw_rows_lose_their_padding_and_names_their_signs() {
        let rows = [1u8, 2, 3, 0xee, 0xee, 4, 5, 6, 0xee, 0xee];
        assert_eq!(unpadded(3, 2, 5, &rows), [1, 2, 3, 4, 5, 6]);
        assert_eq!(plain("s1+88"), "s1-88");
        assert_eq!(plain("CS_ScreenProbe_RayMiss_80a88544"), "CS_ScreenProbe_RayMiss_80a88544");
    }

    #[test]
    fn formats() {
        assert_eq!(Kind::of(10), Some(Kind::Rgba16F));
        assert_eq!(Kind::of(26), Some(Kind::R11G11B10F));
        assert_eq!(Kind::of(41), Some(Kind::R32F));
        assert_eq!(Kind::of(42), Some(Kind::R32AsRgb9E5));
        assert_eq!(Kind::of(54), Some(Kind::R16F));
        assert_eq!(Kind::of(2), Some(Kind::Rgba32F));
        // R8_UNORM, R16_UINT, depth.
        assert_eq!(Kind::of(61), None);
        assert_eq!(Kind::of(57), None);
        assert_eq!(Kind::of(40), None);
    }
}
