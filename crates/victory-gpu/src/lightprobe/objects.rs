//! Which objects the screen probes' rays hit, and what light came back from
//! each (`frame-<n>-objets.txt`, with `VICTORY_LIGHT_PROBE_RAW=1`).
//!
//! Everything here is read out of the title's own programs as this fork
//! translates them (disassembly of `CS_ScreenProbes_TraceRays_RayBinning_BVH_
//! Mixed_ShaderBinning_WithFar_43a82a92` and `CS_ScreenProbes_Inject_19876d57`,
//! 29/11); none of it is documented anywhere, and the first run is its test.
//!
//! # A ray's record
//!
//! The trace program stores three dwords a ray in its biggest buffer (view
//! `s1+88`), at `3 * ray`, `ray` being `probe * 128 + ray of the probe`
//! (its last four stores; the inject program loads the same three):
//!
//! | dword | bits | holds |
//! |---|---|---|
//! | 0 | 14:0 | the hit distance, a 16-bit float without its sign |
//! | 0 | 15 | a mark (not understood) |
//! | 0 | 26:16 | a barycentric coordinate, times 2047 |
//! | 0 | 31:27 | five bits (not understood) |
//! | 1 | 9:0 | the geometry's number in its bottom-level structure (`0x3ff`: none) |
//! | 1 | 16:10 | seven bits (not understood) |
//! | 1 | 31:17 | the instance's number: the low 15 bits of dword 28 of its node |
//! | 2 | 10:0 | the other barycentric coordinate, times 2047 |
//! | 2 | 27:11 | the primitive's number in the geometry |
//! | 2 | 28 | a mark (not understood) |
//! | 2 | 29 | which of the title's two tables of instances the number is of |
//! | 2 | 30 | a mark (not understood) |
//! | 2 | 31 | something was hit |
//!
//! The inject program shades a ray only with bit 31 of dword 2 set and a
//! geometry other than `0x3ff`: that is a hit here. A record of three zero
//! dwords is a ray nothing was stored for.
//!
//! The light of ray `ray` is dword `ray` of the buffer of four bytes a ray
//! that the resolve programs and `CS_ScreenProbe_RayMiss` write (its view
//! `s1+112`), packed as R9G9B9E5 (the inject program unpacks it so).
//!
//! # An instance's node
//!
//! 128 bytes in the top-level structure (`docs/fork-ray-tracing.md`). The
//! trace program reads of the node it hit: dword 13's low 24 bits (added to
//! the geometry's number: the place in the title's table of materials),
//! dword 15 (the bottom-level structure's address in 256-byte units) and
//! dword 28's low 16 bits (the number above).
//!
//! The nodes of a structure are found as the trace program finds them: from
//! the root's pointer (the header's dword 12) down the box nodes, whose
//! first four dwords are their children's pointers (`victory_shader::bvh`:
//! a pointer's low three bits are the node's kind, 4 and 5 boxes, 6 an
//! instance; the node is `(pointer >> 3) * 64` bytes from the header). If
//! that finds none, from the header's own count and place (dword 3 how
//! many, dword 13 where). Either way most of them must name a bottom level
//! in title memory, or they are not taken for instances.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Bytes of a ray's record.
pub(super) const RECORD: usize = 12;
/// The geometry number of a ray that hit nothing.
const NO_GEOMETRY: u32 = 0x3ff;
/// A hit nearer than this (metres) is counted as "near": the rays of the
/// black surfaces stop at about 0.1 (run 324, frame 2900).
pub(super) const NEAR: f32 = 0.16;
/// An instance's node.
const NODE: usize = 128;

/// What names an object in a ray's record.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub(super) struct Key {
    /// Bit 29 of dword 2: the title's table of instances the number is of.
    pub(super) table: u8,
    pub(super) instance: u16,
    pub(super) geometry: u16,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Ray {
    /// Three zero dwords.
    Empty,
    Miss,
    Hit { key: Key, primitive: u32, distance: f32 },
}

/// A ray's record.
pub(super) fn ray(w: [u32; 3]) -> Ray {
    if w == [0; 3] {
        return Ray::Empty;
    }
    let geometry = w[1] & 0x3ff;
    if w[2] >> 31 == 0 || geometry == NO_GEOMETRY {
        return Ray::Miss;
    }
    Ray::Hit {
        key: Key { table: (w[2] >> 29 & 1) as u8, instance: (w[1] >> 17) as u16, geometry: geometry as u16 },
        primitive: w[2] >> 11 & 0x1_ffff,
        distance: super::half((w[0] & 0x7fff) as u16),
    }
}

/// What the rays that hit one object brought back.
#[derive(Default, Debug)]
pub(super) struct Sum {
    pub(super) hits: u64,
    pub(super) near: u64,
    distance: f64,
    /// The luminance of each hit whose light is known.
    lights: Vec<f32>,
    /// Of them, exactly zero.
    pub(super) dark: u64,
    /// The first ray that hit it (its place in the raw files).
    pub(super) example: u32,
}

impl Sum {
    pub(super) fn distance(&self) -> f64 {
        self.distance / self.hits.max(1) as f64
    }

    /// Mean and median luminance of the hits whose light is known.
    pub(super) fn light(&mut self) -> Option<(f64, f32)> {
        if self.lights.is_empty() {
            return None;
        }
        let mean = self.lights.iter().map(|l| f64::from(*l)).sum::<f64>() / self.lights.len() as f64;
        let at = self.lights.len() / 2;
        let median = *self.lights.select_nth_unstable_by(at, f32::total_cmp).1;
        Some((mean, median))
    }
}

/// Every ray of a frame.
#[derive(Default, Debug)]
pub(super) struct Tally {
    pub(super) slots: u64,
    pub(super) empty: u64,
    pub(super) miss: u64,
    pub(super) hits: u64,
    pub(super) near: u64,
    pub(super) dark: u64,
    /// Whether the rays' light was read.
    pub(super) lit: bool,
    /// By the high four bits of dword 2: records without a geometry, with
    /// one (the empty ones are not counted). For checking the layout.
    pub(super) marks: [[u64; 2]; 16],
    pub(super) objects: HashMap<Key, Sum>,
}

fn dword(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]])
}

/// The rays of the records `hits` holds, with their light if `light` holds
/// a dword a ray.
pub(super) fn tally(hits: &[u8], light: Option<&[u8]>) -> Tally {
    let mut t = Tally { lit: light.is_some(), ..Tally::default() };
    for (i, record) in hits.chunks_exact(RECORD).enumerate() {
        let w = [dword(record, 0), dword(record, 1), dword(record, 2)];
        t.slots += 1;
        let hit = ray(w);
        if hit != Ray::Empty {
            t.marks[(w[2] >> 28) as usize][usize::from(w[1] & 0x3ff != NO_GEOMETRY)] += 1;
        }
        match hit {
            Ray::Empty => t.empty += 1,
            Ray::Miss => t.miss += 1,
            Ray::Hit { key, distance, .. } => {
                t.hits += 1;
                let sum = t.objects.entry(key).or_insert_with(|| Sum { example: i as u32, ..Sum::default() });
                sum.hits += 1;
                sum.distance += f64::from(distance);
                if distance < NEAR {
                    sum.near += 1;
                    t.near += 1;
                }
                if let Some(word) = light.and_then(|l| l.get(4 * i..4 * i + 4)) {
                    let rgb = super::shared_exponent(dword(word, 0));
                    let l = super::luminance(3, &[rgb[0], rgb[1], rgb[2], 0.0]);
                    sum.lights.push(l);
                    if l == 0.0 {
                        sum.dark += 1;
                        t.dark += 1;
                    }
                }
            }
        }
    }
    t
}

/// A top-level structure as the card held it right after the trace.
pub(super) struct Top {
    pub(super) view: String,
    pub(super) address: u64,
    /// From `address` on; zeros where the directory had no page.
    pub(super) bytes: Vec<u8>,
    /// Of the 64 KiB pages `bytes` lies in: how many, how many were there.
    pub(super) pages: [u64; 2],
}

/// An instance's node.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Instance {
    /// Which structure it is in, and where (bytes from its header).
    pub(super) top: usize,
    pub(super) offset: u64,
    /// Dword 28's low 16 bits.
    pub(super) number: u16,
    /// Dwords 12, 13 and 14.
    pub(super) words: [u32; 3],
    /// The bottom-level structure's address.
    pub(super) bottom: u64,
    /// Dwords 19, 23 and 27 as floats (the place, if dwords 16-27 are the
    /// matrix from the object to the world), and 3, 7 and 11.
    pub(super) place: [f32; 3],
    pub(super) inverse: [f32; 3],
}

/// Whether `address` can be the title's GPU memory (`crate::memory`: above
/// 4 GiB, under 128 GiB).
fn title(address: u64) -> bool {
    (1 << 32..1 << 37).contains(&address)
}

/// A structure's version (6) with its marks, as words: `bottom`, `packed`,
/// `compacted`, `rehydrated`.
pub(super) fn state(header0: u32) -> String {
    if header0 == 0 {
        return "zero".into();
    }
    if header0 & 0xffff != 6 {
        return format!("not-a-structure({header0:#x})");
    }
    let marks = header0 >> 16;
    let mut out: Vec<String> = [(0x8000, "bottom"), (0x100, "packed"), (0x4, "compacted"), (0x2, "rehydrated")]
        .iter()
        .filter(|(bit, _)| marks & bit != 0)
        .map(|(_, name)| (*name).to_owned())
        .collect();
    let other = marks & !0x8106;
    if other != 0 {
        out.push(format!("{other:#x}"));
    }
    if out.is_empty() { "plain".into() } else { out.join("+") }
}

/// The instance whose node `node` is, `offset` bytes into structure `top`.
fn instance(top: usize, offset: usize, node: &[u8]) -> Instance {
    let f = |k: usize| f32::from_bits(dword(node, k));
    Instance {
        top,
        offset: offset as u64,
        number: dword(node, 28) as u16,
        words: [dword(node, 12), dword(node, 13), dword(node, 14)],
        bottom: u64::from(dword(node, 15)) << 8,
        place: [f(19), f(23), f(27)],
        inverse: [f(3), f(7), f(11)],
    }
}

/// The instances under the root of structure `top` (number `n`), by their
/// place.
fn walked(top: &Top, n: usize) -> Vec<Instance> {
    /// No child (`victory_shader::bvh::NONE`).
    const NONE: u32 = 0xffff_ffff;
    /// Nodes looked at, at most (a structure that is not right may loop).
    const MOST: usize = 1 << 20;
    let b = &top.bytes;
    let Some(header) = header(b) else { return Vec::new() };
    let (mut stack, mut seen, mut out) = (vec![header[12]], HashSet::new(), Vec::new());
    while let Some(pointer) = stack.pop() {
        if pointer == NONE || seen.len() >= MOST || !seen.insert(pointer) {
            continue;
        }
        let at = (pointer >> 3) as usize * 64;
        match pointer & 7 {
            4 | 5 => {
                if let Some(children) = b.get(at..at + 16) {
                    stack.extend((0..4).map(|i| dword(children, i)));
                }
            }
            6 => {
                if at >= 64 && let Some(node) = b.get(at..at + NODE) {
                    out.push(instance(n, at, node));
                }
            }
            _ => {}
        }
    }
    out.sort_by_key(|i| i.offset);
    out
}

/// The instances found in a structure, and how: `walk` (from the root) or
/// `header` (from the header's count and place).
#[derive(Debug, PartialEq)]
pub(super) struct Found {
    pub(super) by: &'static str,
    pub(super) all: Vec<Instance>,
}

/// The instances of structure `top` (number `n`), or why they are not
/// found.
pub(super) fn instances(top: &Top, n: usize) -> Result<Found, String> {
    let b = &top.bytes;
    if b.len() < 64 {
        return Err("less than a header was read".into());
    }
    let (version, count, at) = (dword(b, 0), dword(b, 3) as usize, dword(b, 13) as usize);
    if version & 0xffff != 6 {
        return Err(format!("its first dword is {version:#x}, not version 6"));
    }
    if version >> 16 & 0x8000 != 0 {
        return Err("it is marked a bottom level".into());
    }
    let mut why = String::new();
    let all = walked(top, n);
    let good = all.iter().filter(|i| title(i.bottom)).count();
    if !all.is_empty() && good * 2 >= all.len() {
        return Ok(Found { by: "walk", all });
    }
    let _ = write!(why, "under the root {:#x} {good} of {} instance nodes name a bottom level in title memory; ", dword(b, 12), all.len());
    if count == 0 {
        return Ok(Found { by: "header", all: Vec::new() });
    }
    // The header's dword 13 as bytes, then as 64-byte nodes.
    for start in [at, at.saturating_mul(64)] {
        if start < 64 || start % 64 != 0 {
            let _ = write!(why, "{start:#x} is no place for nodes; ");
            continue;
        }
        let Some(nodes) = count.checked_mul(NODE).and_then(|len| b.get(start..start.checked_add(len)?)) else {
            let _ = write!(why, "{count} nodes from {start:#x} end past the {:#x} bytes read; ", b.len());
            continue;
        };
        let all: Vec<Instance> = nodes.chunks_exact(NODE).enumerate().map(|(i, node)| instance(n, start + i * NODE, node)).collect();
        let good = all.iter().filter(|i| title(i.bottom)).count();
        if good * 2 >= all.len() {
            return Ok(Found { by: "header", all });
        }
        let _ = write!(why, "from {start:#x} only {good} of {} nodes name a bottom level in title memory; ", all.len());
    }
    Err(why.trim_end_matches("; ").to_owned())
}

/// What is known of a bottom-level structure.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Bottom {
    /// Its header's 16 dwords as the card holds them; `None`: the directory
    /// has no page there (a shader reads zeros).
    pub(super) header: Option<[u32; 16]>,
    /// Of the pages it lies in (by its header's size): how many, how many
    /// the directory has, how many of those are an arena's.
    pub(super) pages: [u64; 3],
    /// If the builder unpacked it: its bytes, the frame it last did.
    pub(super) packed: Option<(u64, u64)>,
}

/// The 16 dwords of the header `bytes` start with.
pub(super) fn header(bytes: &[u8]) -> Option<[u32; 16]> {
    let b = bytes.get(..64)?;
    Some(std::array::from_fn(|i| dword(b, i)))
}

/// The bytes of a structure whose header's first dwords these are (its
/// dword 1 counts 64-byte nodes without the last one), or of the header
/// alone if it is not one.
pub(super) fn bytes_of(header: Option<&[u32; 16]>) -> u64 {
    match header {
        Some(h) if h[0] & 0xffff == 6 => (u64::from(h[1]) + 1) * 64,
        _ => 64,
    }
}

fn floats(v: &[f32]) -> String {
    v.iter().map(|f| if f.is_finite() { format!("{f:.2}") } else { "x".into() }).collect::<Vec<_>>().join(",")
}

/// The file's text. `tops` with what [`instances`] found in each; `bottoms`
/// by address.
pub(super) fn text(
    frame: u64,
    sources: &[String],
    tally: &mut Tally,
    tops: &[(Top, Result<Found, String>)],
    bottoms: &HashMap<u64, Bottom>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# frame {frame}: the objects the screen probes' rays hit (VICTORY_LIGHT_PROBE_RAW)");
    let _ = writeln!(out, "# One line an object, most hits first. table, instance, geometry: as the ray's record names it");
    let _ = writeln!(out, "# (dword 2 bit 29, dword 1 bits 31:17, dword 1 bits 9:0). hits: rays that hit it; share: of all hits;");
    let _ = writeln!(out, "# near: share of its hits nearer than {NEAR} m; distance: mean, metres; light, median: luminance its hits");
    let _ = writeln!(out, "# brought back (x: not read); dark: share of them exactly zero; example: one such ray (its record is at");
    let _ = writeln!(out, "# byte 12 * example of the trace's biggest raw file, its light at byte 4 * example).");
    let _ = writeln!(out, "# top: the view of the top-level structure a node with that number was found in (none: in none read),");
    let _ = writeln!(out, "# tops: in how many (also: the second one's view and bottom level; the record does not say which structure");
    let _ = writeln!(out, "# the ray was in); node: the node's offset there; id, shift, root: its dwords 12, 13, 14; place: its");
    let _ = writeln!(out, "# dwords 19, 23, 27 and inverse: 3, 7, 11, as floats; bottom: its bottom-level structure's address.");
    let _ = writeln!(out, "# header, state, nodes, elements, box: that structure's header on the card at the frame's present (dword");
    let _ = writeln!(out, "# 0 and what it says, dwords 1 and 3, dwords 4-9); pages, held, arena: the 64 KiB pages it lies in, those");
    let _ = writeln!(out, "# shaders can read (the others read zeros), those of them kept in an arena; packed: bytes@frame if the");
    let _ = writeln!(out, "# builder unpacked it (no: it did not).");
    for s in sources {
        let _ = writeln!(out, "source {s}");
    }
    let share = |n: u64, of: u64| n as f64 / of.max(1) as f64;
    let _ = writeln!(
        out,
        "rays slots={} empty={} miss={} hit={} near={:.4} dark={} light={}",
        tally.slots,
        tally.empty,
        tally.miss,
        tally.hits,
        share(tally.near, tally.hits),
        if tally.lit { format!("{:.4}", share(tally.dark, tally.hits)) } else { "x".into() },
        if tally.lit { "read" } else { "not-read" },
    );
    for (value, [none, some]) in tally.marks.iter().enumerate() {
        if none + some > 0 {
            let _ = writeln!(out, "marks high-bits={value:#x} without-geometry={none} with-geometry={some}");
        }
    }
    let mut by_number: HashMap<u16, Vec<&Instance>> = HashMap::new();
    for (k, (top, found)) in tops.iter().enumerate() {
        let head: Vec<String> = (0..16).map(|i| top.bytes.get(4 * i..4 * i + 4).map_or("-".into(), |w| format!("{:x}", dword(w, 0)))).collect();
        let _ = write!(
            out,
            "top k={k} view={} address={:#x} bytes={:#x} pages={} held={} state={} header={}",
            top.view,
            top.address,
            top.bytes.len(),
            top.pages[0],
            top.pages[1],
            top.bytes.get(..4).map_or("unread".into(), |w| state(dword(w, 0))),
            head.join(","),
        );
        match found {
            Ok(found) => {
                let _ = writeln!(out, " instances={} found-by={}", found.all.len(), found.by);
                for i in &found.all {
                    by_number.entry(i.number & 0x7fff).or_default().push(i);
                }
            }
            Err(why) => {
                let _ = writeln!(out, " instances=not-found why=\"{why}\"");
            }
        }
    }
    let hits = tally.hits;
    let mut objects: Vec<(&Key, &mut Sum)> = tally.objects.iter_mut().collect();
    objects.sort_by(|a, b| b.1.hits.cmp(&a.1.hits).then(a.0.cmp(b.0)));
    for (key, sum) in objects {
        let _ = write!(
            out,
            "object table={} instance={} geometry={} hits={} share={:.5} near={:.4} distance={:.3}",
            key.table,
            key.instance,
            key.geometry,
            sum.hits,
            share(sum.hits, hits),
            share(sum.near, sum.hits),
            sum.distance(),
        );
        match sum.light() {
            Some((mean, median)) => {
                let _ = write!(out, " light={mean:.6} median={median:.6} dark={:.4}", share(sum.dark, sum.lights.len() as u64));
            }
            None => out += " light=x median=x dark=x",
        }
        let _ = write!(out, " example={}", sum.example);
        let found = by_number.get(&key.instance).map_or(&[][..], |v| &v[..]);
        let Some(i) = found.first() else {
            out += " top=none tops=0\n";
            continue;
        };
        let _ = write!(out, " top={} tops={}", tops[i.top].0.view, found.len());
        if let Some(other) = found.get(1) {
            // (Which structure the ray was in is not in its record.)
            let _ = write!(out, " also={}@{:#x}", tops[other.top].0.view, other.bottom);
        }
        let _ = write!(
            out,
            " node={:#x} id={:#x} shift={:#x} root={:#x} place={} inverse={} bottom={:#x}",
            i.offset,
            i.words[0],
            i.words[1],
            i.words[2],
            floats(&i.place),
            floats(&i.inverse),
            i.bottom,
        );
        match bottoms.get(&i.bottom) {
            None => out += " header=unread\n",
            Some(b) => {
                match &b.header {
                    Some(h) => {
                        let bounds: Vec<f32> = h[4..10].iter().map(|w| f32::from_bits(*w)).collect();
                        let _ = write!(out, " header={:#x} state={} nodes={} elements={} box={}", h[0], state(h[0]), h[1], h[3], floats(&bounds));
                    }
                    None => out += " header=no-page state=no-page nodes=x elements=x box=x",
                }
                let _ = write!(out, " pages={} held={} arena={}", b.pages[0], b.pages[1], b.pages[2]);
                match b.packed {
                    Some((len, frame)) => {
                        let _ = writeln!(out, " packed={len:#x}@{frame}");
                    }
                    None => out += " packed=no\n",
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record: distance 2.5 m, instance 1234 of table 1, geometry 7,
    /// primitive 4321.
    fn record(distance: u16, instance: u32, geometry: u32, primitive: u32, table: u32) -> [u32; 3] {
        [u32::from(distance) | 5 << 27 | 100 << 16, instance << 17 | 3 << 10 | geometry, 1 << 31 | table << 29 | primitive << 11 | 9]
    }

    fn bytes(words: &[[u32; 3]]) -> Vec<u8> {
        words.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn a_rays_record() {
        // 2.5 as a 16-bit float is 0x4100.
        assert_eq!(
            ray(record(0x4100, 1234, 7, 4321, 1)),
            Ray::Hit { key: Key { table: 1, instance: 1234, geometry: 7 }, primitive: 4321, distance: 2.5 }
        );
        assert_eq!(ray([0; 3]), Ray::Empty);
        // No geometry, or the hit bit clear: a miss.
        assert_eq!(ray(record(0x4100, 1234, 0x3ff, 0, 1)), Ray::Miss);
        let mut w = record(0x4100, 1234, 7, 4321, 0);
        w[2] &= 0x7fff_ffff;
        assert_eq!(ray(w), Ray::Miss);
        // The fields do not run into each other at their largest.
        assert_eq!(
            ray(record(0x7fff & 0x3c00, 0x7fff, 0x3fe, 0x1_ffff, 0)),
            Ray::Hit { key: Key { table: 0, instance: 0x7fff, geometry: 0x3fe }, primitive: 0x1_ffff, distance: 1.0 }
        );
    }

    #[test]
    fn rays_are_counted_by_object() {
        // 0.1 m is about 0x2e66 as a 16-bit float; light 1, 0.5, 0 packed.
        let hits = bytes(&[
            record(0x4100, 5, 1, 10, 1),
            record(0x2e66, 5, 1, 11, 1),
            [0; 3],
            record(0x4100, 5, 0x3ff, 0, 1),
            record(0x4000, 9, 0, 3, 0),
        ]);
        let lit = 256u32 | 128 << 9 | 16 << 27;
        let light: Vec<u8> = [lit, 0, 77, 77, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut t = tally(&hits, Some(&light));
        assert_eq!((t.slots, t.empty, t.miss, t.hits, t.near, t.dark), (5, 1, 1, 3, 1, 2));
        // The marks: 0xa (hit, table 1) three times, one of them with no
        // geometry; 0x8 once.
        assert_eq!(t.marks[0xa], [1, 2]);
        assert_eq!(t.marks[0x8], [0, 1]);
        let sum = t.objects.get_mut(&Key { table: 1, instance: 5, geometry: 1 }).unwrap();
        assert_eq!((sum.hits, sum.near, sum.dark, sum.example), (2, 1, 1, 0));
        assert!((sum.distance() - 1.3).abs() < 0.01);
        let (mean, median) = sum.light().unwrap();
        // Luminance of (1, 0.5, 0) is 0.5702; the other hit is black.
        assert!((mean - 0.2851).abs() < 1e-4 && (median - 0.5702).abs() < 1e-4);
        // Without the light nothing is said of it.
        let mut t = tally(&hits, None);
        assert!(!t.lit && t.dark == 0);
        assert!(t.objects.get_mut(&Key { table: 0, instance: 9, geometry: 0 }).unwrap().light().is_none());
        // A light buffer that is too short leaves the last rays unlit.
        let mut t = tally(&hits, Some(&light[..16]));
        assert!(t.objects.get_mut(&Key { table: 0, instance: 9, geometry: 0 }).unwrap().light().is_none());
    }

    /// A top level of two instances from byte `at`, the header's dword 13
    /// being `said`.
    fn top(at: usize, said: u32) -> Top {
        let mut b = vec![0u8; at + 2 * NODE];
        let mut put = |i: usize, v: u32| b[i..i + 4].copy_from_slice(&v.to_le_bytes());
        put(0, 6);
        put(12, 2);
        put(52, said);
        for (i, (number, bottom, x)) in [(40u32, 0xd_740a_0000u64, 1.5f32), (0x1_8007, 0xe_45a8_0000, -2.0)].iter().enumerate() {
            let node = at + i * NODE;
            put(node + 48, 0xff00_0000 | i as u32);
            put(node + 52, 100 + i as u32);
            put(node + 56, 0x4000_0008);
            put(node + 60, (*bottom >> 8) as u32);
            put(node + 4 * 19, x.to_bits());
            put(node + 4 * 28, *number);
        }
        Top { view: "s1+8".into(), address: 0xd_0000_0000, bytes: b, pages: [1, 1] }
    }

    /// [`top`] with a root: a box node at byte 64 over a box node at byte
    /// 128 that has the two instances (and a triangle, and itself).
    fn rooted(at: usize) -> Top {
        let mut t = top(at, 0);
        let mut put = |i: usize, v: u32| t.bytes[i..i + 4].copy_from_slice(&v.to_le_bytes());
        put(48, 1 << 3 | 4);
        for (i, child) in [2 << 3 | 5, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff].iter().enumerate() {
            put(64 + 4 * i, *child);
        }
        let node = |byte: usize, kind: u32| (byte as u32 / 64) << 3 | kind;
        for (i, child) in [node(at + NODE, 6), node(at, 6), node(128, 5), node(192, 2)].iter().enumerate() {
            put(128 + 4 * i, *child);
        }
        t
    }

    #[test]
    fn instances_are_found_from_the_header() {
        let found = instances(&top(256, 256), 3).unwrap();
        assert_eq!(found.by, "header");
        let found = found.all;
        assert_eq!(found.len(), 2);
        assert_eq!(
            found[0],
            Instance {
                top: 3,
                offset: 256,
                number: 40,
                words: [0xff00_0000, 100, 0x4000_0008],
                bottom: 0xd_740a_0000,
                place: [1.5, 0.0, 0.0],
                inverse: [0.0; 3],
            }
        );
        assert_eq!((found[1].number, found[1].bottom, found[1].offset), (0x8007, 0xe_45a8_0000, 384));
        // The place counted in nodes.
        assert_eq!(instances(&top(256, 4), 0).unwrap().all.len(), 2);
        // From the root, whatever the header says of their place: the same
        // two, in the order of their places.
        let walked = instances(&rooted(256), 3).unwrap();
        assert_eq!((walked.by, &walked.all), ("walk", &found));
        // A root that leads to a node that is no instance is not believed:
        // the header's place is.
        let mut t = rooted(256);
        t.bytes[128..144].copy_from_slice(&[3 << 3 | 6, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
        t.bytes[52..56].copy_from_slice(&256u32.to_le_bytes());
        assert_eq!(instances(&t, 3).unwrap(), Found { by: "header", all: found.clone() });
        // Nodes that are not instances, a place past what was read, no
        // structure, a bottom level.
        assert!(instances(&top(256, 192), 0).unwrap_err().contains("name a bottom level"));
        assert!(instances(&top(256, 512), 0).unwrap_err().contains("end past"));
        let mut t = top(256, 256);
        t.bytes[0] = 0;
        assert!(instances(&t, 0).unwrap_err().contains("not version 6"));
        t.bytes[0] = 6;
        t.bytes[3] = 0x80;
        assert!(instances(&t, 0).unwrap_err().contains("bottom level"));
        t.bytes.truncate(32);
        assert!(instances(&t, 0).is_err());
    }

    #[test]
    fn a_structures_state_and_size() {
        assert_eq!(state(0), "zero");
        assert_eq!(state(6), "plain");
        assert_eq!(state(0x8002_0006), "bottom+rehydrated");
        assert_eq!(state(0x8104_0006), "bottom+packed+compacted");
        assert_eq!(state(0x8010_0006), "bottom+0x10");
        assert_eq!(state(0x1234_5678), "not-a-structure(0x12345678)");
        let mut h = [0u32; 16];
        assert_eq!(bytes_of(Some(&h)), 64);
        (h[0], h[1]) = (0x8000_0006, 99);
        assert_eq!(bytes_of(Some(&h)), 6400);
        assert_eq!(bytes_of(None), 64);
        let t = top(256, 256);
        assert_eq!(header(&t.bytes).map(|h| (h[0], h[3], h[13])), Some((6, 2, 256)));
        assert_eq!(header(&t.bytes[..63]), None);
    }

    #[test]
    fn the_files_text() {
        let hits = bytes(&[record(0x4100, 40, 1, 10, 1), record(0x4100, 40, 1, 12, 1), record(0x2e66, 7, 0, 3, 1), record(0x4100, 99, 2, 3, 0)]);
        let light: Vec<u8> = [0u32, 256 | 16 << 27, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut t = tally(&hits, Some(&light));
        let (a, bad) = (top(256, 256), top(256, 192));
        let found = [instances(&a, 0), instances(&bad, 1)];
        let tops: Vec<(Top, Result<Found, String>)> = [a, bad].into_iter().zip(found).collect();
        let mut header = [0u32; 16];
        (header[0], header[1], header[3], header[4]) = (0x8002_0006, 1023, 300, 1.0f32.to_bits());
        let bottoms: HashMap<u64, Bottom> = [
            (0xd_740a_0000, Bottom { header: Some(header), pages: [2, 1, 1], packed: Some((0x10000, 2890)) }),
            (0xe_45a8_0000, Bottom { header: None, pages: [1, 0, 0], packed: None }),
        ]
        .into();
        let text = text(2900, &["hits a.bin".into()], &mut t, &tops, &bottoms);
        let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines[0], "source hits a.bin");
        assert_eq!(lines[1], "rays slots=4 empty=0 miss=0 hit=4 near=0.2500 dark=0.7500 light=read");
        assert_eq!(lines[2], "marks high-bits=0x8 without-geometry=0 with-geometry=1");
        assert_eq!(lines[3], "marks high-bits=0xa without-geometry=0 with-geometry=3");
        assert!(lines[4].starts_with("top k=0 view=s1+8 address=0xd00000000 bytes=0x200 pages=1 held=1 state=plain header=6,0,0,2,"));
        assert!(lines[4].ends_with(" instances=2 found-by=header"));
        assert!(lines[5].contains("instances=not-found why=\"under the root 0x0 0 of 0 instance nodes name a bottom level in title memory; from 0xc0 only 0 of 2 nodes"));
        // The object with most hits first, with its node and its bottom
        // level; the half of its hits that is black.
        assert_eq!(
            lines[6],
            "object table=1 instance=40 geometry=1 hits=2 share=0.50000 near=0.0000 distance=2.500 light=0.106300 median=0.212600 dark=0.5000 \
             example=0 top=s1+8 tops=1 node=0x100 id=0xff000000 shift=0x64 root=0x40000008 place=1.50,0.00,0.00 inverse=0.00,0.00,0.00 \
             bottom=0xd740a0000 header=0x80020006 state=bottom+rehydrated nodes=1023 elements=300 box=1.00,0.00,0.00,0.00,0.00,0.00 \
             pages=2 held=1 arena=1 packed=0x10000@2890"
        );
        // The number is compared on 15 bits: node 0x8007 is instance 7. Its
        // bottom level has no page.
        assert!(lines[7].starts_with("object table=0 instance=99 geometry=2 hits=1 ") || lines[7].starts_with("object table=1 instance=7 "));
        let seven = lines.iter().find(|l| l.contains(" instance=7 ")).unwrap();
        assert!(seven.contains(" near=1.0000 ") && seven.contains("bottom=0xe45a80000 header=no-page state=no-page"));
        assert!(seven.ends_with("pages=1 held=0 arena=0 packed=no"));
        let lost = lines.iter().find(|l| l.contains(" instance=99 ")).unwrap();
        assert!(lost.ends_with("top=none tops=0"));
    }
}
