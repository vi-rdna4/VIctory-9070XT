//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU (the
/// destinations of the copies at their place that flights writing `written`
/// keep out of title memory). With `fills` ([`fill_card`], where the
/// submission is prepared behind those flights): not a fill that the card
/// reads out of the copy's host copy instead ([`kept_fills`]). With
/// [`order_aware`]: not a step that stands ahead of every such copy whose
/// destination it reads. `count`: whether this is the one look of a
/// submission that the frame-rate line counts ([`ORDER`]).
pub(super) fn read_by(runs: &[&HostList], written: &[(usize, usize)], ranges: Vec<(usize, usize)>, fills: bool, count: bool) -> bool {
    let (read, spared) = read_by_left(runs, written, ranges, fills, |_, _| false);
    if count && order_aware() {
        if read {
            ORDER[1].fetch_add(1, Ordering::Relaxed);
        } else if spared {
            ORDER[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    read
}

/// [`read_by`], but for the copies and fills that `taken` names (their list
/// by address, their place in it): those are done on the card in front of the
/// lists ([`card_steps`]) and read nothing on the CPU. With the answer, and
/// only with [`order_aware`]: whether a step that the rule without it waits
/// for was let go on for its place ([`read_in_order`]).
fn read_by_left(
    runs: &[&HostList],
    written: &[(usize, usize)],
    mut ranges: Vec<(usize, usize)>,
    fills: bool,
    taken: impl Fn(usize, usize) -> bool,
) -> (bool, bool) {
    join_ranges(&mut ranges, []);
    let carded = if fills { carded_steps(&kept_fills(runs, written)) } else { Vec::new() };
    let order = order_aware();
    // With `order`: the steps that read one of `ranges` or keep a
    // destination out of title memory, in the submission's order.
    let mut steps: Vec<InOrder> = Vec::new();
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            // What it reads on the CPU.
            let read: Option<(usize, usize)> = match step {
                Step::Fill(..) if !carded.is_empty() && carded.contains(&(at, i)) => None,
                Step::Copy(..) | Step::Fill(..) if taken(at, i) => None,
                &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => Some((src, src + len)),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    Some((at, at + len))
                }
                &Step::Plane((at, len), _) => Some((at, at.saturating_add(len))),
                Step::Host(_, (from, to)) => Some((*from, *to)),
                Step::Placed(p) if p.from.is_some() => Some((p.src, p.src + p.len)),
                _ => None,
            };
            let read = read.filter(|r| touches(&ranges, r.0, r.1));
            if !order {
                if read.is_some() {
                    return (true, false);
                }
                continue;
            }
            let kept = match step {
                Step::Placed(p) if !matches!(p.waits(written), Waits::No) => Some((p.dst, p.dst + p.len)),
                _ => None,
            };
            if read.is_some() || kept.is_some() {
                steps.push((read, kept));
            }
        }
    }
    if !order {
        return (false, false);
    }
    read_in_order(&steps, written)
}

/// Whether a step that reads the destination of a copy at its place on the
/// CPU waits for flights only where it stands behind that copy
/// (`VICTORY_PLACED_ORDER_AWARE=1`; off by default, and then [`read_by`] is
/// as it was: any step of the submission that reads such a destination
/// waits, wherever it stands).
///
/// Why a step ahead of the copy need not wait. What the wait gives: the
/// flights land, then the steps are done in their order, so the step reads
/// title memory before the copy behind it is done there: the bytes of before
/// the copy, as the landing left them. Without the wait the step reads title
/// memory now, and the copy is not done there either (it is kept out). The
/// two are the same bytes if no flight puts anything into them when it
/// lands, that is if `written` does not meet what the step reads: so a step
/// whose bytes flights may write waits as before, also where
/// `VICTORY_FILL_TITLE` let it go on (`blocked_with` stops such a read by
/// itself, but for that setting; nothing is taken from what it stops). What
/// the submission's own steps ahead of it put into title memory is there
/// either way, in their order: a title copy, a copy at its place that
/// nothing keeps out; and a copy at its place ahead of it that is kept out
/// and writes its bytes makes it wait, as ever. (A step of ours that may
/// write anywhere stops the whole submission before this is asked.)
///
/// Only the wait is decided by this: what the CPU and the card do with the
/// steps is the same with it and without it.
pub(super) fn order_aware() -> bool {
    ORDER_AWARE.load(Ordering::Relaxed)
}

/// What [`order_aware`] says, for a whole submission ([`fill_card_latch`]).
static ORDER_AWARE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since the last frame-rate line, with [`order_aware`], of the one counted
/// look a submission ([`read_by`]): waits not taken, every step that reads a
/// copy kept out of title memory standing ahead of it; and waits taken still.
static ORDER: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A step, as [`read_in_order`] sees it: the title memory it reads on the
/// CPU (from, to) if that meets the destination of a copy at its place kept
/// out of title memory, anywhere in the submission; and the destination it
/// keeps out itself, if it is such a copy.
type InOrder = (Option<(usize, usize)>, Option<(usize, usize)>);

/// With [`order_aware`], for the `steps` of a submission in their order and
/// flights that may write `written` (in order, joined): whether one of them
/// waits (it reads a destination kept out by a copy ahead of it, or bytes
/// that flights may write), and whether one ahead of that was let go on.
fn read_in_order(steps: &[InOrder], written: &[(usize, usize)]) -> (bool, bool) {
    // The destinations kept out so far.
    let mut ahead: Vec<(usize, usize)> = Vec::new();
    let mut spared = false;
    for &(read, kept) in steps {
        if let Some((from, to)) = read {
            if ahead.iter().any(|r| from < r.1 && r.0 < to) || touches(written, from, to) {
                return (true, spared);
            }
            spared = true;
        }
        // (Behind its own read: a copy does not read what it writes.)
        ahead.extend(kept);
    }
    (false, spared)
}

/// Whether a fill of upload memory that reads the destination of a copy at
/// its place, behind that copy, is left to the card where flights keep the
/// copy out of title memory (`VICTORY_PLACED_FILL_CARD=1`; off by default,
/// and then nothing here is asked).
///
/// The title copies some hundred bytes of its ring of constants (in its 174
/// MB heap, which nearly every flight declares written as a whole) into a
/// small buffer of their own, and the draws behind the copy read that buffer
/// as a constant buffer of a descriptor table. The copy is done at its place
/// in the list, out of the heap's host copy; title memory is not given it
/// (the source is not there yet). The constant buffer was a fill: the CPU
/// reads title memory when the list is submitted, so it stood until the
/// flights had landed: 0.8 to 1 wait a frame, 28 ms of the submitting thread
/// (run283, `place::read_by` behind more than nine tenths of the wait).
///
/// What is done instead: the fill is left out, and its descriptor slot (the
/// fill's alone, [`card_steps::FillTo::Slot`]) is made to show the copy's
/// host copy at the fill's bytes. No command is added: the draw reads the
/// host copy where it stands in its list, behind the copy, as every draw
/// that reads a buffer view of that buffer does.
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait nothing in the air writes the copy's source or destination, so the
/// copy is done in title memory at its step, and the fill behind it reads
/// there the bytes the copy put: every byte it reads is one of them
/// ([`fill_from`]: all inside the one copy, which stands ahead of it, and no
/// other step of the submission writes any of them: no other copy, at its
/// place or in title memory, no step of ours that runs, and no declared
/// shader write but the copy's own). On the card the host copy holds the
/// same bytes from the copy's place in the list on: that it does is what
/// the copy at its place already stands on (see the file), and nothing of
/// the submission writes them again, ahead of the draw or behind it.
///
/// Left to the wait as before: a fill without a slot of its own (a root
/// view's, a texture upload's), bytes a constant view cannot show where
/// they lie in the host copy ([`fits`]), and any other step that reads the
/// destination on the CPU.
pub(super) fn fill_card() -> bool {
    FILL_CARD.load(Ordering::Relaxed)
}

/// What [`fill_card`] says, for a whole submission.
static FILL_CARD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// With [`fill_card`]: whether a fill whose bytes several copies at their
/// place write between them is left to the card too
/// (`VICTORY_PLACED_FILL_MULTI=1`; off by default, and then a fill is of one
/// copy or waits, as before). After run284: nine fills a frame read on the
/// card, 2.4 still waiting as "not of one copy ahead of them alone".
///
/// The rule ([`fill_from`]): every copy at its place that writes one of the
/// fill's bytes stands ahead of the fill and writes the same host copy; the
/// copies cover every byte the fill reads; nothing else of the submission
/// writes one of them. Whether flights keep a copy out of title memory does
/// not count past the first (one at least is kept out, else the CPU fills as
/// ever): the list copies into the host copy either way.
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait every one of these copies is done in title memory at its step, in
/// the order of the steps, and the fill behind them reads, for each byte,
/// what the last copy that writes it put. On the card the same copies run in
/// the same order (the lists', and the submission's from list to list) into
/// the one host copy, so behind the last of them it holds, for each byte,
/// what the last copy that writes it put; the draw stands behind the fill's
/// step, so behind them all, and nothing of the submission writes these
/// bytes again. No byte is left that no copy wrote: such a byte would be
/// title memory's own, and nothing here brings the host copy up to date
/// there (the fill waits: [`Stays::Partly`]).
///
/// The answer must not depend on which copies are kept out, past "one is":
/// the wait is decided with what flights wrote then ([`read_by`]) and the
/// slots are pointed with what they write when the steps are done
/// ([`fills_on_card`]), which may be less. A fill that was not waited for is
/// then still read on the card, or reads no copy kept out at all and is the
/// CPU's, every copy being in title memory.
pub(super) fn fill_multi() -> bool {
    FILL_MULTI.load(Ordering::Relaxed)
}

/// What [`fill_multi`] says, for a whole submission.
static FILL_MULTI: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether steps are not given to the card in front of a submission
/// ([`card_steps`]) where that would leave a copy at its place read on the CPU
/// with bytes that are not there yet (`VICTORY_PLACED_STALE_FIX=1`; off by
/// default, and then nothing here is asked).
///
/// The hole. Where [`card_steps`] takes steps of a submission, the wait for
/// flights is not looked at any more (`late_blocked` is not called). Its plan
/// sees a copy at its place only as something in the way of what it takes;
/// it does not ask [`Placed::waits`]. So in such a submission:
///
/// - a copy at its place that takes its source on the CPU, out of memory
///   flights may write ([`Waits::Yes`]), is given the bytes of before their
///   landing, and the list copies those;
/// - a step left on the CPU (a fill or copy that was not asked for, a
///   texture, a movie plane, host work, another copy's source) that reads the
///   destination of a copy kept out of title memory ([`Waits::ForReaders`])
///   reads what was there before the copy.
///
/// With the switch such a submission is refused by [`card_steps`]
/// ([`left_stale`]) and so takes the old wait, which was always right: every
/// step on the CPU, behind the flights. Fills that the card reads out of the
/// copy's host copy ([`fill_card`]) are no readers, as in [`read_by`].
pub(super) fn stale_fix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_STALE_FIX").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`stale_fix`]: submissions refused to
/// [`card_steps`] for a copy at its place that takes its source on the CPU,
/// and for a step left on the CPU that reads a copy kept out of title memory.
static STALE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`stale_fix`], before [`card_steps`] gives steps of `runs` to the
/// card, flights in the air writing `written`: whether a copy at its place
/// would be read on the CPU with bytes that are not there yet (see
/// [`stale_fix`]). `taken`: the copies and fills the card would do (their
/// list by address, their place in it).
pub(super) fn left_stale(runs: &[&HostList], written: &[(usize, usize)], taken: impl Fn(usize, usize) -> bool) -> bool {
    let mut placed: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            let Step::Placed(p) = step else {
                continue;
            };
            match p.waits(written) {
                Waits::No => {}
                Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                Waits::Yes => {
                    STALE[0].fetch_add(1, Ordering::Relaxed);
                    return true;
                }
            }
        }
    }
    let stale = !placed.is_empty() && read_by_left(runs, written, placed, fill_card(), taken).0;
    if stale {
        STALE[1].fetch_add(1, Ordering::Relaxed);
    }
    stale
}

/// At the beginning of a submission, under its lock: what the setting is for
/// all of it (the variable at launch, or what the file of `VICTORY_LIVE_FILE`
/// says now: `crate::live`). Asked once, so that the wait that is not taken
/// and the fill that is left out go by the same answer.
pub(super) fn fill_card_latch() {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = match crate::live::value(const { crate::live::index("VICTORY_PLACED_FILL_CARD") }) {
        Some(live) => live != 0,
        None => *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILL_CARD").is_some_and(|v| v == "1")),
    };
    FILL_CARD.store(on, Ordering::Relaxed);
    // (`VICTORY_PLACED_FILL_MULTI`: the same way, and nothing without the
    // first.)
    static MULTI: OnceLock<bool> = OnceLock::new();
    let multi = match crate::live::value(const { crate::live::index("VICTORY_PLACED_FILL_MULTI") }) {
        Some(live) => live != 0,
        None => *MULTI.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILL_MULTI").is_some_and(|v| v == "1")),
    };
    FILL_MULTI.store(on && multi, Ordering::Relaxed);
    // (`VICTORY_PLACED_ORDER_AWARE`: the same way, with or without the
    // other two.)
    static ORDERED: OnceLock<bool> = OnceLock::new();
    let ordered = match crate::live::value(const { crate::live::index("VICTORY_PLACED_ORDER_AWARE") }) {
        Some(live) => live != 0,
        None => *ORDERED.get_or_init(|| std::env::var_os("VICTORY_PLACED_ORDER_AWARE").is_some_and(|v| v == "1")),
    };
    ORDER_AWARE.store(ordered, Ordering::Relaxed);
}

/// Since the last frame-rate line, with [`fill_card`]: fills left to the
/// card; fills that waited for flights, by why ([`Stays::place`], 1 to 7);
/// and, of the fills left to the card, those of several copies
/// ([`fill_multi`]).
static FILLS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// A step of a submission, as [`fill_from`] sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// A copy at its place: its destination, the host copy of it (by
    /// address), and whether flights keep it out of title memory.
    Placed { dst: usize, len: usize, shadow: usize, kept: bool },
    /// A title buffer copy done in title memory: its destination.
    Copy { dst: usize, len: usize },
    /// A fill of upload memory: what it reads, and whether a descriptor slot
    /// of its own shows its memory.
    Fill { src: usize, len: usize, slot: bool },
    /// Shaders are declared to write a host copy (by address).
    Shader { at: usize, len: usize, shadow: usize },
    /// A step of ours that may write title memory anywhere.
    Run,
    /// Anything that writes no title memory and no host copy.
    Other,
}

/// Why a fill that reads a copy kept out of title memory waits for flights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stays {
    /// Its memory is not shown by a descriptor slot of its own.
    NoSlot,
    /// A constant view cannot show its bytes where they lie in the host copy.
    Place,
    /// A copy at its place behind it writes bytes it reads (the draws that
    /// read its slot may stand behind that copy or ahead of it).
    Behind,
    /// Several copies at their place ahead of it write its bytes between
    /// them, and nothing else is in the way: [`fill_multi`] reads them on
    /// the card.
    Several,
    /// It reads bytes that no copy at its place ahead of it writes: title
    /// memory's own, which the host copy is not brought up to date with here.
    Partly,
    /// The copies that write its bytes write two host copies: no one view
    /// shows them all.
    Copies,
    /// Something else of the submission writes its bytes, or may: a copy
    /// done in title memory, a step of ours that runs, shaders (a declared
    /// write that is not a copy's own); or its list is named twice in the
    /// submission and the other time it cannot be read on the card.
    Other,
}

impl Stays {
    /// Its place in [`FILLS`].
    fn place(self) -> usize {
        match self {
            Stays::NoSlot => 1,
            Stays::Place => 2,
            Stays::Behind => 3,
            Stays::Several => 4,
            Stays::Partly => 5,
            Stays::Copies => 6,
            Stays::Other => 7,
        }
    }
}

/// For the fill at `i` of a submission's steps `seen`: the copies at their
/// place whose host copy holds, behind the last of them, every byte the fill
/// would read in title memory once nothing in the air kept a copy out of it:
/// the place of the last, and how many they are (more than one only with
/// `multi`, [`fill_multi`]). `None`: the fill reads no copy that is kept out,
/// and is done as ever.
///
/// Which copies are kept out counts for that `None` alone (see
/// [`fill_multi`]).
fn fill_from(seen: &[Seen], i: usize, multi: bool) -> Result<Option<(usize, usize)>, Stays> {
    let Some(&Seen::Fill { src, len, slot }) = seen.get(i) else {
        return Ok(None);
    };
    let read = (src, src + len);
    let meets = |at: usize, n: usize| n != 0 && len != 0 && at < read.1 && read.0 < at + n;
    if !seen.iter().any(|s| matches!(*s, Seen::Placed { dst, len, kept: true, .. } if meets(dst, len))) {
        return Ok(None);
    }
    // The copies at their place that write what it reads: their place, and
    // the host copy, the destination and the bytes.
    let mut copies: Vec<(usize, (usize, usize, usize))> = Vec::new();
    for (k, s) in seen.iter().enumerate() {
        match *s {
            Seen::Run => return Err(Stays::Other),
            Seen::Copy { dst, len } if meets(dst, len) => return Err(Stays::Other),
            Seen::Placed { dst, len, shadow, .. } if meets(dst, len) => copies.push((k, (shadow, dst, len))),
            _ => {}
        }
    }
    // The copies' own declared writes, and no other shader's.
    if seen.iter().any(|s| matches!(*s, Seen::Shader { at, len, shadow } if meets(at, len) && !copies.iter().any(|c| c.1 == (shadow, at, len)))) {
        return Err(Stays::Other);
    }
    // (One at least: the copy kept out that it reads.)
    let Some(&(last, (into, _, _))) = copies.last() else {
        return Err(Stays::Other);
    };
    if copies.iter().any(|&(k, _)| k > i) {
        return Err(Stays::Behind);
    }
    if copies.iter().any(|&(_, (shadow, _, _))| shadow != into) {
        return Err(Stays::Copies);
    }
    let mut covered: Vec<(usize, usize)> = Vec::new();
    join_ranges(&mut covered, copies.iter().map(|&(_, (_, dst, n))| (dst, dst + n)));
    if !covered.iter().any(|r| r.0 <= read.0 && read.1 <= r.1) {
        return Err(Stays::Partly);
    }
    if !slot {
        return Err(Stays::NoSlot);
    }
    if copies.len() > 1 && !multi {
        return Err(Stays::Several);
    }
    Ok(Some((last, copies.len())))
}

/// Whether a constant view can show `len` bytes at the card address `gpu`
/// of a buffer that has `room` bytes from there on: views begin at a
/// multiple of 256 bytes and are of one (as `descriptor::host::constant_at`
/// makes them, 64 KiB at most).
fn fits(gpu: u64, len: usize, room: u64) -> bool {
    const LARGEST: usize = 64 << 10;
    len != 0 && len <= LARGEST && gpu % 256 == 0 && (len as u64).next_multiple_of(256) <= room
}

/// What the card reads for a fill: the host copy, the title address, the
/// bytes, the fill's slot (title heap, slot), and how many copies at their
/// place wrote the bytes.
type FromCopy = (std::sync::Arc<Shadow>, usize, usize, (usize, u32), usize);

/// A fill that reads the destination of a copy at its place which flights
/// keep out of title memory: its list (by address) and its place in it, and
/// what the card reads instead, or why it waits.
struct KeptFill {
    list: usize,
    step: usize,
    how: Result<FromCopy, Stays>,
    /// Whether it waits by its place too ([`order_aware`]'s rule): a copy
    /// kept out ahead of it writes bytes it reads, or flights may.
    behind: bool,
}

/// Those of `runs`, with flights in the air that may write `written`.
fn kept_fills(runs: &[&HostList], written: &[(usize, usize)]) -> Vec<KeptFill> {
    let mut seen = Vec::new();
    // Which step each is: its list by address, its place in it. (One
    // list's lock at a time: a submission may name a list twice.)
    let mut steps = Vec::new();
    let mut kept: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            seen.push(match step {
                Step::Placed(p) => {
                    let keeps = !matches!(p.waits(written), Waits::No);
                    if keeps {
                        kept.push((p.dst, p.dst + p.len));
                    }
                    Seen::Placed {
                        dst: p.dst,
                        len: p.len,
                        shadow: std::sync::Arc::as_ptr(&p.shadow) as usize,
                        kept: keeps,
                    }
                }
                &Step::Copy(dst, _, len) => Seen::Copy { dst, len },
                Step::Fill(_, src, len, to) => Seen::Fill {
                    src: *src,
                    len: *len,
                    slot: matches!(to, Some(card_steps::FillTo::Slot(..))),
                },
                Step::GpuWrite(shadow, at, len) => Seen::Shader {
                    at: *at,
                    len: *len,
                    shadow: std::sync::Arc::as_ptr(shadow) as usize,
                },
                Step::Run(_) => Seen::Run,
                _ => Seen::Other,
            });
            steps.push((at, i));
        }
    }
    if kept.is_empty() {
        return Vec::new();
    }
    join_ranges(&mut kept, []);
    let multi = fill_multi();
    let step_of = |(at, i): (usize, usize)| runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == at).map(|l| (l, i));
    let mut out = Vec::new();
    for (i, s) in seen.iter().enumerate() {
        let &Seen::Fill { src, len, .. } = s else {
            continue;
        };
        if !touches(&kept, src, src + len) {
            continue;
        }
        let how = match fill_from(&seen, i, multi) {
            Ok(None) => continue,
            Err(why) => Err(why),
            // (The last of the copies: they all write the one host copy.)
            Ok(Some((place, copies))) => {
                let shadow = step_of(steps[place]).and_then(|(list, k)| match list.deferred().copies.get(k) {
                    Some(Step::Placed(p)) => Some(p.shadow.clone()),
                    _ => None,
                });
                let slot = step_of(steps[i]).and_then(|(list, k)| match list.deferred().copies.get(k) {
                    Some(Step::Fill(_, _, _, Some(card_steps::FillTo::Slot(heap, index)))) => Some((*heap, *index)),
                    _ => None,
                });
                match (shadow, slot) {
                    (Some(shadow), Some(slot)) => {
                        // (Its last byte too: of several copies none holds
                        // all of it.)
                        let inside = !shadow.in_place()
                            && shadow.offset_in(src as u64).is_some()
                            && shadow.offset_in((src + len - 1) as u64).is_some();
                        let offset = if inside { shadow.offset(src as u64) } else { 0 };
                        // SAFETY: a live buffer.
                        let gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() } + offset;
                        match inside && fits(gpu, len, shadow.width().saturating_sub(offset)) {
                            true => Ok((shadow, src, len, slot, copies)),
                            false => Err(Stays::Place),
                        }
                    }
                    _ => Err(Stays::Other),
                }
            }
        };
        let meets = |at: usize, n: usize| n != 0 && len != 0 && at < src + len && src < at + n;
        let behind = touches(written, src, src + len)
            || seen[..i].iter().any(|s| matches!(*s, Seen::Placed { dst, len, kept: true, .. } if meets(dst, len)));
        out.push(KeptFill {
            list: steps[i].0,
            step: steps[i].1,
            how,
            behind,
        });
    }
    out
}

/// The steps of `fills` that the card reads (their list by address, their
/// place in it). A list that a submission names twice has each step twice:
/// only if both can be.
fn carded_steps(fills: &[KeptFill]) -> Vec<(usize, usize)> {
    let waits = |f: &KeptFill| fills.iter().any(|g| (g.list, g.step) == (f.list, f.step) && g.how.is_err());
    fills.iter().filter(|f| !waits(f)).map(|f| (f.list, f.step)).collect()
}

/// With [`fill_card`], where `runs` are about to wait for the flights that
/// write `written` because a step reads a copy at its place: the fills among
/// those steps are counted for the frame-rate line, by why they wait.
pub(super) fn fills_stayed(runs: &[&HostList], written: &[(usize, usize)]) {
    if !fill_card() {
        return;
    }
    let fills = kept_fills(runs, written);
    let carded = carded_steps(&fills);
    let order = order_aware();
    for f in &fills {
        // (Not what the wait is for: it stands ahead of the copies it reads.)
        if order && !f.behind {
            continue;
        }
        let why = match &f.how {
            Err(why) => why.place(),
            // (The other time its list is named it cannot be.)
            Ok(_) if !carded.contains(&(f.list, f.step)) => Stays::Other.place(),
            Ok(_) => continue,
        };
        FILLS[why].fetch_add(1, Ordering::Relaxed);
    }
}

/// The fills of a submission that the card reads out of a host copy
/// ([`fill_card`]): the CPU leaves them out.
#[derive(Default)]
pub(super) struct Carded(Vec<(usize, usize)>);

impl Carded {
    /// Whether step `i` of `list` is one.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        !self.0.is_empty() && self.0.contains(&(std::ptr::from_ref(list) as usize, i))
    }
}

/// Under the submission lock, before the steps of `runs` are done, with
/// `air` what flights may write now (what the steps go by): the fills that
/// read a copy at its place which `air` keeps out of title memory, and can
/// be read on the card ([`fill_card`]), have their slots pointed at the
/// copy's host copy. Not those `taken` otherwise ([`card_steps`]).
pub(super) fn fills_on_card(runs: &[&HostList], air: &[(usize, usize)], taken: impl Fn(&HostList, usize) -> bool) -> Carded {
    if !fill_card() || air.is_empty() {
        return Carded::default();
    }
    // (Most submissions have no copy at its place.)
    let placed = |l: &&HostList| l.deferred().copies.iter().any(|s| matches!(s, Step::Placed(p) if !matches!(p.waits(air), Waits::No)));
    if !runs.iter().any(placed) {
        return Carded::default();
    }
    let fills = kept_fills(runs, air);
    let steps = carded_steps(&fills);
    let mut out = Vec::new();
    for f in &fills {
        let Ok((shadow, src, len, (heap, index), copies)) = &f.how else {
            continue;
        };
        let Some(list) = runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == f.list) else {
            continue;
        };
        if !steps.contains(&(f.list, f.step)) || out.contains(&(f.list, f.step)) || taken(list, f.step) {
            continue;
        }
        // SAFETY: a live buffer.
        let gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() } + shadow.offset(*src as u64);
        // (A heap that is gone: nothing can read the slot. The list holds
        // the host copy, by the copy's step; the slot holds its buffer.)
        crate::descriptor::constant_slot(*heap, *index, &shadow.buffer, gpu, *len as u32);
        FILLS[0].fetch_add(1, Ordering::Relaxed);
        if *copies > 1 {
            FILLS[8].fetch_add(1, Ordering::Relaxed);
        }
        out.push((f.list, f.step));
    }
    Carded(out)
}

/// For the frame-rate line.
pub(super) fn log_fills(frames: f64) {
    let n: Vec<f64> = FILLS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let stale: Vec<f64> = STALE.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if stale_fix() {
        tracing::info!(
            "submissions not given to the card in front of their lists, per frame (VICTORY_PLACED_STALE_FIX): {:.2} waited for \
             flights instead, where a copy at its place would have been read on the CPU with bytes not there yet ({:.2} for a copy \
             that takes its source on the CPU, {:.2} for a step left on the CPU that reads a copy kept out of title memory)",
            stale[0] + stale[1],
            stale[0],
            stale[1],
        );
    }
    let order: Vec<f64> = ORDER.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if order_aware() || order.iter().any(|n| *n != 0.0) {
        tracing::info!(
            "waits for flights not taken, per frame (VICTORY_PLACED_ORDER_AWARE): {:.2} where every step that reads on the CPU the \
             destination of a copy at its place kept out of title memory stands ahead of that copy and reads nothing flights may \
             write; {:.2} taken still, for a step behind such a copy or one that reads what flights may write",
            order[0],
            order[1],
        );
    }
    if !fill_card() && n.iter().all(|n| *n == 0.0) {
        return;
    }
    tracing::info!(
        "fills of upload memory that read a copy at its place kept out of title memory by flights, per frame \
         (VICTORY_PLACED_FILL_CARD, VICTORY_PLACED_FILL_MULTI {}): {:.2} read on the card out of the copy's host copy instead of \
         waiting ({:.2} of them out of several copies); {:.2} waited for flights ({:.2} without a descriptor slot of their own, \
         {:.2} where a constant view cannot show the host copy, {:.2} with a copy behind them that writes their bytes, {:.2} of \
         several copies ahead of them that VICTORY_PLACED_FILL_MULTI=1 reads on the card, {:.2} that read bytes no copy ahead of \
         them writes, {:.2} of copies into two host copies, {:.2} with another writer of their bytes in the submission)",
        if fill_multi() { "on" } else { "off" },
        n[0],
        n[8],
        n[1..8].iter().sum::<f64>(),
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
    );
}

/// Diagnostics: a pair [`read_by`] waits for: the copy at its place (the
/// host copy of its destination by number, start and bytes; whether the list
/// copies out of upload memory given the source's bytes at submission, else
/// out of the source's host copy; which of its sides flights may write) and
/// the kind of step that reads its destination on the CPU, behind the copy in
/// the submission or ahead of it.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Read {
    copy: (u64, u64, u64),
    upload: bool,
    air: &'static str,
    step: &'static str,
    behind: bool,
}

/// How often since the last frame-rate line; the waits counted for it (the
/// first pair of a submission) and their microseconds; the bytes copied, read
/// by the step, and both; the last places (the copy's destination, source and
/// bytes, the step's address and bytes).
#[cfg(feature = "diagnostics")]
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
struct Reads {
    n: u64,
    waits: u64,
    us: u64,
    copied: u64,
    read: u64,
    both: u64,
    last: [usize; 5],
}

#[cfg(feature = "diagnostics")]
static READS: Mutex<Option<std::collections::HashMap<Read, Reads>>> = Mutex::new(None);
/// The pair the wait that comes next is counted for.
#[cfg(feature = "diagnostics")]
static READ_NEXT: Mutex<Option<Read>> = Mutex::new(None);

/// Diagnostics: a kind of step that reads, as the pairs' line names it and
/// as the line of waits does.
#[cfg(feature = "diagnostics")]
macro_rules! reader {
    ($kind:literal) => {
        ($kind, concat!("the destination of a buffer copy at its place, not in title memory yet (place::read_by), read by ", $kind))
    };
}
#[cfg(feature = "diagnostics")]
type Reader = (&'static str, &'static str);
#[cfg(feature = "diagnostics")]
const READ_COPY: Reader = reader!("a buffer copy's source");
#[cfg(feature = "diagnostics")]
const READ_FILL: Reader = reader!("a fill of upload memory");
/// (Flights may write what these two read, and they were let go on:
/// `fill_is_titles`.)
#[cfg(feature = "diagnostics")]
const READ_COPY_TITLES: Reader = reader!("a buffer copy's source taken for the title's own bytes (VICTORY_FILL_TITLE)");
#[cfg(feature = "diagnostics")]
const READ_FILL_TITLES: Reader = reader!("a fill of upload memory taken for the title's own bytes (VICTORY_FILL_TITLE)");
#[cfg(feature = "diagnostics")]
const READ_TEXTURE: Reader = reader!("a texture");
#[cfg(feature = "diagnostics")]
const READ_PLANE: Reader = reader!("a movie plane");
#[cfg(feature = "diagnostics")]
const READ_HOST: Reader = reader!("host work of ours that reads title memory");
#[cfg(feature = "diagnostics")]
const READ_PLACED: Reader = reader!("another copy at its place, its source taken on the CPU at submission");

/// Diagnostics: a copy at its place whose readers are waited for: its place
/// among the submission's steps, the host copy of its destination, whether
/// it copies out of upload memory, the sides flights may write, and its
/// destination, source and bytes.
#[cfg(feature = "diagnostics")]
type ReadCopy = (usize, (u64, u64, u64), bool, &'static str, usize, usize, usize);
/// Diagnostics: a step that [`read_by`] looks at: its place among the
/// submission's steps, its kind, and the title memory it reads (from, to).
#[cfg(feature = "diagnostics")]
type ReadStep = (usize, Reader, usize, usize);

/// Diagnostics: the pairs of `copies` and `steps` that [`read_by`] says yes
/// for (the same rule: the step's bytes meet the copy's destination), each
/// with its step's name in the line of waits and the last places.
#[cfg(feature = "diagnostics")]
fn read_pairs(copies: &[ReadCopy], steps: &[ReadStep]) -> Vec<(Read, &'static str, [usize; 5])> {
    let mut out = Vec::new();
    for &(at, (step, long), from, to) in steps {
        for &(place, copy, upload, air, dst, src, len) in copies {
            if from >= to || len == 0 || !(from < dst + len && dst < to) {
                continue;
            }
            let pair = Read {
                copy,
                upload,
                air,
                step,
                behind: at > place,
            };
            out.push((pair, long, [dst, src, len, from, to - from]));
        }
    }
    out
}

/// Diagnostics: nothing is named for the wait that comes next.
#[cfg(feature = "diagnostics")]
pub(super) fn read_forgotten() {
    *READ_NEXT.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Diagnostics, where [`read_by`] is about to make `runs` wait for the
/// flights that write `written`: counts every pair of a copy at its place and
/// a step that reads its destination on the CPU, and names the first for the
/// line of waits: what read (the kind, the address, the bytes), and an
/// address of the copy's that flights may write (to tell the declared write
/// it lies in). `None`, and nothing counted, where no pair is found.
#[cfg(feature = "diagnostics")]
pub(super) fn read_by_noted(written: &[(usize, usize)], runs: &[&HostList]) -> Option<(&'static str, usize, usize, usize)> {
    read_forgotten();
    let (mut copies, mut steps): (Vec<ReadCopy>, Vec<ReadStep>) = (Vec::new(), Vec::new());
    let mut place = 0;
    // (A read that flights may write was let go on, or it had been waited
    // for by itself: `blocked_by`.)
    let air = |from: usize, to: usize| touches(written, from, to);
    // (Fills the card reads are not readers: `read_by`.)
    let carded = if fill_card() { carded_steps(&kept_fills(runs, written)) } else { Vec::new() };
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            place += 1;
            match step {
                Step::Fill(..) if carded.contains(&(at, i)) => {}
                &Step::Copy(_, src, len) => {
                    steps.push((place, if air(src, src + len) { READ_COPY_TITLES } else { READ_COPY }, src, src + len));
                }
                &Step::Fill(_, src, len, _) => {
                    steps.push((place, if air(src, src + len) { READ_FILL_TITLES } else { READ_FILL }, src, src + len));
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    steps.push((place, READ_TEXTURE, at, at + len));
                }
                &Step::Plane((at, len), _) => steps.push((place, READ_PLANE, at, at.saturating_add(len))),
                Step::Host(_, (from, to)) => steps.push((place, READ_HOST, *from, *to)),
                Step::Placed(p) => {
                    if p.from.is_some() {
                        steps.push((place, READ_PLACED, p.src, p.src + p.len));
                    }
                    if matches!(p.waits(written), Waits::ForReaders) {
                        let sides = match (air(p.src, p.src + p.len), air(p.dst, p.dst + p.len)) {
                            (true, true) => "source and destination",
                            (true, false) => "source",
                            _ => "destination",
                        };
                        let (start, bytes) = p.shadow.span();
                        copies.push((place, (p.shadow.id(), start, bytes), p.from.is_some(), sides, p.dst, p.src, p.len));
                    }
                }
                _ => {}
            }
        }
    }
    let mut pairs = read_pairs(&copies, &steps);
    // (A step ahead of the copy is no reader of it, unless flights may write
    // what it reads: `read_in_order`.)
    if order_aware() {
        pairs.retain(|&(pair, _, [_, _, _, at, len])| pair.behind || touches(written, at, at + len));
    }
    let &(first, long, [dst, src, _, at, len]) = pairs.first()?;
    let mut all = READS.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(Default::default);
    for (pair, _, last) in pairs {
        let [dst, _, copied, at, read] = last;
        let both = (dst + copied).min(at + read).saturating_sub(dst.max(at));
        let e = all.entry(pair).or_default();
        e.n += 1;
        e.copied += copied as u64;
        e.read += read as u64;
        e.both += both as u64;
        e.last = last;
    }
    *READ_NEXT.lock().unwrap_or_else(|e| e.into_inner()) = Some(first);
    Some((long, at, len, if first.air == "destination" { dst } else { src }))
}

/// Diagnostics: the wait for what [`read_by_noted`] last named took `us`.
#[cfg(feature = "diagnostics")]
pub(super) fn read_waited(us: u64) {
    let Some(pair) = READ_NEXT.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let mut all = READS.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(pair).or_default();
    e.waits += 1;
    e.us += us;
}

/// Diagnostics, for the frame-rate line: the five pairs met most often.
#[cfg(feature = "diagnostics")]
pub(super) fn log_reads(frames: f64) {
    let all = READS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(pair, e)| (std::cmp::Reverse(e.n), std::cmp::Reverse(e.us), pair.copy, pair.step));
    for (pair, e) in all.into_iter().take(5) {
        let each = |bytes: u64| bytes / e.n.max(1);
        let [dst, src, len, at, read] = e.last;
        tracing::info!(
            "copies at their place whose destination is read on the CPU before flights landed (place::read_by), per frame: {:.2} \
             times, {:.1} ms in {:.2} waits: a copy of {:#x} bytes (last {src:#x} to {dst:#x}+{len:#x}) into host copy #{} of \
             {:#x}+{:#x}{}, out of {}, flights may write its {}; read {} by {}: {:#x} bytes (last {at:#x}+{read:#x}), {:#x} of them \
             the copy's",
            e.n as f64 / frames,
            e.us as f64 / 1e3 / frames,
            e.waits as f64 / frames,
            each(e.copied),
            pair.copy.0,
            pair.copy.1,
            pair.copy.2,
            // (Where it lies changes from run to run; its size does not.)
            if pair.copy.2 == 0x0ae0_0000 { " (the title's 174 MB heap)" } else { "" },
            if pair.upload { "upload memory given the source's bytes at submission" } else { "the source's host copy" },
            pair.air,
            if pair.behind { "behind it" } else { "ahead of it" },
            pair.step,
            each(e.read),
            each(e.both),
        );
    }
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    let enhanced = *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    });
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64)
        .filter(|s| owned(s.written(), s.in_place(), s.stores_kept(), by_address_sources()))
}

/// `VICTORY_BVH_SIZE_COPY=1` (off unless asked for; port of VIctory-NVIDIA
/// 1788f11, 28/11): a source that shaders store in by address without
/// declaring it (the ray-tracing structure builder's compacted sizes, which
/// the title copies from where the builder put them to its own structures in
/// the same list) is copied out of its host copy on the card at the copy's
/// place, as a declared one is. Off, such a source counts as the title's
/// CPU's, and the copy takes the bytes title memory has at submission: the
/// sizes from before the builder stored them (a compacted copy then too
/// small, writing over its neighbour: black patches).
pub(crate) fn by_address_sources() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BVH_SIZE_COPY").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_BVH_SIZE_COPY=1: the builder's compacted sizes reach the title's copies after the card stored them");
        }
        on
    })
}

/// Whether a source's host copy is the shaders' ([`shaders_own`]): written by
/// declared shader writes, or (`by_address`, [`by_address_sources`]) stored in
/// by address; never one that is title memory itself. Pure, for testing.
fn owned(written: bool, in_place: bool, stores_kept: bool, by_address: bool) -> bool {
    !in_place && (written || (by_address && stores_kept))
}

/// With [`by_address_sources`]: a copy of at most this many bytes out of a
/// buffer the builder stores in by address, into memory without a host copy,
/// goes behind the list ([`late_size_copy`]).
const LATE_MOST: usize = 64;

/// Copies [`late_size_copy`] put behind their list (in the log at powers of two).
static LATE_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_BVH_SIZE_COPY=1`: whether a copy that cannot be placed is one of
/// the builder's sizes into memory the card does not hold (the title's own
/// objects, which its CPU reads): then it is done when the list has run, as a
/// bottom-of-pipe write, from title memory, which by then has what the card
/// stored. Otherwise it stays at submission.
pub(crate) fn late_size_copy(dst: usize, src: usize, len: usize) -> bool {
    if !by_address_sources()
        || len > LATE_MOST
        || crate::shadow::peek(dst as u64, len as u64).is_some_and(|s| !s.in_place())
    {
        return false;
    }
    let late = match crate::shadow::peek(src as u64, len as u64) {
        // (A size the builder stored there comes back with the landing of its
        // list: `crate::memory::in_size_pages` names those pages.)
        None => crate::memory::in_size_pages(src as u64, len as u64),
        Some(s) => owned(s.written(), s.in_place(), s.stores_kept(), true),
    };
    if late {
        let n = LATE_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(n, "VICTORY_BVH_SIZE_COPY: small copies of the builder's sizes done when their list had run");
        }
    }
    late
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_for_all(host, &self.list) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        wait_for_all(host, &self.list);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        unsafe { wait_for_all(host, &self.list) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written();
        self.changed_something();
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer(len.next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn by_address_sources_are_the_shaders_only_when_asked() {
        // (written, in place, stores kept, switch)
        assert!(super::owned(true, false, false, false));
        assert!(!super::owned(true, true, false, false));
        assert!(!super::owned(false, false, true, false));
        assert!(super::owned(false, false, true, true));
        assert!(!super::owned(false, true, true, true));
        assert!(!super::owned(false, false, false, true));
    }

    use super::{InOrder, Seen, Stays, fill_from, fits, read_in_order};

    /// A step that reads `from..to`, which meets a destination kept out.
    fn reads(from: usize, to: usize) -> InOrder {
        (Some((from, to)), None)
    }

    /// A copy at its place kept out of title memory, to `from..to`.
    fn keeps(from: usize, to: usize) -> InOrder {
        (None, Some((from, to)))
    }

    /// `VICTORY_PLACED_ORDER_AWARE`: a step ahead of the copy whose
    /// destination it reads does not wait; one behind it does.
    #[test]
    fn a_step_ahead_of_the_copy_it_reads_does_not_wait() {
        // Flights write the copy's source, somewhere else.
        let written = [(0x10_0000, 0x20_0000)];
        // The fill, then the copy: no wait, and one was not taken.
        assert_eq!(read_in_order(&[reads(0x1000, 0x1230), keeps(0x1000, 0x1230)], &written), (false, true));
        // The copy, then the fill: the wait, as ever.
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230), reads(0x1000, 0x1230)], &written), (true, false));
        // One byte of it is enough, at either end.
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230), reads(0x122f, 0x2000)], &written), (true, false));
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230), reads(0x800, 0x1001)], &written), (true, false));
        // Fill, copy, fill: the second waits; the first was let go on.
        let steps = [reads(0x1000, 0x1230), keeps(0x1000, 0x1230), reads(0x1000, 0x1230)];
        assert_eq!(read_in_order(&steps, &written), (true, true));
        // Two copies: each step by the copies ahead of it alone.
        let steps = [keeps(0x1000, 0x1100), reads(0x2000, 0x2100), keeps(0x2000, 0x2100), reads(0x3000, 0x3100), keeps(0x3000, 0x3100)];
        assert_eq!(read_in_order(&steps, &written), (false, true));
        let steps = [keeps(0x1000, 0x1100), keeps(0x2000, 0x2100), reads(0x2000, 0x2100)];
        assert_eq!(read_in_order(&steps, &written), (true, false));
        // Nothing reads, nothing there.
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230)], &written), (false, false));
        assert_eq!(read_in_order(&[], &written), (false, false));
    }

    /// A step ahead of the copy waits still where flights may write what it
    /// reads: the landing would change those bytes under it.
    #[test]
    fn a_step_ahead_of_the_copy_waits_for_what_flights_write() {
        let steps = [reads(0x1000, 0x1230), keeps(0x1000, 0x1230)];
        // Flights write the destination, or a part of what is read.
        for written in [[(0x1000, 0x1230)], [(0x1200, 0x4000)], [(0, 0x1001)]] {
            assert_eq!(read_in_order(&steps, &written), (true, false), "{written:?}");
        }
        // Next to it: not.
        for written in [[(0x1230, 0x4000)], [(0, 0x1000)]] {
            assert_eq!(read_in_order(&steps, &written), (false, true), "{written:?}");
        }
        // Nothing in the air at all.
        assert_eq!(read_in_order(&steps, &[]), (false, true));
    }

    /// A copy at its place that takes its source on the CPU is a reader and
    /// a copy at once: it reads ahead of what it writes, and what stands
    /// behind it reads its destination.
    #[test]
    fn a_copy_that_reads_on_the_cpu_stands_ahead_of_itself() {
        let written = [(0x10_0000, 0x20_0000)];
        let both: InOrder = (Some((0x1000, 0x1100)), Some((0x1000, 0x1100)));
        assert_eq!(read_in_order(&[both], &written), (false, true));
        assert_eq!(read_in_order(&[both, both], &written), (true, true));
        // A chain: the second reads what the first keeps out.
        let chain: [InOrder; 2] = [(None, Some((0x1000, 0x1100))), (Some((0x1000, 0x1100)), Some((0x2000, 0x2100)))];
        assert_eq!(read_in_order(&chain, &written), (true, false));
    }

    fn placed(dst: usize, len: usize, kept: bool) -> Seen {
        Seen::Placed { dst, len, shadow: 7, kept }
    }

    /// A copy at its place, kept out of title memory, into the host copy
    /// `shadow`.
    fn placed_in(shadow: usize, dst: usize, len: usize) -> Seen {
        Seen::Placed { dst, len, shadow, kept: true }
    }

    fn fill(src: usize, len: usize) -> Seen {
        Seen::Fill { src, len, slot: true }
    }

    /// Without `VICTORY_PLACED_FILL_MULTI` and with it.
    fn both(seen: &[Seen], i: usize) -> [Result<Option<(usize, usize)>, Stays>; 2] {
        [fill_from(seen, i, false), fill_from(seen, i, true)]
    }

    /// The case of run283: 0x230 bytes of the title's ring copied at their
    /// place into a buffer of their own, and a constant buffer of a table
    /// filled from that buffer behind the copy. The same with the second
    /// switch and without it.
    #[test]
    fn a_fill_behind_the_copy_it_reads_is_left_to_the_card() {
        let own = Seen::Shader { at: 0x1000, len: 0x230, shadow: 7 };
        let seen = [Seen::Other, own, placed(0x1000, 0x230, true), Seen::Other, fill(0x1000, 0x230), fill(0x9000, 64)];
        assert_eq!(both(&seen, 4), [Ok(Some((2, 1))); 2]);
        // A part of the copy, and several fills of it.
        let seen = [placed(0x1000, 0x230, true), fill(0x1100, 0x130), fill(0x1000, 1), fill(0x1000, 0x230)];
        for i in [1, 2, 3] {
            assert_eq!(both(&seen, i), [Ok(Some((0, 1))); 2], "{i}");
        }
        // Each of its own copy.
        let seen = [placed(0x1000, 0x100, true), placed(0x1100, 0x100, true), fill(0x1100, 0x100), fill(0x1000, 0x100)];
        assert_eq!(both(&seen, 2), [Ok(Some((1, 1))); 2]);
        assert_eq!(both(&seen, 3), [Ok(Some((0, 1))); 2]);
    }

    /// What reads no copy that flights keep out of title memory is done as
    /// ever, and nothing but a fill is looked at.
    #[test]
    fn a_fill_that_reads_no_kept_copy_is_the_cpus() {
        let seen = [placed(0x1000, 0x230, false), fill(0x1000, 0x230), placed(0x2000, 0x100, true), fill(0x2100, 64), fill(0x1ff0, 16)];
        for i in [1, 3, 4, 0, 2, 9] {
            assert_eq!(both(&seen, i), [Ok(None); 2], "{i}");
        }
        // Nothing read.
        assert_eq!(both(&[placed(0x1000, 0x230, true), fill(0x1000, 0)], 1), [Ok(None); 2]);
    }

    /// One copy: bytes that are not all its own, a copy behind the fill, and
    /// anything else that writes them: the wait, as before, with the second
    /// switch too, and by its reason.
    #[test]
    fn a_fill_whose_bytes_something_else_writes_waits() {
        let kept = placed(0x1000, 0x230, true);
        let stays = |seen: &[Seen], i: usize, why: Stays| assert_eq!(both(seen, i), [Err(why); 2], "{seen:?}");
        // Ahead of the copy: it reads what was there before it.
        stays(&[fill(0x1000, 0x230), kept], 0, Stays::Behind);
        // Past the copy's end, before its beginning.
        stays(&[kept, fill(0x1000, 0x231)], 1, Stays::Partly);
        stays(&[kept, fill(0xfff, 2)], 1, Stays::Partly);
        // Another copy into the same bytes behind it.
        stays(&[kept, fill(0x1000, 0x230), placed(0x1200, 0x100, true)], 1, Stays::Behind);
        // A copy done in title memory, wherever it stands; a step that runs.
        stays(&[kept, Seen::Copy { dst: 0x1220, len: 0x100 }, fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Copy { dst: 0x800, len: 0x801 }], 1, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Run], 1, Stays::Other);
        // Shaders of the submission write the bytes: another host copy,
        // other bytes of the same one.
        stays(&[kept, Seen::Shader { at: 0x1000, len: 0x230, shadow: 8 }, fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Shader { at: 0x1000, len: 0x240, shadow: 7 }], 1, Stays::Other);
        // Apart from the fill's bytes none of that is in the way.
        let seen = [
            kept,
            Seen::Copy { dst: 0x1230, len: 0x100 },
            placed(0x800, 0x800, true),
            Seen::Shader { at: 0x1230, len: 8, shadow: 9 },
            fill(0x1000, 0x230),
        ];
        assert_eq!(both(&seen, 4), [Ok(Some((0, 1))); 2]);
    }

    /// Several copies ahead of the fill that write all of its bytes between
    /// them, into one host copy: the wait without the second switch (told
    /// apart: the switch would take it), the card with it: the last copy's
    /// place, and how many they are.
    #[test]
    fn a_fill_of_several_copies_ahead_is_left_to_the_card_with_the_second_switch() {
        let several = |seen: &[Seen], i: usize, last: usize, n: usize| {
            assert_eq!(both(seen, i), [Err(Stays::Several), Ok(Some((last, n)))], "{seen:?}");
        };
        // Side by side, in either order; a part of both.
        let (a, b) = (placed(0x1000, 0x100, true), placed(0x1100, 0x100, true));
        several(&[a, b, fill(0x1000, 0x200)], 2, 1, 2);
        several(&[b, Seen::Other, a, fill(0x1080, 0x100)], 3, 2, 2);
        // One over a part of the other.
        several(&[placed(0x1000, 0x180, true), Seen::Other, placed(0x1100, 0x130, true), fill(0x1040, 0x1c0)], 3, 2, 2);
        // The same bytes twice: on the card as in title memory the last
        // one's stand.
        let kept = placed(0x1000, 0x230, true);
        several(&[kept, kept, fill(0x1000, 0x230)], 2, 1, 2);
        several(&[kept, kept, kept, fill(0x1010, 0x20)], 3, 2, 3);
        // One of them is in title memory already (no flight writes its
        // source or destination): the list copies it into the host copy all
        // the same.
        several(&[placed(0x1000, 0x10, false), kept, fill(0x1000, 0x230)], 2, 1, 2);
        several(&[kept, placed(0x1000, 0x10, false), fill(0x1000, 0x230)], 2, 1, 2);
        // Their own declared writes are no other shader's.
        let seen = [
            Seen::Shader { at: 0x1000, len: 0x100, shadow: 7 },
            a,
            Seen::Shader { at: 0x1100, len: 0x100, shadow: 7 },
            b,
            fill(0x1000, 0x200),
        ];
        several(&seen, 4, 3, 2);
        // A buffer used twice (a copy, a draw, a copy, a draw): the second
        // fill reads the second copy on the card; the first waits, a copy
        // behind it writes its bytes.
        let seen = [kept, fill(0x1000, 0x230), kept, fill(0x1000, 0x230)];
        assert_eq!(both(&seen, 1), [Err(Stays::Behind); 2]);
        several(&seen, 3, 2, 2);
    }

    /// Several copies that do not hold every byte the fill reads on the
    /// card, in one host copy, behind them all: the wait, with the second
    /// switch too, and by its reason.
    #[test]
    fn a_fill_of_several_copies_waits_where_the_card_would_not_read_the_same() {
        let (a, b) = (placed(0x1000, 0x100, true), placed(0x1100, 0x100, true));
        let stays = |seen: &[Seen], i: usize, why: Stays| assert_eq!(both(seen, i), [Err(why); 2], "{seen:?}");
        // Bytes between the copies that neither writes (blocks of 0xd0 at
        // every 0x100); past the last one's end; before the first.
        stays(&[placed(0x1000, 0xd0, true), placed(0x1100, 0xd0, true), fill(0x1000, 0x1d0)], 2, Stays::Partly);
        stays(&[a, b, fill(0x1000, 0x201)], 2, Stays::Partly);
        stays(&[a, b, fill(0xfff, 0x200)], 2, Stays::Partly);
        // Into two host copies: no one view shows both.
        stays(&[placed_in(7, 0x1000, 0x100), placed_in(8, 0x1100, 0x100), fill(0x1000, 0x200)], 2, Stays::Copies);
        // One of them behind the fill.
        stays(&[a, fill(0x1000, 0x200), b], 1, Stays::Behind);
        // Another writer of the bytes: a copy in title memory, a step that
        // runs, shaders (a declared write that is neither copy's own).
        stays(&[a, b, Seen::Copy { dst: 0x11f0, len: 0x20 }, fill(0x1000, 0x200)], 3, Stays::Other);
        stays(&[a, b, fill(0x1000, 0x200), Seen::Run], 2, Stays::Other);
        stays(&[a, b, Seen::Shader { at: 0x1000, len: 0x200, shadow: 7 }, fill(0x1000, 0x200)], 3, Stays::Other);
        // No slot of its own.
        stays(&[a, b, Seen::Fill { src: 0x1000, len: 0x200, slot: false }], 2, Stays::NoSlot);
    }

    /// The wait is decided with what flights write then, the slots are
    /// pointed with what they write when the steps are done, which may be
    /// less: a fill that was not waited for is still read on the card, or
    /// reads no copy kept out at all (every copy is in title memory, and the
    /// CPU fills).
    #[test]
    fn which_copies_are_kept_out_does_not_change_what_the_card_reads() {
        let seen = |kept: [bool; 2]| [placed(0x1000, 0x100, kept[0]), placed(0x1100, 0x100, kept[1]), fill(0x1000, 0x200)];
        for kept in [[true, true], [true, false], [false, true]] {
            assert_eq!(fill_from(&seen(kept), 2, true), Ok(Some((1, 2))), "{kept:?}");
        }
        assert_eq!(both(&seen([false, false]), 2), [Ok(None); 2]);
        // One copy: on the card, or the CPU's.
        assert_eq!(both(&[placed(0x1000, 0x200, true), fill(0x1000, 0x200)], 1), [Ok(Some((0, 1))); 2]);
        assert_eq!(both(&[placed(0x1000, 0x200, false), fill(0x1000, 0x200)], 1), [Ok(None); 2]);
    }

    /// A fill whose memory no slot of its own shows cannot be pointed
    /// elsewhere: it waits, and is told apart from the others.
    #[test]
    fn a_fill_without_a_slot_waits() {
        let bare = Seen::Fill { src: 0x1000, len: 0x230, slot: false };
        assert_eq!(both(&[placed(0x1000, 0x230, true), bare], 1), [Err(Stays::NoSlot); 2]);
        assert_eq!(both(&[bare, placed(0x1000, 0x230, true)], 0), [Err(Stays::Behind); 2]);
        assert_eq!(both(&[placed(0x1000, 0x230, false), bare], 1), [Ok(None); 2]);
    }

    /// Each reason a fill waits for has a counter of its own on the
    /// frame-rate line, behind the fills read on the card.
    #[test]
    fn every_reason_to_wait_has_its_own_counter() {
        let all = [Stays::NoSlot, Stays::Place, Stays::Behind, Stays::Several, Stays::Partly, Stays::Copies, Stays::Other];
        let places: Vec<usize> = all.iter().map(|why| why.place()).collect();
        assert_eq!(places, (1..=7).collect::<Vec<usize>>());
        // (And one more for the fills read out of several copies.)
        assert_eq!(super::FILLS.len(), 9);
    }

    /// A constant view begins at a multiple of 256 bytes and is of one.
    #[test]
    fn a_constant_view_shows_the_host_copy_only_where_it_fits() {
        // The buffers of run283: 0xd0, 0x120 and 0x230 bytes at the start
        // of host copies of 64 KiB.
        for len in [0xd0, 0x120, 0x230] {
            assert!(fits(0x7_0000, len, 1 << 16));
        }
        assert!(fits(0x7_0100, 0x100, 0x100));
        assert!(!fits(0x7_0100, 0x101, 0x100));
        assert!(!fits(0x7_0010, 0x40, 1 << 16));
        assert!(!fits(0x7_0000, 0, 1 << 16));
        assert!(fits(0x7_0000, 64 << 10, 1 << 16));
        assert!(!fits(0x7_0000, (64 << 10) + 1, 1 << 20));
    }

    /// The diagnostic names a pair where `read_by` waits, and only there: a
    /// step whose bytes meet the copy's destination, behind it or ahead.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn reads_are_named_as_read_by_finds_them() {
        use super::*;
        // A copy of 0x100 bytes to 0x1000, second of the steps.
        let copies: [ReadCopy; 1] = [(2, (7, 0x1000, 0x4000), false, "source", 0x1000, 0x9000, 0x100)];
        let steps: [ReadStep; 5] = [
            (1, READ_FILL, 0x10c0, 0x1140),
            (3, READ_FILL_TITLES, 0x1080, 0x10a0),
            (4, READ_TEXTURE, 0x1100, 0x1200),
            (5, READ_HOST, 0, 0),
            (6, READ_COPY, 0x9000, 0x9100),
        ];
        let pairs = read_pairs(&copies, &steps);
        assert_eq!(pairs.len(), 2);
        let pair = Read {
            copy: (7, 0x1000, 0x4000),
            upload: false,
            air: "source",
            step: READ_FILL.0,
            behind: false,
        };
        assert_eq!((pairs[0].0, pairs[0].2), (pair, [0x1000, 0x9000, 0x100, 0x10c0, 0x80]));
        assert_eq!(pairs[1].0, Read { step: READ_FILL_TITLES.0, behind: true, ..pair });
        assert!(pairs[1].1.ends_with("read by a fill of upload memory taken for the title's own bytes (VICTORY_FILL_TITLE)"));
        // The rule is `read_by`'s: the joined destinations, met or not.
        for (step, met) in steps.iter().zip([true, true, false, false, false]) {
            assert_eq!(touches(&[(0x1000, 0x1100)], step.2, step.3), met);
            assert_eq!(read_pairs(&copies, std::slice::from_ref(step)).len(), usize::from(met));
        }
        assert!(read_pairs(&[], &steps).is_empty());
    }

    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
