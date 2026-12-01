//! Settings changed while the title runs, from a file (release and
//! diagnostics builds). Only with `VICTORY_LIVE_FILE=<path>`: without it
//! nothing here does anything, no thread is started, and every setting is
//! what its variable said at launch, as before.
//!
//! A thread of ours looks at the file every second and reads it again when
//! its date or size changed. One instruction a line, `#` begins a comment,
//! spaces do not count:
//!
//! - `VICTORY_X=1` / `VICTORY_X=0`: the setting is that from now on. A line
//!   taken out (or the file deleted): the setting is again what it was at
//!   launch (its environment variable).
//! - `ALTERNER=<seconds>,VICTORY_X[,VICTORY_Y..]`: as `VICTORY_AB` (`ab`):
//!   every so many seconds the next phase begins, setting number n is on in
//!   the phases whose number has bit n, and each phase's frame times are
//!   logged at its end in the very same `A/B phase ..` line. The line taken
//!   out: the alternation stops.
//!
//! Only the settings of [`LIST`] can be named: those whose code was read for
//! what a change between two frames does (see each). Anything else is warned
//! about once and left out. What the file asks for is put in force at the
//! title's next present, by the thread that presents ([`presented`]), and
//! each change is logged: `live: VICTORY_X now on (file)`.
//!
//! Reading a setting ([`value`]) is one atomic load.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// A setting that can change while the title runs.
pub(crate) struct Setting {
    pub(crate) name: &'static str,
    /// The greatest value a line may give it (`1`: off or on).
    most: u8,
    /// Its values when an alternation has it off and on.
    off_on: (u8, u8),
}

const fn switch(name: &'static str) -> Setting {
    Setting { name, most: 1, off_on: (0, 1) }
}

/// The settings a file may name, and no other.
///
/// The first fourteen were made to change while the title runs (`ab::pick`,
/// `toggled!`): each is asked at every use and decides one thing (a slot, a
/// submission, a refresh, a fault); what they remember is told apart by the
/// lists' epochs, the buffers' count of changes or the guards' own state,
/// not by the setting. Those behind them were read for this (the last two
/// are told at their lines):
///
/// - `VICTORY_FILL_TITLE`: asked at each read of title memory a flight may
///   write; what it goes by (the guards, the pages landed in lately) is kept
///   whether it is on or not.
/// - `VICTORY_RDNA_BIND_CACHE`: asked once a draw. What a list remembers is
///   told stale by the views' revision, which a change moves (before and
///   after: `queue::live_presented`), so nothing remembered under one way
///   is served under the other.
/// - `VICTORY_VILOCITY_DRAW`: the bias masks are made with every pipeline
///   and a chunk's card address is kept with every chunk, read or not; a
///   table's hash is chosen when the table is made and stays its own (so a
///   change reaches the tables made after it only).
/// - `VICTORY_LANDED_AT_PRESENT` (0, 1, 2): asked at each present; the
///   flight noted at the present before is only ever waited for if it has
///   not landed.
/// - `VICTORY_PLACED_FILL_CARD`: asked once a submission, under its lock
///   (`host::place::fill_card_latch`), and everything the submission decides
///   by it (whether it waits, which fills the CPU leaves out, which slots
///   are pointed at a host copy) goes by that one answer. Nothing is kept
///   from one submission to the next: a slot pointed at a host copy is its
///   list's alone, and that list has gone to the card with it.
/// - `VICTORY_PLACED_FILL_MULTI`: asked at the same place, once a submission
///   under its lock, and only says which fills the setting above takes (those
///   whose bytes several copies write); the same one answer decides the wait
///   and the slots, and nothing is kept from one submission to the next.
/// - `VICTORY_PLACED_ORDER_AWARE`: asked at the same place, once a submission
///   under its lock (`host::place::fill_card_latch`), and only says whether
///   the submission waits for flights (`host::place::read_by`): what the CPU
///   and the card do with its steps is the same either way, and nothing is
///   kept from one submission to the next. A look ahead of the lock
///   (`card_steps::cut_for`) may go by the submission before's answer: that
///   only chooses between two ways that are both right.
/// - `VICTORY_BVH_FAULTS_ALL` (0 to 48, thousands of pages: n x 1,024):
///   asked once a frame, where the pages shaders found empty are taken
///   (`memory::faults_limit`), and only without `VICTORY_BVH_FAULTS_RECYCLE`.
///   It can only raise the count given at launch: a value below it, `0`, or
///   the line taken out leave the launch's count. Pages taken under a higher
///   count stay (none is ever given back there), so a change back only stops
///   new ones; an alternation of it compares nothing.
///
/// Not here: `VICTORY_RDNA_BATCH_COPIES` (a heap's blocks of kept references
/// are made, or not, with the heap: a heap made without them cannot go the
/// batched way later).
pub(crate) const LIST: [Setting; 25] = [
    Setting { name: "VICTORY_KEEP_SHOWN", most: 2, off_on: (0, 2) },
    // The number of parts, as the variable; an alternation has 1 and 8.
    Setting { name: "VICTORY_JOIN_PARTS", most: 64, off_on: (1, 8) },
    switch("VICTORY_PLACED_ORDER"),
    switch("VICTORY_UPLOAD_AHEAD"),
    switch("VICTORY_ASYNC_SUBMIT"),
    switch("VICTORY_LIST_VIEWS"),
    switch("VICTORY_READY_ONCE"),
    switch("VICTORY_LAND_ECHO"),
    switch("VICTORY_UNDER_WIDE"),
    switch("VICTORY_QUICK_FIND"),
    switch("VICTORY_SAME_RECORDS"),
    switch("VICTORY_TAKE_PARTS"),
    switch("VICTORY_OPEN_ONE_VIEW"),
    switch("VICTORY_GUARD_REST"),
    switch("VICTORY_FILL_TITLE"),
    switch("VICTORY_RDNA_BIND_CACHE"),
    switch("VICTORY_VILOCITY_DRAW"),
    Setting { name: "VICTORY_LANDED_AT_PRESENT", most: 2, off_on: (0, 1) },
    switch("VICTORY_PLACED_FILL_CARD"),
    // Thousands of pages (x 1,024), at most `memory::MOST`; only ever more
    // than at launch.
    Setting { name: "VICTORY_BVH_FAULTS_ALL", most: 48, off_on: (0, 8) },
    switch("VICTORY_PLACED_FILL_MULTI"),
    switch("VICTORY_PLACED_ORDER_AWARE"),
    // Asked once per declaration of shader writes (`Shadow::gpu_writes`),
    // which it alone decides: copied back or left on the card. Nothing is
    // kept by it from one declaration to the next.
    switch("VICTORY_WC_NO_BACK"),
    // Asked once when a list is closed (whether what its steps refresh is
    // found and kept with them) and once per submission (whether that is
    // gone by, `host::list_fronts`). A change between the two is safe: a
    // submission goes by what its lists kept only if every one of them has
    // it, for the count of steps it has now, and has not been looked at by
    // a submission before; else it goes through the steps as before (so do
    // the lists closed while the setting was off). What a list kept says
    // only what its own steps say, and nothing is kept from one submission
    // to the next. (`check` is by the variable only: 1 here is plain on.)
    switch("VICTORY_LIST_FRONTS"),
    // Asked once a flush of refreshes (or once a refresh that goes alone):
    // whether a refresh is told that it copies nothing from what is seen of
    // its copy without a lock (`shadow::lockfree_refresh`), or under the
    // copy's locks as before. A change between two refreshes is safe: what
    // is seen without a lock (a copy's `copied_seen`, `ranged_seen`,
    // `pending_n`) is stored by the very code that changes what the locks
    // guard, on or off, so it is never out of date when the setting comes
    // on; an answer is used at once and none is kept; and the answer
    // without a lock is "nothing new" or "perhaps", and "perhaps" goes on
    // to the locks. (`check` is by the variable only: 1 here is plain on.)
    switch("VICTORY_LOCKFREE_REFRESH"),
];

const N: usize = LIST.len();

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The place of `name` in [`LIST`], for [`value`]. Worked out when the
/// program is built (`const { .. }`): a name that is not in the list does
/// not build.
pub(crate) const fn index(name: &str) -> usize {
    let mut i = 0;
    while i < N {
        if same(LIST[i].name, name) {
            return i;
        }
        i += 1;
    }
    panic!("not a setting that can change while the title runs (live::LIST)")
}

/// The place of `name` in [`LIST`], if it is there.
fn find(name: &str) -> Option<usize> {
    LIST.iter().position(|s| s.name == name)
}

/// What is in force for each setting: 0, its value at launch; else the value
/// and one.
static FORCED: [AtomicU8; N] = [const { AtomicU8::new(0) }; N];

/// The value of setting `index` ([`index`]) if the file gives it one now
/// (a line of its own, or an alternation); `None`: as at launch.
#[inline]
pub(crate) fn value(index: usize) -> Option<u8> {
    FORCED[index].load(Relaxed).checked_sub(1)
}

/// What a file asks for.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Wanted {
    /// The value of each setting that has a line of its own.
    fixed: [Option<u8>; N],
    /// The alternation: seconds a phase, and the settings by their bit.
    alternate: Option<(f64, Vec<usize>)>,
}

/// The seconds and settings of an `ALTERNER` line (as `ab::parse`, and only
/// settings of [`LIST`], each once).
fn parse_alternate(text: &str) -> Result<(f64, Vec<usize>), String> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts.next().and_then(|s| s.parse::<f64>().ok()).filter(|s| *s > 1.0 && s.is_finite());
    let Some(seconds) = seconds else {
        return Err("the seconds of a phase must be a number above 1".into());
    };
    let mut switches = Vec::new();
    for name in parts.filter(|s| !s.is_empty()) {
        let Some(i) = find(name) else {
            return Err(format!("{name} is not a setting that can change while the title runs"));
        };
        if switches.contains(&i) {
            return Err(format!("{name} is named twice"));
        }
        switches.push(i);
    }
    if switches.is_empty() || switches.len() > 8 {
        return Err("one to eight settings must be named".into());
    }
    Ok((seconds, switches))
}

/// What `text` (a file's) asks for, and what is wrong with the lines that
/// are left out.
pub(crate) fn parse(text: &str) -> (Wanted, Vec<String>) {
    let mut wanted = Wanted::default();
    let mut wrong = Vec::new();
    for line in text.trim_start_matches('\u{feff}').lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut refuse = |why: String| wrong.push(format!("the line \"{line}\" is left out: {why}"));
        let Some((name, value)) = line.split_once('=').map(|(n, v)| (n.trim(), v.trim())) else {
            refuse("it is not NAME=value".into());
            continue;
        };
        if name.eq_ignore_ascii_case("ALTERNER") {
            if wanted.alternate.is_some() {
                refuse("there is an ALTERNER line above it already".into());
                continue;
            }
            match parse_alternate(value) {
                Ok(alternate) => wanted.alternate = Some(alternate),
                Err(why) => refuse(why),
            }
            continue;
        }
        let Some(i) = find(name) else {
            refuse(format!("{name} is not a setting that can change while the title runs"));
            continue;
        };
        let most = LIST[i].most;
        let Some(value) = value.parse::<u8>().ok().filter(|v| *v <= most) else {
            refuse(format!("the value must be a whole number from 0 to {most}"));
            continue;
        };
        if wanted.fixed[i].is_some() {
            refuse("the setting has a line above it already".into());
            continue;
        }
        wanted.fixed[i] = Some(value);
    }
    // A setting that alternates has no value of its own.
    if let Some((_, switches)) = &wanted.alternate {
        for &i in switches {
            if wanted.fixed[i].take().is_some() {
                wrong.push(format!("the line of {} is left out: the ALTERNER line names it too", LIST[i].name));
            }
        }
    }
    (wanted, wrong)
}

/// The text of a file as read: UTF-8, or UTF-16 with its mark (what
/// PowerShell's `>` writes).
fn decode(bytes: &[u8]) -> String {
    match bytes {
        [0xff, 0xfe, rest @ ..] => {
            let words: Vec<u16> = rest.chunks_exact(2).map(|w| u16::from_le_bytes([w[0], w[1]])).collect();
            String::from_utf16_lossy(&words)
        }
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

/// What the run has seen of the alternation's phase under way (as `ab`).
struct Phase {
    started: Instant,
    number: u64,
    began: Instant,
    last: Instant,
    drawn: u64,
    frames: Vec<f32>,
    draws: u64,
}

/// The frames' mean, median and nine tenths (as `ab::summary`).
fn summary(frames: &mut [f32]) -> (f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = frames.iter().sum::<f32>() / frames.len() as f32;
    frames.sort_by(f32::total_cmp);
    (mean, frames[frames.len() / 2], frames[frames.len() * 9 / 10])
}

/// What gave a setting its value.
#[derive(Clone, Copy, Debug, PartialEq)]
enum By {
    File,
    Alternation,
}

/// A setting whose value in force changes: which, to what (`None`: as at
/// launch), by what.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Change {
    index: usize,
    will: Option<u8>,
    by: By,
}

/// What is in force and why, as the presenting thread keeps it.
#[derive(Default)]
struct Run {
    wanted: Wanted,
    phase: Option<Phase>,
    /// The alternation's settings that are on, a bit each.
    bits: u32,
    /// What [`FORCED`] holds.
    now: [Option<u8>; N],
}

impl Run {
    /// The file asks for `wanted` from now on. (An alternation that is the
    /// same goes on as it was; another begins at its first phase.)
    fn file(&mut self, wanted: Wanted) {
        if wanted.alternate != self.wanted.alternate {
            (self.phase, self.bits) = (None, 0);
        }
        self.wanted = wanted;
    }

    /// A present of the title at `now`, with `drawn` draws so far: the line
    /// of the alternation's phase that ends with it, if one does (the format
    /// of `ab::presented`, which `ab_phases.py` reads).
    fn present(&mut self, now: Instant, drawn: u64) -> Option<String> {
        let (seconds, switches) = self.wanted.alternate.as_ref()?;
        let p = self.phase.get_or_insert_with(|| Phase {
            started: now,
            number: 0,
            began: now,
            last: now,
            drawn,
            frames: Vec::new(),
            draws: 0,
        });
        if (now - p.began).as_secs_f64() > 1.0 {
            p.frames.push((now - p.last).as_secs_f32() * 1000.0);
            p.draws += drawn.saturating_sub(p.drawn);
        }
        (p.last, p.drawn) = (now, drawn);
        let number = ((now - p.started).as_secs_f64() / seconds) as u64;
        if number == p.number {
            return None;
        }
        let bits = |number: u64| (number % (1 << switches.len())) as u32;
        let (was, will) = (bits(p.number), bits(number));
        let (mean, median, most) = summary(&mut p.frames);
        let on: Vec<&str> = switches.iter().enumerate().filter(|(n, _)| was >> n & 1 != 0).map(|(_, &i)| LIST[i].name).collect();
        let line = format!(
            "A/B phase {} bits {was} on [{}]: {} frames, mean {mean:.1} ms, median {median:.1}, p90 {most:.1}, {:.0} draws a frame",
            p.number,
            on.join(" "),
            p.frames.len(),
            p.draws as f64 / p.frames.len().max(1) as f64
        );
        self.bits = will;
        (p.number, p.began, p.draws) = (number, now, 0);
        p.frames.clear();
        Some(line)
    }

    /// What each setting is to be, and by what.
    fn targets(&self) -> [(Option<u8>, By); N] {
        let mut targets = self.wanted.fixed.map(|v| (v, By::File));
        if let Some((_, switches)) = &self.wanted.alternate {
            for (n, &i) in switches.iter().enumerate() {
                let (off, on) = LIST[i].off_on;
                targets[i] = (Some(if self.bits >> n & 1 != 0 { on } else { off }), By::Alternation);
            }
        }
        targets
    }

    /// The settings that are not what they are to be, noted as changed.
    fn changes(&mut self) -> Vec<Change> {
        let mut changes = Vec::new();
        for (index, (will, by)) in self.targets().into_iter().enumerate() {
            if self.now[index] != will {
                self.now[index] = will;
                changes.push(Change { index, will, by });
            }
        }
        changes
    }

    /// For the end of the window's caption: the settings the file gives a
    /// value now, without their `VICTORY_`; empty if none.
    fn caption(&self) -> String {
        let given: Vec<String> = (0..N)
            .filter_map(|i| self.now[i].map(|v| format!("{}={v}", LIST[i].name.trim_start_matches("VICTORY_"))))
            .collect();
        if given.is_empty() { String::new() } else { format!(" | direct: {}", given.join(" ")) }
    }
}

/// How a change is logged.
fn change_line(change: &Change) -> String {
    let setting = &LIST[change.index];
    let now = match change.will {
        None => "as at launch".to_string(),
        Some(v) if setting.most > 1 => v.to_string(),
        Some(0) => "off".to_string(),
        Some(_) => "on".to_string(),
    };
    let by = match change.by {
        By::File => "file",
        By::Alternation => "alternation",
    };
    format!("live: {} now {now} ({by})", setting.name)
}

/// What the file was last read to ask for, until the next present takes it.
static PENDING: Mutex<Option<Wanted>> = Mutex::new(None);
/// [`Run::caption`], for the caption's writer.
static CAPTION: Mutex<String> = Mutex::new(String::new());

fn lock<T>(of: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a file is watched (`VICTORY_LIVE_FILE`); the first time, starts
/// the thread that reads it.
fn active() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(path) = std::env::var_os("VICTORY_LIVE_FILE").filter(|p| !p.is_empty()).map(std::path::PathBuf::from) else {
            return false;
        };
        let shown = path.display().to_string();
        match std::thread::Builder::new().name("victory-live".into()).spawn(move || watch(&path)) {
            Ok(_) => {
                tracing::info!("live: settings are read from {shown} while the title runs (VICTORY_LIVE_FILE)");
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "live: no thread to read {shown}: settings stay as at launch");
                false
            }
        }
    })
}

/// Why setting `index` cannot change in this run, if it cannot.
fn kept(index: usize) -> Option<&'static str> {
    // Lists that are only written down (`VICTORY_THIN=1`) are translated in
    // the line of submissions: without the line they would never be.
    if LIST[index].name == "VICTORY_ASYNC_SUBMIT" && crate::list::thin::wanted() {
        return Some("VICTORY_THIN=1 needs VICTORY_ASYNC_SUBMIT, which stays as at launch");
    }
    None
}

/// Takes out of `wanted` what this run cannot do, and says why.
fn settle(wanted: &mut Wanted, wrong: &mut Vec<String>) {
    for i in 0..N {
        if wanted.fixed[i].is_some()
            && let Some(why) = kept(i)
        {
            wanted.fixed[i] = None;
            wrong.push(format!("the line of {} is left out: {why}", LIST[i].name));
        }
    }
    let Some((_, switches)) = &wanted.alternate else {
        return;
    };
    let why = switches.iter().find_map(|&i| kept(i));
    #[cfg(feature = "diagnostics")]
    let why = why.or_else(|| crate::ab::active().then_some("VICTORY_AB alternates already"));
    if let Some(why) = why {
        wanted.alternate = None;
        wrong.push(format!("the ALTERNER line is left out: {why}"));
    }
}

/// The thread that reads the file: every second, if its date or size is
/// another. (A file that is not there asks for nothing.)
fn watch(path: &std::path::Path) {
    const MOST: u64 = 64 << 10;
    let mut last = None;
    let mut warned = std::collections::HashSet::new();
    loop {
        let seen = std::fs::metadata(path).ok().map(|m| (m.modified().ok(), m.len()));
        if last != Some(seen) {
            let text = match seen {
                None => Some(String::new()),
                Some((_, len)) if len > MOST => {
                    if warned.insert(String::new()) {
                        tracing::warn!("live: the file is over {MOST} bytes and is not read");
                    }
                    None
                }
                // (Not readable just now, as while an editor writes it: at
                // the next look.)
                Some(_) => std::fs::read(path).ok().map(|bytes| decode(&bytes)),
            };
            if let Some(text) = text {
                last = Some(seen);
                let (mut wanted, mut wrong) = parse(&text);
                settle(&mut wanted, &mut wrong);
                for why in wrong {
                    if warned.insert(why.clone()) {
                        tracing::warn!("live: {why}");
                    }
                }
                *lock(&PENDING) = Some(wanted);
            }
        }
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

/// The title's present ends on this thread: what the file asks for is put
/// in force, and the alternation goes on. `change`: called for each setting
/// that changes with its name and what it will be (`None`: as at launch),
/// before the change (`false`) and after it (`true`).
pub(crate) fn presented(change: impl Fn(&str, Option<u8>, bool)) {
    if !active() {
        return;
    }
    static RUN: Mutex<Option<Run>> = Mutex::new(None);
    let mut run = lock(&RUN);
    let run = run.get_or_insert_with(Run::default);
    if let Some(wanted) = lock(&PENDING).take() {
        run.file(wanted);
    }
    if let Some(line) = run.present(Instant::now(), crate::draw::drawn()) {
        tracing::info!("{line}");
    }
    let changes = run.changes();
    if changes.is_empty() {
        return;
    }
    for c in &changes {
        let name = LIST[c.index].name;
        change(name, c.will, false);
        FORCED[c.index].store(c.will.map_or(0, |v| v + 1), Relaxed);
        change(name, c.will, true);
        tracing::info!("{}", change_line(c));
    }
    *lock(&CAPTION) = run.caption();
}

/// For the end of the window's caption: ` | direct: FILL_TITLE=1 ..`, the
/// settings the file gives a value now; empty if none (or no file).
pub(crate) fn caption() -> String {
    if !active() {
        return String::new();
    }
    lock(&CAPTION).clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const FILL: usize = index("VICTORY_FILL_TITLE");
    const PLACED: usize = index("VICTORY_PLACED_ORDER");
    const LANDED: usize = index("VICTORY_LANDED_AT_PRESENT");
    const KEEP: usize = index("VICTORY_KEEP_SHOWN");

    #[test]
    fn values_comments_and_spaces_are_read() {
        let text = "\u{feff}# essai du soir\n  VICTORY_FILL_TITLE = 1  \nVICTORY_PLACED_ORDER=0 # coupe\n\n   # rien\nVICTORY_LANDED_AT_PRESENT=2\r\n";
        let (wanted, wrong) = parse(text);
        assert_eq!(wrong, Vec::<String>::new());
        assert_eq!(wanted.fixed[FILL], Some(1));
        assert_eq!(wanted.fixed[PLACED], Some(0));
        assert_eq!(wanted.fixed[LANDED], Some(2));
        assert_eq!(wanted.fixed.iter().flatten().count(), 3);
        assert_eq!(wanted.alternate, None);
        assert_eq!(parse(""), (Wanted::default(), vec![]));
        assert_eq!(parse("# VICTORY_FILL_TITLE=1"), (Wanted::default(), vec![]));
    }

    #[test]
    fn lines_that_are_wrong_are_left_out_and_said() {
        let text = "VICTORY_FILL_TITLE\nVICTORY_FILL_TITLE=oui\nVICTORY_FILL_TITLE=2\nVICTORY_NONE_SUCH=1\nVICTORY_PLACED_ORDER=1\nVICTORY_PLACED_ORDER=0\nVICTORY_LANDED_AT_PRESENT=3\nVICTORY_FILL_TITLE=-1";
        let (wanted, wrong) = parse(text);
        assert_eq!(wrong.len(), 7, "{wrong:?}");
        assert!(wrong[0].contains("\"VICTORY_FILL_TITLE\"") && wrong[0].contains("NAME=value"));
        assert!(wrong[2].contains("from 0 to 1"));
        assert!(wrong[3].contains("VICTORY_NONE_SUCH is not a setting"));
        assert!(wrong[4].contains("a line above"));
        assert!(wrong[5].contains("from 0 to 2"));
        // Only the good line is kept (the first of the two).
        assert_eq!(wanted.fixed[PLACED], Some(1));
        assert_eq!(wanted.fixed.iter().flatten().count(), 1);
    }

    #[test]
    fn only_the_settings_of_the_list_can_be_named() {
        for name in [
            "VICTORY_KEEP_SHOWN",
            "VICTORY_JOIN_PARTS",
            "VICTORY_PLACED_ORDER",
            "VICTORY_UPLOAD_AHEAD",
            "VICTORY_ASYNC_SUBMIT",
            "VICTORY_LIST_VIEWS",
            "VICTORY_READY_ONCE",
            "VICTORY_LAND_ECHO",
            "VICTORY_UNDER_WIDE",
            "VICTORY_QUICK_FIND",
            "VICTORY_SAME_RECORDS",
            "VICTORY_TAKE_PARTS",
            "VICTORY_OPEN_ONE_VIEW",
            "VICTORY_GUARD_REST",
            "VICTORY_FILL_TITLE",
            "VICTORY_RDNA_BIND_CACHE",
            "VICTORY_VILOCITY_DRAW",
            "VICTORY_LANDED_AT_PRESENT",
            "VICTORY_PLACED_FILL_CARD",
            "VICTORY_BVH_FAULTS_ALL",
            "VICTORY_PLACED_FILL_MULTI",
            "VICTORY_PLACED_ORDER_AWARE",
            "VICTORY_WC_NO_BACK",
            "VICTORY_LIST_FRONTS",
            "VICTORY_LOCKFREE_REFRESH",
        ] {
            let i = find(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(index(name), i);
            let (wanted, wrong) = parse(&format!("{name}=1"));
            assert_eq!((wanted.fixed[i], wrong.len()), (Some(1), 0), "{name}");
        }
        assert_eq!(LIST.len(), 25, "a setting added to the list is added to this test, once its code is read");
        for name in ["VICTORY_RDNA_BATCH_COPIES", "VICTORY_THIN", "VICTORY_RELAY", "VICTORY_LIVE_FILE", "victory_fill_title", "FILL_TITLE"] {
            assert_eq!(find(name), None);
            let (wanted, wrong) = parse(&format!("{name}=1\nALTERNER=5,{name}"));
            assert_eq!((wanted, wrong.len()), (Wanted::default(), 2), "{name}");
        }
        // Values past on and off only where the setting has them.
        assert_eq!(parse("VICTORY_KEEP_SHOWN=2").0.fixed[KEEP], Some(2));
        assert_eq!(parse("VICTORY_JOIN_PARTS=8").0.fixed[index("VICTORY_JOIN_PARTS")], Some(8));
        assert_eq!(parse("VICTORY_JOIN_PARTS=65").1.len(), 1);
        assert_eq!(parse("VICTORY_RDNA_BIND_CACHE=2").1.len(), 1);
    }

    #[test]
    fn an_alternation_is_read() {
        let (wanted, wrong) = parse(" alterner = 10 , VICTORY_FILL_TITLE,VICTORY_PLACED_ORDER \nVICTORY_KEEP_SHOWN=1");
        assert_eq!(wrong, Vec::<String>::new());
        assert_eq!(wanted.alternate, Some((10.0, vec![FILL, PLACED])));
        assert_eq!(wanted.fixed[KEEP], Some(1));
        for bad in [
            "ALTERNER=10",
            "ALTERNER=x,VICTORY_FILL_TITLE",
            "ALTERNER=1,VICTORY_FILL_TITLE",
            "ALTERNER=10,VICTORY_FILL_TITLE,VICTORY_FILL_TITLE",
            "ALTERNER=10,VICTORY_FILL_TITLE,VICTORY_RDNA_BATCH_COPIES",
            "ALTERNER=inf,VICTORY_FILL_TITLE",
        ] {
            let (wanted, wrong) = parse(bad);
            assert_eq!((wanted.alternate, wrong.len()), (None, 1), "{bad}");
        }
        // One alternation, and a setting in it has no line of its own.
        let (wanted, wrong) = parse("ALTERNER=10,VICTORY_FILL_TITLE\nALTERNER=20,VICTORY_PLACED_ORDER\nVICTORY_FILL_TITLE=1");
        assert_eq!(wanted.alternate, Some((10.0, vec![FILL])));
        assert_eq!(wanted.fixed[FILL], None);
        assert_eq!(wrong.len(), 2, "{wrong:?}");
    }

    #[test]
    fn a_file_of_powershell_is_read() {
        let words: Vec<u8> = [0xff, 0xfe].into_iter().chain("VICTORY_FILL_TITLE=1\r\n".encode_utf16().flat_map(u16::to_le_bytes)).collect();
        assert_eq!(parse(&decode(&words)).0.fixed[FILL], Some(1));
        assert_eq!(parse(&decode(b"\xef\xbb\xbfVICTORY_FILL_TITLE=1")).0.fixed[FILL], Some(1));
    }

    #[test]
    fn a_line_taken_out_gives_the_value_at_launch_back() {
        let mut run = Run::default();
        assert_eq!(run.changes(), vec![]);
        assert_eq!(run.caption(), "");
        run.file(parse("VICTORY_FILL_TITLE=1\nVICTORY_PLACED_ORDER=0").0);
        let changes = run.changes();
        assert_eq!(
            changes,
            vec![Change { index: PLACED, will: Some(0), by: By::File }, Change { index: FILL, will: Some(1), by: By::File }]
        );
        assert_eq!(change_line(&changes[0]), "live: VICTORY_PLACED_ORDER now off (file)");
        assert_eq!(change_line(&changes[1]), "live: VICTORY_FILL_TITLE now on (file)");
        assert_eq!(run.caption(), " | direct: PLACED_ORDER=0 FILL_TITLE=1");
        // The same file read again: nothing changes.
        run.file(parse("VICTORY_PLACED_ORDER=0\nVICTORY_FILL_TITLE=1").0);
        assert_eq!(run.changes(), vec![]);
        // One line gone, the other changed.
        run.file(parse("VICTORY_PLACED_ORDER=1").0);
        let changes = run.changes();
        assert_eq!(
            changes,
            vec![Change { index: PLACED, will: Some(1), by: By::File }, Change { index: FILL, will: None, by: By::File }]
        );
        assert_eq!(change_line(&changes[1]), "live: VICTORY_FILL_TITLE now as at launch (file)");
        assert_eq!(run.caption(), " | direct: PLACED_ORDER=1");
        // The file emptied (or deleted): all as at launch.
        run.file(Wanted::default());
        assert_eq!(run.changes(), vec![Change { index: PLACED, will: None, by: By::File }]);
        assert_eq!(run.caption(), "");
        assert_eq!(run.now, [None; N]);
        // What is kept for the readers: nothing is as at launch.
        assert_eq!(value(FILL), None, "no test puts a setting in force");
        assert_eq!(change_line(&Change { index: LANDED, will: Some(2), by: By::File }), "live: VICTORY_LANDED_AT_PRESENT now 2 (file)");
    }

    #[test]
    fn an_alternation_goes_through_all_combinations_and_logs_its_phases() {
        let mut run = Run::default();
        run.file(parse("ALTERNER=2,VICTORY_FILL_TITLE,VICTORY_KEEP_SHOWN\nVICTORY_PLACED_ORDER=1").0);
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        // Phase 0: both off, by their own values for off.
        assert_eq!(run.present(at(0), 0), None);
        assert_eq!(
            run.changes(),
            vec![
                Change { index: KEEP, will: Some(0), by: By::Alternation },
                Change { index: PLACED, will: Some(1), by: By::File },
                Change { index: FILL, will: Some(0), by: By::Alternation },
            ]
        );
        assert_eq!(run.caption(), " | direct: KEEP_SHOWN=0 PLACED_ORDER=1 FILL_TITLE=0");
        // The frames of the first second are left out.
        assert_eq!(run.present(at(500), 5), None);
        assert_eq!(run.present(at(1500), 15), None);
        assert_eq!(run.changes(), vec![]);
        let line = run.present(at(2500), 35).unwrap();
        assert_eq!(line, "A/B phase 0 bits 0 on []: 2 frames, mean 1000.0 ms, median 1000.0, p90 1000.0, 15 draws a frame");
        // Phase 1: the first is on.
        let changes = run.changes();
        assert_eq!(changes, vec![Change { index: FILL, will: Some(1), by: By::Alternation }]);
        assert_eq!(change_line(&changes[0]), "live: VICTORY_FILL_TITLE now on (alternation)");
        assert_eq!(run.present(at(3600), 45), None);
        let line = run.present(at(4100), 50).unwrap();
        assert_eq!(line, "A/B phase 1 bits 1 on [VICTORY_FILL_TITLE]: 2 frames, mean 800.0 ms, median 1100.0, p90 1100.0, 8 draws a frame");
        // Phase 2: the second alone, at its value for on.
        assert_eq!(
            run.changes(),
            vec![Change { index: KEEP, will: Some(2), by: By::Alternation }, Change { index: FILL, will: Some(0), by: By::Alternation }]
        );
        let line = run.present(at(6100), 50).unwrap();
        assert!(line.starts_with("A/B phase 2 bits 2 on [VICTORY_KEEP_SHOWN]: 1 frames,"), "{line}");
        // Phase 3: both; then phase 4 is as phase 0.
        assert_eq!(run.changes(), vec![Change { index: FILL, will: Some(1), by: By::Alternation }]);
        let line = run.present(at(8100), 50).unwrap();
        assert!(line.starts_with("A/B phase 3 bits 3 on [VICTORY_FILL_TITLE VICTORY_KEEP_SHOWN]: 1 frames,"), "{line}");
        assert_eq!(run.changes().len(), 2);
        assert_eq!((run.now[FILL], run.now[KEEP]), (Some(0), Some(0)));
        // The same line read again: the alternation goes on where it is.
        run.file(parse("ALTERNER=2,VICTORY_FILL_TITLE,VICTORY_KEEP_SHOWN").0);
        assert_eq!(run.changes(), vec![Change { index: PLACED, will: None, by: By::File }]);
        let line = run.present(at(10100), 50).unwrap();
        assert!(line.starts_with("A/B phase 4 bits 0 on []:"), "{line}");
        assert_eq!(run.changes(), vec![Change { index: FILL, will: Some(1), by: By::Alternation }]);
        // The line taken out: it stops, and the settings are as at launch.
        run.file(Wanted::default());
        assert_eq!(run.present(at(20000), 50), None);
        assert_eq!(run.changes(), vec![Change { index: KEEP, will: None, by: By::File }, Change { index: FILL, will: None, by: By::File }]);
        assert_eq!(run.caption(), "");
    }

    #[test]
    fn the_phase_line_is_the_one_ab_writes() {
        // What `ab_phases.py` looks for, word for word.
        let mut run = Run::default();
        run.file(parse("ALTERNER=1.5,VICTORY_READY_ONCE").0);
        let start = Instant::now();
        (0..=200u64).for_each(|n| {
            if let Some(line) = run.present(start + Duration::from_millis(n * 10), n * 1000) {
                let rest = line.strip_prefix("A/B phase 0 bits 0 on []: ").unwrap();
                let (frames, rest) = rest.split_once(" frames, mean ").unwrap();
                let (mean, rest) = rest.split_once(" ms, median ").unwrap();
                let (median, rest) = rest.split_once(", p90 ").unwrap();
                let (most, draws) = rest.split_once(", ").unwrap();
                assert_eq!((frames, mean, median, most, draws), ("50", "10.0", "10.0", "10.0", "1000 draws a frame"));
            }
        });
        assert_eq!(run.bits, 1);
    }
}
