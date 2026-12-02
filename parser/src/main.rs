mod filter;
mod itch;
mod verify;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};

use filter::{by_type, FilterState};
use itch::StockDirectory;

const TOOL: &str = "itch-filter";
const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIT_VERSION: &str = env!("GIT_VERSION");

#[derive(Parser)]
#[command(name = TOOL, version, about = "Streaming Nasdaq TotalView-ITCH 5.0 filter (WP1)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Count {
        input: PathBuf,
        #[arg(long, value_parser = parse_bytes)]
        max_bytes: Option<u64>,
        #[arg(long)]
        json: Option<PathBuf>,
    },
    Directory {
        input: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        full: bool,
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
    },
    Filter {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        symbols: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, value_parser = parse_bytes)]
        max_bytes: Option<u64>,
        #[arg(long)]
        force: bool,
    },
    Verify {
        paths: Vec<PathBuf>,
        #[arg(long, value_delimiter = ',', default_value = "QQQ,AAPL,MSFT")]
        show: Vec<String>,
    },
    Batch {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long)]
        symbols: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        to: Option<String>,
        #[arg(long, value_delimiter = ',')]
        dates: Vec<String>,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        dry_run: bool,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Count { input, max_bytes, json } => cmd_count(&input, max_bytes, json.as_deref()),
        Cmd::Directory { input, out, full, only } => cmd_directory(&input, out.as_deref(), full, &only),
        Cmd::Filter { input, symbols, out_dir, max_bytes, force } => {
            let wanted = read_symbols(&symbols)?;
            match filter_day(&input, &wanted, &symbols, &out_dir, max_bytes, force)? {
                DayOutcome::Skipped => eprintln!("already complete, skipped (use --force to redo)"),
                DayOutcome::Done(m) => print_summary(&m),
            }
            Ok(())
        }
        Cmd::Verify { paths, show } => cmd_verify(&paths, &show),
        Cmd::Batch { input_dir, symbols, out_dir, from, to, dates, force, dry_run } => {
            cmd_batch(&input_dir, &symbols, &out_dir, from, to, dates, force, dry_run)
        }
    }
}


fn parse_bytes(s: &str) -> Result<u64, String> {
    let t = s.trim().to_ascii_uppercase();
    let (num, mult) = [
        ("GIB", 1u64 << 30),
        ("MIB", 1 << 20),
        ("KIB", 1 << 10),
        ("GB", 1_000_000_000),
        ("MB", 1_000_000),
        ("KB", 1_000),
        ("G", 1_000_000_000),
        ("M", 1_000_000),
        ("K", 1_000),
        ("B", 1),
    ]
    .iter()
    .find_map(|(suf, m)| t.strip_suffix(suf).map(|n| (n.trim().to_string(), *m)))
    .unwrap_or((t.clone(), 1));
    num.parse::<u64>()
        .map(|n| n * mult)
        .map_err(|_| format!("cannot parse byte count '{s}' (examples: 400000000, 400MB, 400MiB)"))
}

fn read_symbols(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out: Vec<String> = text
        .lines()
        .map(|l| l.split('#').next().unwrap_or("").trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty())
        .collect();
    for s in &out {
        if s.len() > 8 || !s.bytes().all(|c| c.is_ascii_graphic()) {
            bail!("bad symbol '{s}' in {}", path.display());
        }
    }
    out.sort();
    out.dedup();
    if out.is_empty() {
        bail!("no symbols in {}", path.display());
    }
    Ok(out)
}

fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}


fn norm_path(p: &Path) -> String {
    let abs = fs::canonicalize(p).or_else(|_| std::path::absolute(p)).unwrap_or_else(|_| p.to_path_buf());
    let s = abs.to_string_lossy().replace('\\', "/");
    let s = s.strip_prefix("//?/").unwrap_or(&s).trim_end_matches('/').to_ascii_lowercase();
    s
}

fn check_out_dir(input: &Path, out_dir: &Path) -> Result<()> {
    let raw_dir = input.parent().map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p });
    let raw = norm_path(raw_dir.unwrap_or(Path::new(".")));
    let out = norm_path(out_dir);
    if out == raw || out.starts_with(&format!("{raw}/")) {
        bail!(
            "refusing to write into the raw-data folder ({}); choose an --out-dir elsewhere",
            raw_dir.unwrap_or(Path::new(".")).display()
        );
    }
    Ok(())
}

fn open_input(input: &Path) -> Result<(File, u64)> {
    let f = File::open(input).with_context(|| format!("opening {}", input.display()))?;
    let size = f.metadata()?.len();
    Ok((f, size))
}

struct Progress {
    start: Instant,
    next: u64,
    step: u64,
    total: u64,
}

impl Progress {
    fn new(total: u64) -> Self {
        Self { start: Instant::now(), next: 0, step: 1 << 30, total }
    }
    #[inline]
    fn tick(&mut self, offset: u64, ts: u64) {
        if offset >= self.next {
            self.next = offset + self.step;
            if offset > 0 {
                let secs = self.start.elapsed().as_secs_f64();
                eprintln!(
                    "  {:>6.1} / {:.1} GB  {:>5.1}%  {:>6.0} MB/s  at {} ET",
                    offset as f64 / 1e9,
                    self.total as f64 / 1e9,
                    100.0 * offset as f64 / self.total.max(1) as f64,
                    offset as f64 / 1e6 / secs.max(1e-9),
                    itch::fmt_ts(ts)
                );
            }
        }
    }
}


#[derive(Serialize)]
struct CountReport {
    tool: &'static str,
    version: &'static str,
    git: &'static str,
    input: String,
    input_size: u64,
    max_bytes: Option<u64>,
    bytes_consumed: u64,
    messages_total: u64,
    counts_by_type: BTreeMap<String, u64>,
    length_mismatches: BTreeMap<String, u64>,
    unknown_types: BTreeMap<String, u64>,
    zero_length: u64,
    orphans: u64,
    non_monotonic_timestamps: u64,
    first_time_et: Option<String>,
    last_time_et: String,
    trailing_bytes: u64,
    elapsed_s: f64,
}

fn cmd_count(input: &Path, max_bytes: Option<u64>, json: Option<&Path>) -> Result<()> {
    let (file, size) = open_input(input)?;
    let mut st = FilterState::new(&[]);
    let mut prog = Progress::new(max_bytes.unwrap_or(size).min(size));
    let t0 = Instant::now();
    let end = itch::scan(file, max_bytes, |m, off| {
        st.process(m);
        prog.tick(off, st.stats.last_ts);
        Ok(())
    })?;
    let s = &st.stats;
    let rep = CountReport {
        tool: TOOL,
        version: VERSION,
        git: GIT_VERSION,
        input: input.display().to_string(),
        input_size: size,
        max_bytes,
        bytes_consumed: end.consumed,
        messages_total: s.messages_total(),
        counts_by_type: by_type(&s.total, |_| true),
        length_mismatches: by_type(&s.len_mismatch, |_| true),
        unknown_types: s.unknown_types(),
        zero_length: s.zero_len,
        orphans: s.orphans,
        non_monotonic_timestamps: s.non_monotonic_ts,
        first_time_et: s.first_ts.map(itch::fmt_ts),
        last_time_et: itch::fmt_ts(s.last_ts),
        trailing_bytes: end.trailing,
        elapsed_s: t0.elapsed().as_secs_f64(),
    };

    println!("input            {}", rep.input);
    println!("bytes consumed   {} of {}{}", rep.bytes_consumed, size, if end.limit_hit { " (limit reached)" } else { "" });
    println!("messages         {}", rep.messages_total);
    println!("time range (ET)  {} .. {}", rep.first_time_et.as_deref().unwrap_or("-"), rep.last_time_et);
    let mut rows: Vec<_> = rep.counts_by_type.iter().collect();
    rows.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    println!("type  count");
    for (t, n) in rows {
        println!("  {t:<3} {n:>12}");
    }
    println!("length mismatches {:?}", rep.length_mismatches);
    println!("unknown types     {:?}", rep.unknown_types);
    println!("zero-length {}, orphans {}, non-monotonic ts {}, trailing bytes {}", rep.zero_length, rep.orphans, rep.non_monotonic_timestamps, rep.trailing_bytes);
    println!("elapsed {:.1} s ({:.0} MB/s)", rep.elapsed_s, rep.bytes_consumed as f64 / 1e6 / rep.elapsed_s.max(1e-9));
    if let Some(p) = json {
        fs::write(p, serde_json::to_string_pretty(&rep)?)?;
    }
    Ok(())
}

#[derive(Debug)]
struct StopScan;
impl std::fmt::Display for StopScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stop")
    }
}
impl std::error::Error for StopScan {}

fn cmd_directory(input: &Path, out: Option<&Path>, full: bool, only: &[String]) -> Result<()> {
    let (file, _) = open_input(input)?;
    let only: Vec<String> = only.iter().map(|s| s.trim().to_ascii_uppercase()).collect();
    let mut rows: Vec<StockDirectory> = Vec::new();
    let res = itch::scan(file, None, |m, _| {
        match m.first() {
            Some(b'R') => {
                if let Some(r) = StockDirectory::parse(m) {
                    if only.is_empty() || only.contains(&r.symbol) {
                        rows.push(r);
                    }
                }
            }
            Some(b'S') if !full && m.len() >= 12 && m[11] == b'Q' => return Err(StopScan.into()),
            _ => {}
        }
        Ok(())
    });
    if let Err(e) = res {
        if !e.is::<StopScan>() {
            return Err(e);
        }
    }
    let mut w: Box<dyn Write> = match out {
        Some(p) => Box::new(BufWriter::new(File::create(p)?)),
        None => Box::new(BufWriter::new(std::io::stdout().lock())),
    };
    writeln!(w, "{}", StockDirectory::CSV_HEADER)?;
    for r in &rows {
        writeln!(w, "{}", r.csv_row())?;
    }
    w.flush()?;
    eprintln!("{} directory records", rows.len());
    Ok(())
}


#[derive(Serialize, Deserialize, Clone)]
struct Manifest {
    tool: String,
    version: String,
    git: String,
    complete: bool,
    partial_input: bool,
    input: String,
    input_size: u64,
    input_modified_unix: Option<u64>,
    max_bytes: Option<u64>,
    bytes_consumed: u64,
    trailing_bytes: u64,
    symbols_file: String,
    symbols_requested: Vec<String>,
    symbols_found: Vec<serde_json::Value>,
    symbols_missing: Vec<String>,
    output: String,
    output_bytes: u64,
    messages_total: u64,
    messages_kept: u64,
    counts_total: BTreeMap<String, u64>,
    counts_kept: BTreeMap<String, u64>,
    length_mismatches: BTreeMap<String, u64>,
    unknown_types: BTreeMap<String, u64>,
    zero_length: u64,
    orphans: u64,
    non_monotonic_timestamps: u64,
    first_time_et: Option<String>,
    last_time_et: String,
    system_events: Vec<serde_json::Value>,
    started_unix: f64,
    finished_unix: f64,
    elapsed_s: f64,
    read_mb_per_s: f64,
}

enum DayOutcome {
    Skipped,
    Done(Manifest),
}

fn stem_of(input: &Path) -> Result<String> {
    Ok(input
        .file_stem()
        .context("input has no file name")?
        .to_string_lossy()
        .into_owned())
}

fn manifest_path(out_dir: &Path, stem: &str) -> PathBuf {
    out_dir.join(format!("{stem}.manifest.json"))
}

fn read_manifest(p: &Path) -> Option<Manifest> {
    serde_json::from_str(&fs::read_to_string(p).ok()?).ok()
}


fn is_done(size: u64, wanted: &[String], out_dir: &Path, stem: &str) -> bool {
    let Some(m) = read_manifest(&manifest_path(out_dir, stem)) else { return false };
    let out_ok = fs::metadata(out_dir.join(format!("{stem}.itch"))).map(|md| md.len() == m.output_bytes).unwrap_or(false);
    m.complete && !m.partial_input && m.input_size == size && m.symbols_requested == wanted && out_ok
}

fn filter_day(
    input: &Path,
    wanted: &[String],
    symbols_file: &Path,
    out_dir: &Path,
    max_bytes: Option<u64>,
    force: bool,
) -> Result<DayOutcome> {
    check_out_dir(input, out_dir)?;
    let (file, size) = open_input(input)?;
    let stem = stem_of(input)?;
    if !force && max_bytes.is_none() && is_done(size, wanted, out_dir, &stem) {
        return Ok(DayOutcome::Skipped);
    }
    fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    let mpath = manifest_path(out_dir, &stem);
    if mpath.exists() {
        fs::remove_file(&mpath)?;
    }
    let out_path = out_dir.join(format!("{stem}.itch"));
    let part_path = out_dir.join(format!("{stem}.itch.partial"));
    let dir_path = out_dir.join(format!("{stem}.directory.csv"));

    eprintln!("{} ({:.1} GB) -> {}", input.display(), size as f64 / 1e9, out_path.display());
    let modified = file.metadata().ok().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_secs());
    let started = unix_now();
    let t0 = Instant::now();

    let mut st = FilterState::new(wanted);
    let mut w = BufWriter::with_capacity(8 << 20, File::create(&part_path).with_context(|| format!("creating {}", part_path.display()))?);
    let mut prog = Progress::new(max_bytes.unwrap_or(size).min(size));
    let end = itch::scan(file, max_bytes, |m, off| {
        if st.process(m) {
            w.write_all(&(m.len() as u16).to_be_bytes())?;
            w.write_all(m)?;
        }
        prog.tick(off, st.stats.last_ts);
        Ok(())
    })?;
    let out_file = w.into_inner().map_err(|e| e.into_error())?;
    out_file.sync_all()?;
    drop(out_file);
    let output_bytes = fs::metadata(&part_path)?.len();
    if output_bytes != st.stats.kept_bytes {
        bail!("output size {} != bytes kept {}", output_bytes, st.stats.kept_bytes);
    }
    fs::rename(&part_path, &out_path)?;

    {
        let mut d = BufWriter::new(File::create(&dir_path)?);
        writeln!(d, "{}", StockDirectory::CSV_HEADER)?;
        for r in &st.directory {
            writeln!(d, "{}", r.csv_row())?;
        }
        d.flush()?;
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let (found, missing) = st.found_and_missing(wanted);
    let s = &st.stats;
    let m = Manifest {
        tool: TOOL.into(),
        version: VERSION.into(),
        git: GIT_VERSION.into(),
        complete: true,
        partial_input: end.limit_hit || max_bytes.is_some_and(|l| l < size),
        input: norm_display(input),
        input_size: size,
        input_modified_unix: modified,
        max_bytes,
        bytes_consumed: end.consumed,
        trailing_bytes: end.trailing,
        symbols_file: norm_display(symbols_file),
        symbols_requested: wanted.to_vec(),
        symbols_found: found.iter().map(|r| serde_json::to_value(r).unwrap_or_default()).collect(),
        symbols_missing: missing,
        output: norm_display(&out_path),
        output_bytes,
        messages_total: s.messages_total(),
        messages_kept: s.messages_kept(),
        counts_total: by_type(&s.total, |_| true),
        counts_kept: by_type(&s.kept, |_| true),
        length_mismatches: by_type(&s.len_mismatch, |_| true),
        unknown_types: s.unknown_types(),
        zero_length: s.zero_len,
        orphans: s.orphans,
        non_monotonic_timestamps: s.non_monotonic_ts,
        first_time_et: s.first_ts.map(itch::fmt_ts),
        last_time_et: itch::fmt_ts(s.last_ts),
        system_events: st.events.iter().map(|e| serde_json::to_value(e).unwrap_or_default()).collect(),
        started_unix: started,
        finished_unix: unix_now(),
        elapsed_s: elapsed,
        read_mb_per_s: end.consumed as f64 / 1e6 / elapsed.max(1e-9),
    };
    let tmp = out_dir.join(format!("{stem}.manifest.json.tmp"));
    fs::write(&tmp, serde_json::to_string_pretty(&m)?)?;
    fs::rename(&tmp, &mpath)?;
    Ok(DayOutcome::Done(m))
}

fn norm_display(p: &Path) -> String {
    let abs = fs::canonicalize(p).or_else(|_| std::path::absolute(p)).unwrap_or_else(|_| p.to_path_buf());
    let s = abs.to_string_lossy().into_owned();
    s.strip_prefix(r"\\?\").map(str::to_string).unwrap_or(s)
}

fn print_summary(m: &Manifest) {
    eprintln!(
        "done: {} msgs read, {} kept ({:.2} GB written), {}/{} symbols found, {:.0} s at {:.0} MB/s{}",
        m.messages_total,
        m.messages_kept,
        m.output_bytes as f64 / 1e9,
        m.symbols_found.len(),
        m.symbols_requested.len(),
        m.elapsed_s,
        m.read_mb_per_s,
        if m.partial_input { "  [PARTIAL: --max-bytes]" } else { "" }
    );
    if !m.symbols_missing.is_empty() {
        eprintln!("  missing from directory: {}", m.symbols_missing.join(" "));
    }
    let warn: Vec<String> = [
        (!m.length_mismatches.is_empty()).then(|| format!("length mismatches {:?}", m.length_mismatches)),
        (!m.unknown_types.is_empty()).then(|| format!("unknown types {:?}", m.unknown_types)),
        (m.orphans > 0).then(|| format!("{} orphan messages", m.orphans)),
        (m.trailing_bytes > 0).then(|| format!("{} trailing bytes (truncated file?)", m.trailing_bytes)),
    ]
    .into_iter()
    .flatten()
    .collect();
    for w in warn {
        eprintln!("  WARNING: {w}");
    }
}


fn parse_day_name(name: &str) -> Option<((u32, u32, u32), String)> {
    let rest = name.strip_prefix('S')?;
    let (date, rest) = rest.split_at_checked(6)?;
    let ver = rest.strip_prefix("-v")?.strip_suffix(".txt")?;
    if !date.bytes().all(|c| c.is_ascii_digit()) || ver.is_empty() {
        return None;
    }
    let mm: u32 = date[0..2].parse().ok()?;
    let dd: u32 = date[2..4].parse().ok()?;
    let yy: u32 = date[4..6].parse().ok()?;
    Some(((2000 + yy, mm, dd), ver.to_string()))
}

fn parse_iso(s: &str) -> Result<(u32, u32, u32)> {
    let p: Vec<&str> = s.trim().split('-').collect();
    if p.len() != 3 {
        bail!("bad date '{s}', expected YYYY-MM-DD");
    }
    Ok((p[0].parse()?, p[1].parse()?, p[2].parse()?))
}

#[allow(clippy::too_many_arguments)]
fn cmd_batch(
    input_dir: &Path,
    symbols: &Path,
    out_dir: &Path,
    from: Option<String>,
    to: Option<String>,
    dates: Vec<String>,
    force: bool,
    dry_run: bool,
) -> Result<()> {
    let wanted = read_symbols(symbols)?;
    let from = from.as_deref().map(parse_iso).transpose()?;
    let to = to.as_deref().map(parse_iso).transpose()?;
    let dates: Vec<_> = dates.iter().map(|d| parse_iso(d)).collect::<Result<_>>()?;

    let mut days = Vec::new();
    for e in fs::read_dir(input_dir).with_context(|| format!("listing {}", input_dir.display()))? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        let Some((date, ver)) = parse_day_name(&name) else { continue };
        if from.is_some_and(|f| date < f) || to.is_some_and(|t| date > t) {
            continue;
        }
        if !dates.is_empty() && !dates.contains(&date) {
            continue;
        }
        days.push((date, ver, e.path()));
    }
    days.sort();
    if days.is_empty() {
        bail!("no S<MMDDYY>-v<NN>.txt files matched in {}", input_dir.display());
    }
    check_out_dir(&days[0].2, out_dir)?;
    eprintln!("{} day(s), {} symbols, output {}", days.len(), wanted.len(), out_dir.display());

    let (mut done, mut skipped, mut failed) = (0, 0, Vec::new());
    for (i, (date, ver, path)) in days.iter().enumerate() {
        let label = format!("[{}/{}] {:04}-{:02}-{:02}", i + 1, days.len(), date.0, date.1, date.2);
        if ver != "50" {
            eprintln!("{label} WARNING: format version v{ver}, parser written for v50; check the spec before trusting the output");
        }
        if dry_run {
            let size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let stem = stem_of(path)?;
            let state = if !force && is_done(size, &wanted, out_dir, &stem) { "done, would skip" } else { "would filter" };
            eprintln!("{label} {} {state}", path.display());
            continue;
        }
        eprintln!("{label}");
        match filter_day(path, &wanted, symbols, out_dir, None, force) {
            Ok(DayOutcome::Skipped) => {
                eprintln!("  already complete, skipped");
                skipped += 1;
            }
            Ok(DayOutcome::Done(m)) => {
                print_summary(&m);
                done += 1;
            }
            Err(e) => {
                eprintln!("  FAILED: {e:#}");
                failed.push(label);
            }
        }
    }
    eprintln!("batch finished: {done} filtered, {skipped} skipped, {} failed", failed.len());
    if !failed.is_empty() {
        bail!("failed days: {}", failed.join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_suffixes() {
        assert_eq!(parse_bytes("400MB").unwrap(), 400_000_000);
        assert_eq!(parse_bytes("400MiB").unwrap(), 400 << 20);
        assert_eq!(parse_bytes("123").unwrap(), 123);
        assert!(parse_bytes("abc").is_err());
    }

    #[test]
    fn day_names() {
        assert_eq!(parse_day_name("S010322-v50.txt"), Some(((2022, 1, 3), "50".into())));
        assert_eq!(parse_day_name("S123123-v51.txt"), Some(((2023, 12, 31), "51".into())));
        assert_eq!(parse_day_name("notes.txt"), None);
        assert_eq!(parse_day_name("S0103-v50.txt"), None);
    }

    #[test]
    fn out_dir_inside_raw_dir_is_refused() {
        let tmp = std::env::temp_dir().join("itch_filter_test_raw");
        fs::create_dir_all(&tmp).unwrap();
        let input = tmp.join("S010322-v50.txt");
        assert!(check_out_dir(&input, &tmp).is_err());
        assert!(check_out_dir(&input, &tmp.join("sub")).is_err());
        assert!(check_out_dir(&input, &std::env::temp_dir().join("itch_filter_test_out")).is_ok());
    }
}

fn cmd_verify(paths: &[PathBuf], show: &[String]) -> Result<()> {
    let mut files = Vec::new();
    for p in paths {
        if p.is_dir() {
            for e in fs::read_dir(p)? {
                let e = e?.path();
                if e.extension().is_some_and(|x| x == "itch") {
                    files.push(e);
                }
            }
        } else {
            files.push(p.clone());
        }
    }
    files.sort_by_key(|p| {
        let n = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
        parse_day_name(&n.replace(".itch", ".txt")).map(|d| d.0).unwrap_or((0, 0, 0))
    });
    let mut bad = 0;
    for f in &files {
        let r = verify::verify_file(f)?;
        let stem = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        fs::write(f.with_file_name(format!("{stem}.verify.json")), serde_json::to_string_pretty(&r)?)?;
        let px: Vec<String> = show
            .iter()
            .filter_map(|s| r.symbols.iter().find(|c| &c.symbol == s))
            .map(|c| format!("{} {:.2}->{:.2} [{:.2},{:.2}]", c.symbol, c.first_price.unwrap_or(0.0), c.last_price.unwrap_or(0.0), c.min_price.unwrap_or(0.0), c.max_price.unwrap_or(0.0)))
            .collect();
        println!(
            "{stem}  {}  {:>11} msgs  {:>10} orders  {:>6} live at end  {}",
            if r.ok { "OK  " } else { "FAIL" },
            r.messages,
            r.orders_added,
            r.orders_live_at_end,
            px.join("  ")
        );
        for p in &r.problems {
            println!("    {p}");
        }
        if !r.ok {
            bad += 1;
        }
    }
    println!("{} file(s) verified, {} with problems", files.len(), bad);
    if bad > 0 {
        bail!("{bad} file(s) failed verification");
    }
    Ok(())
}
