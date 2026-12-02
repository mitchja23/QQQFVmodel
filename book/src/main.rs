mod engine;
mod itch;
mod table;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};

use engine::{Config, Engine, Integrity, TimeReport, BBO_SPEC, MIDS_SPEC, NS, TRADES_SPEC};
use table::{write_parquet, Table};

const TOOL: &str = "itch-book";
const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIT_VERSION: &str = env!("GIT_VERSION");

const FORBIDDEN: &[&str] = &["d:/580project/2022trainingdataone", "d:/580project/hw"];

#[derive(Parser)]
#[command(name = TOOL, version, about = "WP2: book reconstruction, BBO, 1-second mids and trade tape from filtered ITCH 5.0")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct Opts {
    #[arg(long)]
    out_root: PathBuf,
    #[arg(long, default_value = "ALL")]
    bbo_symbols: String,
    #[arg(long, default_value = "QQQ")]
    trade_symbols: String,
    #[arg(long, default_value = "09:30:00-16:00:00")]
    bbo_window: String,
    #[arg(long)]
    allow_unverified: bool,
    #[arg(long)]
    force: bool,
}

#[derive(Subcommand)]
enum Cmd {
    Day {
        #[arg(long)]
        input: PathBuf,
        #[command(flatten)]
        opts: Opts,
    },
    Batch {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        to: Option<String>,
        #[arg(long, value_delimiter = ',')]
        dates: Vec<String>,
        #[arg(long)]
        dry_run: bool,
        #[command(flatten)]
        opts: Opts,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Day { input, opts } => {
            let cfg = make_config(&opts)?;
            match run_day(&input, &opts, &cfg)? {
                Outcome::Skipped => eprintln!("already complete, skipped (use --force to redo)"),
                Outcome::Done(m) => print_summary(&m),
            }
            Ok(())
        }
        Cmd::Batch { input_dir, from, to, dates, dry_run, opts } => cmd_batch(&input_dir, from, to, dates, dry_run, &opts),
    }
}


fn parse_hms(s: &str) -> Result<i64> {
    let p: Vec<&str> = s.trim().split(':').collect();
    if p.len() != 3 {
        bail!("bad time '{s}', expected HH:MM:SS");
    }
    let (h, m, sec): (i64, i64, i64) = (p[0].parse()?, p[1].parse()?, p[2].parse()?);
    Ok((h * 3600 + m * 60 + sec) * NS)
}

fn split_list(s: &str) -> Vec<String> {
    let mut v: Vec<String> = s.split(',').map(|x| x.trim().to_ascii_uppercase()).filter(|x| !x.is_empty()).collect();
    v.sort();
    v.dedup();
    v
}

fn make_config(o: &Opts) -> Result<Config> {
    let (a, b) = o.bbo_window.split_once('-').context("--bbo-window must be HH:MM:SS-HH:MM:SS")?;
    let bbo = split_list(&o.bbo_symbols);
    let cfg = Config {
        bbo_start: parse_hms(a)?,
        bbo_end: parse_hms(b)?,
        bbo_symbols: if bbo == ["ALL"] { Vec::new() } else { bbo },
        trade_symbols: split_list(&o.trade_symbols),
        ..Config::default()
    };
    if cfg.bbo_end <= cfg.bbo_start {
        bail!("empty --bbo-window");
    }
    Ok(cfg)
}

fn norm_path(p: &Path) -> String {
    let abs = fs::canonicalize(p).or_else(|_| std::path::absolute(p)).unwrap_or_else(|_| p.to_path_buf());
    let s = abs.to_string_lossy().replace('\\', "/");
    s.strip_prefix("//?/").unwrap_or(&s).trim_end_matches('/').to_ascii_lowercase()
}

fn norm_display(p: &Path) -> String {
    let abs = fs::canonicalize(p).or_else(|_| std::path::absolute(p)).unwrap_or_else(|_| p.to_path_buf());
    let s = abs.to_string_lossy().into_owned();
    s.strip_prefix(r"\\?\").map(str::to_string).unwrap_or(s)
}

fn check_out_root(input_dir: &Path, out_root: &Path) -> Result<()> {
    let out = norm_path(out_root);
    let mut bad: Vec<String> = FORBIDDEN.iter().map(|s| s.to_string()).collect();
    bad.push(norm_path(input_dir));
    for b in bad {
        if out == b || out.starts_with(&format!("{b}/")) {
            bail!("refusing to write under {b}; choose another --out-root");
        }
    }
    Ok(())
}

fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn parse_stem(stem: &str) -> Option<(i32, u32, u32)> {
    let d = stem.strip_prefix('S')?.get(0..6)?;
    if !d.bytes().all(|c| c.is_ascii_digit()) || !stem.get(7..)?.starts_with("-v") {
        return None;
    }
    Some((2000 + d[4..6].parse::<i32>().ok()?, d[0..2].parse().ok()?, d[2..4].parse().ok()?))
}

fn days_from_civil(y: i32, m: u32, d: u32) -> i32 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m as i32 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i32 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_iso(s: &str) -> Result<(i32, u32, u32)> {
    let p: Vec<&str> = s.trim().split('-').collect();
    if p.len() != 3 {
        bail!("bad date '{s}', expected YYYY-MM-DD");
    }
    Ok((p[0].parse()?, p[1].parse()?, p[2].parse()?))
}


#[derive(Serialize, Deserialize, Clone)]
struct OutFile {
    path: String,
    bytes: u64,
    rows: u64,
}

#[derive(Serialize, Deserialize, Clone)]
struct SymReport {
    symbol: String,
    locate: u16,
    round_lot: u64,
    bbo_rows: u64,
    rth_bbo_changes: u64,
    rth_locked_crossed_changes: u64,
    rth_rl_locked_crossed_changes: u64,
    mids_rows: u64,
    mids_null_while_trading: u64,
    odd_mids: u64,
    trades: BTreeMap<char, u64>,
    rth_any: serde_json::Value,
    rth_round_lot: serde_json::Value,
}

#[derive(Serialize, Deserialize, Clone)]
struct BookManifest {
    tool: String,
    version: String,
    git: String,
    complete: bool,
    date: String,
    input: String,
    input_size: u64,
    input_modified_unix: Option<u64>,
    input_filter_git: Option<String>,
    input_verify_ok: Option<bool>,
    config: serde_json::Value,
    outputs: BTreeMap<String, OutFile>,
    problems: Vec<String>,
    integrity: serde_json::Value,
    counts_by_type: BTreeMap<String, u64>,
    trailing_bytes: u64,
    system_events: serde_json::Value,
    halts: serde_json::Value,
    #[serde(default)]
    session_close_ns: Option<i64>,
    #[serde(default)]
    session_close_et: Option<String>,
    #[serde(default)]
    early_close: bool,
    symbols: Vec<SymReport>,
    started_unix: f64,
    elapsed_s: f64,
    read_mb_per_s: f64,
}

enum Outcome {
    Skipped,
    Done(Box<BookManifest>),
}

fn manifest_path(out_root: &Path, stem: &str) -> PathBuf {
    out_root.join("book").join(format!("{stem}.book.json"))
}

fn is_done(input: &Path, out_root: &Path, stem: &str, cfg: &Config) -> bool {
    let Ok(text) = fs::read_to_string(manifest_path(out_root, stem)) else { return false };
    let Ok(m) = serde_json::from_str::<BookManifest>(&text) else { return false };
    let Ok(md) = fs::metadata(input) else { return false };
    let outs_ok = m.outputs.values().all(|o| fs::metadata(&o.path).map(|x| x.len() == o.bytes).unwrap_or(false));
    m.complete
        && m.version == VERSION
        && m.input_size == md.len()
        && m.config == serde_json::to_value(cfg).unwrap_or_default()
        && m.outputs.len() == 3
        && outs_ok
}

fn sibling_json(input: &Path, stem: &str, suffix: &str) -> Option<serde_json::Value> {
    let p = input.with_file_name(format!("{stem}.{suffix}.json"));
    serde_json::from_str(&fs::read_to_string(p).ok()?).ok()
}


fn run_day(input: &Path, opts: &Opts, cfg: &Config) -> Result<Outcome> {
    let stem = input.file_stem().context("input has no file name")?.to_string_lossy().into_owned();
    let (y, mo, d) = parse_stem(&stem).with_context(|| format!("cannot read a date from '{stem}' (expected S<MMDDYY>-v<NN>)"))?;
    let input_dir = input.parent().unwrap_or(Path::new("."));
    check_out_root(input_dir, &opts.out_root)?;
    if !opts.force && is_done(input, &opts.out_root, &stem, cfg) {
        return Ok(Outcome::Skipped);
    }

    let filter_manifest = sibling_json(input, &stem, "manifest");
    let verify = sibling_json(input, &stem, "verify");
    let verify_ok = verify.as_ref().and_then(|v| v["ok"].as_bool());
    if verify_ok != Some(true) && !opts.allow_unverified {
        bail!("{stem}: verify.json missing or not ok (run itch-filter verify, or pass --allow-unverified)");
    }
    if filter_manifest.as_ref().and_then(|m| m["complete"].as_bool()) != Some(true) {
        bail!("{stem}: filter manifest missing or not complete");
    }

    let date = format!("{y:04}-{mo:02}-{d:02}");
    let date_days = days_from_civil(y, mo, d);
    let file = File::open(input).with_context(|| format!("opening {}", input.display()))?;
    let md = file.metadata()?;
    let size = md.len();
    let modified = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_secs());
    eprintln!("{} ({:.2} GB) {date}", input.display(), size as f64 / 1e9);

    for sub in ["bbo", "mids_1s", "trades", "book"] {
        fs::create_dir_all(opts.out_root.join(sub))?;
    }
    let mpath = manifest_path(&opts.out_root, &stem);
    if mpath.exists() {
        fs::remove_file(&mpath)?;
    }

    let started = unix_now();
    let t0 = Instant::now();
    let mut eng = Engine::new(cfg.clone());
    let mut next_report = 1u64 << 30;
    let end = itch::scan(file, |m, off| {
        eng.process(m);
        if off >= next_report {
            next_report += 1 << 30;
            let s = t0.elapsed().as_secs_f64();
            eprintln!(
                "  {:>5.1} / {:.1} GB  {:>4.0} MB/s  at {} ET",
                off as f64 / 1e9,
                size as f64 / 1e9,
                off as f64 / 1e6 / s.max(1e-9),
                itch::fmt_ts(eng.last_ts())
            );
        }
        Ok(())
    })?;
    eng.finish();
    let read_s = t0.elapsed().as_secs_f64();

    let input_disp = norm_display(input);
    let meta: Vec<(String, String)> = vec![
        ("tool".into(), TOOL.into()),
        ("version".into(), VERSION.into()),
        ("git".into(), GIT_VERSION.into()),
        ("input".into(), input_disp.clone()),
        ("input_size".into(), size.to_string()),
        ("date".into(), date.clone()),
        ("config".into(), serde_json::to_string(cfg)?),
        ("prices".into(), "integer, 1e-4 USD, raw (not split-adjusted)".into()),
        ("ts_ns".into(), "int64 nanoseconds since midnight US/Eastern".into()),
        ("session_close_ns".into(), eng.session_end.to_string()),
        (
            "session_note".into(),
            "regular hours end at session_close_ns (Nasdaq end-of-market event; 13:00 on early-close days); \
             the 1-second grid always runs to 16:00, so later rows are after the close"
                .into(),
        ),
    ];
    let mut outputs = BTreeMap::new();
    let tables: [(&str, table::Spec, fn(&engine::Sym) -> &Table); 3] = [
        ("bbo", BBO_SPEC, |s| &s.bbo),
        ("mids_1s", MIDS_SPEC, |s| &s.mids),
        ("trades", TRADES_SPEC, |s| &s.trades),
    ];
    for (key, spec, pick) in tables {
        let path = opts.out_root.join(key).join(format!("{stem}.{key}.parquet"));
        let part = path.with_extension("parquet.partial");
        let mut parts: Vec<(&str, &Table)> = eng.syms.iter().map(|s| (s.name.as_str(), pick(s))).filter(|(_, t)| t.len() > 0).collect();
        parts.sort_by(|a, b| a.0.cmp(b.0));
        let mut m = meta.clone();
        m.push(("table".into(), key.into()));
        let rows = write_parquet(&part, spec, date_days, &parts, &m)?;
        fs::rename(&part, &path)?;
        let bytes = fs::metadata(&path)?.len();
        outputs.insert(key.to_string(), OutFile { path: norm_display(&path), bytes, rows });
    }

    let ig: &Integrity = &eng.integrity;
    let mut problems = Vec::new();
    for (name, v) in [
        ("messages too short", ig.too_short),
        ("non-monotonic timestamps", ig.non_monotonic_ts),
        ("foreign-locate messages", ig.foreign_locates),
        ("conflicting R registrations (same locate, different symbol or round lot)", ig.duplicate_registrations),
        ("references to unknown orders", ig.unknown_order_refs),
        ("duplicate order adds", ig.duplicate_adds),
        ("executions/cancels larger than the order", ig.over_executions),
        ("order/locate mismatches", ig.locate_mismatches),
        ("adds with a bad side byte", ig.bad_side),
        ("price-level inconsistencies", ig.level_errors),
        ("orders live at end of day", ig.orders_live_at_end),
        ("trailing bytes", end.trailing),
    ] {
        if v > 0 {
            problems.push(format!("{v} {name}"));
        }
    }
    if !eng.saw_end_of_market {
        problems.push("no end-of-market (S M) event; regular hours assumed to end at 16:00".into());
    }
    for s in &eng.syms {
        if s.stats.mids_rows != cfg.grid_n as u64 {
            problems.push(format!("{}: {} mids rows, expected {}", s.name, s.stats.mids_rows, cfg.grid_n));
        }
    }
    if let Some(fm) = &filter_manifest {
        if fm["output_bytes"].as_u64() != Some(size) {
            problems.push("input size differs from its filter manifest".into());
        }
    }

    let tr = |r: TimeReport| serde_json::to_value(r).unwrap_or_default();
    let session_ns = eng.session_ns();
    let mut syms: Vec<SymReport> = eng
        .syms
        .iter()
        .map(|s| {
            let st = &s.stats;
            SymReport {
                symbol: s.name.clone(),
                locate: s.locate,
                round_lot: s.round_lot,
                bbo_rows: st.bbo_rows,
                rth_bbo_changes: st.rth_changes,
                rth_locked_crossed_changes: st.rth_locked_crossed_changes,
                rth_rl_locked_crossed_changes: st.rth_rl_locked_crossed_changes,
                mids_rows: st.mids_rows,
                mids_null_while_trading: st.mids_null_while_trading,
                odd_mids: st.odd_mids,
                trades: st.trades.clone(),
                rth_any: tr(st.any.report(session_ns)),
                rth_round_lot: tr(st.rl.report(session_ns)),
            }
        })
        .collect();
    syms.sort_by(|a, b| a.symbol.cmp(&b.symbol));

    let counts: BTreeMap<String, u64> = eng
        .counts
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(t, n)| ((t as u8 as char).to_string(), *n))
        .collect();
    let m = BookManifest {
        tool: TOOL.into(),
        version: VERSION.into(),
        git: GIT_VERSION.into(),
        complete: true,
        date,
        input: input_disp,
        input_size: size,
        input_modified_unix: modified,
        input_filter_git: filter_manifest.as_ref().and_then(|m| m["git"].as_str().map(String::from)),
        input_verify_ok: verify_ok,
        config: serde_json::to_value(cfg)?,
        outputs,
        problems,
        integrity: serde_json::to_value(ig)?,
        counts_by_type: counts,
        trailing_bytes: end.trailing,
        system_events: serde_json::to_value(&eng.system_events)?,
        halts: serde_json::to_value(&eng.halts)?,
        session_close_ns: Some(eng.session_end),
        session_close_et: Some(itch::fmt_ts(eng.session_end)),
        early_close: eng.session_end < engine::CLOSE_NS,
        symbols: syms,
        started_unix: started,
        elapsed_s: t0.elapsed().as_secs_f64(),
        read_mb_per_s: end.consumed as f64 / 1e6 / read_s.max(1e-9),
    };
    let tmp = mpath.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(&m)?)?;
    fs::rename(&tmp, &mpath)?;
    Ok(Outcome::Done(Box::new(m)))
}

fn print_summary(m: &BookManifest) {
    let o = |k: &str| m.outputs.get(k).map_or("-".to_string(), |f| format!("{} rows, {:.0} MB", f.rows, f.bytes as f64 / 1e6));
    eprintln!("done {}: {:.0} s ({:.0} MB/s read)", m.date, m.elapsed_s, m.read_mb_per_s);
    eprintln!("  bbo     {}", o("bbo"));
    eprintln!("  mids_1s {}", o("mids_1s"));
    eprintln!("  trades  {}", o("trades"));
    if m.early_close {
        eprintln!("  EARLY CLOSE: regular hours end at {} ET", m.session_close_et.as_deref().unwrap_or("?"));
    }
    if let Some(q) = m.symbols.iter().find(|s| s.symbol == "QQQ") {
        let a = &q.rth_any;
        eprintln!(
            "  QQQ: median spread {} (1e-4 $), one cent {:.1}% of two-sided time, locked {:.4}%, crossed {:.4}%",
            a["median_spread_px"],
            100.0 * a["frac_spread_one_cent"].as_f64().unwrap_or(0.0),
            100.0 * a["frac_locked"].as_f64().unwrap_or(0.0),
            100.0 * a["frac_crossed"].as_f64().unwrap_or(0.0)
        );
    }
    let lc: f64 = m
        .symbols
        .iter()
        .map(|s| s.rth_any["frac_locked"].as_f64().unwrap_or(0.0) + s.rth_any["frac_crossed"].as_f64().unwrap_or(0.0))
        .fold(0.0, f64::max);
    eprintln!("  worst symbol locked+crossed time (state T, regular hours): {:.4}%", 100.0 * lc);
    if m.problems.is_empty() {
        eprintln!("  no problems");
    }
    for p in &m.problems {
        eprintln!("  PROBLEM: {p}");
    }
}


fn cmd_batch(input_dir: &Path, from: Option<String>, to: Option<String>, dates: Vec<String>, dry_run: bool, opts: &Opts) -> Result<()> {
    let cfg = make_config(opts)?;
    check_out_root(input_dir, &opts.out_root)?;
    let from = from.as_deref().map(parse_iso).transpose()?;
    let to = to.as_deref().map(parse_iso).transpose()?;
    let dates: Vec<_> = dates.iter().map(|d| parse_iso(d)).collect::<Result<_>>()?;
    let mut days = Vec::new();
    for e in fs::read_dir(input_dir).with_context(|| format!("listing {}", input_dir.display()))? {
        let p = e?.path();
        if p.extension().is_none_or(|x| x != "itch") {
            continue;
        }
        let stem = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let Some(date) = parse_stem(&stem) else { continue };
        if from.is_some_and(|f| date < f) || to.is_some_and(|t| date > t) || (!dates.is_empty() && !dates.contains(&date)) {
            continue;
        }
        days.push((date, p));
    }
    days.sort();
    if days.is_empty() {
        bail!("no S<MMDDYY>-v<NN>.itch files matched in {}", input_dir.display());
    }
    eprintln!("{} day(s), output {}", days.len(), opts.out_root.display());
    let (mut done, mut skipped, mut failed, mut with_problems) = (0, 0, Vec::new(), Vec::new());
    let t0 = Instant::now();
    for (i, (date, path)) in days.iter().enumerate() {
        let label = format!("[{}/{}] {:04}-{:02}-{:02}", i + 1, days.len(), date.0, date.1, date.2);
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        if dry_run {
            let st = if !opts.force && is_done(path, &opts.out_root, &stem, &cfg) { "done, would skip" } else { "would build" };
            eprintln!("{label} {st}");
            continue;
        }
        eprintln!("{label}");
        match run_day(path, opts, &cfg) {
            Ok(Outcome::Skipped) => {
                eprintln!("  already complete, skipped");
                skipped += 1;
            }
            Ok(Outcome::Done(m)) => {
                print_summary(&m);
                if !m.problems.is_empty() {
                    with_problems.push(label.clone());
                }
                done += 1;
            }
            Err(e) => {
                eprintln!("  FAILED: {e:#}");
                failed.push(label);
            }
        }
    }
    eprintln!(
        "batch finished in {:.0} min: {done} built, {skipped} skipped, {} failed, {} with problems",
        t0.elapsed().as_secs_f64() / 60.0,
        failed.len(),
        with_problems.len()
    );
    if !with_problems.is_empty() {
        eprintln!("  days with problems: {}", with_problems.join(", "));
    }
    if !failed.is_empty() {
        bail!("failed days: {}", failed.join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod main_tests {
    use super::*;

    #[test]
    fn stems_and_dates() {
        assert_eq!(parse_stem("S010322-v50"), Some((2022, 1, 3)));
        assert_eq!(parse_stem("S123022-v50"), Some((2022, 12, 30)));
        assert_eq!(parse_stem("notes"), None);
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2022, 1, 3), 18_995);
        assert_eq!(parse_hms("09:30:00").unwrap(), engine::OPEN_NS);
    }

    #[test]
    fn forbidden_out_roots() {
        assert!(check_out_root(Path::new("D:/580Project/filtered"), Path::new("D:/580Project/2022TrainingDataOne/x")).is_err());
        assert!(check_out_root(Path::new("D:/580Project/filtered"), Path::new("D:/580Project/hw")).is_err());
        assert!(check_out_root(Path::new("D:/580Project/filtered"), Path::new("D:/580Project/filtered")).is_err());
        assert!(check_out_root(Path::new("D:/580Project/filtered"), Path::new("G:/580Project/derived")).is_ok());
    }
}
