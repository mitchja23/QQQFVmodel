use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::filter::by_type;
use crate::itch::{self, be_u32, StockDirectory};

#[derive(Default)]
pub struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
}
type Fast = BuildHasherDefault<IdHasher>;

#[derive(Clone, Copy)]
struct Order {
    locate: u16,
    shares: u32,
    price: u32,
}

#[inline]
fn be_u64(m: &[u8], off: usize) -> u64 {
    u64::from_be_bytes(m[off..off + 8].try_into().unwrap())
}

const OPEN_NS: u64 = 34_200 * 1_000_000_000;
const CLOSE_NS: u64 = 57_600 * 1_000_000_000;

#[derive(Default, Serialize, Clone)]
pub struct SymbolCheck {
    pub symbol: String,
    pub locate: u16,
    pub regular_hours_trades: u64,
    pub first_price: Option<f64>,
    pub last_price: Option<f64>,
    pub min_price: Option<f64>,
    pub max_price: Option<f64>,
}

#[derive(Serialize)]
pub struct VerifyReport {
    pub file: String,
    pub ok: bool,
    pub problems: Vec<String>,
    pub file_bytes: u64,
    pub messages: u64,
    pub counts: BTreeMap<String, u64>,
    pub counts_match_manifest: Option<bool>,
    pub foreign_locates: u64,
    pub non_monotonic_ts: u64,
    pub trailing_bytes: u64,
    pub unknown_order_refs: u64,
    pub duplicate_adds: u64,
    pub over_executions: u64,
    pub locate_mismatches: u64,
    pub orders_added: u64,
    pub orders_live_at_end: u64,
    pub symbols: Vec<SymbolCheck>,
}

pub fn verify_file(path: &Path) -> Result<VerifyReport> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_bytes = file.metadata()?.len();
    let stem = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let mpath = path.with_file_name(format!("{stem}.manifest.json"));
    let manifest: Option<serde_json::Value> =
        fs::read_to_string(&mpath).ok().and_then(|s| serde_json::from_str(&s).ok());

    let mut counts = [0u64; 256];
    let mut orders: HashMap<u64, Order, Fast> = HashMap::with_capacity_and_hasher(1 << 22, Fast::default());
    let mut known: Vec<bool> = vec![false; 1 << 16];
    let mut syms: HashMap<u16, SymbolCheck> = HashMap::new();
    let (mut foreign, mut nonmono, mut unknown, mut dup, mut over, mut locmis, mut added) = (0u64, 0, 0, 0, 0, 0, 0);
    let mut last_ts = 0u64;

    let trade = |syms: &mut HashMap<u16, SymbolCheck>, loc: u16, ts: u64, px: u32| {
        if !(OPEN_NS..CLOSE_NS).contains(&ts) {
            return;
        }
        if let Some(s) = syms.get_mut(&loc) {
            let p = px as f64 / 10_000.0;
            s.regular_hours_trades += 1;
            s.first_price.get_or_insert(p);
            s.last_price = Some(p);
            s.min_price = Some(s.min_price.map_or(p, |m| m.min(p)));
            s.max_price = Some(s.max_price.map_or(p, |m| m.max(p)));
        }
    };

    let end = itch::scan(file, None, |m, _| {
        if m.len() < itch::HEADER_LEN {
            return Ok(());
        }
        let t = m[0];
        counts[t as usize] += 1;
        let loc = itch::locate(m);
        let ts = itch::timestamp(m);
        if ts < last_ts {
            nonmono += 1;
        }
        last_ts = ts;
        if t == b'R' {
            if let Some(r) = StockDirectory::parse(m) {
                known[loc as usize] = true;
                syms.insert(loc, SymbolCheck { symbol: r.symbol, locate: loc, ..Default::default() });
            }
        } else if loc != 0 && !known[loc as usize] {
            foreign += 1;
        }
        let mut take = |orders: &mut HashMap<u64, Order, Fast>, r: u64, n: u32| -> Option<Order> {
            match orders.get_mut(&r) {
                None => {
                    unknown += 1;
                    None
                }
                Some(o) => {
                    if o.locate != loc {
                        locmis += 1;
                    }
                    if n > o.shares {
                        over += 1;
                    }
                    let snap = *o;
                    o.shares = o.shares.saturating_sub(n);
                    if o.shares == 0 {
                        orders.remove(&r);
                    }
                    Some(snap)
                }
            }
        };
        match t {
            b'A' | b'F' if m.len() >= 36 => {
                added += 1;
                let o = Order { locate: loc, shares: be_u32(m, 20), price: be_u32(m, 32) };
                if orders.insert(be_u64(m, 11), o).is_some() {
                    dup += 1;
                }
            }
            b'E' if m.len() >= 31 => {
                if let Some(o) = take(&mut orders, be_u64(m, 11), be_u32(m, 19)) {
                    trade(&mut syms, loc, ts, o.price);
                }
            }
            b'C' if m.len() >= 36 => {
                take(&mut orders, be_u64(m, 11), be_u32(m, 19));
                if m[31] == b'Y' {
                    trade(&mut syms, loc, ts, be_u32(m, 32));
                }
            }
            b'X' if m.len() >= 23 => {
                take(&mut orders, be_u64(m, 11), be_u32(m, 19));
            }
            b'D' if m.len() >= 19 => match orders.remove(&be_u64(m, 11)) {
                None => unknown += 1,
                Some(o) if o.locate != loc => locmis += 1,
                _ => {}
            },
            b'U' if m.len() >= 35 => match orders.remove(&be_u64(m, 11)) {
                None => unknown += 1,
                Some(o) => {
                    if o.locate != loc {
                        locmis += 1;
                    }
                    added += 1;
                    let n = Order { locate: o.locate, shares: be_u32(m, 27), price: be_u32(m, 31) };
                    if orders.insert(be_u64(m, 19), n).is_some() {
                        dup += 1;
                    }
                }
            },
            b'P' if m.len() >= 44 => trade(&mut syms, loc, ts, be_u32(m, 32)),
            _ => {}
        }
        Ok(())
    })?;

    let counts_map = by_type(&counts, |_| true);
    let mut problems = Vec::new();
    let counts_match = manifest.as_ref().map(|mf| {
        let want: BTreeMap<String, u64> = serde_json::from_value(mf["counts_kept"].clone()).unwrap_or_default();
        want == counts_map
    });
    match counts_match {
        Some(false) => problems.push("message counts differ from manifest counts_kept".into()),
        None => problems.push("no readable manifest".into()),
        _ => {}
    }
    if let Some(mf) = &manifest {
        if mf["output_bytes"].as_u64() != Some(file_bytes) {
            problems.push(format!("file size {file_bytes} != manifest output_bytes {}", mf["output_bytes"]));
        }
        let found: HashSet<String> = mf["symbols_found"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v["symbol"].as_str().map(String::from)).collect())
            .unwrap_or_default();
        let here: HashSet<String> = syms.values().map(|s| s.symbol.clone()).collect();
        if found != here {
            problems.push("directory records differ from manifest symbols_found".into());
        }
    }
    for (name, v) in [
        ("trailing bytes", end.trailing),
        ("foreign-locate messages", foreign),
        ("non-monotonic timestamps", nonmono),
        ("references to unknown orders", unknown),
        ("duplicate order adds", dup),
        ("executions/cancels larger than the order", over),
        ("order/locate mismatches", locmis),
    ] {
        if v > 0 {
            problems.push(format!("{v} {name}"));
        }
    }

    let mut symbols: Vec<SymbolCheck> = syms.into_values().collect();
    symbols.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    Ok(VerifyReport {
        file: path.display().to_string(),
        ok: problems.is_empty(),
        problems,
        file_bytes,
        messages: counts.iter().sum(),
        counts: counts_map,
        counts_match_manifest: counts_match,
        foreign_locates: foreign,
        non_monotonic_ts: nonmono,
        trailing_bytes: end.trailing,
        unknown_order_refs: unknown,
        duplicate_adds: dup,
        over_executions: over,
        locate_mismatches: locmis,
        orders_added: added,
        orders_live_at_end: orders.len() as u64,
        symbols,
    })
}
