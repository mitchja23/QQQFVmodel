use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use serde::Serialize;

use crate::itch::{self, be_u32, be_u64};
use crate::table::{Kind, Spec, Table, NULL};

pub const NS: i64 = 1_000_000_000;
pub const OPEN_NS: i64 = 34_200 * NS;
pub const CLOSE_NS: i64 = 57_600 * NS;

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


pub const BBO_SPEC: Spec = &[
    ("ts_ns", Kind::I64),
    ("bid_px", Kind::OptI64),
    ("bid_sz", Kind::I64),
    ("bid_n", Kind::I32),
    ("ask_px", Kind::OptI64),
    ("ask_sz", Kind::I64),
    ("ask_n", Kind::I32),
    ("rl_bid_px", Kind::OptI64),
    ("rl_bid_sz", Kind::I64),
    ("rl_ask_px", Kind::OptI64),
    ("rl_ask_sz", Kind::I64),
    ("trading_state", Kind::Char),
];

pub const MIDS_SPEC: Spec = &[
    ("ts_ns", Kind::I64),
    ("bid_px", Kind::OptI64),
    ("ask_px", Kind::OptI64),
    ("mid_px", Kind::OptI64),
    ("bid_sz", Kind::I64),
    ("ask_sz", Kind::I64),
    ("rl_bid_px", Kind::OptI64),
    ("rl_ask_px", Kind::OptI64),
    ("rl_mid_px", Kind::OptI64),
    ("last_update_ns", Kind::OptI64),
    ("n_updates", Kind::I32),
    ("trading_state", Kind::Char),
];

pub const TRADES_SPEC: Spec = &[
    ("ts_ns", Kind::I64),
    ("msg_type", Kind::Char),
    ("order_ref", Kind::OptI64),
    ("match_number", Kind::OptI64),
    ("price", Kind::OptI64),
    ("shares", Kind::OptI64),
    ("passive_side", Kind::OptChar),
    ("printable", Kind::OptBool),
    ("order_px", Kind::OptI64),
    ("cross_type", Kind::OptChar),
    ("prev_bid_px", Kind::OptI64),
    ("prev_ask_px", Kind::OptI64),
    ("prev_mid_px", Kind::OptI64),
    ("prev_bid_sz", Kind::I64),
    ("prev_ask_sz", Kind::I64),
    ("trading_state", Kind::Char),
];


#[derive(Clone, Copy)]
struct Order {
    sym: u32,
    side: u8,
    price: u32,
    shares: u32,
}

#[derive(Clone, Copy, Default)]
struct Level {
    shares: u64,
    orders: u32,
}

#[derive(Default)]
pub struct Book {
    bids: BTreeMap<u32, Level>,
    asks: BTreeMap<u32, Level>,
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Quote {
    pub bid: u32,
    pub bid_sz: u64,
    pub bid_n: u32,
    pub ask: u32,
    pub ask_sz: u64,
    pub ask_n: u32,
    pub rl_bid: u32,
    pub rl_bid_sz: u64,
    pub rl_ask: u32,
    pub rl_ask_sz: u64,
    pub state: u8,
}

#[inline]
fn opt(px: u32) -> i64 {
    if px == 0 { NULL } else { px as i64 }
}

#[inline]
fn mid(bid: u32, ask: u32) -> i64 {
    if bid == 0 || ask == 0 { NULL } else { (bid as i64 + ask as i64) / 2 }
}

impl Book {
    fn side(&mut self, s: u8) -> &mut BTreeMap<u32, Level> {
        if s == b'B' { &mut self.bids } else { &mut self.asks }
    }

    fn add(&mut self, s: u8, px: u32, sh: u32) {
        let l = self.side(s).entry(px).or_default();
        l.shares += sh as u64;
        l.orders += 1;
    }

    fn reduce(&mut self, s: u8, px: u32, sh: u32, gone: bool) -> bool {
        let side = self.side(s);
        let Some(l) = side.get_mut(&px) else { return false };
        let mut ok = l.shares >= sh as u64 && l.orders >= 1;
        l.shares = l.shares.saturating_sub(sh as u64);
        if gone {
            l.orders = l.orders.saturating_sub(1);
        }
        if l.orders == 0 {
            ok &= l.shares == 0;
            side.remove(&px);
        }
        ok
    }

    pub fn quote(&self, round_lot: u64, state: u8) -> Quote {
        let (bid, bid_sz, bid_n) = self.bids.iter().next_back().map_or((0, 0, 0), |(p, l)| (*p, l.shares, l.orders));
        let (ask, ask_sz, ask_n) = self.asks.iter().next().map_or((0, 0, 0), |(p, l)| (*p, l.shares, l.orders));
        let (rl_bid, rl_bid_sz) = self.bids.iter().rev().find(|(_, l)| l.shares >= round_lot).map_or((0, 0), |(p, l)| (*p, l.shares));
        let (rl_ask, rl_ask_sz) = self.asks.iter().find(|(_, l)| l.shares >= round_lot).map_or((0, 0), |(p, l)| (*p, l.shares));
        Quote { bid, bid_sz, bid_n, ask, ask_sz, ask_n, rl_bid, rl_bid_sz, rl_ask, rl_ask_sz, state }
    }
}



#[derive(Clone, Copy, PartialEq, Eq)]
enum Cat {
    NotTrading,
    Empty,
    OneSided,
    Locked,
    Crossed,
    Normal,
}

fn classify(bid: u32, ask: u32, state: u8) -> Cat {
    if state != b'T' {
        Cat::NotTrading
    } else if bid == 0 && ask == 0 {
        Cat::Empty
    } else if bid == 0 || ask == 0 {
        Cat::OneSided
    } else if bid > ask {
        Cat::Crossed
    } else if bid == ask {
        Cat::Locked
    } else {
        Cat::Normal
    }
}

#[derive(Default, Clone)]
pub struct TimeSplit {
    pub not_trading: u64,
    pub empty: u64,
    pub one_sided: u64,
    pub locked: u64,
    pub crossed: u64,
    pub normal: u64,
    pub spread_ns: HashMap<u32, u64>,
}

impl TimeSplit {
    fn add(&mut self, bid: u32, ask: u32, state: u8, d: u64) {
        match classify(bid, ask, state) {
            Cat::NotTrading => self.not_trading += d,
            Cat::Empty => self.empty += d,
            Cat::OneSided => self.one_sided += d,
            Cat::Locked => self.locked += d,
            Cat::Crossed => self.crossed += d,
            Cat::Normal => {
                self.normal += d;
                *self.spread_ns.entry(ask - bid).or_default() += d;
            }
        }
    }

    /// `session_ns`: length of the regular session (open to the end-of-market `M` event).
    pub fn report(&self, session_ns: i64) -> TimeReport {
        let tot = session_ns.max(1) as f64;
        let mut sp: Vec<(u32, u64)> = self.spread_ns.iter().map(|(k, v)| (*k, *v)).collect();
        sp.sort();
        let total: u64 = sp.iter().map(|x| x.1).sum();
        let mut acc = 0u64;
        let mut median = None;
        for (s, d) in &sp {
            acc += d;
            if median.is_none() && 2 * acc >= total && total > 0 {
                median = Some(*s);
            }
        }
        let one_tick = sp.iter().find(|x| x.0 == 100).map_or(0, |x| x.1);
        TimeReport {
            frac_normal: self.normal as f64 / tot,
            frac_locked: self.locked as f64 / tot,
            frac_crossed: self.crossed as f64 / tot,
            frac_one_sided: self.one_sided as f64 / tot,
            frac_empty: self.empty as f64 / tot,
            frac_not_trading: self.not_trading as f64 / tot,
            median_spread_px: median,
            frac_spread_one_cent: if total > 0 { one_tick as f64 / total as f64 } else { 0.0 },
            mean_spread_px: if total > 0 { sp.iter().map(|(s, d)| *s as f64 * *d as f64).sum::<f64>() / total as f64 } else { 0.0 },
        }
    }
}

#[derive(Serialize, Clone)]
pub struct TimeReport {
    pub frac_normal: f64,
    pub frac_locked: f64,
    pub frac_crossed: f64,
    pub frac_one_sided: f64,
    pub frac_empty: f64,
    pub frac_not_trading: f64,
    pub median_spread_px: Option<u32>,
    pub frac_spread_one_cent: f64,
    pub mean_spread_px: f64,
}

#[derive(Default)]
pub struct SymStats {
    pub any: TimeSplit,
    pub rl: TimeSplit,
    pub bbo_rows: u64,
    pub rth_changes: u64,
    pub rth_locked_crossed_changes: u64,
    pub rth_rl_locked_crossed_changes: u64,
    pub mids_rows: u64,
    pub mids_null_while_trading: u64,
    pub odd_mids: u64,
    pub trades: BTreeMap<char, u64>,
}

impl SymStats {
    fn accumulate(&mut self, q: &Quote, from: i64, to: i64, session_end: i64) {
        let a = from.max(OPEN_NS);
        let b = to.min(session_end);
        if b <= a {
            return;
        }
        let d = (b - a) as u64;
        self.any.add(q.bid, q.ask, q.state, d);
        self.rl.add(q.rl_bid, q.rl_ask, q.state, d);
    }
}


#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Config {
    pub bbo_start: i64,
    pub bbo_end: i64,
    pub grid_first: i64,
    pub grid_step: i64,
    pub grid_n: usize,
    pub bbo_symbols: Vec<String>,
    pub trade_symbols: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bbo_start: OPEN_NS,
            bbo_end: CLOSE_NS,
            grid_first: OPEN_NS + NS,
            grid_step: NS,
            grid_n: 23_400,
            bbo_symbols: Vec::new(),
            trade_symbols: vec!["QQQ".into()],
        }
    }
}

pub struct Sym {
    pub name: String,
    pub locate: u16,
    pub round_lot: u64,
    book: Book,
    state: u8,
    dirty: bool,
    committed: Quote,
    since: i64,
    last_change: i64,
    updates_in_sec: i64,
    want_bbo: bool,
    want_trades: bool,
    pub stats: SymStats,
    pub bbo: Table,
    pub mids: Table,
    pub trades: Table,
}

impl Sym {
    fn push_bbo(&mut self, ts: i64, q: &Quote) {
        self.stats.bbo_rows += 1;
        self.bbo.push(&[
            ts,
            opt(q.bid),
            q.bid_sz as i64,
            q.bid_n as i64,
            opt(q.ask),
            q.ask_sz as i64,
            q.ask_n as i64,
            opt(q.rl_bid),
            q.rl_bid_sz as i64,
            opt(q.rl_ask),
            q.rl_ask_sz as i64,
            q.state as i64,
        ]);
    }

    fn on_change(&mut self, ts: i64, q: Quote, cfg: &Config, session_end: i64) {
        let old = self.committed;
        self.stats.accumulate(&old, self.since, ts, session_end);
        self.since = ts;
        if self.want_bbo && ts > cfg.bbo_start && ts <= cfg.bbo_end {
            self.push_bbo(ts, &q);
        }
        if ts > cfg.grid_first - cfg.grid_step {
            self.updates_in_sec += 1;
        }
        if ts > OPEN_NS && ts <= session_end {
            self.stats.rth_changes += 1;
            if matches!(classify(q.bid, q.ask, q.state), Cat::Locked | Cat::Crossed) {
                self.stats.rth_locked_crossed_changes += 1;
            }
            if matches!(classify(q.rl_bid, q.rl_ask, q.state), Cat::Locked | Cat::Crossed) {
                self.stats.rth_rl_locked_crossed_changes += 1;
            }
        }
        self.committed = q;
        self.last_change = ts;
    }

    fn sample(&mut self, g: i64) {
        let q = self.committed;
        let m = mid(q.bid, q.ask);
        if m != NULL && (q.bid as i64 + q.ask as i64) % 2 != 0 {
            self.stats.odd_mids += 1;
        }
        if m == NULL && q.state == b'T' {
            self.stats.mids_null_while_trading += 1;
        }
        self.stats.mids_rows += 1;
        self.mids.push(&[
            g,
            opt(q.bid),
            opt(q.ask),
            m,
            q.bid_sz as i64,
            q.ask_sz as i64,
            opt(q.rl_bid),
            opt(q.rl_ask),
            mid(q.rl_bid, q.rl_ask),
            if self.last_change > 0 { self.last_change } else { NULL },
            self.updates_in_sec,
            q.state as i64,
        ]);
        self.updates_in_sec = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_trade(&mut self, ts: i64, t: u8, oref: i64, mtch: i64, px: i64, sh: i64, side: u8, printable: i64, order_px: i64, cross: u8) {
        *self.stats.trades.entry(t as char).or_default() += 1;
        let q = self.committed;
        self.trades.push(&[
            ts,
            t as i64,
            oref,
            mtch,
            px,
            sh,
            side as i64,
            printable,
            order_px,
            cross as i64,
            opt(q.bid),
            opt(q.ask),
            mid(q.bid, q.ask),
            q.bid_sz as i64,
            q.ask_sz as i64,
            self.state as i64,
        ]);
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct HaltEvent {
    pub symbol: String,
    pub timestamp_ns: i64,
    pub time_et: String,
    pub state: char,
    pub reason: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct SystemEvent {
    pub code: char,
    pub timestamp_ns: i64,
    pub time_et: String,
}

#[derive(Default, Serialize, Clone, Debug)]
pub struct Integrity {
    pub messages: u64,
    pub too_short: u64,
    pub non_monotonic_ts: u64,
    pub foreign_locates: u64,
    /// a locate registered again with a different symbol or round lot (a real conflict)
    pub duplicate_registrations: u64,
    /// a locate registered again with the same symbol and round lot (harmless; Nasdaq re-sends the directory)
    pub repeated_registrations: u64,
    pub unknown_order_refs: u64,
    pub duplicate_adds: u64,
    pub over_executions: u64,
    pub locate_mismatches: u64,
    pub bad_side: u64,
    pub level_errors: u64,
    pub orders_live_at_end: u64,
}

pub struct Engine {
    pub cfg: Config,
    pub syms: Vec<Sym>,
    loc2sym: Vec<u32>,
    orders: HashMap<u64, Order, Fast>,
    cur_ts: i64,
    dirty: Vec<u32>,
    next_k: usize,
    snap_done: bool,
    finished: bool,
    pub counts: [u64; 256],
    pub integrity: Integrity,
    pub system_events: Vec<SystemEvent>,
    pub halts: Vec<HaltEvent>,
    /// End of regular hours: the first `S` event `M` (end of market hours), capped at 16:00.
    /// Stays at 16:00 if no `M` event is seen. 13:00 on early-close days.
    pub session_end: i64,
    pub saw_end_of_market: bool,
}

const NONE: u32 = u32::MAX;

impl Engine {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            syms: Vec::new(),
            loc2sym: vec![NONE; 1 << 16],
            orders: HashMap::with_capacity_and_hasher(1 << 22, Fast::default()),
            cur_ts: 0,
            dirty: Vec::new(),
            next_k: 0,
            snap_done: false,
            finished: false,
            counts: [0; 256],
            integrity: Integrity::default(),
            system_events: Vec::new(),
            halts: Vec::new(),
            session_end: CLOSE_NS,
            saw_end_of_market: false,
        }
    }

    pub fn session_ns(&self) -> i64 {
        self.session_end - OPEN_NS
    }

    fn system_event(&mut self, code: u8, ts: i64) {
        self.system_events.push(SystemEvent { code: code as char, timestamp_ns: ts, time_et: itch::fmt_ts(ts) });
        if code == b'M' && !self.saw_end_of_market {
            self.saw_end_of_market = true;
            self.session_end = ts.clamp(OPEN_NS, CLOSE_NS);
        }
    }

    pub fn last_ts(&self) -> i64 {
        self.cur_ts
    }

    #[inline]
    fn sym_of(&mut self, loc: u16) -> Option<u32> {
        let s = self.loc2sym[loc as usize];
        if s == NONE {
            if loc != 0 {
                self.integrity.foreign_locates += 1;
            }
            None
        } else {
            Some(s)
        }
    }

    #[inline]
    fn mark(&mut self, si: u32) {
        let s = &mut self.syms[si as usize];
        if !s.dirty {
            s.dirty = true;
            self.dirty.push(si);
        }
    }

    fn register(&mut self, loc: u16, name: String, round_lot: u32) {
        let existing = self.loc2sym[loc as usize];
        if existing != NONE {
            let s = &self.syms[existing as usize];
            let rl = if round_lot == 0 { 100 } else { round_lot as u64 };
            if s.name == name && s.round_lot == rl {
                self.integrity.repeated_registrations += 1;
            } else {
                self.integrity.duplicate_registrations += 1;
            }
            return;
        }
        let want_bbo = self.cfg.bbo_symbols.is_empty() || self.cfg.bbo_symbols.contains(&name);
        let want_trades = self.cfg.trade_symbols.contains(&name);
        let q = Quote { state: b'T', ..Default::default() };
        self.loc2sym[loc as usize] = self.syms.len() as u32;
        self.syms.push(Sym {
            name,
            locate: loc,
            round_lot: if round_lot == 0 { 100 } else { round_lot as u64 },
            book: Book::default(),
            state: b'T',
            dirty: false,
            committed: q,
            since: 0,
            last_change: 0,
            updates_in_sec: 0,
            want_bbo,
            want_trades,
            stats: SymStats::default(),
            bbo: Table::new(BBO_SPEC),
            mids: Table::new(MIDS_SPEC),
            trades: Table::new(TRADES_SPEC),
        });
    }

    fn commit(&mut self) {
        let ts = self.cur_ts;
        let end = self.session_end;
        let mut dirty = std::mem::take(&mut self.dirty);
        for &si in &dirty {
            let s = &mut self.syms[si as usize];
            s.dirty = false;
            let q = s.book.quote(s.round_lot, s.state);
            if q != s.committed {
                s.on_change(ts, q, &self.cfg, end);
            }
        }
        dirty.clear();
        self.dirty = dirty;
    }

    fn advance(&mut self, new_ts: i64) {
        self.commit();
        if !self.snap_done && new_ts > self.cfg.bbo_start {
            let t = self.cfg.bbo_start;
            for s in self.syms.iter_mut().filter(|s| s.want_bbo) {
                let q = s.committed;
                s.push_bbo(t, &q);
            }
            self.snap_done = true;
        }
        while self.next_k < self.cfg.grid_n {
            let g = self.cfg.grid_first + self.next_k as i64 * self.cfg.grid_step;
            if g >= new_ts {
                break;
            }
            for s in self.syms.iter_mut() {
                s.sample(g);
            }
            self.next_k += 1;
        }
        self.cur_ts = new_ts;
    }

    pub fn process(&mut self, m: &[u8]) {
        if m.len() < itch::HEADER_LEN {
            self.integrity.too_short += 1;
            return;
        }
        let t = m[0];
        self.counts[t as usize] += 1;
        self.integrity.messages += 1;
        let ts = itch::timestamp(m) as i64;
        if ts > self.cur_ts {
            self.advance(ts);
        } else if ts < self.cur_ts {
            self.integrity.non_monotonic_ts += 1;
        }
        let loc = itch::locate(m);
        let len = m.len();
        match t {
            b'R' if len >= 39 => self.register(loc, itch::symbol_str(m, 11), be_u32(m, 21)),
            b'S' if len >= 12 => self.system_event(m[11], ts),
            b'H' if len >= 25 => {
                if let Some(si) = self.sym_of(loc) {
                    let st = m[19];
                    let s = &mut self.syms[si as usize];
                    let first = s.state == b'T' && st == b'T';
                    if !first || ts > OPEN_NS {
                        self.halts.push(HaltEvent {
                            symbol: s.name.clone(),
                            timestamp_ns: ts,
                            time_et: itch::fmt_ts(ts),
                            state: st as char,
                            reason: String::from_utf8_lossy(&m[21..25]).trim().to_string(),
                        });
                    }
                    s.state = st;
                    self.mark(si);
                }
            }
            b'A' | b'F' if len >= 36 => {
                if let Some(si) = self.sym_of(loc) {
                    let side = m[19];
                    if side != b'B' && side != b'S' {
                        self.integrity.bad_side += 1;
                        return;
                    }
                    let o = Order { sym: si, side, price: be_u32(m, 32), shares: be_u32(m, 20) };
                    if self.orders.insert(be_u64(m, 11), o).is_some() {
                        self.integrity.duplicate_adds += 1;
                    }
                    self.syms[si as usize].book.add(side, o.price, o.shares);
                    self.mark(si);
                }
            }
            b'E' if len >= 31 => {
                let (r, n) = (be_u64(m, 11), be_u32(m, 19));
                if let Some(o) = self.take(r, n, loc) {
                    let s = &mut self.syms[o.sym as usize];
                    if s.want_trades {
                        s.push_trade(ts, b'E', r as i64, be_u64(m, 23) as i64, o.price as i64, n as i64, o.side, 1, o.price as i64, 0);
                    }
                }
            }
            b'C' if len >= 36 => {
                let (r, n) = (be_u64(m, 11), be_u32(m, 19));
                if let Some(o) = self.take(r, n, loc) {
                    let s = &mut self.syms[o.sym as usize];
                    if s.want_trades {
                        let printable = (m[31] == b'Y') as i64;
                        s.push_trade(ts, b'C', r as i64, be_u64(m, 23) as i64, be_u32(m, 32) as i64, n as i64, o.side, printable, o.price as i64, 0);
                    }
                }
            }
            b'X' if len >= 23 => {
                self.take(be_u64(m, 11), be_u32(m, 19), loc);
            }
            b'D' if len >= 19 => match self.orders.remove(&be_u64(m, 11)) {
                None => self.integrity.unknown_order_refs += 1,
                Some(o) => {
                    if self.syms[o.sym as usize].locate != loc {
                        self.integrity.locate_mismatches += 1;
                    }
                    if !self.syms[o.sym as usize].book.reduce(o.side, o.price, o.shares, true) {
                        self.integrity.level_errors += 1;
                    }
                    self.mark(o.sym);
                }
            },
            b'U' if len >= 35 => match self.orders.remove(&be_u64(m, 11)) {
                None => self.integrity.unknown_order_refs += 1,
                Some(o) => {
                    if self.syms[o.sym as usize].locate != loc {
                        self.integrity.locate_mismatches += 1;
                    }
                    let b = &mut self.syms[o.sym as usize].book;
                    if !b.reduce(o.side, o.price, o.shares, true) {
                        self.integrity.level_errors += 1;
                    }
                    let n = Order { sym: o.sym, side: o.side, price: be_u32(m, 31), shares: be_u32(m, 27) };
                    b.add(n.side, n.price, n.shares);
                    if self.orders.insert(be_u64(m, 19), n).is_some() {
                        self.integrity.duplicate_adds += 1;
                    }
                    self.mark(o.sym);
                }
            },
            b'P' if len >= 44 => {
                if let Some(si) = self.sym_of(loc) {
                    let s = &mut self.syms[si as usize];
                    if s.want_trades {
                        s.push_trade(ts, b'P', be_u64(m, 11) as i64, be_u64(m, 36) as i64, be_u32(m, 32) as i64, be_u32(m, 20) as i64, 0, 1, NULL, 0);
                    }
                }
            }
            b'Q' if len >= 40 => {
                if let Some(si) = self.sym_of(loc) {
                    let s = &mut self.syms[si as usize];
                    if s.want_trades {
                        s.push_trade(ts, b'Q', NULL, be_u64(m, 31) as i64, be_u32(m, 27) as i64, be_u64(m, 11) as i64, 0, 1, NULL, m[39]);
                    }
                }
            }
            b'B' if len >= 19 => {
                if let Some(si) = self.sym_of(loc) {
                    let s = &mut self.syms[si as usize];
                    if s.want_trades {
                        s.push_trade(ts, b'B', NULL, be_u64(m, 11) as i64, NULL, NULL, 0, NULL, NULL, 0);
                    }
                }
            }
            _ => {}
        }
    }

    fn take(&mut self, r: u64, n: u32, loc: u16) -> Option<Order> {
        let Some(o) = self.orders.get_mut(&r) else {
            self.integrity.unknown_order_refs += 1;
            return None;
        };
        if n > o.shares {
            self.integrity.over_executions += 1;
        }
        let snap = *o;
        let n = n.min(o.shares);
        o.shares -= n;
        let gone = o.shares == 0;
        if gone {
            self.orders.remove(&r);
        }
        let s = &mut self.syms[snap.sym as usize];
        if s.locate != loc {
            self.integrity.locate_mismatches += 1;
        }
        if !s.book.reduce(snap.side, snap.price, n, gone) {
            self.integrity.level_errors += 1;
        }
        self.mark(snap.sym);
        Some(snap)
    }

    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.advance(i64::MAX);
        let end = self.session_end;
        for s in self.syms.iter_mut() {
            let q = s.committed;
            s.stats.accumulate(&q, s.since, end, end);
        }
        self.integrity.orders_live_at_end = self.orders.len() as u64;
        self.finished = true;
    }
}
