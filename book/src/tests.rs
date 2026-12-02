use crate::engine::{Config, Engine, CLOSE_NS, NS, OPEN_NS};
use crate::table::NULL;

fn hdr(t: u8, loc: u16, ts: i64, len: usize) -> Vec<u8> {
    let mut m = vec![0u8; len];
    m[0] = t;
    m[1..3].copy_from_slice(&loc.to_be_bytes());
    m[5..11].copy_from_slice(&(ts as u64).to_be_bytes()[2..8]);
    m
}
fn sym8(m: &mut [u8], off: usize, s: &str) {
    m[off..off + 8].copy_from_slice(format!("{s:<8}").as_bytes());
}
fn r(loc: u16, ts: i64, s: &str) -> Vec<u8> {
    let mut m = hdr(b'R', loc, ts, 39);
    sym8(&mut m, 11, s);
    m[19] = b'Q';
    m[21..25].copy_from_slice(&100u32.to_be_bytes());
    m
}
fn h(loc: u16, ts: i64, state: u8) -> Vec<u8> {
    let mut m = hdr(b'H', loc, ts, 25);
    m[19] = state;
    m[21..25].copy_from_slice(b"LUDP");
    m
}
fn a(loc: u16, ts: i64, oref: u64, side: u8, sh: u32, px: u32) -> Vec<u8> {
    let mut m = hdr(b'A', loc, ts, 36);
    m[11..19].copy_from_slice(&oref.to_be_bytes());
    m[19] = side;
    m[20..24].copy_from_slice(&sh.to_be_bytes());
    m[32..36].copy_from_slice(&px.to_be_bytes());
    m
}
fn e(loc: u16, ts: i64, oref: u64, n: u32, mtch: u64) -> Vec<u8> {
    let mut m = hdr(b'E', loc, ts, 31);
    m[11..19].copy_from_slice(&oref.to_be_bytes());
    m[19..23].copy_from_slice(&n.to_be_bytes());
    m[23..31].copy_from_slice(&mtch.to_be_bytes());
    m
}
fn c(loc: u16, ts: i64, oref: u64, n: u32, mtch: u64, printable: u8, px: u32) -> Vec<u8> {
    let mut m = hdr(b'C', loc, ts, 36);
    m[11..19].copy_from_slice(&oref.to_be_bytes());
    m[19..23].copy_from_slice(&n.to_be_bytes());
    m[23..31].copy_from_slice(&mtch.to_be_bytes());
    m[31] = printable;
    m[32..36].copy_from_slice(&px.to_be_bytes());
    m
}
fn x(loc: u16, ts: i64, oref: u64, n: u32) -> Vec<u8> {
    let mut m = hdr(b'X', loc, ts, 23);
    m[11..19].copy_from_slice(&oref.to_be_bytes());
    m[19..23].copy_from_slice(&n.to_be_bytes());
    m
}
fn d(loc: u16, ts: i64, oref: u64) -> Vec<u8> {
    let mut m = hdr(b'D', loc, ts, 19);
    m[11..19].copy_from_slice(&oref.to_be_bytes());
    m
}
fn u(loc: u16, ts: i64, old: u64, new: u64, sh: u32, px: u32) -> Vec<u8> {
    let mut m = hdr(b'U', loc, ts, 35);
    m[11..19].copy_from_slice(&old.to_be_bytes());
    m[19..27].copy_from_slice(&new.to_be_bytes());
    m[27..31].copy_from_slice(&sh.to_be_bytes());
    m[31..35].copy_from_slice(&px.to_be_bytes());
    m
}
fn p(loc: u16, ts: i64, sh: u32, px: u32, mtch: u64) -> Vec<u8> {
    let mut m = hdr(b'P', loc, ts, 44);
    m[19] = b'B';
    m[20..24].copy_from_slice(&sh.to_be_bytes());
    sym8(&mut m, 24, "QQQ");
    m[32..36].copy_from_slice(&px.to_be_bytes());
    m[36..44].copy_from_slice(&mtch.to_be_bytes());
    m
}

fn s(ts: i64, code: u8) -> Vec<u8> {
    let mut m = hdr(b'S', 0, ts, 12);
    m[11] = code;
    m
}
fn r_lot(loc: u16, ts: i64, sym: &str, lot: u32) -> Vec<u8> {
    let mut m = r(loc, ts, sym);
    m[21..25].copy_from_slice(&lot.to_be_bytes());
    m
}

fn run(msgs: &[Vec<u8>]) -> Engine {
    let mut eng = Engine::new(Config::default());
    for m in msgs {
        eng.process(m);
    }
    eng.finish();
    eng
}

const Q: u16 = 5;
const MS: i64 = 1_000_000;

#[test]
fn book_bbo_grid_and_tape() {
    let t = OPEN_NS;
    let msgs = vec![
        r(Q, 3 * 3600 * NS, "QQQ"),
        h(Q, 3 * 3600 * NS + 1, b'T'),
        a(Q, 8 * 3600 * NS, 1, b'B', 100, 4_000_000),
        a(Q, 8 * 3600 * NS + 1, 2, b'B', 50, 4_000_100),
        a(Q, 8 * 3600 * NS + 2, 3, b'S', 200, 4_000_300),
        a(Q, 8 * 3600 * NS + 3, 4, b'S', 100, 4_000_300),
        e(Q, t + 500 * MS, 2, 50, 77),
        x(Q, t + 500 * MS, 3, 100),
        u(Q, t + 1500 * MS, 1, 5, 300, 4_000_200),
        d(Q, t + 2 * NS, 4),
        p(Q, t + 3 * NS, 10, 4_000_250, 78),
        c(Q, t + 4 * NS, 5, 100, 79, b'Y', 4_000_200),
    ];
    let eng = run(&msgs);
    let s = &eng.syms[0];
    assert_eq!(s.name, "QQQ");

    let b = &s.bbo;
    assert_eq!(b.col("ts_ns"), &[t, t + 500 * MS, t + 1500 * MS, t + 2 * NS, t + 4 * NS]);
    assert_eq!(b.col("bid_px")[0], 4_000_100);
    assert_eq!(b.col("bid_sz")[0], 50);
    assert_eq!(b.col("rl_bid_px")[0], 4_000_000);
    assert_eq!(b.col("rl_bid_sz")[0], 100);
    assert_eq!(b.col("ask_sz")[0], 300);
    assert_eq!(b.col("ask_n")[0], 2);
    assert_eq!(b.col("bid_px")[1], 4_000_000);
    assert_eq!(b.col("ask_sz")[1], 200);
    assert_eq!(b.col("bid_px")[2], 4_000_200);
    assert_eq!(b.col("bid_sz")[2], 300);
    assert_eq!(b.col("ask_sz")[3], 100);
    assert_eq!(b.col("ask_n")[3], 1);
    assert_eq!(b.col("bid_sz")[4], 200);
    assert_eq!(b.col("trading_state")[0], b'T' as i64);

    let m = &s.mids;
    assert_eq!(m.len(), 23_400);
    assert_eq!(m.col("ts_ns")[0], t + NS);
    assert_eq!(*m.col("ts_ns").last().unwrap(), CLOSE_NS);
    assert_eq!(m.col("mid_px")[0], 4_000_150);
    assert_eq!(m.col("n_updates")[0], 1);
    assert_eq!(m.col("bid_px")[1], 4_000_200);
    assert_eq!(m.col("ask_sz")[1], 100);
    assert_eq!(m.col("n_updates")[1], 2);
    assert_eq!(m.col("last_update_ns")[1], t + 2 * NS);
    assert_eq!(m.col("mid_px")[1], 4_000_250);
    assert_eq!(m.col("n_updates")[10], 0);
    assert_eq!(m.col("last_update_ns")[10], t + 4 * NS);

    let tp = &s.trades;
    assert_eq!(tp.col("msg_type"), &[b'E' as i64, b'P' as i64, b'C' as i64]);
    assert_eq!(tp.col("price")[0], 4_000_100);
    assert_eq!(tp.col("passive_side")[0], b'B' as i64);
    assert_eq!(tp.col("shares")[0], 50);
    assert_eq!(tp.col("match_number")[0], 77);
    assert_eq!(tp.col("prev_bid_px")[0], 4_000_100);
    assert_eq!(tp.col("prev_ask_px")[0], 4_000_300);
    assert_eq!(tp.col("passive_side")[1], 0);
    assert_eq!(tp.col("price")[1], 4_000_250);
    assert_eq!(tp.col("prev_mid_px")[1], 4_000_250);
    assert_eq!(tp.col("printable")[2], 1);
    assert_eq!(tp.col("order_px")[2], 4_000_200);

    let ig = &eng.integrity;
    assert_eq!(ig.unknown_order_refs + ig.level_errors + ig.over_executions + ig.duplicate_adds, 0);
    assert_eq!(ig.orders_live_at_end, 2); 
}

#[test]
fn halt_and_locked_time_are_measured() {
    let t = OPEN_NS;
    let msgs = vec![
        r(Q, 3 * 3600 * NS, "AAPL"),
        h(Q, 3 * 3600 * NS + 1, b'T'),
        a(Q, 8 * 3600 * NS, 1, b'B', 100, 1_000_000),
        a(Q, 8 * 3600 * NS, 2, b'S', 100, 1_000_100),
        a(Q, t + 100 * NS, 3, b'B', 100, 1_000_100),
        d(Q, t + 110 * NS, 3),
        h(Q, t + 1000 * NS, b'H'),
        h(Q, t + 1300 * NS, b'T'),
    ];
    let eng = run(&msgs);
    let s = &eng.syms[0];
    let any = s.stats.any.report(eng.session_ns());
    let tot = (CLOSE_NS - OPEN_NS) as f64;
    assert_eq!(eng.session_end, CLOSE_NS);
    assert!((any.frac_locked - 10.0 * NS as f64 / tot).abs() < 1e-12);
    assert!((any.frac_not_trading - 300.0 * NS as f64 / tot).abs() < 1e-12);
    assert_eq!(any.median_spread_px, Some(100));
    assert_eq!(s.stats.rth_locked_crossed_changes, 1);
    assert_eq!(eng.halts.len(), 2);
    assert_eq!(eng.halts[0].state, 'H');
    let st = s.mids.col("trading_state");
    assert_eq!(st[1000], b'H' as i64);
    assert_eq!(st[1299], b'T' as i64);
    assert_eq!(s.mids.len(), 23_400);
    assert_eq!(s.trades.len(), 0); 
}

#[test]
fn early_close_ends_regular_hours_at_the_m_event() {
    let t = OPEN_NS;
    let close = 13 * 3600 * NS + 46_255; 
    let msgs = vec![
        r(Q, 3 * 3600 * NS, "AAPL"),
        a(Q, 8 * 3600 * NS, 1, b'B', 100, 1_000_000),
        a(Q, 8 * 3600 * NS, 2, b'S', 100, 1_000_200),
        a(Q, t + 100 * NS, 3, b'B', 100, 1_000_100), 
        d(Q, t + 110 * NS, 3),
        s(close, b'M'),
        a(Q, close + 60 * NS, 4, b'B', 100, 1_000_200),
        s(17 * 3600 * NS, b'E'),
    ];
    let eng = run(&msgs);
    assert_eq!(eng.session_end, close);
    assert!(eng.saw_end_of_market);
    let st = &eng.syms[0].stats;
    let rep = st.any.report(eng.session_ns());
    let tot = (close - OPEN_NS) as f64;
    let sum = rep.frac_normal + rep.frac_locked + rep.frac_crossed + rep.frac_one_sided + rep.frac_empty + rep.frac_not_trading;
    assert!((sum - 1.0).abs() < 1e-12, "fractions sum to {sum}");
    assert_eq!(rep.frac_locked, 0.0);
    assert!((rep.frac_spread_one_cent - 10.0 * NS as f64 / tot).abs() < 1e-12);
    assert_eq!(st.rth_locked_crossed_changes, 0);
    let m = &eng.syms[0].mids;
    assert_eq!(m.len(), 23_400);
    assert_eq!(*m.col("bid_px").last().unwrap(), 1_000_200);
}

#[test]
fn normal_day_m_event_after_1600_keeps_1600() {
    let eng = run(&[r(Q, 3 * 3600 * NS, "QQQ"), s(CLOSE_NS + 46_255, b'M')]);
    assert_eq!(eng.session_end, CLOSE_NS);
}

#[test]
fn repeated_registration_is_harmless_conflict_is_flagged() {
    let eng = run(&[
        r(Q, 3 * 3600 * NS, "QQQ"),
        r(Q, 6 * 3600 * NS, "QQQ"),
        r(7, 3 * 3600 * NS, "AAPL"),
        r_lot(7, 6 * 3600 * NS, "AAPL", 10),
    ]);
    assert_eq!(eng.integrity.repeated_registrations, 1);
    assert_eq!(eng.integrity.duplicate_registrations, 1);
    assert_eq!(eng.syms.len(), 2);
}

#[test]
fn empty_book_gives_null_mids_and_full_grid() {
    let eng = run(&[r(Q, 3 * 3600 * NS, "QQQ"), d(Q, OPEN_NS + 5, 99)]);
    let s = &eng.syms[0];
    assert_eq!(s.mids.len(), 23_400);
    assert!(s.mids.col("mid_px").iter().all(|&v| v == NULL));
    assert_eq!(s.bbo.len(), 1); 
    assert_eq!(eng.integrity.unknown_order_refs, 1);
}
