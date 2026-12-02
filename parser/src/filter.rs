use std::collections::{BTreeMap, HashSet};

use serde::Serialize;

use crate::itch::{self, StockDirectory};

#[derive(Debug, Clone, Serialize)]
pub struct SystemEvent {
    pub code: char,
    pub timestamp_ns: u64,
    pub time_et: String,
}

pub struct Stats {
    pub total: [u64; 256],
    pub kept: [u64; 256],
    pub len_mismatch: [u64; 256],
    pub kept_bytes: u64,
    pub zero_len: u64,
    pub too_short: u64,
    pub orphans: u64,
    pub first_ts: Option<u64>,
    pub last_ts: u64,
    pub non_monotonic_ts: u64,
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            total: [0; 256],
            kept: [0; 256],
            len_mismatch: [0; 256],
            kept_bytes: 0,
            zero_len: 0,
            too_short: 0,
            orphans: 0,
            first_ts: None,
            last_ts: 0,
            non_monotonic_ts: 0,
        }
    }
}

impl Stats {
    pub fn messages_total(&self) -> u64 {
        self.total.iter().sum()
    }
    pub fn messages_kept(&self) -> u64 {
        self.kept.iter().sum()
    }
    pub fn unknown_types(&self) -> BTreeMap<String, u64> {
        by_type(&self.total, |t| itch::expected_len(t).is_none())
    }
}

pub fn by_type(a: &[u64; 256], pred: impl Fn(u8) -> bool) -> BTreeMap<String, u64> {
    (0..=255u8)
        .filter(|&t| a[t as usize] > 0 && pred(t))
        .map(|t| (type_key(t), a[t as usize]))
        .collect()
}

pub fn type_key(t: u8) -> String {
    if t.is_ascii_graphic() {
        (t as char).to_string()
    } else {
        format!("0x{t:02x}")
    }
}

pub struct FilterState {
    wanted: HashSet<Vec<u8>>,
    keep: Vec<bool>,
    seen: Vec<bool>,
    pub stats: Stats,
    pub directory: Vec<StockDirectory>,
    pub events: Vec<SystemEvent>,
}

impl FilterState {
    pub fn new(wanted: &[String]) -> Self {
        Self {
            wanted: wanted.iter().map(|s| s.as_bytes().to_vec()).collect(),
            keep: vec![false; 1 << 16],
            seen: vec![false; 1 << 16],
            stats: Stats::default(),
            directory: Vec::new(),
            events: Vec::new(),
        }
    }


    #[inline]
    pub fn process(&mut self, m: &[u8]) -> bool {
        let st = &mut self.stats;
        if m.is_empty() {
            st.zero_len += 1;
            return false;
        }
        let t = m[0];
        st.total[t as usize] += 1;
        let exp = itch::expected_len(t);
        if let Some(e) = exp {
            if e != m.len() {
                st.len_mismatch[t as usize] += 1;
            }
        }
        if m.len() < itch::HEADER_LEN {
            st.too_short += 1;
            return false;
        }
        let ts = itch::timestamp(m);
        if st.first_ts.is_none() {
            st.first_ts = Some(ts);
        }
        if ts < st.last_ts {
            st.non_monotonic_ts += 1;
        }
        st.last_ts = ts;

        if exp.is_none() {
            return false;
        }
        let loc = itch::locate(m) as usize;
        match t {
            b'R' => {
                if let Some(r) = StockDirectory::parse(m) {
                    self.seen[loc] = true;
                    if self.wanted.contains(r.symbol.as_bytes()) {
                        self.keep[loc] = true;
                    }
                    self.directory.push(r);
                }
            }
            b'S' if m.len() >= 12 => self.events.push(SystemEvent {
                code: m[11] as char,
                timestamp_ns: ts,
                time_et: itch::fmt_ts(ts),
            }),
            _ => {}
        }
        if loc != 0 && !self.seen[loc] {
            st.orphans += 1;
        }
        let keep = loc == 0 || self.keep[loc];
        if keep {
            st.kept[t as usize] += 1;
            st.kept_bytes += 2 + m.len() as u64;
        }
        keep
    }

    pub fn found_and_missing(&self, wanted: &[String]) -> (Vec<StockDirectory>, Vec<String>) {
        let found: Vec<StockDirectory> = self
            .directory
            .iter()
            .filter(|r| self.wanted.contains(r.symbol.as_bytes()))
            .cloned()
            .collect();
        let have: HashSet<&str> = found.iter().map(|r| r.symbol.as_str()).collect();
        let missing = wanted.iter().filter(|s| !have.contains(s.as_str())).cloned().collect();
        (found, missing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::itch::tests::header;

    fn dir_msg(locate: u16, sym: &str) -> Vec<u8> {
        let mut m = header(b'R', locate, 1, 39);
        let mut s = [b' '; 8];
        s[..sym.len()].copy_from_slice(sym.as_bytes());
        m[11..19].copy_from_slice(&s);
        m[19] = b'Q';
        m
    }

    #[test]
    fn keeps_only_wanted_locates_and_system_messages() {
        let wanted = vec!["QQQ".to_string(), "AAPL".to_string(), "NOPE".to_string()];
        let mut f = FilterState::new(&wanted);
        let mut s = header(b'S', 0, 0, 12);
        s[11] = b'O';
        assert!(f.process(&s));
        assert!(f.process(&dir_msg(8752, "QQQ")));
        assert!(f.process(&dir_msg(27, "AAPL")));
        assert!(!f.process(&dir_msg(28, "AAPLW")));
        assert!(f.process(&header(b'A', 8752, 2, 36)));
        assert!(f.process(&header(b'D', 27, 3, 19)));
        assert!(!f.process(&header(b'D', 28, 4, 19)));
        assert!(!f.process(&header(b'A', 999, 5, 36))); 
        assert!(!f.process(&header(b'Z', 8752, 6, 30))); 
        assert!(f.process(&header(b'A', 8752, 1, 30)));

        assert_eq!(f.stats.orphans, 1);
        assert_eq!(f.stats.unknown_types().get("Z"), Some(&1));
        assert_eq!(f.stats.len_mismatch[b'A' as usize], 1);
        assert_eq!(f.stats.non_monotonic_ts, 1);
        assert_eq!(f.events.len(), 1);
        let (found, missing) = f.found_and_missing(&wanted);
        assert_eq!(found.len(), 2);
        assert_eq!(missing, vec!["NOPE".to_string()]);
    }
}
