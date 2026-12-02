use std::io::Read;

use anyhow::Result;

pub const HEADER_LEN: usize = 11;
pub const fn expected_len(t: u8) -> Option<usize> {
    match t {
        b'S' => Some(12),
        b'R' => Some(39), 
        b'H' => Some(25), 
        b'Y' => Some(20), 
        b'L' => Some(26), 
        b'V' => Some(35), 
        b'W' => Some(12), 
        b'K' => Some(28), 
        b'J' => Some(35), 
        b'h' => Some(21), 
        b'A' => Some(36), 
        b'F' => Some(40), 
        b'E' => Some(31), 
        b'C' => Some(36), 
        b'X' => Some(23), 
        b'D' => Some(19), 
        b'U' => Some(35), 
        b'P' => Some(44), 
        b'Q' => Some(40), 
        b'B' => Some(19), 
        b'I' => Some(50), 
        b'N' => Some(20), 
        b'O' => Some(48), 
        _ => None,
    }
}

#[inline]
pub fn locate(m: &[u8]) -> u16 {
    u16::from_be_bytes([m[1], m[2]])
}

#[inline]
pub fn timestamp(m: &[u8]) -> u64 {
    let mut b = [0u8; 8];
    b[2..8].copy_from_slice(&m[5..11]);
    u64::from_be_bytes(b)
}

#[inline]
pub fn be_u32(m: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([m[off], m[off + 1], m[off + 2], m[off + 3]])
}

pub fn symbol_bytes(m: &[u8], off: usize) -> &[u8] {
    let s = &m[off..off + 8];
    let end = s.iter().rposition(|&c| c != b' ').map_or(0, |i| i + 1);
    &s[..end]
}

pub fn fmt_ts(ns: u64) -> String {
    let s = ns / 1_000_000_000;
    format!(
        "{:02}:{:02}:{:02}.{:09}",
        s / 3600,
        (s / 60) % 60,
        s % 60,
        ns % 1_000_000_000
    )
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct StockDirectory {
    pub locate: u16,
    pub timestamp_ns: u64,
    pub symbol: String,
    pub market_category: char,
    pub financial_status: char,
    pub round_lot_size: u32,
    pub round_lots_only: char,
    pub issue_classification: char,
    pub issue_subtype: String,
    pub authenticity: char,
    pub short_sale_threshold: char,
    pub ipo_flag: char,
    pub luld_ref_price_tier: char,
    pub etp_flag: char,
    pub etp_leverage_factor: u32,
    pub inverse_indicator: char,
}

impl StockDirectory {
    pub fn parse(m: &[u8]) -> Option<Self> {
        if m.len() < 39 || m[0] != b'R' {
            return None;
        }
        let c = |i: usize| m[i] as char;
        Some(Self {
            locate: locate(m),
            timestamp_ns: timestamp(m),
            symbol: String::from_utf8_lossy(symbol_bytes(m, 11)).into_owned(),
            market_category: c(19),
            financial_status: c(20),
            round_lot_size: be_u32(m, 21),
            round_lots_only: c(25),
            issue_classification: c(26),
            issue_subtype: String::from_utf8_lossy(&m[27..29]).trim().to_string(),
            authenticity: c(29),
            short_sale_threshold: c(30),
            ipo_flag: c(31),
            luld_ref_price_tier: c(32),
            etp_flag: c(33),
            etp_leverage_factor: be_u32(m, 34),
            inverse_indicator: c(38),
        })
    }

    pub const CSV_HEADER: &'static str = "locate,timestamp_ns,symbol,market_category,financial_status,round_lot_size,round_lots_only,issue_classification,issue_subtype,authenticity,short_sale_threshold,ipo_flag,luld_ref_price_tier,etp_flag,etp_leverage_factor,inverse_indicator";

    pub fn csv_row(&self) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.locate,
            self.timestamp_ns,
            self.symbol,
            self.market_category,
            self.financial_status,
            self.round_lot_size,
            self.round_lots_only,
            self.issue_classification,
            self.issue_subtype,
            self.authenticity,
            self.short_sale_threshold,
            self.ipo_flag,
            self.luld_ref_price_tier,
            self.etp_flag,
            self.etp_leverage_factor,
            self.inverse_indicator
        )
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScanEnd {
    pub consumed: u64,
    pub limit_hit: bool,
    pub trailing: u64,
}

const READ_BUF: usize = 16 * 1024 * 1024;


pub fn scan<R: Read, F: FnMut(&[u8], u64) -> Result<()>>(
    mut r: R,
    limit: Option<u64>,
    mut f: F,
) -> Result<ScanEnd> {
    let mut buf = vec![0u8; READ_BUF];
    let (mut start, mut end) = (0usize, 0usize);
    let mut consumed: u64 = 0;
    let mut eof = false;
    loop {
        loop {
            let avail = end - start;
            if avail < 2 {
                break;
            }
            let len = u16::from_be_bytes([buf[start], buf[start + 1]]) as usize;
            if avail < 2 + len {
                break;
            }
            let total = 2 + len as u64;
            if let Some(l) = limit {
                if consumed + total > l {
                    return Ok(ScanEnd { consumed, limit_hit: true, trailing: 0 });
                }
            }
            f(&buf[start + 2..start + 2 + len], consumed)?;
            start += 2 + len;
            consumed += total;
        }
        if eof {
            return Ok(ScanEnd { consumed, limit_hit: false, trailing: (end - start) as u64 });
        }
        buf.copy_within(start..end, 0);
        end -= start;
        start = 0;
        let n = loop {
            match r.read(&mut buf[end..]) {
                Ok(n) => break n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        };
        if n == 0 {
            eof = true;
        } else {
            end += n;
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;


    pub struct Chunky<'a> {
        pub data: &'a [u8],
        pub pos: usize,
        pub chunk: usize,
    }
    impl Read for Chunky<'_> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let n = self.chunk.min(out.len()).min(self.data.len() - self.pos);
            out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    pub fn header(t: u8, locate: u16, ts: u64, len: usize) -> Vec<u8> {
        let mut m = vec![0u8; len];
        m[0] = t;
        m[1..3].copy_from_slice(&locate.to_be_bytes());
        m[5..11].copy_from_slice(&ts.to_be_bytes()[2..8]);
        m
    }

    pub fn frame(stream: &mut Vec<u8>, m: &[u8]) {
        stream.extend_from_slice(&(m.len() as u16).to_be_bytes());
        stream.extend_from_slice(m);
    }

    #[test]
    fn header_fields() {
        let m = header(b'A', 8752, 34_200_000_000_123, 36);
        assert_eq!(locate(&m), 8752);
        assert_eq!(timestamp(&m), 34_200_000_000_123);
        assert_eq!(fmt_ts(34_200_000_000_123), "09:30:00.000000123");
    }

    #[test]
    fn parses_real_qqq_directory_record() {
        let hex = "52223000000a3e694669385151512020202020474e000000644e514520504e4e3159000000014e";
        let m: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        let r = StockDirectory::parse(&m).unwrap();
        assert_eq!(r.locate, 8752);
        assert_eq!(r.symbol, "QQQ");
        assert_eq!(r.market_category, 'G');
        assert_eq!(r.round_lot_size, 100);
        assert_eq!(r.etp_flag, 'Y');
        assert_eq!(r.etp_leverage_factor, 1);
    }

    #[test]
    fn scan_handles_split_messages_and_limit() {
        let mut s = Vec::new();
        for i in 0..1000u16 {
            let t = if i % 2 == 0 { b'D' } else { b'A' };
            frame(&mut s, &header(t, i, i as u64, expected_len(t).unwrap()));
        }
        s.extend_from_slice(&[0, 50, 1, 2]);
        let mut n = 0;
        let end = scan(Chunky { data: &s, pos: 0, chunk: 7 }, None, |m, _| {
            assert_eq!(locate(m), n);
            n += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(n, 1000);
        assert_eq!(end.trailing, 4);
        assert!(!end.limit_hit);

        let mut n = 0;
        let end = scan(Chunky { data: &s, pos: 0, chunk: 5 }, Some(96), |_, _| {
            n += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(n, 3);
        assert_eq!(end.consumed, 80);
        assert!(end.limit_hit);
    }
}
