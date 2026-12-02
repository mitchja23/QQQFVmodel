use std::io::Read;

use anyhow::Result;

pub const HEADER_LEN: usize = 11;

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

#[inline]
pub fn be_u64(m: &[u8], off: usize) -> u64 {
    u64::from_be_bytes(m[off..off + 8].try_into().unwrap())
}

pub fn symbol_str(m: &[u8], off: usize) -> String {
    let s = &m[off..off + 8];
    let end = s.iter().rposition(|&c| c != b' ').map_or(0, |i| i + 1);
    String::from_utf8_lossy(&s[..end]).into_owned()
}

pub fn fmt_ts(ns: i64) -> String {
    let ns = ns.max(0) as u64;
    let s = ns / 1_000_000_000;
    format!("{:02}:{:02}:{:02}.{:09}", s / 3600, (s / 60) % 60, s % 60, ns % 1_000_000_000)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScanEnd {
    pub consumed: u64,
    pub trailing: u64,
}

const READ_BUF: usize = 16 * 1024 * 1024;


pub fn scan<R: Read, F: FnMut(&[u8], u64) -> Result<()>>(mut r: R, mut f: F) -> Result<ScanEnd> {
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
            f(&buf[start + 2..start + 2 + len], consumed)?;
            start += 2 + len;
            consumed += 2 + len as u64;
        }
        if eof {
            return Ok(ScanEnd { consumed, trailing: (end - start) as u64 });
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
