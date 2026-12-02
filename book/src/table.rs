use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use parquet::basic::{Compression, Encoding};
use parquet::data_type::{BoolType, ByteArray, ByteArrayType, Int32Type, Int64Type};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::format::KeyValue;
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::ColumnPath;

pub const NULL: i64 = i64::MIN;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    I64,
    OptI64,
    I32,
    Char,
    OptChar,
    OptBool,
}

pub type Spec = &'static [(&'static str, Kind)];

pub struct Table {
    pub spec: Spec,
    pub cols: Vec<Vec<i64>>,
}

impl Table {
    pub fn new(spec: Spec) -> Self {
        Self { spec, cols: spec.iter().map(|_| Vec::new()).collect() }
    }

    pub fn len(&self) -> usize {
        self.cols.first().map_or(0, |c| c.len())
    }

    #[inline]
    pub fn push(&mut self, row: &[i64]) {
        debug_assert_eq!(row.len(), self.cols.len());
        for (c, v) in self.cols.iter_mut().zip(row) {
            c.push(*v);
        }
    }

    pub fn col(&self, name: &str) -> &[i64] {
        let i = self.spec.iter().position(|(n, _)| *n == name).unwrap_or_else(|| panic!("no column {name}"));
        &self.cols[i]
    }
}

const ROWS_PER_GROUP: usize = 1 << 20;

fn schema_text(spec: Spec) -> String {
    let mut s = String::from("message t {\n  REQUIRED INT32 date (DATE);\n  REQUIRED BYTE_ARRAY symbol (UTF8);\n");
    for (n, k) in spec {
        let line = match k {
            Kind::I64 => format!("  REQUIRED INT64 {n};\n"),
            Kind::OptI64 => format!("  OPTIONAL INT64 {n};\n"),
            Kind::I32 => format!("  REQUIRED INT32 {n};\n"),
            Kind::Char => format!("  REQUIRED BYTE_ARRAY {n} (UTF8);\n"),
            Kind::OptChar => format!("  OPTIONAL BYTE_ARRAY {n} (UTF8);\n"),
            Kind::OptBool => format!("  OPTIONAL BOOLEAN {n};\n"),
        };
        s.push_str(&line);
    }
    s.push('}');
    s
}

pub fn write_parquet(path: &Path, spec: Spec, date_days: i32, parts: &[(&str, &Table)], meta: &[(String, String)]) -> Result<u64> {
    let schema = Arc::new(parse_message_type(&schema_text(spec)).context("parquet schema")?);
    let mut b = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled(ColumnPath::from("symbol"), true)
        .set_column_encoding(ColumnPath::from("date"), Encoding::DELTA_BINARY_PACKED);
    for (n, k) in spec {
        b = match k {
            Kind::I64 | Kind::OptI64 | Kind::I32 => b.set_column_encoding(ColumnPath::from(*n), Encoding::DELTA_BINARY_PACKED),
            Kind::Char | Kind::OptChar => b.set_column_dictionary_enabled(ColumnPath::from(*n), true),
            Kind::OptBool => b,
        };
    }
    let kv = meta.iter().map(|(k, v)| KeyValue { key: k.clone(), value: Some(v.clone()) }).collect();
    let props = Arc::new(b.set_key_value_metadata(Some(kv)).build());

    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = SerializedFileWriter::new(file, schema, props)?;
    let chars: Vec<ByteArray> = (0..=255u8).map(|c| ByteArray::from(vec![c])).collect();
    let mut rows = 0u64;
    for (sym, t) in parts {
        let n = t.len();
        let mut start = 0;
        while start < n {
            let end = (start + ROWS_PER_GROUP).min(n);
            let m = end - start;
            let mut rg = w.next_row_group()?;
            let mut ci = 0usize;
            while let Some(mut col) = rg.next_column()? {
                match ci {
                    0 => {
                        col.typed::<Int32Type>().write_batch(&vec![date_days; m], None, None)?;
                    }
                    1 => {
                        let s = ByteArray::from(*sym);
                        col.typed::<ByteArrayType>().write_batch(&vec![s; m], None, None)?;
                    }
                    _ => {
                        let (_, kind) = spec[ci - 2];
                        let v = &t.cols[ci - 2][start..end];
                        write_col(&mut col, kind, v, &chars)?;
                    }
                }
                col.close()?;
                ci += 1;
            }
            rg.close()?;
            rows += m as u64;
            start = end;
        }
    }
    w.close()?;
    Ok(rows)
}

fn write_col(col: &mut parquet::file::writer::SerializedColumnWriter<'_>, kind: Kind, v: &[i64], chars: &[ByteArray]) -> Result<()> {
    let defs = |is_null: &dyn Fn(i64) -> bool| -> Vec<i16> { v.iter().map(|&x| if is_null(x) { 0 } else { 1 }).collect() };
    match kind {
        Kind::I64 => {
            col.typed::<Int64Type>().write_batch(v, None, None)?;
        }
        Kind::OptI64 => {
            let d = defs(&|x| x == NULL);
            let vals: Vec<i64> = v.iter().copied().filter(|&x| x != NULL).collect();
            col.typed::<Int64Type>().write_batch(&vals, Some(&d), None)?;
        }
        Kind::I32 => {
            let vals: Vec<i32> = v.iter().map(|&x| x as i32).collect();
            col.typed::<Int32Type>().write_batch(&vals, None, None)?;
        }
        Kind::Char => {
            let vals: Vec<ByteArray> = v.iter().map(|&x| chars[(x as u8) as usize].clone()).collect();
            col.typed::<ByteArrayType>().write_batch(&vals, None, None)?;
        }
        Kind::OptChar => {
            let d = defs(&|x| x == 0 || x == NULL);
            let vals: Vec<ByteArray> = v.iter().filter(|&&x| x != 0 && x != NULL).map(|&x| chars[(x as u8) as usize].clone()).collect();
            col.typed::<ByteArrayType>().write_batch(&vals, Some(&d), None)?;
        }
        Kind::OptBool => {
            let d = defs(&|x| x == NULL);
            let vals: Vec<bool> = v.iter().filter(|&&x| x != NULL).map(|&x| x != 0).collect();
            col.typed::<BoolType>().write_batch(&vals, Some(&d), None)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::record::RowAccessor;

    const SPEC: Spec = &[("ts_ns", Kind::I64), ("px", Kind::OptI64), ("n", Kind::I32), ("st", Kind::Char), ("side", Kind::OptChar), ("ok", Kind::OptBool)];

    #[test]
    fn roundtrip_with_nulls() {
        let mut t = Table::new(SPEC);
        t.push(&[5, 1_234_500, 3, b'T' as i64, b'B' as i64, 1]);
        t.push(&[6, NULL, 4, b'H' as i64, 0, NULL]);
        let p = std::env::temp_dir().join("itch_book_table_test.parquet");
        let n = write_parquet(&p, SPEC, 19_000, &[("QQQ", &t)], &[("tool".into(), "test".into())]).unwrap();
        assert_eq!(n, 2);
        let r = SerializedFileReader::new(File::open(&p).unwrap()).unwrap();
        assert_eq!(r.metadata().file_metadata().num_rows(), 2);
        let rows: Vec<_> = r.get_row_iter(None).unwrap().map(|r| r.unwrap()).collect();
        assert_eq!(rows[0].get_string(1).unwrap(), "QQQ");
        assert_eq!(rows[0].get_long(3).unwrap(), 1_234_500);
        assert!(rows[1].get_long(3).is_err());
        assert_eq!(rows[1].get_string(5).unwrap(), "H");
        assert_eq!(rows[0].get_string(6).unwrap(), "B");
        assert!(rows[1].get_string(6).is_err());
        assert!(rows[0].get_bool(7).unwrap());
        let kv = r.metadata().file_metadata().key_value_metadata().unwrap();
        assert!(kv.iter().any(|k| k.key == "tool"));
    }
}
