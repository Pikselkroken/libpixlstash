//! Prepares a JPEG strip or tile of a TIFF for the decoder.
//!
//! libjpeg only stores a table when it reads one, and builds it when a scan
//! uses it. The decoder here builds each Huffman table it reads, which takes
//! far longer. A TIFF multiplies that: every strip uses the shared tables, and
//! many strips may point at the same bytes. So the decoder only gets the
//! tables a scan uses.

use crate::decode::{DecodeError, corrupt};

const SOF2: u8 = 0xC2;
const DHT: u8 = 0xC4;
const DAC: u8 = 0xCC;
const EOI: u8 = 0xD9;
const SOS: u8 = 0xDA;
const DQT: u8 = 0xDB;
const DNL: u8 = 0xDC;
const COM: u8 = 0xFE;

/// The last table read for each id: DC Huffman, AC Huffman, quantization.
#[derive(Default)]
pub(crate) struct Tables<'a>([[Option<&'a [u8]>; 4]; 3]);

impl<'a> Tables<'a> {
    /// The tables of a JPEGTables field. Nothing else in the field counts:
    /// libjpeg resets it at the start of each strip.
    pub(crate) fn shared(field: &'a [u8]) -> Result<Self, DecodeError> {
        let mut tables = Self::default();
        let end = tables.read(field, &mut Vec::new(), 2);
        if !field.starts_with(&[0xFF, 0xD8]) || !matches!(field.get(end + 1), None | Some(&EOI)) {
            return Err(corrupt("bogus JPEGTables field"));
        }
        Ok(tables)
    }

    /// The strip `stream` with each table in front of the first scan that uses
    /// it. The strip's own tables stay for the strips after it, as they do in
    /// libjpeg.
    pub(crate) fn join(&mut self, stream: &'a [u8]) -> Result<Vec<u8>, DecodeError> {
        let mut written = Self::default();
        let mut frame = (0, None);
        let mut out = stream.get(..2).unwrap_or(stream).to_vec();
        let mut at = 2;
        loop {
            let end = self.read(stream, &mut out, at);
            let marker = stream.get(end + 1).copied().unwrap_or(EOI);
            let header = segment(stream, end + 2);
            let (0xC0..=0xC3 | 0xC5..=0xCF | SOS, Some(header)) = (marker, header) else {
                if matches!(marker, DHT | DQT) {
                    // libtiff fills up a table that the strip's end cuts.
                    let filled = [&stream[end + 2..], &[0xFF, EOI].repeat(1 << 15)].concat();
                    segment(&filled, 0)
                        .and_then(|table| Tables::default().store(marker, table))
                        .ok_or_else(|| corrupt("damaged JPEG table"))?;
                }
                // It ends the image itself when a strip runs out.
                let rest: &[u8] = if matches!(marker, EOI | DHT | DQT) {
                    &[0xFF, EOI]
                } else {
                    &stream[end..]
                };
                out.extend_from_slice(rest);
                return Ok(out);
            };
            at = end + 4 + header.len();
            if marker != SOS {
                frame = (marker, header.get(5));
                out.extend_from_slice(&stream[end..at]);
                continue;
            }
            let progressive = frame.0 == SOF2;
            self.write(&mut written, header, progressive, &mut out);
            at = next_marker(stream, at);
            out.extend_from_slice(&stream[end..at]);
            // A first scan with every component completes the picture. libtiff
            // ignores damage behind it, but the tables up to there stay.
            if !progressive && frame.1.take() == header.first() {
                out.extend_from_slice(&[0xFF, EOI]);
                self.read(stream, &mut Vec::new(), at);
                return Ok(out);
            }
        }
    }

    /// Reads up to the next frame header or scan, the end of the image, or a
    /// damaged table or segment, and returns where that is. Takes the tables
    /// and copies the other segments the decoder uses to `out`.
    fn read(&mut self, stream: &'a [u8], out: &mut Vec<u8>, mut at: usize) -> usize {
        loop {
            let start = next_marker(stream, at);
            let Some(&marker) = stream.get(start + 1) else {
                return start;
            };
            let body = segment(stream, start + 2);
            match (marker, body) {
                (DHT | DQT, Some(body)) if self.store(marker, body).is_some() => {}
                (DAC | DNL | 0xE1..=0xED | 0xEF | COM, Some(_)) => {}
                (0xC0..=0xCF | EOI | SOS | DQT, _) | (_, None) => return start,
                (_, Some(body)) => push_segment(out, marker, body),
            }
            at = start + 4 + body.map_or(0, <[u8]>::len);
        }
    }

    /// Takes the tables of a DHT or DQT segment, or `None` if one is damaged.
    fn store(&mut self, marker: u8, mut body: &'a [u8]) -> Option<()> {
        while let Some(&id) = body.first() {
            let class = usize::from(id >> 4);
            let (kind, length) = if marker == DQT {
                (2, if class == 0 { 65 } else { 129 })
            } else {
                let symbols: usize = body.get(1..17)?.iter().map(|&n| usize::from(n)).sum();
                (class, 17 + symbols)
            };
            if marker == DHT && (class > 1 || length > 17 + 256) {
                return None;
            }
            let (table, rest) = body.split_at_checked(length)?;
            *self.0[kind].get_mut(usize::from(id & 0x0F))? = Some(table);
            body = rest;
        }
        Some(())
    }

    /// Writes the tables that the scan with this header uses, except those
    /// already in `written`.
    fn write(&self, written: &mut Self, header: &[u8], progressive: bool, out: &mut Vec<u8>) {
        let [_, components @ .., first, last, bits] = header else {
            return;
        };
        let mut put = |kind: usize, id: usize, keep: bool| {
            if let Some(&table @ Some(body)) = self.0[kind].get(id)
                && table != written.0[kind][id]
                && !(keep && written.0[kind][id].is_some())
            {
                push_segment(out, [DHT, DHT, DQT][kind], body);
                written.0[kind][id] = table;
            }
        };
        (0..4).for_each(|id| put(2, id, false));
        for ids in components.iter().skip(1).step_by(2) {
            if !progressive || *first == 0 {
                // A scan that refines the DC values uses no table, but the
                // decoder here asks for one.
                put(0, usize::from(ids >> 4), progressive && *bits > 0x0F);
            }
            if !progressive || *last > 0 {
                put(1, usize::from(ids & 0x0F), false);
            }
        }
    }
}

/// Where the next marker with contents is, or the stream's length. TEM and
/// the restart markers have none.
fn next_marker(stream: &[u8], mut at: usize) -> usize {
    while let Some(rest) = stream.get(at..)
        && let Some(skipped) = first_ff(rest)
    {
        at += skipped;
        match stream.get(at + 1) {
            Some(0x00 | 0x01 | 0xD0..=0xD7) => at += 2,
            Some(0xFF) | None => at += 1,
            Some(_) => return at,
        }
    }
    stream.len().max(at)
}

/// Where the first 0xFF is. Whole blocks without one are passed over first,
/// which compiles to vector code.
fn first_ff(bytes: &[u8]) -> Option<usize> {
    let clean = |block: &&[u8; 16]| !block.iter().fold(false, |ff, &b| ff | (b == 0xFF));
    let at = bytes.as_chunks().0.iter().take_while(clean).count() * 16;
    Some(at + bytes[at..].iter().position(|&b| b == 0xFF)?)
}

/// The contents of the segment whose length is at `at`.
fn segment(stream: &[u8], at: usize) -> Option<&[u8]> {
    let rest = stream.get(at..)?;
    rest.get(2..usize::from(u16::from_be_bytes(*rest.first_chunk()?)))
}

/// Appends a segment. `body` fits: it is one, or part of one.
fn push_segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(body);
}
