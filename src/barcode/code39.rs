use super::BarcodeResult;

const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-. $/+%*";
const PATTERNS: [u16; 44] = [
    0x034, 0x121, 0x061, 0x160, 0x031, 0x130, 0x070, 0x025, 0x124, 0x064, 0x109, 0x049, 0x148,
    0x019, 0x118, 0x058, 0x00d, 0x10c, 0x04c, 0x01c, 0x103, 0x043, 0x142, 0x013, 0x112, 0x052,
    0x007, 0x106, 0x046, 0x016, 0x181, 0x0c1, 0x1c0, 0x091, 0x190, 0x0d0, 0x085, 0x184, 0x0c4,
    0x0a8, 0x0a2, 0x08a, 0x02a, 0x094,
];

pub(super) fn decode(widths: &[f64]) -> Option<BarcodeResult> {
    let mut best: Option<BarcodeResult> = None;
    for drop_front in 0..=2 {
        for drop_back in 0..=2 {
            if widths.len() < drop_front + drop_back + 29 {
                continue;
            }
            let slice = &widths[drop_front..widths.len() - drop_back];
            if let Some(candidate) = decode_exact(slice) {
                if best
                    .as_ref()
                    .map_or(true, |prev| candidate.width_error < prev.width_error)
                {
                    best = Some(candidate);
                }
            }
        }
    }
    best
}

fn decode_exact(widths: &[f64]) -> Option<BarcodeResult> {
    if widths.len() < 29 || widths.len() % 10 != 9 {
        return None;
    }
    let count = (widths.len() + 1) / 10;
    let mut values = Vec::with_capacity(count);
    let mut text = String::new();
    let mut error: f64 = 0.0;
    for (i, symbol) in widths.chunks(10).enumerate() {
        let mut sorted: [f64; 9] = symbol[..9].try_into().ok()?;
        sorted.sort_by(f64::total_cmp);
        let narrow = sorted[..6].iter().sum::<f64>() / 6.0;
        let wide = sorted[6..].iter().sum::<f64>() / 3.0;
        if narrow <= 0.0
            || !(1.65..=3.8).contains(&(wide / narrow))
            || sorted[6] < sorted[5] * 1.3
            || symbol
                .get(9)
                .is_some_and(|g| !(0.45..=3.5).contains(&(g / narrow)))
        {
            return None;
        }
        let split = (sorted[5] + sorted[6]) / 2.0;
        let mut pattern = 0;
        for &width in &symbol[..9] {
            let is_wide = width > split;
            let residual = (width - if is_wide { wide } else { narrow }).abs() / narrow;
            if residual > 0.75 {
                return None;
            }
            error = error.max(residual);
            pattern = (pattern << 1) | u16::from(is_wide);
        }
        let value = PATTERNS.iter().position(|&bits| bits == pattern)?;
        let c = ALPHABET[value];
        if (i == 0 || i + 1 == count) != (c == b'*') {
            return None;
        }
        if c != b'*' {
            text.push(char::from(c));
        }
        values.push(value as i32);
    }
    Some(BarcodeResult {
        text,
        check_ok: true,
        values,
        width_error: error,
        error: None,
    })
}

#[cfg(test)]
mod tests {
    use crate::{
        barcode::{decode_block_with_mode, BarcodeMode},
        geometry::Homography,
        Gray, Rect,
    };

    #[test]
    fn reads_code_39_from_a_printed_band() {
        let patterns = ["121121211", "211112112", "211211112", "121121211"];
        let mut row = vec![255; 14];
        for pattern in patterns {
            for (i, width) in pattern.bytes().enumerate() {
                row.extend(std::iter::repeat_n(
                    if i % 2 == 0 { 0 } else { 255 },
                    usize::from(width - b'0') * 4,
                ));
            }
            row.extend([255; 4]);
        }
        row.extend([255; 14]);
        let w = row.len();
        let h = 48;
        let mut pixels = vec![255; w * h];
        for line in pixels.chunks_mut(w).skip(8).take(32) {
            line.copy_from_slice(&row);
        }
        let scan = Gray::new(w, h, pixels).unwrap();
        let result = decode_block_with_mode(
            &scan,
            &Homography::identity(),
            Rect::new(0.0, 0.0, w as f64, h as f64),
            BarcodeMode::LinearOnly,
        )
        .unwrap();
        assert!(result.check_ok);
        assert_eq!(result.text, "A1");
    }
}
