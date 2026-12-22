//! Nearest-valid fill: every invalid pixel takes the value of its Euclidean-nearest valid pixel.

const NONE: u32 = u32::MAX;
const FAR: f64 = 1e18;

#[derive(Default)]
pub struct Scratch {
    source_row: Vec<u32>,
    below: Vec<u32>,
    height: Vec<f64>,
    hull: Vec<usize>,
    bound: Vec<f64>,
    source_col: Vec<usize>,
}

fn nearest_in_column(valid: &[bool], rows: usize, cols: usize, s: &mut Scratch) {
    s.source_row.clear();
    s.source_row.resize(rows * cols, NONE);
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            s.source_row[i] = match (valid[i], r) {
                (true, _) => r as u32,
                (false, 0) => NONE,
                (false, _) => s.source_row[i - cols],
            };
        }
    }
    s.below.clear();
    s.below.resize(cols, NONE);
    for r in (0..rows).rev() {
        for c in 0..cols {
            let i = r * cols + c;
            if valid[i] {
                s.below[c] = r as u32;
            }
            s.source_row[i] = match (s.source_row[i], s.below[c]) {
                (NONE, under) => under,
                (above, NONE) => above,
                (above, under) if r as u32 - above <= under - r as u32 => above,
                (_, under) => under,
            };
        }
    }
}

fn lower_envelope(height: &[f64], hull: &mut [usize], bound: &mut [f64], source_col: &mut [usize]) {
    let parabola = |q: usize| height[q] + (q * q) as f64;
    let crossing = |p: usize, q: usize| (parabola(q) - parabola(p)) / (2.0 * (q - p) as f64);
    let mut k = 0;
    hull[0] = 0;
    bound[0] = f64::NEG_INFINITY;
    bound[1] = f64::INFINITY;
    for q in 1..height.len() {
        let mut at = crossing(hull[k], q);
        while at <= bound[k] {
            k -= 1;
            at = crossing(hull[k], q);
        }
        k += 1;
        hull[k] = q;
        bound[k] = at;
        bound[k + 1] = f64::INFINITY;
    }
    let mut k = 0;
    for (q, nearest) in source_col.iter_mut().enumerate() {
        while bound[k + 1] < q as f64 {
            k += 1;
        }
        *nearest = hull[k];
    }
}

pub fn nearest(values: &mut [f32], valid: &[bool], rows: usize, cols: usize, s: &mut Scratch) {
    nearest_in_column(valid, rows, cols, s);
    s.height.resize(cols, 0.0);
    s.hull.resize(cols, 0);
    s.bound.resize(cols + 1, 0.0);
    s.source_col.resize(cols, 0);
    for r in 0..rows {
        let row_valid = &valid[r * cols..][..cols];
        if row_valid.iter().all(|&v| v) {
            continue;
        }
        let sources = &s.source_row[r * cols..][..cols];
        s.height.iter_mut().zip(sources).for_each(|(height, &source)| {
            *height = if source == NONE {
                FAR
            } else {
                (r as f64 - f64::from(source)).powi(2)
            }
        });
        lower_envelope(&s.height, &mut s.hull, &mut s.bound, &mut s.source_col);
        for c in (0..cols).filter(|&c| !row_valid[c]) {
            let col = s.source_col[c];
            values[r * cols + c] = values[sources[col] as usize * cols + col];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_distance(valid: &[bool], rows: usize, cols: usize, r: usize, c: usize) -> usize {
        (0..rows * cols)
            .filter(|&i| valid[i])
            .map(|i| (i / cols).abs_diff(r).pow(2) + (i % cols).abs_diff(c).pow(2))
            .min()
            .unwrap()
    }

    #[test]
    fn fills_from_a_euclidean_nearest_valid_pixel() {
        let (rows, cols) = (23, 31);
        for keep in [2usize, 5, 11, 97] {
            let valid: Vec<bool> = (0..rows * cols)
                .map(|i| (i * 7919 + i / cols * 13) % keep == 0)
                .collect();
            let mut values: Vec<f32> = (0..rows * cols)
                .map(|i| if valid[i] { i as f32 } else { f32::NAN })
                .collect();
            nearest(&mut values, &valid, rows, cols, &mut Scratch::default());
            for (i, &value) in values.iter().enumerate() {
                let source = value as usize;
                let (r, c) = (i / cols, i % cols);
                let distance = (source / cols).abs_diff(r).pow(2) + (source % cols).abs_diff(c).pow(2);
                assert!(valid[source]);
                assert_eq!(
                    distance,
                    brute_distance(&valid, rows, cols, r, c),
                    "pixel {i} keep {keep}"
                );
            }
        }
    }

    #[test]
    fn leaves_valid_pixels_untouched() {
        let valid = vec![true, false, true, true];
        let mut values = vec![1.0, f32::NAN, 3.0, 4.0];
        nearest(&mut values, &valid, 2, 2, &mut Scratch::default());
        assert_eq!(values, vec![1.0, 1.0, 3.0, 4.0]);
    }
}
