//! Small float RGB image type with the operations the generator needs.

use image::{ImageBuffer, Rgb, RgbImage};

#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    /// RGB, row-major, values 0..255 (not clamped while working)
    pub px: Vec<f32>,
}

impl Img {
    pub fn new(w: usize, h: usize, fill: [f32; 3]) -> Self {
        let mut px = Vec::with_capacity(w * h * 3);
        for _ in 0..w * h {
            px.extend_from_slice(&fill);
        }
        Img { w, h, px }
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        (y * self.w + x) * 3
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        let i = self.idx(x, y);
        [self.px[i], self.px[i + 1], self.px[i + 2]]
    }

    #[inline]
    pub fn blend(&mut self, x: usize, y: usize, c: [f32; 3], a: f32) {
        let i = self.idx(x, y);
        for k in 0..3 {
            self.px[i + k] += (c[k] - self.px[i + k]) * a;
        }
    }

    /// Bilinear sample with edge clamping; returns None outside the image.
    pub fn sample(&self, x: f32, y: f32) -> Option<[f32; 3]> {
        if x < -0.5 || y < -0.5 || x > self.w as f32 - 0.5 || y > self.h as f32 - 0.5 {
            return None;
        }
        let xf = (x.max(0.0)).min(self.w as f32 - 1.0);
        let yf = (y.max(0.0)).min(self.h as f32 - 1.0);
        let x0 = xf.floor() as usize;
        let y0 = yf.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = xf - x0 as f32;
        let fy = yf - y0 as f32;
        let a = self.get(x0, y0);
        let b = self.get(x1, y0);
        let c = self.get(x0, y1);
        let d = self.get(x1, y1);
        let mut out = [0.0; 3];
        for k in 0..3 {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bot = c[k] + (d[k] - c[k]) * fx;
            out[k] = top + (bot - top) * fy;
        }
        Some(out)
    }

    pub fn crop(&self, x0: i64, y0: i64, x1: i64, y1: i64) -> Img {
        let w = (x1 - x0).max(1) as usize;
        let h = (y1 - y0).max(1) as usize;
        let mut out = Img::new(w, h, [0.0; 3]);
        for y in 0..h {
            let sy = (y0 + y as i64).clamp(0, self.h as i64 - 1) as usize;
            for x in 0..w {
                let sx = (x0 + x as i64).clamp(0, self.w as i64 - 1) as usize;
                let i = out.idx(x, y);
                let j = self.idx(sx, sy);
                out.px[i..i + 3].copy_from_slice(&self.px[j..j + 3]);
            }
        }
        out
    }

    /// Area-average resize (each output pixel averages the input area it covers).
    pub fn resize_area(&self, nw: usize, nh: usize) -> Img {
        let mut out = Img::new(nw, nh, [0.0; 3]);
        let sx = self.w as f64 / nw as f64;
        let sy = self.h as f64 / nh as f64;
        for oy in 0..nh {
            let ya = oy as f64 * sy;
            let yb = ya + sy;
            for ox in 0..nw {
                let xa = ox as f64 * sx;
                let xb = xa + sx;
                let mut acc = [0.0f64; 3];
                let mut wsum = 0.0f64;
                let mut y = ya.floor() as usize;
                while (y as f64) < yb && y < self.h {
                    let wy = (yb.min(y as f64 + 1.0) - ya.max(y as f64)).max(0.0);
                    let mut x = xa.floor() as usize;
                    while (x as f64) < xb && x < self.w {
                        let wx = (xb.min(x as f64 + 1.0) - xa.max(x as f64)).max(0.0);
                        let wgt = wx * wy;
                        let p = self.get(x, y);
                        for k in 0..3 {
                            acc[k] += p[k] as f64 * wgt;
                        }
                        wsum += wgt;
                        x += 1;
                    }
                    y += 1;
                }
                let i = out.idx(ox, oy);
                for k in 0..3 {
                    out.px[i + k] = (acc[k] / wsum.max(1e-12)) as f32;
                }
            }
        }
        out
    }

    /// Exact 2:1 average, much faster than the general area resize.
    pub fn downscale_2x(&self) -> Img {
        let (w, h) = (self.w / 2, self.h / 2);
        let mut out = Img::new(w, h, [0.0; 3]);
        for y in 0..h {
            let r0 = (2 * y) * self.w * 3;
            let r1 = (2 * y + 1) * self.w * 3;
            for x in 0..w {
                let a = r0 + 6 * x;
                let b = r1 + 6 * x;
                let o = (y * w + x) * 3;
                for k in 0..3 {
                    out.px[o + k] = 0.25 * (self.px[a + k] + self.px[a + 3 + k] + self.px[b + k] + self.px[b + 3 + k]);
                }
            }
        }
        out
    }

    /// Separable Gaussian blur with mirrored edges (like OpenCV BORDER_REFLECT),
    /// kernel cut at 4 sigma.
    pub fn gaussian_blur(&self, sigma: f32) -> Img {
        if sigma <= 0.0 {
            return self.clone();
        }
        let r = (sigma * 4.0).ceil() as i64;
        let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
        let s: f32 = k.iter().sum();
        k.iter_mut().for_each(|v| *v /= s);
        let reflect = |i: i64, n: i64| -> usize {
            let mut i = i;
            // fedcba|abcdefgh|hgfedcb, repeated for kernels wider than the image
            loop {
                if i < 0 {
                    i = -i - 1;
                } else if i >= n {
                    i = 2 * n - i - 1;
                } else {
                    return i as usize;
                }
            }
        };
        // For each output position, the source index of every kernel tap
        let taps = |n: usize| -> Vec<usize> {
            let mut t = Vec::with_capacity(n * k.len());
            for x in 0..n as i64 {
                for j in 0..k.len() as i64 {
                    t.push(reflect(x + j - r, n as i64));
                }
            }
            t
        };
        let kl = k.len();
        let tx = taps(self.w);
        let mut tmp = vec![0.0f32; self.px.len()];
        for y in 0..self.h {
            let row = &self.px[y * self.w * 3..(y + 1) * self.w * 3];
            let out = &mut tmp[y * self.w * 3..(y + 1) * self.w * 3];
            for x in 0..self.w {
                let (mut a, mut b, mut c) = (0.0f32, 0.0f32, 0.0f32);
                for (j, kv) in k.iter().enumerate() {
                    let s = tx[x * kl + j] * 3;
                    a += row[s] * kv;
                    b += row[s + 1] * kv;
                    c += row[s + 2] * kv;
                }
                out[x * 3] = a;
                out[x * 3 + 1] = b;
                out[x * 3 + 2] = c;
            }
        }
        let ty = taps(self.h);
        let stride = self.w * 3;
        let mut px = vec![0.0f32; self.px.len()];
        for y in 0..self.h {
            let out = &mut px[y * stride..(y + 1) * stride];
            for (j, kv) in k.iter().enumerate() {
                let src = &tmp[ty[y * kl + j] * stride..(ty[y * kl + j] + 1) * stride];
                for (o, s) in out.iter_mut().zip(src.iter()) {
                    *o += s * kv;
                }
            }
        }
        Img { w: self.w, h: self.h, px }
    }

    pub fn to_rgb8(&self) -> RgbImage {
        ImageBuffer::from_fn(self.w as u32, self.h as u32, |x, y| {
            let p = self.get(x as usize, y as usize);
            Rgb([
                p[0].round().clamp(0.0, 255.0) as u8,
                p[1].round().clamp(0.0, 255.0) as u8,
                p[2].round().clamp(0.0, 255.0) as u8,
            ])
        })
    }

    pub fn from_rgb8(im: &RgbImage) -> Img {
        let (w, h) = (im.width() as usize, im.height() as usize);
        let px = im.as_raw().iter().map(|&v| v as f32).collect();
        Img { w, h, px }
    }
}

/// Single-channel float field used for masks, noise and lighting.
#[derive(Clone)]
pub struct Field {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Field {
    pub fn new(w: usize, h: usize, fill: f32) -> Self {
        Field { w, h, v: vec![fill; w * h] }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.v[y * self.w + x]
    }

    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let xf = x.clamp(0.0, self.w as f32 - 1.0);
        let yf = y.clamp(0.0, self.h as f32 - 1.0);
        let x0 = xf.floor() as usize;
        let y0 = yf.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = xf - x0 as f32;
        let fy = yf - y0 as f32;
        let top = self.at(x0, y0) + (self.at(x1, y0) - self.at(x0, y0)) * fx;
        let bot = self.at(x0, y1) + (self.at(x1, y1) - self.at(x0, y1)) * fx;
        top + (bot - top) * fy
    }

    /// Box blur repeated three times, close to a Gaussian of the given sigma.
    pub fn blur(&self, sigma: f32) -> Field {
        let r = ((sigma * sigma * 4.0 / 3.0 + 1.0).sqrt() / 2.0 * 2.0).round().max(1.0) as i64;
        let mut f = self.clone();
        for _ in 0..3 {
            f = f.box_pass(r, true).box_pass(r, false);
        }
        f
    }

    fn box_pass(&self, r: i64, horizontal: bool) -> Field {
        let mut out = Field::new(self.w, self.h, 0.0);
        let (n, m) = if horizontal { (self.w, self.h) } else { (self.h, self.w) };
        for line in 0..m {
            let get = |i: i64| -> f32 {
                let i = i.clamp(0, n as i64 - 1) as usize;
                if horizontal { self.at(i, line) } else { self.at(line, i) }
            };
            let mut acc: f32 = (-r..=r).map(get).sum();
            for i in 0..n {
                let val = acc / (2 * r + 1) as f32;
                if horizontal {
                    out.v[line * self.w + i] = val;
                } else {
                    out.v[i * self.w + line] = val;
                }
                acc += get(i as i64 + r + 1) - get(i as i64 - r);
            }
        }
        out
    }

    pub fn normalise(&mut self) {
        let lo = self.v.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = self.v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let span = (hi - lo).max(1e-6);
        self.v.iter_mut().for_each(|v| *v = (*v - lo) / span);
    }
}
