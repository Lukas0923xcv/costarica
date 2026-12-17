//! Places a rendered plate into a car scene: perspective, dirt, screws,
//! lighting taken from the scene, a loose crop box. Then the game-style
//! blur stage: resize, Gaussian blur, wash-out, grain, JPEG.

use crate::img::{Field, Img};
use crate::plate::{self, H, W};
use rand::Rng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// Frame the blurred crop is stored at (matches the plate's 2:1 shape).
pub const OUT_W: usize = 366;
pub const OUT_H: usize = 183;

#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub rot_deg: f32,
    pub keystone: f32,
    pub shear: f32,
    pub dirt: f32,
    pub light: (f32, f32),
    pub shadow_prob: f32,
    pub margin: f32,
    /// How strongly the scene's own brightness pattern is copied onto the plate
    pub scene_light: f32,
}

pub fn level(name: &str) -> Level {
    match name {
        // Plate fills the crop, no tilt, no dirt: the old flat test
        "flat" => Level { rot_deg: 0.0, keystone: 0.0, shear: 0.0, dirt: 0.0, light: (1.0, 1.0), shadow_prob: 0.0, margin: 0.0, scene_light: 0.0 },
        "easy" => Level { rot_deg: 3.0, keystone: 0.05, shear: 0.02, dirt: 0.25, light: (0.85, 1.05), shadow_prob: 0.0, margin: 0.03, scene_light: 0.5 },
        "medium" => Level { rot_deg: 5.0, keystone: 0.09, shear: 0.03, dirt: 0.4, light: (0.7, 1.1), shadow_prob: 0.0, margin: 0.05, scene_light: 0.7 },
        "hard" => Level { rot_deg: 8.0, keystone: 0.14, shear: 0.04, dirt: 0.6, light: (0.55, 1.15), shadow_prob: 0.5, margin: 0.08, scene_light: 1.0 },
        _ => panic!("unknown level {name}, use flat, easy, medium or hard"),
    }
}

/// Low-frequency noise in 0..1 over a w x h area. Stored at quarter
/// resolution and sampled bilinearly; it has no fine detail to lose.
pub struct Noise {
    q: Field,
    fx: f32,
    fy: f32,
}

impl Noise {
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.q.sample(x as f32 * self.fx, y as f32 * self.fy)
    }
}

pub fn smooth_noise(w: usize, h: usize, scale: usize, rng: &mut StdRng) -> Noise {
    let (qw, qh) = ((w / 4).max(2), (h / 4).max(2));
    let qs = (scale / 4).max(1);
    let gw = (qw / qs).max(2);
    let gh = (qh / qs).max(2);
    let mut g = Field::new(gw, gh, 0.0);
    g.v.iter_mut().for_each(|v| *v = rng.r#gen::<f32>());
    let mut q = Field::new(qw, qh, 0.0);
    for y in 0..qh {
        for x in 0..qw {
            q.v[y * qw + x] = g.sample(x as f32 * (gw - 1) as f32 / (qw - 1) as f32, y as f32 * (gh - 1) as f32 / (qh - 1) as f32);
        }
    }
    let mut q = q.blur(qs as f32 / 4.0);
    q.normalise();
    Noise { q, fx: (qw - 1) as f32 / (w - 1).max(1) as f32, fy: (qh - 1) as f32 / (h - 1).max(1) as f32 }
}

/// Brownish stains, stronger toward the edges, plus fine specks.
pub fn add_dirt(img: &mut Img, amount: f32, rng: &mut StdRng) {
    if amount <= 0.0 {
        return;
    }
    let (w, h) = (img.w, img.h);
    let big = smooth_noise(w, h, 40, rng);
    let small = smooth_noise(w, h, 12, rng);
    let colours = [[130.0, 115.0, 95.0], [140.0, 130.0, 120.0], [100.0, 90.0, 80.0]];
    let colour = colours[rng.gen_range(0..colours.len())];
    for y in 0..h {
        for x in 0..w {
            let edge = (x as f32 / w as f32).min(1.0 - x as f32 / w as f32).min(y as f32 / h as f32).min(1.0 - y as f32 / h as f32);
            let mut stain = big.at(x, y) * 0.6 + small.at(x, y) * 0.4;
            stain *= 1.2 - (edge * 4.0).clamp(0.0, 0.6);
            let a = ((stain - (1.0 - amount)) * 2.5).clamp(0.0, 0.55);
            if a > 0.0 {
                img.blend(x, y, colour, a);
            }
        }
    }
    // Specks: place the expected number directly instead of testing every pixel
    let n = (w * h) as f32 * 0.004 * amount;
    for _ in 0..n.round() as usize {
        let i = img.idx(rng.gen_range(0..w), rng.gen_range(0..h));
        let f = rng.gen_range(0.5..0.8);
        for k in 0..3 {
            img.px[i + k] *= f;
        }
    }
}

/// Homography mapping src[i] -> dst[i] for four point pairs.
pub fn homography(src: &[[f64; 2]; 4], dst: &[[f64; 2]; 4]) -> [f64; 9] {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (src[i][0], src[i][1]);
        let (u, v) = (dst[i][0], dst[i][1]);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    // Gaussian elimination with partial pivoting
    for col in 0..8 {
        let piv = (col..8).max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap()).unwrap();
        a.swap(col, piv);
        for row in 0..8 {
            if row != col {
                let f = a[row][col] / a[col][col];
                for k in col..9 {
                    a[row][k] -= f * a[col][k];
                }
            }
        }
    }
    let mut hm = [0.0; 9];
    for i in 0..8 {
        hm[i] = a[i][8] / a[i][i];
    }
    hm[8] = 1.0;
    hm
}

pub fn apply_h(hm: &[f64; 9], x: f64, y: f64) -> (f64, f64) {
    let d = hm[6] * x + hm[7] * y + hm[8];
    ((hm[0] * x + hm[1] * y + hm[2]) / d, (hm[3] * x + hm[4] * y + hm[5]) / d)
}

pub fn procedural_scene(w: usize, h: usize, rng: &mut StdRng) -> Img {
    let paints = [[225.0, 225.0, 225.0], [195.0, 190.0, 190.0], [125.0, 120.0, 120.0], [45.0, 40.0, 40.0], [170.0, 40.0, 40.0], [30.0, 60.0, 150.0], [210.0, 205.0, 200.0]];
    let paint = paints[rng.gen_range(0..paints.len())];
    let k: f32 = rng.gen_range(0.85..1.05);
    let mut img = Img::new(w, h, paint.map(|v| v * k));
    let by = (h as f32 * rng.gen_range(0.72..0.85)) as usize;
    for y in by..h {
        for x in 0..w {
            let i = img.idx(x, y);
            let c = if y < by + 25 { [32.0, 30.0, 30.0] } else { paint.map(|v| v * 0.55) };
            img.px[i..i + 3].copy_from_slice(&c);
        }
    }
    let dirt: f32 = rng.gen_range(0.0..0.4);
    add_dirt(&mut img, dirt, rng);
    img
}

/// Resize a scene to cover w x h (crop the overflow), keeping its aspect.
pub fn fit_scene(scene: &Img, w: usize, h: usize, rng: &mut StdRng) -> Img {
    let s = (w as f32 / scene.w as f32).max(h as f32 / scene.h as f32) * rng.gen_range(1.0..1.25);
    let nw = ((scene.w as f32 * s).ceil() as usize).max(w);
    let nh = ((scene.h as f32 * s).ceil() as usize).max(h);
    let big = if s < 1.0 { scene.resize_area(nw, nh) } else { resize_bilinear(scene, nw, nh) };
    let x0 = rng.gen_range(0..=(nw - w)) as i64;
    let y0 = rng.gen_range(0..=(nh - h)) as i64;
    big.crop(x0, y0, x0 + w as i64, y0 + h as i64)
}

fn resize_bilinear(src: &Img, w: usize, h: usize) -> Img {
    let mut out = Img::new(w, h, [0.0; 3]);
    for y in 0..h {
        for x in 0..w {
            let sx = (x as f32 + 0.5) * src.w as f32 / w as f32 - 0.5;
            let sy = (y as f32 + 0.5) * src.h as f32 / h as f32 - 0.5;
            let p = src.sample(sx, sy).unwrap_or([0.0; 3]);
            let i = out.idx(x, y);
            out.px[i..i + 3].copy_from_slice(&p);
        }
    }
    out
}

pub struct Photo {
    /// Sharp crop around the plate, any size
    pub crop: Img,
    /// Plate corners TL, TR, BR, BL in the OUT_W x OUT_H frame
    pub corners: [[f32; 2]; 4],
}

/// Compose a plate into a scene. `scene` None uses a procedural car body.
pub fn compose(plate_img: &Img, scene: Option<&Img>, lv: &Level, rng: &mut StdRng) -> Photo {
    let mut plate_img = plate_img.clone();
    let dirt = lv.dirt * rng.gen_range(0.3..1.0);
    add_dirt(&mut plate_img, dirt, rng);

    // Canvas just large enough for the biggest, most rotated plate plus margin
    let (cw, ch) = (820usize, 500usize);
    let mut canvas = match scene {
        Some(s) => fit_scene(s, cw, ch, rng),
        None => procedural_scene(cw, ch, rng),
    };

    // Plate quad: size, keystone, shear, rotation, placement
    let w0: f64 = rng.gen_range(560.0..680.0);
    let h0 = w0 / 2.0;
    let k: f64 = if lv.keystone > 0.0 { rng.gen_range(-lv.keystone as f64..lv.keystone as f64) } else { 0.0 };
    let (top_w, bot_w) = (w0 * (1.0 - k.max(0.0)), w0 * (1.0 + k.min(0.0)));
    let sh: f64 = if lv.shear > 0.0 { rng.gen_range(-lv.shear as f64..lv.shear as f64) * w0 } else { 0.0 };
    let mut quad = [[-top_w / 2.0 + sh, -h0 / 2.0], [top_w / 2.0 + sh, -h0 / 2.0], [bot_w / 2.0 - sh, h0 / 2.0], [-bot_w / 2.0 - sh, h0 / 2.0]];
    let a: f64 = if lv.rot_deg > 0.0 { rng.gen_range(-lv.rot_deg as f64..lv.rot_deg as f64).to_radians() } else { 0.0 };
    let (ca, sa) = (a.cos(), a.sin());
    let centre = [cw as f64 / 2.0, ch as f64 / 2.0];
    for q in quad.iter_mut() {
        let (x, y) = (q[0], q[1]);
        *q = [x * ca - y * sa + centre[0], x * sa + y * ca + centre[1]];
    }

    // Lighting copied from the scene: its smoothed brightness around the
    // plate, relative to the mean, modulates the plate
    let scene_gain = if lv.scene_light > 0.0 {
        let mut lum = Field::new(cw, ch, 0.0);
        for y in 0..ch {
            for x in 0..cw {
                let p = canvas.get(x, y);
                lum.v[y * cw + x] = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            }
        }
        let lum = lum.blur(60.0);
        let mean = lum.v.iter().sum::<f32>() / lum.v.len() as f32;
        Some((lum, mean.max(1.0)))
    } else {
        None
    };

    let src = [[0.0, 0.0], [W as f64, 0.0], [W as f64, H as f64], [0.0, H as f64]];
    let inv = homography(&quad, &src);
    let xs = quad.iter().map(|q| q[0]);
    let ys = quad.iter().map(|q| q[1]);
    let (qx0, qx1) = (xs.clone().fold(f64::INFINITY, f64::min), xs.fold(f64::NEG_INFINITY, f64::max));
    let (qy0, qy1) = (ys.clone().fold(f64::INFINITY, f64::min), ys.fold(f64::NEG_INFINITY, f64::max));
    for y in (qy0.floor().max(0.0) as usize)..(qy1.ceil() as usize + 1).min(ch) {
        for x in (qx0.floor().max(0.0) as usize)..(qx1.ceil() as usize + 1).min(cw) {
            let (u, v) = apply_h(&inv, x as f64 + 0.5, y as f64 + 0.5);
            // Soft 1 px edge so the plate outline is antialiased
            let edge = (u + 0.5).min(W as f64 + 0.5 - u).min(v + 0.5).min(H as f64 + 0.5 - v);
            if edge <= 0.0 {
                continue;
            }
            if let Some(mut p) = plate_img.sample(u as f32 - 0.5, v as f32 - 0.5) {
                if let Some((lum, mean)) = &scene_gain {
                    let g = (lum.at(x, y) / mean).clamp(0.5, 1.3);
                    let g = 1.0 + (g - 1.0) * lv.scene_light;
                    p = p.map(|c| c * g);
                }
                canvas.blend(x, y, p, edge.min(1.0) as f32);
            }
        }
    }

    // Screws in the two top slots
    let fwd = homography(&src, &quad);
    let r = w0 * 0.022;
    for &(sx, sy) in plate::SLOTS.iter().take(2) {
        let (cx, cy) = apply_h(&fwd, sx as f64 + 32.0, sy as f64 + 8.0);
        for y in ((cy - r - 2.0).max(0.0) as usize)..((cy + r + 2.0) as usize).min(ch) {
            for x in ((cx - r - 2.0).max(0.0) as usize)..((cx + r + 2.0) as usize).min(cw) {
                let d = ((x as f64 + 0.5 - cx).powi(2) + (y as f64 + 0.5 - cy).powi(2)).sqrt();
                let cov = (r + 0.5 - d).clamp(0.0, 1.0) as f32;
                if cov > 0.0 {
                    let hl = ((x as f64 - (cx - r / 3.0)).powi(2) + (y as f64 - (cy - r / 3.0)).powi(2)).sqrt() < r / 3.0;
                    canvas.blend(x, y, if hl { [100.0, 95.0, 90.0] } else { [40.0, 38.0, 35.0] }, cov);
                }
            }
        }
    }

    // Extra light field, colour cast and optional soft shadow band
    let (lo, hi) = lv.light;
    if hi > lo || lv.shadow_prob > 0.0 {
        let gx: f32 = rng.gen_range(-1.0..1.0);
        let gy: f32 = rng.gen_range(-1.0..1.0);
        let noise = smooth_noise(cw, ch, 150, rng);
        let shadow = if rng.r#gen::<f32>() < lv.shadow_prob {
            Some((rng.gen_range(0.0..std::f32::consts::PI), rng.gen_range(-150.0..150.0f32), rng.gen_range(0.25..0.45f32)))
        } else {
            None
        };
        let cast: [f32; 3] = [rng.gen_range(0.92..1.08), rng.gen_range(0.92..1.08), rng.gen_range(0.92..1.08)];
        for y in 0..ch {
            for x in 0..cw {
                let field = 0.5 + 0.5 * (gx * (x as f32 / cw as f32 - 0.5) + gy * (y as f32 / ch as f32 - 0.5));
                let n = noise.at(x, y);
                let mut g = lo + (hi - lo) * (field + 0.3 * n).clamp(0.0, 1.0);
                if let Some((ang, edge, depth)) = shadow {
                    let d = (x as f32 - cw as f32 / 2.0) * ang.cos() + (y as f32 - ch as f32 / 2.0) * ang.sin();
                    g *= 1.0 - depth / (1.0 + (-(d - edge) / 25.0).exp());
                }
                let i = canvas.idx(x, y);
                for k in 0..3 {
                    canvas.px[i + k] *= g * cast[k];
                }
            }
        }
    }

    // Crop box around the plate, deliberately a bit off
    let mw = (qx1 - qx0) * lv.margin as f64;
    let mh = (qy1 - qy0) * lv.margin as f64;
    let jitter = |lo: f64, hi: f64, rng: &mut StdRng| if hi > lo { rng.gen_range(lo..hi) } else { 0.0 };
    let bx0 = (qx0 + jitter(-mw, mw * 0.3, rng)).floor();
    let by0 = (qy0 + jitter(-mh, mh * 0.3, rng)).floor();
    let bx1 = (qx1 + jitter(-mw * 0.3, mw, rng)).ceil();
    let by1 = (qy1 + jitter(-mh * 0.3, mh, rng)).ceil();
    let crop = canvas.crop(bx0 as i64, by0 as i64, bx1 as i64, by1 as i64);
    let (cwf, chf) = ((bx1 - bx0) as f32, (by1 - by0) as f32);
    let mut corners = [[0.0f32; 2]; 4];
    for (i, q) in quad.iter().enumerate() {
        corners[i] = [(q[0] - bx0) as f32 * OUT_W as f32 / cwf, (q[1] - by0) as f32 * OUT_H as f32 / chf];
    }
    Photo { crop, corners }
}

/// The game-style blur: resize the crop to 366 x 183, Gaussian blur, a
/// slight wash-out toward light grey, grain. JPEG happens when saving.
pub fn blur_stage(crop: &Img, sigma: f32, rng: &mut StdRng) -> Img {
    let small = crop.resize_area(OUT_W, OUT_H);
    let mut b = small.gaussian_blur(sigma);
    let grain = Normal::new(0.0f32, 2.0).unwrap();
    let wash = [195.0, 195.0, 205.0];
    for i in 0..b.px.len() {
        let v = b.px[i] * 0.85 + wash[i % 3] * 0.15;
        b.px[i] = (v + grain.sample(rng)).clamp(0.0, 255.0);
    }
    b
}
