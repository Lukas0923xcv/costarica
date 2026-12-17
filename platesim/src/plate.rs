//! Renders the dummy Costa Rica plate (ABC-123) at 732 x 366 px.
//!
//! The design copies the earlier Python generator: off-white plate, blue
//! border, four mounting slots, "COSTA RICA" on top, the number, then
//! "CENTROAMERICA", and a small flag top right. The font is the bundled
//! DejaVu Sans, a stand-in, not the font real plates use.

use crate::img::Img;
use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use serde::Serialize;

pub const W: usize = 732;
pub const H: usize = 366;
/// Drawing happens at SS x the plate size and is then averaged down.
pub const SS: usize = 2;
pub const BLUE: [f32; 3] = [0.16 * 255.0, 0.25 * 255.0, 0.72 * 255.0];
const REF_TEXT: &str = "BMT - 584";
static FONT_BYTES: &[u8] = include_bytes!("../assets/DejaVuSans.ttf");

pub struct TextStyle {
    pub cx: f32,
    pub top: f32,
    pub cap_h: f32,
    pub wscale: f32,
    pub shadow: bool,
}

pub const NUMBER_STYLE: TextStyle = TextStyle { cx: W as f32 / 2.0, top: 110.0, cap_h: 150.0, wscale: 0.58, shadow: true };
const TOP_STYLE: TextStyle = TextStyle { cx: W as f32 / 2.0 - 30.0, top: 48.0, cap_h: 36.0, wscale: 1.0, shadow: false };
const BOTTOM_STYLE: TextStyle = TextStyle { cx: W as f32 / 2.0, top: 292.0, cap_h: 34.0, wscale: 1.0, shadow: false };
/// Slot rectangles (x, y) of size 64 x 16; the first two get screws in photos
pub const SLOTS: [(f32, f32); 4] = [(72.0, 32.0), (W as f32 - 205.0, 32.0), (72.0, H as f32 - 48.0), (W as f32 - 136.0, H as f32 - 48.0)];

pub fn font() -> FontRef<'static> {
    FontRef::try_from_slice(FONT_BYTES).expect("bundled font is valid")
}

/// Text placement in SS pixels: x of each character's pen, plus baseline.
pub struct TextLayout {
    pub pens: Vec<f32>,
    pub baseline: f32,
    pub scale: PxScale,
}

/// Cap height measured from the reference string at a 200 px base size, so
/// every number gets the same character size whatever its letters are.
fn ref_metrics(font: &FontRef) -> (f32, f32) {
    let base = PxScale::from(200.0);
    let sf = font.as_scaled(base);
    let mut pen = 0.0;
    let (mut top, mut bot) = (f32::INFINITY, f32::NEG_INFINITY);
    for c in REF_TEXT.chars() {
        let id = font.glyph_id(c);
        if let Some(og) = font.outline_glyph(id.with_scale_and_position(base, point(pen, 0.0))) {
            let b = og.px_bounds();
            top = top.min(b.min.y);
            bot = bot.max(b.max.y);
        }
        pen += sf.h_advance(id);
    }
    (top, bot)
}

pub fn scale_for(font: &FontRef, style: &TextStyle) -> (PxScale, f32) {
    let (top, bot) = ref_metrics(font);
    let sy = style.cap_h * SS as f32 / (bot - top);
    let sx = sy * style.wscale;
    (PxScale { x: 200.0 * sx, y: 200.0 * sy }, top * sy)
}

/// Ink extent of one glyph relative to its pen position (SS px), at a scale.
pub fn ink_x(font: &FontRef, scale: PxScale, c: char) -> Option<(f32, f32)> {
    let id = font.glyph_id(c);
    font.outline_glyph(id.with_scale_and_position(scale, point(0.0, 0.0)))
        .map(|og| (og.px_bounds().min.x, og.px_bounds().max.x))
}

pub fn layout(font: &FontRef, text: &str, style: &TextStyle) -> TextLayout {
    let (scale, top_px) = scale_for(font, style);
    let sf = font.as_scaled(scale);
    let mut pens = Vec::new();
    let mut pen = 0.0;
    let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
    for c in text.chars() {
        pens.push(pen);
        if let Some((a, b)) = ink_x(font, scale, c) {
            xmin = xmin.min(pen + a);
            xmax = xmax.max(pen + b);
        }
        pen += sf.h_advance(font.glyph_id(c));
    }
    let offset = style.cx * SS as f32 - (xmin + xmax) / 2.0;
    TextLayout {
        pens: pens.into_iter().map(|p| p + offset).collect(),
        baseline: style.top * SS as f32 - top_px,
        scale,
    }
}

fn draw_text(img: &mut Img, font: &FontRef, text: &str, style: &TextStyle) {
    let lay = layout(font, text, style);
    let mut layers = Vec::new();
    if style.shadow {
        layers.push((3.0 * SS as f32, [0.72 * 255.0, 0.72 * 255.0, 0.74 * 255.0]));
    }
    layers.push((0.0, BLUE));
    for (off, colour) in layers {
        for (c, pen) in text.chars().zip(lay.pens.iter()) {
            let g = font.glyph_id(c).with_scale_and_position(lay.scale, point(pen + off, lay.baseline + off));
            if let Some(og) = font.outline_glyph(g) {
                let b = og.px_bounds();
                og.draw(|x, y, cov| {
                    let px = b.min.x as i64 + x as i64;
                    let py = b.min.y as i64 + y as i64;
                    if px >= 0 && py >= 0 && (px as usize) < img.w && (py as usize) < img.h {
                        img.blend(px as usize, py as usize, colour, cov.min(1.0));
                    }
                });
            }
        }
    }
}

/// Coverage of a rounded rectangle at a pixel centre (signed distance, 1 px soft edge).
fn rrect_cov(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> f32 {
    let cx = (x0 + x1) / 2.0;
    let cy = (y0 + y1) / 2.0;
    let hx = (x1 - x0) / 2.0 - r;
    let hy = (y1 - y0) / 2.0 - r;
    let dx = ((px - cx).abs() - hx).max(0.0);
    let dy = ((py - cy).abs() - hy).max(0.0);
    let outside = (dx * dx + dy * dy).sqrt() - r;
    let inside = ((px - cx).abs() - hx).max((py - cy).abs() - hy).min(0.0);
    let d = outside + inside;
    (0.5 - d).clamp(0.0, 1.0)
}

fn fill_rrect(img: &mut Img, r: [f32; 5], colour: [f32; 3]) {
    let [x0, y0, x1, y1, rad] = r.map(|v| v * SS as f32);
    for y in (y0.floor() as usize).saturating_sub(1)..((y1.ceil() as usize) + 1).min(img.h) {
        for x in (x0.floor() as usize).saturating_sub(1)..((x1.ceil() as usize) + 1).min(img.w) {
            let c = rrect_cov(x as f32 + 0.5, y as f32 + 0.5, x0, y0, x1, y1, rad);
            if c > 0.0 {
                img.blend(x, y, colour, c);
            }
        }
    }
}

/// Stroke of a rounded rectangle, centred on its outline.
fn stroke_rrect(img: &mut Img, r: [f32; 5], width: f32, colour: [f32; 3]) {
    let [x0, y0, x1, y1, rad] = r;
    let hw = width / 2.0;
    let s = SS as f32;
    let outer = [x0 - hw, y0 - hw, x1 + hw, y1 + hw, rad + hw].map(|v| v * s);
    let inner = [x0 + hw, y0 + hw, x1 - hw, y1 - hw, (rad - hw).max(0.0)].map(|v| v * s);
    for y in (outer[1].floor() as usize).saturating_sub(1)..((outer[3].ceil() as usize) + 1).min(img.h) {
        for x in (outer[0].floor() as usize).saturating_sub(1)..((outer[2].ceil() as usize) + 1).min(img.w) {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let c = rrect_cov(fx, fy, outer[0], outer[1], outer[2], outer[3], outer[4])
                - rrect_cov(fx, fy, inner[0], inner[1], inner[2], inner[3], inner[4]);
            if c > 0.0 {
                img.blend(x, y, colour, c.min(1.0));
            }
        }
    }
}

fn grey(v: f32) -> [f32; 3] {
    [v * 255.0; 3]
}

/// Plate without the number line, at SS resolution.
fn background_ss(font: &FontRef) -> Img {
    let (w, h) = (W * SS, H * SS);
    let mut img = Img::new(w, h, [255.0; 3]);
    let (wf, hf) = (W as f32, H as f32);
    fill_rrect(&mut img, [4.0, 4.0, wf - 4.0, hf - 4.0, 26.0], [0.965 * 255.0, 0.965 * 255.0, 0.955 * 255.0]);
    stroke_rrect(&mut img, [4.0, 4.0, wf - 4.0, hf - 4.0, 26.0], 2.0, grey(0.75));
    stroke_rrect(&mut img, [16.0, 16.0, wf - 16.0, hf - 16.0, 18.0], 9.0, BLUE);
    for (x, y) in SLOTS {
        fill_rrect(&mut img, [x, y, x + 64.0, y + 16.0, 8.0], grey(0.80));
        stroke_rrect(&mut img, [x, y, x + 64.0, y + 16.0, 8.0], 1.5, grey(0.62));
    }
    draw_text(&mut img, font, "COSTA RICA", &TOP_STYLE);
    draw_text(&mut img, font, "CENTROAMERICA", &BOTTOM_STYLE);
    // Flag: stripes 1:1:2:1:1, blue, white, red, white, blue
    let (fx, fy, fw, fh) = (wf - 128.0, 42.0, 72.0, 42.0);
    let stripes = [([0.0, 0.17 * 255.0, 0.50 * 255.0], 1.0), ([255.0; 3], 1.0), ([0.81 * 255.0, 0.07 * 255.0, 0.15 * 255.0], 2.0), ([255.0; 3], 1.0), ([0.0, 0.17 * 255.0, 0.50 * 255.0], 1.0)];
    let mut y = fy;
    for (c, u) in stripes {
        let hh = fh * u / 6.0;
        fill_rrect(&mut img, [fx, y, fx + fw, y + hh, 0.0], c);
        y += hh;
    }
    stroke_rrect(&mut img, [fx, fy, fx + fw, fy + fh, 0.0], 1.0, grey(0.6));
    img
}

/// Displayed form of a plate number: "ABC-123" -> "ABC - 123".
pub fn display(number: &str) -> String {
    number.replace('-', " - ")
}

/// The background never changes, so it is drawn once per process.
fn cached_background(font: &FontRef) -> &'static Img {
    static BG: std::sync::OnceLock<Img> = std::sync::OnceLock::new();
    BG.get_or_init(|| background_ss(font))
}

/// Full plate at W x H. `number_line` is drawn as given (already in display form).
pub fn render(font: &FontRef, number_line: Option<&str>) -> Img {
    let mut img = cached_background(font).clone();
    if let Some(t) = number_line {
        draw_text(&mut img, font, t, &NUMBER_STYLE);
    }
    img.downscale_2x()
}

pub fn render_plate(font: &FontRef, number: &str) -> Img {
    render(font, Some(&display(number)))
}

#[derive(Serialize)]
pub struct GlyphMetric {
    pub ch: char,
    /// All in SS pixels at the number scale
    pub advance: f32,
    pub ink_min_x: f32,
    pub ink_max_x: f32,
}

pub fn number_metrics(font: &FontRef) -> Vec<GlyphMetric> {
    let (scale, _) = scale_for(font, &NUMBER_STYLE);
    let sf = font.as_scaled(scale);
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- "
        .chars()
        .map(|c| {
            let (a, b) = ink_x(font, scale, c).unwrap_or((0.0, 0.0));
            GlyphMetric { ch: c, advance: sf.h_advance(font.glyph_id(c)), ink_min_x: a, ink_max_x: b }
        })
        .collect()
}
