//! platesim: fast generator for dummy-plate datasets.
//!
//!   platesim dataset --out data/train --count 200000 --level mixed --scenes scenes
//!   platesim dataset --out data/sharp --count 1000 --level medium --sharp-only
//!   platesim blur --dir data/sharp
//!   platesim templates --out templates
//!   platesim plate --number ABC-123 --out plate.png

mod img;
mod photo;
mod plate;

use clap::{Parser, Subcommand};
use img::Img;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Dummy Costa Rica plate generator")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate blurred plate crops with labels
    Dataset {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 1000)]
        count: usize,
        /// flat, easy, medium, hard, or mixed (all four in rotation)
        #[arg(long, default_value = "mixed")]
        level: String,
        #[arg(long, default_value_t = 12.0)]
        sigma_min: f32,
        #[arg(long, default_value_t = 20.0)]
        sigma_max: f32,
        /// Folder of scene images (e.g. from the SDXL step); procedural backgrounds if omitted
        #[arg(long)]
        scenes: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// JPEG quality of the blurred output (the game's imagery is compressed)
        #[arg(long, default_value_t = 55)]
        quality: u8,
        /// Write only the sharp crops (for an edge-blending pass), blur later with `blur`
        #[arg(long)]
        sharp_only: bool,
        /// Also keep the sharp crops next to the blurred ones
        #[arg(long)]
        keep_sharp: bool,
    },
    /// Blur sharp crops written by `dataset --sharp-only`
    Blur {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, default_value_t = 55)]
        quality: u8,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Export plate background and glyph templates for the template matcher
    Templates {
        #[arg(long)]
        out: PathBuf,
    },
    /// Render one sharp plate
    Plate {
        #[arg(long)]
        number: String,
        #[arg(long)]
        out: PathBuf,
    },
}

const LEVELS: [&str; 4] = ["flat", "easy", "medium", "hard"];

fn random_number(rng: &mut StdRng) -> String {
    let l: String = (0..3).map(|_| (b'A' + rng.gen_range(0..26u8)) as char).collect();
    format!("{l}-{:03}", rng.gen_range(0..1000))
}

fn list_images(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| matches!(p.extension().and_then(|s| s.to_str()).map(|s| s.to_lowercase()).as_deref(), Some("jpg" | "jpeg" | "png" | "webp")))
        .collect();
    v.sort();
    v
}

fn load(path: &Path) -> Img {
    let im = image::open(path).unwrap_or_else(|e| panic!("cannot open {}: {e}", path.display())).to_rgb8();
    Img::from_rgb8(&im)
}

fn save_jpeg(img: &Img, path: &Path, quality: u8) {
    let f = BufWriter::new(fs::File::create(path).expect("create output file"));
    image::codecs::jpeg::JpegEncoder::new_with_quality(f, quality)
        .encode_image(&img.to_rgb8())
        .expect("write JPEG");
}

/// Sharp crops are PNG next to the blurred JPEGs: same stem, other extension.
fn sharp_name(file: &str) -> String {
    format!("{}.png", file.trim_end_matches(".jpg"))
}

fn sample_rng(seed: u64, i: usize, stream: u64) -> StdRng {
    StdRng::seed_from_u64(seed.wrapping_mul(1_000_003).wrapping_add(i as u64).wrapping_mul(31).wrapping_add(stream))
}

struct Row {
    file: String,
    plate: String,
    level: String,
    sigma: f32,
    corners: [[f32; 2]; 4],
}

fn write_labels(path: &Path, rows: &[Row]) {
    let mut f = BufWriter::new(fs::File::create(path).expect("create labels.csv"));
    writeln!(f, "file,plate,level,sigma,c0x,c0y,c1x,c1y,c2x,c2y,c3x,c3y").unwrap();
    for r in rows {
        let c: Vec<String> = r.corners.iter().flat_map(|p| p.iter().map(|v| format!("{v:.2}"))).collect();
        writeln!(f, "{},{},{},{:.2},{}", r.file, r.plate, r.level, r.sigma, c.join(",")).unwrap();
    }
}

fn read_labels(path: &Path) -> Vec<Row> {
    let text = fs::read_to_string(path).expect("read labels.csv");
    text.lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let n: Vec<f32> = f[4..12].iter().map(|v| v.parse().unwrap()).collect();
            Row {
                file: f[0].to_string(),
                plate: f[1].to_string(),
                level: f[2].to_string(),
                sigma: f[3].parse().unwrap(),
                corners: [[n[0], n[1]], [n[2], n[3]], [n[4], n[5]], [n[6], n[7]]],
            }
        })
        .collect()
}

fn progress(done: &AtomicUsize, total: usize, start: Instant) {
    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
    if d == total || d % (total / 100).max(1) == 0 {
        let el = start.elapsed().as_secs_f32();
        let rate = d as f32 / el.max(1e-3);
        eprint!("\r{d}/{total}  {rate:.0} images/s  {:.0}s left   ", (total - d) as f32 / rate.max(1e-3));
        if d == total {
            eprintln!();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_dataset(out: &Path, count: usize, level: &str, smin: f32, smax: f32, scenes: Option<&Path>, seed: u64, quality: u8, sharp_only: bool, keep_sharp: bool) {
    let blurred_dir = out.join("blurred");
    let sharp_dir = out.join("sharp");
    if !sharp_only {
        fs::create_dir_all(&blurred_dir).unwrap();
    }
    if sharp_only || keep_sharp {
        fs::create_dir_all(&sharp_dir).unwrap();
    }
    let scene_files = scenes.map(list_images).unwrap_or_default();
    if scenes.is_some() && scene_files.is_empty() {
        panic!("no scene images found");
    }
    let font = plate::font();
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    let rows: Vec<Row> = (0..count)
        .into_par_iter()
        .map(|i| {
            let mut rng = sample_rng(seed, i, 0);
            let number = random_number(&mut rng);
            let lvl = if level == "mixed" { LEVELS[i % 4] } else { level };
            let lv = photo::level(lvl);
            let plate_img = plate::render_plate(&font, &number);
            let scene = if scene_files.is_empty() { None } else { Some(load(&scene_files[rng.gen_range(0..scene_files.len())])) };
            let ph = photo::compose(&plate_img, scene.as_ref(), &lv, &mut rng);
            let sigma = if smax > smin { rng.gen_range(smin..smax) } else { smin };
            let file = format!("{i:07}_{number}.jpg");
            if sharp_only || keep_sharp {
                // Lossless, so an edge-blending pass can rewrite it without JPEG artefacts
                ph.crop.to_rgb8().save(sharp_dir.join(sharp_name(&file))).expect("write sharp PNG");
            }
            if !sharp_only {
                let mut brng = sample_rng(seed, i, 1);
                save_jpeg(&photo::blur_stage(&ph.crop, sigma, &mut brng), &blurred_dir.join(&file), quality);
            }
            progress(&done, count, start);
            Row { file, plate: number, level: lvl.to_string(), sigma, corners: ph.corners }
        })
        .collect();
    write_labels(&out.join("labels.csv"), &rows);
}

fn cmd_blur(dir: &Path, quality: u8, seed: u64) {
    let rows = read_labels(&dir.join("labels.csv"));
    let blurred_dir = dir.join("blurred");
    fs::create_dir_all(&blurred_dir).unwrap();
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    rows.par_iter().enumerate().for_each(|(i, r)| {
        let crop = load(&dir.join("sharp").join(sharp_name(&r.file)));
        let mut rng = sample_rng(seed, i, 1);
        save_jpeg(&photo::blur_stage(&crop, r.sigma, &mut rng), &blurred_dir.join(&r.file), quality);
        progress(&done, rows.len(), start);
    });
}

fn write_npy(path: &Path, img: &Img) {
    let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}, 3), }}", img.h, img.w);
    let total = 10 + header.len() + 1;
    let pad = (64 - total % 64) % 64;
    let mut f = BufWriter::new(fs::File::create(path).unwrap());
    f.write_all(b"\x93NUMPY\x01\x00").unwrap();
    f.write_all(&((header.len() + pad + 1) as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(&vec![b' '; pad]).unwrap();
    f.write_all(b"\n").unwrap();
    for v in &img.px {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn cmd_templates(out: &Path) {
    fs::create_dir_all(out).unwrap();
    let font = plate::font();
    let ow = photo::OUT_W;
    let oh = photo::OUT_H;
    let bg = plate::render(&font, None).resize_area(ow, oh);
    write_npy(&out.join("bg.npy"), &bg);
    let chars: Vec<char> = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-".chars().collect();
    chars.par_iter().for_each(|&c| {
        let mut g = plate::render(&font, Some(&c.to_string())).resize_area(ow, oh);
        for (v, b) in g.px.iter_mut().zip(bg.px.iter()) {
            *v -= b;
        }
        let name = if c == '-' { "glyph_dash.npy".to_string() } else { format!("glyph_{c}.npy") };
        write_npy(&out.join(name), &g);
    });
    let meta = serde_json::json!({
        "plate_w": plate::W, "plate_h": plate::H, "ss": plate::SS,
        "out_w": ow, "out_h": oh,
        "number_cx": plate::NUMBER_STYLE.cx,
        "glyphs": plate::number_metrics(&font),
        "slots": plate::SLOTS,
        "note": "glyph_X.npy = plate with X alone as the number line, minus bg.npy; RGB, 0..255, unblurred, at out_w x out_h",
    });
    fs::write(out.join("meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    eprintln!("templates written to {}", out.display());
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Dataset { out, count, level, sigma_min, sigma_max, scenes, seed, quality, sharp_only, keep_sharp } => {
            cmd_dataset(&out, count, &level, sigma_min, sigma_max, scenes.as_deref(), seed, quality, sharp_only, keep_sharp)
        }
        Cmd::Blur { dir, quality, seed } => cmd_blur(&dir, quality, seed),
        Cmd::Templates { out } => cmd_templates(&out),
        Cmd::Plate { number, out } => {
            let img = plate::render_plate(&plate::font(), &number);
            img.to_rgb8().save(&out).expect("save plate");
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    #[test]
    fn stage_times() {
        let font = plate::font();
        let lv = photo::level("hard");
        let mut rng = sample_rng(1, 0, 0);
        let _ = plate::render_plate(&font, "ABC-123");
        let t = Instant::now();
        for _ in 0..10 { let _ = plate::render_plate(&font, "ABC-123"); }
        eprintln!("render_plate {:?}", t.elapsed() / 10);
        let p = plate::render_plate(&font, "ABC-123");
        let t = Instant::now();
        let mut last = None;
        for _ in 0..10 { last = Some(photo::compose(&p, None, &lv, &mut rng)); }
        eprintln!("compose {:?}", t.elapsed() / 10);
        let crop = last.unwrap().crop;
        let t = Instant::now();
        for _ in 0..10 { let _ = photo::blur_stage(&crop, 16.0, &mut rng); }
        eprintln!("blur_stage {:?}", t.elapsed() / 10);
        let t = Instant::now();
        for _ in 0..10 { let n = photo::smooth_noise(820, 500, 40, &mut rng); let mut s = 0.0; for y in 0..500 { for x in 0..820 { s += n.at(x, y); } } assert!(s > 0.0); }
        eprintln!("smooth_noise 820x500 {:?}", t.elapsed() / 10);
        let t = Instant::now();
        for _ in 0..10 { let _ = photo::procedural_scene(820, 500, &mut rng); }
        eprintln!("procedural_scene {:?}", t.elapsed() / 10);
        let t = Instant::now();
        for _ in 0..10 { let mut q = p.clone(); photo::add_dirt(&mut q, 0.6, &mut rng); }
        eprintln!("add_dirt plate {:?}", t.elapsed() / 10);
    }
}
