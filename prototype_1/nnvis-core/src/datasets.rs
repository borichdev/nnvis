use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::f32::consts::PI;

pub const DATASET_PATTERNS: &[&str] = &[
    "Spiral",
    "3-Spiral",
    "Circles",
    "Concentric Rings (3)",
    "Moons",
    "XOR",
    "Checkerboard",
    "Sine Wave",
    "Ring & Cross",
    "Blobs",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetBundle {
    pub name: String,
    pub x_train: Vec<[f32; 2]>,
    pub y_train: Vec<usize>,
    pub x_test: Vec<[f32; 2]>,
    pub y_test: Vec<usize>,
    pub num_classes: usize,
    pub seed: u64,
    pub noise: f32,
}

fn randn(rng: &mut StdRng) -> f32 {
    let u1: f32 = rng.gen_range(1e-6..1.0);
    let u2: f32 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn normalize_xy(pts: &mut [[f32; 2]]) {
    if pts.is_empty() {
        return;
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for p in pts.iter() {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let span_x = (max_x - min_x).max(1e-6);
    let span_y = (max_y - min_y).max(1e-6);
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    let scale = 1.84 / span_x.max(span_y);
    for p in pts.iter_mut() {
        p[0] = (p[0] - cx) * scale;
        p[1] = (p[1] - cy) * scale;
    }
}

pub fn split_dataset(
    mut pts: Vec<[f32; 2]>,
    labels: Vec<usize>,
    train_ratio: f32,
    seed: u64,
    name: String,
    noise: f32,
) -> DatasetBundle {
    normalize_xy(&mut pts);
    let n = pts.len();
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    indices.shuffle(&mut rng);

    let n_train = ((n as f32 * train_ratio) as usize).clamp(1, n.saturating_sub(1).max(1));
    let mut x_train = Vec::with_capacity(n_train);
    let mut y_train = Vec::with_capacity(n_train);
    let mut x_test = Vec::with_capacity(n.saturating_sub(n_train));
    let mut y_test = Vec::with_capacity(n.saturating_sub(n_train));

    for (pos, &idx) in indices.iter().enumerate() {
        if pos < n_train {
            x_train.push(pts[idx]);
            y_train.push(labels[idx]);
        } else {
            x_test.push(pts[idx]);
            y_test.push(labels[idx]);
        }
    }

    let classes: BTreeSet<usize> = labels.into_iter().collect();
    DatasetBundle {
        name,
        x_train,
        y_train,
        x_test,
        y_test,
        num_classes: classes.len().max(2),
        seed,
        noise,
    }
}

pub fn generate_dataset(
    pattern: &str,
    samples: usize,
    noise: f32,
    seed: u64,
    train_ratio: f32,
) -> DatasetBundle {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut pts = Vec::with_capacity(samples);
    let mut labels = Vec::with_capacity(samples);

    match pattern {
        "Spiral" => {
            let half = samples / 2;
            for c in 0..2 {
                let count = if c == 0 { half } else { samples - half };
                for i in 0..count {
                    let r = (i as f32 / count.max(1) as f32) * 0.92 + 0.05;
                    let t = 1.75 * r * 2.0 * PI + (c as f32) * PI + randn(&mut rng) * noise * 0.6;
                    pts.push([
                        r * t.cos() + randn(&mut rng) * noise * 0.12,
                        r * t.sin() + randn(&mut rng) * noise * 0.12,
                    ]);
                    labels.push(c);
                }
            }
        }
        "3-Spiral" => {
            let per = samples / 3;
            for c in 0..3 {
                let count = if c < 2 { per } else { samples - 2 * per };
                for i in 0..count {
                    let r = (i as f32 / count.max(1) as f32) * 0.92 + 0.05;
                    let t = 1.5 * r * 2.0 * PI + (c as f32) * (2.0 * PI / 3.0) + randn(&mut rng) * noise * 0.5;
                    pts.push([
                        r * t.cos() + randn(&mut rng) * noise * 0.1,
                        r * t.sin() + randn(&mut rng) * noise * 0.1,
                    ]);
                    labels.push(c);
                }
            }
        }
        "Circles" => {
            let half = samples / 2;
            for i in 0..samples {
                let c = if i < half { 0 } else { 1 };
                let r = if c == 0 { 0.38 } else { 0.85 } + randn(&mut rng) * noise * 0.25;
                let a = rng.gen_range(0.0..(2.0 * PI));
                pts.push([r * a.cos(), r * a.sin()]);
                labels.push(c);
            }
        }
        "Concentric Rings (3)" => {
            let per = samples / 3;
            for i in 0..samples {
                let c = (i / per.max(1)).min(2);
                let r = match c {
                    0 => 0.25,
                    1 => 0.58,
                    _ => 0.90,
                } + randn(&mut rng) * noise * 0.18;
                let a = rng.gen_range(0.0..(2.0 * PI));
                pts.push([r * a.cos(), r * a.sin()]);
                labels.push(c);
            }
        }
        "Moons" => {
            let half = samples / 2;
            for i in 0..samples {
                let c = if i < half { 0 } else { 1 };
                let a = rng.gen_range(0.0..PI);
                let (x, y) = if c == 0 {
                    (a.cos(), a.sin())
                } else {
                    (1.0 - a.cos(), 0.45 - a.sin())
                };
                pts.push([x + randn(&mut rng) * noise * 0.3, y + randn(&mut rng) * noise * 0.3]);
                labels.push(c);
            }
        }
        "XOR" => {
            for _ in 0..samples {
                let x = rng.gen_range(-0.95..0.95);
                let y = rng.gen_range(-0.95..0.95);
                let c = if (x >= 0.0) ^ (y >= 0.0) { 1 } else { 0 };
                pts.push([x + randn(&mut rng) * noise * 0.25, y + randn(&mut rng) * noise * 0.25]);
                labels.push(c);
            }
        }
        "Checkerboard" => {
            for _ in 0..samples {
                let x: f32 = rng.gen_range(-1.0..1.0);
                let y: f32 = rng.gen_range(-1.0..1.0);
                let ix = ((x + 1.0) * 2.0).floor() as i32;
                let iy = ((y + 1.0) * 2.0).floor() as i32;
                let c = ((ix + iy).rem_euclid(2)) as usize;
                pts.push([x + randn(&mut rng) * noise * 0.15, y + randn(&mut rng) * noise * 0.15]);
                labels.push(c);
            }
        }
        "Sine Wave" => {
            for _ in 0..samples {
                let x = rng.gen_range(-1.0..1.0);
                let y = rng.gen_range(-1.0..1.0);
                let boundary = 0.55 * (x * PI * 1.5).sin();
                let c = if y > boundary { 1 } else { 0 };
                pts.push([x + randn(&mut rng) * noise * 0.2, y + randn(&mut rng) * noise * 0.2]);
                labels.push(c);
            }
        }
        "Ring & Cross" => {
            for _ in 0..samples {
                let x: f32 = rng.gen_range(-1.0..1.0);
                let y: f32 = rng.gen_range(-1.0..1.0);
                let r = (x * x + y * y).sqrt();
                let c = if r < 0.36 {
                    0
                } else if r < 0.72 && (x.abs() < 0.22 || y.abs() < 0.22) {
                    2
                } else {
                    1
                };
                pts.push([x + randn(&mut rng) * noise * 0.12, y + randn(&mut rng) * noise * 0.12]);
                labels.push(c);
            }
        }
        _ => {
            // Blobs
            let centers = [[-0.55, -0.45], [0.55, -0.35], [0.0, 0.58]];
            for i in 0..samples {
                let c = i % 3;
                pts.push([
                    centers[c][0] + randn(&mut rng) * (0.22 + noise * 0.35),
                    centers[c][1] + randn(&mut rng) * (0.22 + noise * 0.35),
                ]);
                labels.push(c);
            }
        }
    }

    split_dataset(pts, labels, train_ratio, seed, pattern.to_string(), noise)
}
