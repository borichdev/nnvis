use rayon::prelude::*;

use crate::engine::softmax_inplace;
use crate::nn::CustomMlp;

pub const CLASS_RGB: [[f32; 3]; 3] = [
    [0.0, 229.0, 255.0],  // Class 0: Cyan
    [255.0, 77.0, 109.0], // Class 1: Coral Red
    [0.0, 255.0, 136.0],  // Class 2: Mint Green
];

#[inline]
pub fn infer_point(mlp: &CustomMlp, x1: f32, x2: f32) -> Vec<f32> {
    let max_dim = mlp
        .layers
        .iter()
        .map(|l| l.out_dim)
        .max()
        .unwrap_or(mlp.output_dim)
        .max(mlp.input_dim);

    let mut buf_a = vec![0.0_f32; max_dim];
    let mut buf_b = vec![0.0_f32; max_dim];
    buf_a[0] = x1;
    buf_a[1] = x2;

    for layer in &mlp.layers {
        let in_dim = layer.in_dim;
        for o in 0..layer.out_dim {
            let row = &layer.weights[o * in_dim..(o + 1) * in_dim];
            let mut sum = layer.biases[o];
            for i in 0..in_dim {
                sum += row[i] * buf_a[i];
            }
            buf_b[o] = layer.activation.apply(sum);
        }
        std::mem::swap(&mut buf_a, &mut buf_b);
    }

    let mut probs = vec![0.0_f32; mlp.output_dim];
    softmax_inplace(&buf_a[..mlp.output_dim], &mut probs);
    probs
}

/// Parallel CPU inference over a 2D grid [-1.05, 1.05]^2, returning RGBA bytes [res * res * 4].
pub fn render_grid_rgba(mlp: &CustomMlp, grid_res: usize) -> Vec<u8> {
    let res = grid_res.max(8);
    let mut rgba = vec![0_u8; res * res * 4];
    let num_classes = mlp.output_dim.min(3);
    let max_dim = mlp
        .layers
        .iter()
        .map(|l| l.out_dim)
        .max()
        .unwrap_or(mlp.output_dim)
        .max(mlp.input_dim);

    rgba.par_chunks_mut(res * 4)
        .enumerate()
        .for_each(|(py, row_bytes)| {
            let mut buf_a = vec![0.0_f32; max_dim];
            let mut buf_b = vec![0.0_f32; max_dim];
            let mut probs = [0.0_f32; 8];
            let y = 1.05 - (py as f32 / (res - 1) as f32) * 2.10;

            for px in 0..res {
                let x = -1.05 + (px as f32 / (res - 1) as f32) * 2.10;
                buf_a[0] = x;
                buf_a[1] = y;

                for layer in &mlp.layers {
                    let in_dim = layer.in_dim;
                    for o in 0..layer.out_dim {
                        let row = &layer.weights[o * in_dim..(o + 1) * in_dim];
                        let mut sum = layer.biases[o];
                        for i in 0..in_dim {
                            sum += row[i] * buf_a[i];
                        }
                        buf_b[o] = layer.activation.apply(sum);
                    }
                    std::mem::swap(&mut buf_a, &mut buf_b);
                }

                softmax_inplace(&buf_a[..mlp.output_dim], &mut probs[..mlp.output_dim]);

                let mut conf = 0.0_f32;
                let mut r = 0.0_f32;
                let mut g = 0.0_f32;
                let mut b = 0.0_f32;
                for c in 0..num_classes {
                    let p = probs[c];
                    if p > conf {
                        conf = p;
                    }
                    r += p * CLASS_RGB[c][0];
                    g += p * CLASS_RGB[c][1];
                    b += p * CLASS_RGB[c][2];
                }
                let intensity = (0.18 + 0.52 * (conf - 1.0 / num_classes as f32).max(0.0) * 1.4)
                    .clamp(0.12, 0.72);
                let off = px * 4;
                row_bytes[off] = (r * intensity).clamp(0.0, 255.0) as u8;
                row_bytes[off + 1] = (g * intensity).clamp(0.0, 255.0) as u8;
                row_bytes[off + 2] = (b * intensity).clamp(0.0, 255.0) as u8;
                row_bytes[off + 3] = 255;
            }
        });

    rgba
}
