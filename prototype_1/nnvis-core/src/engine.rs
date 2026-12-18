use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::time::Instant;

use crate::datasets::DatasetBundle;
use crate::nn::{CustomMlp, Scratchpad, StepTrace};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizerKind {
    Adam,
    SGD,
    RMSprop,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub optimizer: OptimizerKind,
    pub update_every: usize,
    pub grid_res: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 250,
            batch_size: 32,
            lr: 0.02,
            optimizer: OptimizerKind::Adam,
            update_every: 2,
            grid_res: 88,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepMetrics {
    pub epoch: usize,
    pub total_epochs: usize,
    pub train_loss: f32,
    pub test_loss: f32,
    pub train_acc: f32,
    pub test_acc: f32,
    pub step_ms: f32,
    pub samples_per_sec: f32,
}

#[inline]
pub fn softmax_inplace(logits: &[f32], probs: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0_f32;
    for (p, &v) in probs.iter_mut().zip(logits.iter()) {
        let e = (v - max_v).exp();
        *p = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for p in probs.iter_mut() {
        *p *= inv;
    }
}

#[inline]
pub fn forward_into_scratch(mlp: &CustomMlp, x: &[f32], pad: &mut Scratchpad) {
    pad.a[0].copy_from_slice(x);
    for (li, layer) in mlp.layers.iter().enumerate() {
        let (prev_slice, next_slice) = {
            let (left, right) = pad.a.split_at_mut(li + 1);
            (&left[li], &mut right[0])
        };
        let z_slice = &mut pad.z[li];
        let in_dim = layer.in_dim;
        for o in 0..layer.out_dim {
            let row = &layer.weights[o * in_dim..(o + 1) * in_dim];
            let mut sum = layer.biases[o];
            for i in 0..in_dim {
                sum += row[i] * prev_slice[i];
            }
            z_slice[o] = sum;
            next_slice[o] = layer.activation.apply(sum);
        }
    }
}

pub fn backward_accumulate(mlp: &CustomMlp, target: usize, pad: &mut Scratchpad) -> f32 {
    let n_layers = mlp.layers.len();
    let last = n_layers - 1;
    softmax_inplace(&pad.a[n_layers], &mut pad.probs);
    let loss = -pad.probs[target].max(1e-12).ln();

    // Output layer delta = probs - one_hot(target)
    for o in 0..mlp.output_dim {
        let y = if o == target { 1.0 } else { 0.0 };
        pad.delta[last][o] = pad.probs[o] - y;
    }

    // Backpropagate deltas
    for li in (0..last).rev() {
        let next_layer = &mlp.layers[li + 1];
        let cur_layer = &mlp.layers[li];
        let (left_d, right_d) = pad.delta.split_at_mut(li + 1);
        let d_cur = &mut left_d[li];
        let d_next = &right_d[0];
        let z_cur = &pad.z[li];
        let a_cur = &pad.a[li + 1];

        for i in 0..cur_layer.out_dim {
            let mut sum = 0.0_f32;
            for o in 0..next_layer.out_dim {
                sum += next_layer.weights[o * next_layer.in_dim + i] * d_next[o];
            }
            d_cur[i] = sum * cur_layer.activation.deriv_from_z(z_cur[i], a_cur[i]);
        }
    }

    // Accumulate gradients
    for (li, layer) in mlp.layers.iter().enumerate() {
        let a_prev = &pad.a[li];
        let d_cur = &pad.delta[li];
        let gw = &mut pad.grad_w[li];
        let gb = &mut pad.grad_b[li];
        let in_dim = layer.in_dim;
        for o in 0..layer.out_dim {
            let d = d_cur[o];
            gb[o] += d;
            let row = &mut gw[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                row[i] += d * a_prev[i];
            }
        }
    }

    loss
}

pub fn apply_optimizer(
    mlp: &mut CustomMlp,
    pad: &mut Scratchpad,
    batch_len: usize,
    lr: f32,
    opt: OptimizerKind,
) {
    let inv_b = 1.0 / (batch_len.max(1) as f32);
    pad.step_t += 1;
    let t = pad.step_t as f32;

    for (li, layer) in mlp.layers.iter_mut().enumerate() {
        let gw = &pad.grad_w[li];
        let gb = &pad.grad_b[li];
        match opt {
            OptimizerKind::Adam => {
                let b1 = 0.9_f32;
                let b2 = 0.999_f32;
                let eps = 1e-8_f32;
                let bc1 = 1.0 - b1.powf(t);
                let bc2 = 1.0 - b2.powf(t);
                for idx in 0..layer.weights.len() {
                    let g = gw[idx] * inv_b;
                    pad.m_w[li][idx] = b1 * pad.m_w[li][idx] + (1.0 - b1) * g;
                    pad.v_w[li][idx] = b2 * pad.v_w[li][idx] + (1.0 - b2) * g * g;
                    let m_hat = pad.m_w[li][idx] / bc1;
                    let v_hat = pad.v_w[li][idx] / bc2;
                    layer.weights[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
                for idx in 0..layer.biases.len() {
                    let g = gb[idx] * inv_b;
                    pad.m_b[li][idx] = b1 * pad.m_b[li][idx] + (1.0 - b1) * g;
                    pad.v_b[li][idx] = b2 * pad.v_b[li][idx] + (1.0 - b2) * g * g;
                    let m_hat = pad.m_b[li][idx] / bc1;
                    let v_hat = pad.v_b[li][idx] / bc2;
                    layer.biases[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
            }
            OptimizerKind::SGD => {
                let mom = 0.9_f32;
                for idx in 0..layer.weights.len() {
                    let g = gw[idx] * inv_b;
                    pad.m_w[li][idx] = mom * pad.m_w[li][idx] + g;
                    layer.weights[idx] -= lr * pad.m_w[li][idx];
                }
                for idx in 0..layer.biases.len() {
                    let g = gb[idx] * inv_b;
                    pad.m_b[li][idx] = mom * pad.m_b[li][idx] + g;
                    layer.biases[idx] -= lr * pad.m_b[li][idx];
                }
            }
            OptimizerKind::RMSprop => {
                let alpha = 0.99_f32;
                let eps = 1e-8_f32;
                for idx in 0..layer.weights.len() {
                    let g = gw[idx] * inv_b;
                    pad.v_w[li][idx] = alpha * pad.v_w[li][idx] + (1.0 - alpha) * g * g;
                    layer.weights[idx] -= lr * g / (pad.v_w[li][idx].sqrt() + eps);
                }
                for idx in 0..layer.biases.len() {
                    let g = gb[idx] * inv_b;
                    pad.v_b[li][idx] = alpha * pad.v_b[li][idx] + (1.0 - alpha) * g * g;
                    layer.biases[idx] -= lr * g / (pad.v_b[li][idx].sqrt() + eps);
                }
            }
        }
    }
}

pub fn evaluate_split(
    mlp: &CustomMlp,
    xs: &[[f32; 2]],
    ys: &[usize],
    pad: &mut Scratchpad,
) -> (f32, f32) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let n_layers = mlp.layers.len();
    let mut total_loss = 0.0_f32;
    let mut correct = 0_usize;

    for (x, &y) in xs.iter().zip(ys.iter()) {
        forward_into_scratch(mlp, x, pad);
        softmax_inplace(&pad.a[n_layers], &mut pad.probs);
        total_loss += -pad.probs[y].max(1e-12).ln();
        let mut best_c = 0;
        let mut best_p = pad.probs[0];
        for (c, &p) in pad.probs.iter().enumerate().skip(1) {
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        if best_c == y {
            correct += 1;
        }
    }

    let n = xs.len() as f32;
    (total_loss / n, correct as f32 / n)
}

pub fn train_one_epoch(
    mlp: &mut CustomMlp,
    ds: &DatasetBundle,
    pad: &mut Scratchpad,
    cfg: &TrainConfig,
    epoch: usize,
    total_epochs: usize,
    rng_seed: u64,
) -> StepMetrics {
    let n_train = ds.x_train.len();
    let batch_size = cfg.batch_size.max(1).min(n_train.max(1));
    let mut indices: Vec<usize> = (0..n_train).collect();
    let mut rng = StdRng::seed_from_u64(rng_seed);
    indices.shuffle(&mut rng);

    let t0 = Instant::now();

    for chunk in indices.chunks(batch_size) {
        pad.zero_grads();
        for &idx in chunk {
            forward_into_scratch(mlp, &ds.x_train[idx], pad);
            backward_accumulate(mlp, ds.y_train[idx], pad);
        }
        apply_optimizer(mlp, pad, chunk.len(), cfg.lr, cfg.optimizer);
    }

    let step_ms = t0.elapsed().as_secs_f32() * 1000.0;
    let sps = n_train as f32 / (step_ms / 1000.0).max(1e-6);

    let (train_loss, train_acc) = evaluate_split(mlp, &ds.x_train, &ds.y_train, pad);
    let (test_loss, test_acc) = evaluate_split(mlp, &ds.x_test, &ds.y_test, pad);

    StepMetrics {
        epoch,
        total_epochs,
        train_loss,
        test_loss,
        train_acc,
        test_acc,
        step_ms,
        samples_per_sec: sps,
    }
}

/// Executes a single sample forward+backward+update and returns a full StepTrace for slow-motion UI.
pub fn trace_single_step(
    mlp: &mut CustomMlp,
    sample_x: [f32; 2],
    target_class: usize,
    pad: &mut Scratchpad,
    lr: f32,
    opt: OptimizerKind,
) -> StepTrace {
    let w_before = mlp.extract_weights();
    pad.zero_grads();
    forward_into_scratch(mlp, &sample_x, pad);
    let loss = backward_accumulate(mlp, target_class, pad);

    let grad_w: Vec<Vec<Vec<f32>>> = mlp
        .layers
        .iter()
        .enumerate()
        .map(|(li, l)| {
            (0..l.out_dim)
                .map(|o| {
                    let s = o * l.in_dim;
                    pad.grad_w[li][s..s + l.in_dim].to_vec()
                })
                .collect()
        })
        .collect();

    apply_optimizer(mlp, pad, 1, lr, opt);
    let w_after = mlp.extract_weights();

    StepTrace {
        sample_x,
        target_class,
        loss,
        lr,
        activations: pad.a.clone(),
        deltas: pad.delta.clone(),
        grad_w,
        w_before,
        w_after,
    }
}
