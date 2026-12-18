pub mod datasets;
pub mod engine;
pub mod inference;
pub mod nn;

#[cfg(test)]
mod tests {
    use crate::datasets::generate_dataset;
    use crate::engine::{trace_single_step, train_one_epoch, OptimizerKind, TrainConfig};
    use crate::inference::{infer_point, render_grid_rgba};
    use crate::nn::{Activation, CustomMlp, LayerSpec, Scratchpad};

    #[test]
    fn test_xor_convergence_and_inference() {
        let ds = generate_dataset("XOR", 200, 0.05, 42, 0.8);
        let mut mlp = CustomMlp::new(
            2,
            vec![
                LayerSpec {
                    neurons: 12,
                    activation: Activation::Tanh,
                },
                LayerSpec {
                    neurons: 12,
                    activation: Activation::Tanh,
                },
            ],
            ds.num_classes,
            42,
        );
        let mut pad = Scratchpad::for_model(&mlp);
        let cfg = TrainConfig {
            epochs: 120,
            batch_size: 32,
            lr: 0.03,
            optimizer: OptimizerKind::Adam,
            update_every: 2,
            grid_res: 32,
        };

        let mut last = None;
        for ep in 1..=cfg.epochs {
            last = Some(train_one_epoch(&mut mlp, &ds, &mut pad, &cfg, ep, cfg.epochs, ep as u64));
        }
        let m = last.unwrap();
        assert!(m.train_acc > 0.85, "Expected XOR train_acc > 0.85, got {}", m.train_acc);

        let rgba = render_grid_rgba(&mlp, 32);
        assert_eq!(rgba.len(), 32 * 32 * 4);

        let probs = infer_point(&mlp, 0.5, -0.5);
        assert_eq!(probs.len(), ds.num_classes);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_slow_motion_step_trace() {
        let mut mlp = CustomMlp::new(
            2,
            vec![LayerSpec {
                neurons: 4,
                activation: Activation::ReLU,
            }],
            2,
            7,
        );
        let mut pad = Scratchpad::for_model(&mlp);
        let trace = trace_single_step(&mut mlp, [0.4, -0.6], 1, &mut pad, 0.05, OptimizerKind::Adam);
        assert_eq!(trace.activations.len(), 3);
        assert_eq!(trace.deltas.len(), 2);
        assert!(trace.loss.is_finite());
    }
}
