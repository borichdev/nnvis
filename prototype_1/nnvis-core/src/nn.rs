use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    ReLU,
    Tanh,
    Sigmoid,
    LeakyReLU,
    GELU,
    Linear,
}

impl Activation {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::ReLU => x.max(0.0),
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::LeakyReLU => {
                if x >= 0.0 {
                    x
                } else {
                    0.1 * x
                }
            }
            Activation::GELU => {
                // Fast tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                let c = 0.7978845608_f32;
                let inner = c * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            }
            Activation::Linear => x,
        }
    }

    #[inline]
    pub fn deriv_from_z(self, z: f32, a: f32) -> f32 {
        match self {
            Activation::ReLU => {
                if z > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Tanh => 1.0 - a * a,
            Activation::Sigmoid => a * (1.0 - a),
            Activation::LeakyReLU => {
                if z >= 0.0 {
                    1.0
                } else {
                    0.1
                }
            }
            Activation::GELU => {
                let c = 0.7978845608_f32;
                let x2 = z * z;
                let inner = c * (z + 0.044715 * z * x2);
                let th = inner.tanh();
                let sech2 = 1.0 - th * th;
                let d_inner = c * (1.0 + 3.0 * 0.044715 * x2);
                0.5 * (1.0 + th) + 0.5 * z * sech2 * d_inner
            }
            Activation::Linear => 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSpec {
    pub neurons: usize,
    pub activation: Activation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub activation: Activation,
    /// Row-major flat matrix [out_dim * in_dim]
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

impl LinearLayer {
    pub fn new(in_dim: usize, out_dim: usize, activation: Activation, rng: &mut StdRng) -> Self {
        let scale = match activation {
            Activation::ReLU | Activation::LeakyReLU | Activation::GELU => {
                (2.0 / in_dim.max(1) as f32).sqrt()
            }
            _ => (1.0 / in_dim.max(1) as f32).sqrt(),
        };
        let mut weights = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            let u: f32 = rng.gen_range(-1.0..1.0);
            weights.push(u * scale * 1.2);
        }
        let biases = vec![0.0; out_dim];
        Self {
            in_dim,
            out_dim,
            activation,
            weights,
            biases,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomMlp {
    pub input_dim: usize,
    pub output_dim: usize,
    pub hidden_specs: Vec<LayerSpec>,
    pub layers: Vec<LinearLayer>,
}

impl CustomMlp {
    pub fn new(input_dim: usize, hidden_specs: Vec<LayerSpec>, output_dim: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut layers = Vec::with_capacity(hidden_specs.len() + 1);
        let mut prev = input_dim;
        for spec in &hidden_specs {
            layers.push(LinearLayer::new(prev, spec.neurons, spec.activation, &mut rng));
            prev = spec.neurons;
        }
        layers.push(LinearLayer::new(prev, output_dim, Activation::Linear, &mut rng));
        Self {
            input_dim,
            output_dim,
            hidden_specs,
            layers,
        }
    }

    pub fn count_parameters(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.weights.len() + l.biases.len())
            .sum()
    }

    /// Returns weights per layer as [out_dim][in_dim] for graph visualization
    pub fn extract_weights(&self) -> Vec<Vec<Vec<f32>>> {
        self.layers
            .iter()
            .map(|l| {
                (0..l.out_dim)
                    .map(|o| {
                        let start = o * l.in_dim;
                        l.weights[start..start + l.in_dim].to_vec()
                    })
                    .collect()
            })
            .collect()
    }
}

/// Pre-allocated scratchpad buffers so training & inference make zero heap allocations in hot loops.
#[derive(Debug, Clone)]
pub struct Scratchpad {
    pub a: Vec<Vec<f32>>,       // [layer_idx + 1] (a[0] = input)
    pub z: Vec<Vec<f32>>,       // [layer_idx]
    pub delta: Vec<Vec<f32>>,   // [layer_idx]
    pub grad_w: Vec<Vec<f32>>,  // [layer_idx]
    pub grad_b: Vec<Vec<f32>>,  // [layer_idx]
    pub m_w: Vec<Vec<f32>>,
    pub v_w: Vec<Vec<f32>>,
    pub m_b: Vec<Vec<f32>>,
    pub v_b: Vec<Vec<f32>>,
    pub probs: Vec<f32>,
    pub step_t: u64,
}

impl Scratchpad {
    pub fn for_model(mlp: &CustomMlp) -> Self {
        let mut a = Vec::with_capacity(mlp.layers.len() + 1);
        a.push(vec![0.0; mlp.input_dim]);
        let mut z = Vec::with_capacity(mlp.layers.len());
        let mut delta = Vec::with_capacity(mlp.layers.len());
        let mut grad_w = Vec::with_capacity(mlp.layers.len());
        let mut grad_b = Vec::with_capacity(mlp.layers.len());
        let mut m_w = Vec::with_capacity(mlp.layers.len());
        let mut v_w = Vec::with_capacity(mlp.layers.len());
        let mut m_b = Vec::with_capacity(mlp.layers.len());
        let mut v_b = Vec::with_capacity(mlp.layers.len());

        for l in &mlp.layers {
            a.push(vec![0.0; l.out_dim]);
            z.push(vec![0.0; l.out_dim]);
            delta.push(vec![0.0; l.out_dim]);
            grad_w.push(vec![0.0; l.weights.len()]);
            grad_b.push(vec![0.0; l.biases.len()]);
            m_w.push(vec![0.0; l.weights.len()]);
            v_w.push(vec![0.0; l.weights.len()]);
            m_b.push(vec![0.0; l.biases.len()]);
            v_b.push(vec![0.0; l.biases.len()]);
        }

        Self {
            a,
            z,
            delta,
            grad_w,
            grad_b,
            m_w,
            v_w,
            m_b,
            v_b,
            probs: vec![0.0; mlp.output_dim],
            step_t: 0,
        }
    }

    #[inline]
    pub fn zero_grads(&mut self) {
        for gw in &mut self.grad_w {
            gw.fill(0.0);
        }
        for gb in &mut self.grad_b {
            gb.fill(0.0);
        }
    }
}

/// Snapshot of a single forward+backward+update step for Slow-Motion visualization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepTrace {
    pub sample_x: [f32; 2],
    pub target_class: usize,
    pub loss: f32,
    pub lr: f32,
    pub activations: Vec<Vec<f32>>, // includes input layer a[0]
    pub deltas: Vec<Vec<f32>>,      // per layer
    pub grad_w: Vec<Vec<Vec<f32>>>, // [layer][out][in]
    pub w_before: Vec<Vec<Vec<f32>>>,
    pub w_after: Vec<Vec<Vec<f32>>>,
}
