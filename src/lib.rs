#![forbid(unsafe_code)]

//! A compact, educational encoder-decoder Transformer inference implementation.
//!
//! Computation uses `f64` vectors and matrices for clarity rather than speed.

pub type Sequence = Vec<Vec<f64>>;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub ff_dim: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub max_sequence_len: usize,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            vocab_size: 16,
            d_model: 8,
            num_heads: 2,
            ff_dim: 16,
            encoder_layers: 1,
            decoder_layers: 1,
            max_sequence_len: 32,
            seed: 7,
        }
    }
}

#[derive(Clone, Debug)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // A small deterministic generator is sufficient for reproducible demo weights.
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0
    }

    fn symmetric(&mut self, bound: f64) -> f64 {
        let unit = (self.next() >> 11) as f64 / ((1u64 << 53) as f64);
        (unit * 2.0 - 1.0) * bound
    }
}

#[derive(Clone, Debug)]
struct Linear {
    weights: Vec<Vec<f64>>,
    bias: Vec<f64>,
}

impl Linear {
    fn new(input_dim: usize, output_dim: usize, rng: &mut Rng) -> Self {
        let bound = (6.0 / (input_dim + output_dim) as f64).sqrt();
        let weights = (0..output_dim)
            .map(|_| (0..input_dim).map(|_| rng.symmetric(bound)).collect())
            .collect();
        Self {
            weights,
            bias: vec![0.0; output_dim],
        }
    }

    fn apply(&self, input: &[f64]) -> Vec<f64> {
        self.weights
            .iter()
            .zip(&self.bias)
            .map(|(row, bias)| row.iter().zip(input).map(|(w, x)| w * x).sum::<f64>() + bias)
            .collect()
    }

    fn apply_sequence(&self, input: &[Vec<f64>]) -> Sequence {
        input.iter().map(|row| self.apply(row)).collect()
    }
}

#[derive(Clone, Debug)]
struct LayerNorm {
    gamma: Vec<f64>,
    beta: Vec<f64>,
}

impl LayerNorm {
    fn new(width: usize) -> Self {
        Self {
            gamma: vec![1.0; width],
            beta: vec![0.0; width],
        }
    }

    fn apply(&self, input: &[f64]) -> Vec<f64> {
        let mean = input.iter().sum::<f64>() / input.len() as f64;
        let variance = input.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / input.len() as f64;
        let inverse_std = 1.0 / (variance + 1e-5).sqrt();
        input
            .iter()
            .enumerate()
            .map(|(i, x)| (x - mean) * inverse_std * self.gamma[i] + self.beta[i])
            .collect()
    }

    fn apply_sequence(&self, input: &[Vec<f64>]) -> Sequence {
        input.iter().map(|row| self.apply(row)).collect()
    }
}

#[derive(Clone, Debug)]
struct FeedForward {
    first: Linear,
    second: Linear,
}

impl FeedForward {
    fn new(width: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            first: Linear::new(width, hidden, rng),
            second: Linear::new(hidden, width, rng),
        }
    }

    fn apply(&self, input: &[Vec<f64>]) -> Sequence {
        input
            .iter()
            .map(|row| {
                let hidden: Vec<f64> = self
                    .first
                    .apply(row)
                    .into_iter()
                    .map(|x| x.max(0.0))
                    .collect();
                self.second.apply(&hidden)
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
struct MultiHeadAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    width: usize,
    heads: usize,
}

impl MultiHeadAttention {
    fn new(width: usize, heads: usize, rng: &mut Rng) -> Self {
        Self {
            query: Linear::new(width, width, rng),
            key: Linear::new(width, width, rng),
            value: Linear::new(width, width, rng),
            output: Linear::new(width, width, rng),
            width,
            heads,
        }
    }

    fn apply(
        &self,
        queries: &[Vec<f64>],
        keys: &[Vec<f64>],
        values: &[Vec<f64>],
        causal: bool,
    ) -> Sequence {
        let head_width = self.width / self.heads;
        let projected_q = self.query.apply_sequence(queries);
        let projected_k = self.key.apply_sequence(keys);
        let projected_v = self.value.apply_sequence(values);
        let mut combined = vec![vec![0.0; self.width]; queries.len()];

        for head in 0..self.heads {
            let start = head * head_width;
            let end = start + head_width;
            for qi in 0..queries.len() {
                let mut scores = Vec::with_capacity(keys.len());
                for ki in 0..keys.len() {
                    if causal && ki > qi {
                        scores.push(f64::NEG_INFINITY);
                    } else {
                        let dot = projected_q[qi][start..end]
                            .iter()
                            .zip(&projected_k[ki][start..end])
                            .map(|(q, k)| q * k)
                            .sum::<f64>();
                        scores.push(dot / (head_width as f64).sqrt());
                    }
                }
                let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut probabilities: Vec<f64> =
                    scores.iter().map(|s| (s - max_score).exp()).collect();
                let denominator = probabilities.iter().sum::<f64>();
                for probability in &mut probabilities {
                    *probability /= denominator;
                }
                for (ki, probability) in probabilities.iter().enumerate() {
                    for offset in 0..head_width {
                        combined[qi][start + offset] +=
                            probability * projected_v[ki][start + offset];
                    }
                }
            }
        }
        self.output.apply_sequence(&combined)
    }
}

#[derive(Clone, Debug)]
struct EncoderLayer {
    self_attention: MultiHeadAttention,
    attention_norm: LayerNorm,
    feed_forward: FeedForward,
    feed_forward_norm: LayerNorm,
}

impl EncoderLayer {
    fn new(config: &Config, rng: &mut Rng) -> Self {
        Self {
            self_attention: MultiHeadAttention::new(config.d_model, config.num_heads, rng),
            attention_norm: LayerNorm::new(config.d_model),
            feed_forward: FeedForward::new(config.d_model, config.ff_dim, rng),
            feed_forward_norm: LayerNorm::new(config.d_model),
        }
    }

    fn apply(&self, input: &[Vec<f64>]) -> Sequence {
        let attended = self.self_attention.apply(input, input, input, false);
        let after_attention = self
            .attention_norm
            .apply_sequence(&residual(input, &attended));
        let transformed = self.feed_forward.apply(&after_attention);
        self.feed_forward_norm
            .apply_sequence(&residual(&after_attention, &transformed))
    }
}

#[derive(Clone, Debug)]
struct DecoderLayer {
    self_attention: MultiHeadAttention,
    self_norm: LayerNorm,
    cross_attention: MultiHeadAttention,
    cross_norm: LayerNorm,
    feed_forward: FeedForward,
    feed_forward_norm: LayerNorm,
}

impl DecoderLayer {
    fn new(config: &Config, rng: &mut Rng) -> Self {
        Self {
            self_attention: MultiHeadAttention::new(config.d_model, config.num_heads, rng),
            self_norm: LayerNorm::new(config.d_model),
            cross_attention: MultiHeadAttention::new(config.d_model, config.num_heads, rng),
            cross_norm: LayerNorm::new(config.d_model),
            feed_forward: FeedForward::new(config.d_model, config.ff_dim, rng),
            feed_forward_norm: LayerNorm::new(config.d_model),
        }
    }

    fn apply(&self, input: &[Vec<f64>], memory: &[Vec<f64>]) -> Sequence {
        let attended = self.self_attention.apply(input, input, input, true);
        let after_self = self.self_norm.apply_sequence(&residual(input, &attended));
        let crossed = self
            .cross_attention
            .apply(&after_self, memory, memory, false);
        let after_cross = self
            .cross_norm
            .apply_sequence(&residual(&after_self, &crossed));
        let transformed = self.feed_forward.apply(&after_cross);
        self.feed_forward_norm
            .apply_sequence(&residual(&after_cross, &transformed))
    }
}

fn residual(left: &[Vec<f64>], right: &[Vec<f64>]) -> Sequence {
    left.iter()
        .zip(right)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect())
        .collect()
}

/// Add the standard sinusoidal position signal to a sequence of token embeddings.
pub fn add_sinusoidal_positions(sequence: &mut [Vec<f64>]) {
    if sequence.is_empty() {
        return;
    }
    let width = sequence[0].len();
    for (position, row) in sequence.iter_mut().enumerate() {
        for (dimension, value) in row.iter_mut().enumerate() {
            let pair = (dimension / 2) * 2;
            let angle = position as f64 / 10000_f64.powf(pair as f64 / width as f64);
            *value += if dimension % 2 == 0 {
                angle.sin()
            } else {
                angle.cos()
            };
        }
    }
}

/// Encoder-decoder Transformer with deterministic demo weights and inference only.
#[derive(Clone, Debug)]
pub struct Transformer {
    config: Config,
    source_embedding: Vec<Vec<f64>>,
    target_embedding: Vec<Vec<f64>>,
    encoder: Vec<EncoderLayer>,
    decoder: Vec<DecoderLayer>,
    vocabulary_projection: Linear,
}

impl Transformer {
    pub fn new(config: Config) -> Result<Self, String> {
        if config.vocab_size == 0
            || config.d_model == 0
            || config.ff_dim == 0
            || config.max_sequence_len == 0
        {
            return Err(
                "vocab_size, d_model, ff_dim, and max_sequence_len must be non-zero".into(),
            );
        }
        if config.num_heads == 0 || config.d_model % config.num_heads != 0 {
            return Err("num_heads must be non-zero and divide d_model".into());
        }
        let mut rng = Rng(config.seed);
        let embedding_bound = (3.0 / config.d_model as f64).sqrt();
        let make_embedding = |rng: &mut Rng| {
            (0..config.vocab_size)
                .map(|_| {
                    (0..config.d_model)
                        .map(|_| rng.symmetric(embedding_bound))
                        .collect()
                })
                .collect::<Vec<Vec<f64>>>()
        };
        let source_embedding = make_embedding(&mut rng);
        let target_embedding = make_embedding(&mut rng);
        let encoder = (0..config.encoder_layers)
            .map(|_| EncoderLayer::new(&config, &mut rng))
            .collect();
        let decoder = (0..config.decoder_layers)
            .map(|_| DecoderLayer::new(&config, &mut rng))
            .collect();
        let vocabulary_projection = Linear::new(config.d_model, config.vocab_size, &mut rng);
        Ok(Self {
            config,
            source_embedding,
            target_embedding,
            encoder,
            decoder,
            vocabulary_projection,
        })
    }

    fn embed(&self, tokens: &[usize], table: &[Vec<f64>]) -> Result<Sequence, String> {
        if tokens.is_empty() {
            return Err("token sequences must not be empty".into());
        }
        if tokens.len() > self.config.max_sequence_len {
            return Err(format!(
                "sequence length {} exceeds configured maximum {}",
                tokens.len(),
                self.config.max_sequence_len
            ));
        }
        let mut sequence = tokens
            .iter()
            .map(|&token| {
                table.get(token).cloned().ok_or_else(|| {
                    format!(
                        "token id {token} is outside vocabulary size {}",
                        self.config.vocab_size
                    )
                })
            })
            .collect::<Result<Sequence, String>>()?;
        add_sinusoidal_positions(&mut sequence);
        Ok(sequence)
    }

    /// Encode a non-empty source token sequence into contextual memory states.
    pub fn encode(&self, source_tokens: &[usize]) -> Result<Sequence, String> {
        let mut states = self.embed(source_tokens, &self.source_embedding)?;
        for layer in &self.encoder {
            states = layer.apply(&states);
        }
        Ok(states)
    }

    /// Return vocabulary logits for every position in a target prefix.
    /// The decoder's self-attention is causally masked at each position.
    pub fn logits(
        &self,
        source_tokens: &[usize],
        target_prefix: &[usize],
    ) -> Result<Sequence, String> {
        let memory = self.encode(source_tokens)?;
        let mut states = self.embed(target_prefix, &self.target_embedding)?;
        for layer in &self.decoder {
            states = layer.apply(&states, &memory);
        }
        Ok(self.vocabulary_projection.apply_sequence(&states))
    }

    /// Greedily generate up to `max_new_tokens`; output excludes BOS and includes EOS if emitted.
    pub fn greedy_decode(
        &self,
        source_tokens: &[usize],
        bos_id: usize,
        eos_id: usize,
        max_new_tokens: usize,
    ) -> Result<Vec<usize>, String> {
        if bos_id >= self.config.vocab_size || eos_id >= self.config.vocab_size {
            return Err("BOS and EOS ids must be inside the vocabulary".into());
        }
        if max_new_tokens > self.config.max_sequence_len {
            return Err("max_new_tokens exceeds configured maximum sequence length".into());
        }
        let mut prefix = vec![bos_id];
        let mut generated = Vec::new();
        for _ in 0..max_new_tokens {
            let scores = self.logits(source_tokens, &prefix)?;
            let last = scores.last().expect("non-empty target prefix");
            let next = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap();
            generated.push(next);
            if next == eos_id {
                break;
            }
            prefix.push(next);
        }
        Ok(generated)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoidal_positions_match_standard_values() {
        let mut sequence = vec![vec![0.0; 4]; 2];
        add_sinusoidal_positions(&mut sequence);
        assert!((sequence[0][0] - 0.0).abs() < 1e-12);
        assert!((sequence[0][1] - 1.0).abs() < 1e-12);
        assert!((sequence[1][0] - 1.0_f64.sin()).abs() < 1e-12);
        assert!((sequence[1][1] - 1.0_f64.cos()).abs() < 1e-12);
        assert!((sequence[1][2] - (1.0_f64 / 100.0).sin()).abs() < 1e-12);
    }

    #[test]
    fn causal_attention_does_not_read_future_values() {
        let mut rng = Rng(123);
        let attention = MultiHeadAttention::new(4, 2, &mut rng);
        let queries = vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.5, 0.6, 0.7, 0.8]];
        let keys = queries.clone();
        let first_values = vec![vec![1.0; 4], vec![2.0; 4]];
        let changed_future = vec![vec![1.0; 4], vec![200.0; 4]];
        let first = attention.apply(&queries, &keys, &first_values, true);
        let changed = attention.apply(&queries, &keys, &changed_future, true);
        assert_eq!(first[0], changed[0]);
        assert_ne!(first[1], changed[1]);
    }

    #[test]
    fn initialization_is_deterministic_and_inference_is_well_formed() {
        let config = Config::default();
        let first = Transformer::new(config.clone()).unwrap();
        let second = Transformer::new(config).unwrap();
        let source = [1, 2, 3];
        let prefix = [0, 4];
        assert_eq!(
            first.logits(&source, &prefix).unwrap(),
            second.logits(&source, &prefix).unwrap()
        );
        assert_eq!(first.logits(&source, &prefix).unwrap().len(), prefix.len());
        assert_eq!(
            first.logits(&source, &prefix).unwrap()[0].len(),
            first.config().vocab_size
        );
        assert!(!first.greedy_decode(&source, 0, 1, 4).unwrap().is_empty());
    }

    #[test]
    fn invalid_shapes_and_token_ids_return_errors() {
        assert!(Transformer::new(Config {
            d_model: 7,
            num_heads: 2,
            ..Config::default()
        })
        .is_err());
        let model = Transformer::new(Config::default()).unwrap();
        assert!(model.encode(&[]).is_err());
        assert!(model.encode(&[model.config().vocab_size]).is_err());
    }
}
