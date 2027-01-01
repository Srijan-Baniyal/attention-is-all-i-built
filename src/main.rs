use educational_transformer::{Config, Transformer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = Config {
        vocab_size: 12,
        d_model: 8,
        num_heads: 2,
        ff_dim: 16,
        encoder_layers: 1,
        decoder_layers: 1,
        max_sequence_len: 16,
        seed: 42,
    };
    let model = Transformer::new(config)?;
    let source = [2, 5, 3];
    let generated = model.greedy_decode(&source, 1, 2, 6)?;

    println!("Educational Transformer inference demo");
    println!("source token ids: {source:?}");
    println!("greedy output ids (BOS excluded; EOS included if emitted): {generated:?}");
    println!(
        "This demonstrates inference with deterministic toy weights; it does not train a model."
    );
    Ok(())
}
