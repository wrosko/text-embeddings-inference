use super::*;

// The synthetic graphs cast input_ids and attention_mask to f32 and concatenate them
// along the last axis. The token outputs contain [id, mask] per token. The sentence
// output sums both channels across the sequence, so it differs from mean pooling.
const DUAL_OUTPUTS: &[u8] = include_bytes!("../tests/fixtures/dual.onnx");
const POOLED_OUTPUT: &[u8] = include_bytes!("../tests/fixtures/pooled.onnx");
const TOKEN_OUTPUT: &[u8] = include_bytes!("../tests/fixtures/token-only.onnx");
// Same token output as above, plus `past_key_values.0.{key,value}` inputs of shape
// [batch, 2, past_sequence, 4] (2 key/value heads of size 4) whose sums are added to it.
const PAST_KEY_VALUES: &[u8] = include_bytes!("../tests/fixtures/past-key-values.onnx");

fn backend(graph: &[u8], padding_side: PaddingSide, pool: Pool) -> OrtBackend {
    let session = Session::builder(ort_environment().unwrap())
        .unwrap()
        .with_intra_threads(1)
        .unwrap()
        .commit_from_memory(graph)
        .unwrap();
    OrtBackend {
        session: Mutex::new(session),
        // No media graphs: these fixtures are text-only, so this backend must behave exactly as
        // it did before media existed, `supports_media() == false` included. `feature_inputs` is
        // empty for the same reason — a text-only graph declares no encoded-feature inputs, so the
        // text path appends nothing extra.
        media_graphs: None,
        media_tokens: None,
        media_geometry: None,
        feature_inputs: Vec::new(),
        config: Config {
            pad_token_id: Some(0),
            hidden_size: Some(2),
            num_hidden_layers: Some(1),
            ..Default::default()
        },
        tokenizer_config: TokenizerConfig { padding_side },
        token_type_ids: false,
        token_type_ids_key: String::from("token_type_ids"),
        position_ids: false,
        past_key_values: None,
        pool,
    }
}

fn batch(pooled_indices: Vec<u32>, raw_indices: Vec<u32>) -> Batch {
    Batch {
        input_ids: vec![2, 3, 4, 4, 5, 2],
        token_type_ids: vec![0; 6],
        position_ids: vec![0, 1, 2, 0, 1, 0],
        cumulative_seq_lengths: vec![0, 3, 5, 6],
        max_length: 3,
        pooled_indices,
        raw_indices,
    }
}

fn assert_raw(embeddings: &Embeddings, row: usize, ids: &[f32]) {
    let expected: Vec<_> = ids.iter().map(|&id| vec![id, 1.0]).collect();
    let Some(Embedding::All(actual)) = embeddings.get(&row) else {
        panic!("Expected raw token embeddings for row {row}");
    };
    assert_eq!(actual, &expected);
}

fn assert_pooled(embeddings: &Embeddings, row: usize, expected: &[f32]) {
    let Some(Embedding::Pooled(actual)) = embeddings.get(&row) else {
        panic!("Expected pooled embedding for row {row}");
    };
    assert_eq!(actual, expected);
}

#[test]
fn sentence_and_token_outputs_serve_the_requested_rows() {
    for padding_side in [PaddingSide::Left, PaddingSide::Right] {
        let backend = backend(DUAL_OUTPUTS, padding_side, Pool::Mean);
        assert!(backend.supports_token_embeddings());

        let mixed = backend.embed(batch(vec![1], vec![0, 2])).unwrap();
        assert_eq!(mixed.len(), 3);
        assert_pooled(&mixed, 1, &[9.0, 2.0]);
        assert_raw(&mixed, 0, &[2.0, 3.0, 4.0]);
        assert_raw(&mixed, 2, &[2.0]);

        let raw = backend.embed(batch(vec![], vec![0, 1, 2])).unwrap();
        assert_raw(&raw, 1, &[4.0, 5.0]);
        assert_raw(&raw, 2, &[2.0]);
    }
}

#[test]
fn sentence_only_output_cannot_serve_raw_embeddings() {
    let backend = backend(POOLED_OUTPUT, PaddingSide::Right, Pool::Mean);
    assert!(!backend.supports_token_embeddings());
    let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
    assert_pooled(&pooled, 0, &[9.0, 3.0]);
    assert_pooled(&pooled, 1, &[9.0, 2.0]);
    assert_pooled(&pooled, 2, &[2.0, 1.0]);
    assert!(matches!(
        backend.embed(batch(vec![], vec![0, 1, 2])),
        Err(BackendError::Inference(message)) if message.contains("does not provide token embeddings")
    ));
}

#[test]
fn pooled_output_can_have_singleton_dimensions() {
    let values = ndarray::array![[[9.0, 3.0]], [[9.0, 2.0]], [[2.0, 1.0]]];
    let mut embeddings = Embeddings::default();
    insert_pooled_embeddings(
        values.view().into_dyn(),
        &batch(vec![1], vec![0, 2]),
        &mut embeddings,
    )
    .unwrap();
    assert_eq!(embeddings.len(), 1);
    assert_pooled(&embeddings, 1, &[9.0, 2.0]);
}

#[test]
fn token_only_output_can_pool_mixed_batches() {
    for (padding_side, pool, expected) in [
        (PaddingSide::Left, Pool::Cls, [4.0, 1.0]),
        (PaddingSide::Right, Pool::LastToken, [5.0, 1.0]),
        (PaddingSide::Left, Pool::Mean, [4.5, 1.0]),
        (PaddingSide::Right, Pool::Mean, [4.5, 1.0]),
    ] {
        let backend = backend(TOKEN_OUTPUT, padding_side, pool);
        let mixed = backend.embed(batch(vec![1], vec![0, 2])).unwrap();
        assert_pooled(&mixed, 1, &expected);
        assert_raw(&mixed, 0, &[2.0, 3.0, 4.0]);
        assert_raw(&mixed, 2, &[2.0]);
    }
}

#[test]
fn past_key_values_use_the_attention_head_size() {
    // GQA with 4 attention heads of size 4 sharing 2 key/value heads, once with the head size
    // derived from `hidden_size` and once with an explicit `head_dim` as in Qwen3 configs
    for (hidden_size, num_attention_heads, head_dim) in [(16, 4, None), (64, 8, Some(4))] {
        let mut backend = backend(PAST_KEY_VALUES, PaddingSide::Right, Pool::Mean);
        backend.config.hidden_size = Some(hidden_size);
        backend.config.num_attention_heads = Some(num_attention_heads);
        backend.config.num_key_value_heads = Some(2);
        backend.config.head_dim = head_dim;
        backend.past_key_values = Some(backend.config.past_key_values_shape().unwrap());

        let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
        assert_pooled(&pooled, 0, &[3.0, 1.0]);
        assert_pooled(&pooled, 1, &[4.5, 1.0]);
        assert_pooled(&pooled, 2, &[2.0, 1.0]);
    }
}

#[test]
fn config_names_are_resolved_for_past_key_values() {
    // `nomic-ai/nomic-embed-text-v1.5` has both names of each field, GPT-2 style configs have only
    // `n_embd`, `n_layer`, and `n_head`
    for content in [
        r#"{"hidden_size": 16, "n_embd": 16, "num_hidden_layers": 1, "n_layer": 1, "num_attention_heads": 4, "n_head": 4, "num_key_value_heads": 2}"#,
        r#"{"n_embd": 16, "n_layer": 1, "n_head": 4, "num_key_value_heads": 2}"#,
    ] {
        let mut backend = backend(PAST_KEY_VALUES, PaddingSide::Right, Pool::Mean);
        backend.config = serde_json::from_str(content).unwrap();
        backend.past_key_values = Some(backend.config.past_key_values_shape().unwrap());

        let pooled = backend.embed(batch(vec![0, 1, 2], vec![])).unwrap();
        assert_pooled(&pooled, 0, &[3.0, 1.0]);
    }

    // DistilBERT configs name none of them, which only the `past_key_values` inputs need
    let config: Config =
        serde_json::from_str(r#"{"dim": 768, "n_layers": 6, "n_heads": 12}"#).unwrap();
    assert!(matches!(
        config.past_key_values_shape(),
        Err(BackendError::Start(message))
            if message.contains("`num_hidden_layers` or `n_layer` is required")
    ));
}

/// A chained export's unused modalities must be fed a `[0, dim]` tensor at the width the *graph*
/// declared, not at a width this crate assumed.
///
/// This is the shape that silently returns a plausible-but-wrong vector when it is wrong: the text
/// graph gathers over the placeholder positions, and a mis-shaped feature tensor can still
/// produce 768 finite numbers. Asserted here, and exercised end to end by every plain `/embed`
/// request on such a model — which is only servable *because* these tensors are supplied.
#[test]
fn empty_features_are_zero_rows_at_the_declared_width() {
    for dim in [1usize, 512, 768] {
        let array = empty_features(dim);
        assert_eq!(array.shape(), &[0, dim]);
        assert_eq!(array.len(), 0);
        assert!(ort::value::Tensor::from_array(array).is_ok());
    }
}

/// An encoder whose output the text graph does not take is refused at start-up, naming both
/// sides. This is what makes the chained hand-off graph-derived rather than filename-derived.
#[test]
fn an_encoder_that_does_not_compose_is_refused() {
    let declared = vec![
        FeatureInput {
            name: "audio_features".to_string(),
            dim: 512,
        },
        FeatureInput {
            name: "image_features".to_string(),
            dim: 512,
        },
    ];

    assert!(require_feature_sink(&declared, "image_features", "vision").is_ok());
    assert!(require_feature_sink(&declared, "audio_features", "audio").is_ok());

    let err = require_feature_sink(&declared, "video_features", "video")
        .expect_err("the text graph does not take `video_features`");
    assert!(matches!(err, BackendError::Start(_)), "{err}");
    let message = err.to_string();
    assert!(message.contains("video_features"), "{message}");
    assert!(message.contains("image_features"), "{message}");

    // A text graph with no feature inputs composes with nothing, which is the self-contained
    // layout: there is no encoder output it could accept.
    assert!(require_feature_sink(&[], "image_features", "vision").is_err());
}

/// `config.json` nests EmbeddingGemma 2's token ids under `text_config` and OmniDeBERTa's at the
/// top level. Both are read, top level first, so neither model needs the other's spelling.
#[test]
fn nested_and_flat_token_ids_both_resolve() {
    let gemma: Config = serde_json::from_str(
        r#"{"text_config": {"bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0},
            "eoa_token_index": 258883, "vision_soft_tokens_per_image": 280,
            "vision_config": {"patch_size": 16, "pooling_kernel_size": 3}}"#,
    )
    .unwrap();
    assert_eq!(gemma.resolved_bos_token_id(), Some(2));
    assert_eq!(gemma.resolved_eos_token_id(), Some(1));
    assert_eq!(gemma.resolved_pad_token_id(), Some(0));
    // Spelled `_index` rather than `_id` in this checkpoint.
    assert_eq!(gemma.resolved_eoa_token_id(), Some(258_883));
    assert_eq!(gemma.vision_soft_tokens_per_image, Some(280));
    assert_eq!(
        gemma.vision_config.as_ref().and_then(|v| v.patch_size),
        Some(16)
    );

    let omni: Config = serde_json::from_str(
        r#"{"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, "eoa_token_id": 128004}"#,
    )
    .unwrap();
    assert_eq!(omni.resolved_bos_token_id(), Some(1));
    assert_eq!(omni.resolved_eos_token_id(), Some(2));
    assert_eq!(omni.resolved_pad_token_id(), Some(0));
    assert_eq!(omni.resolved_eoa_token_id(), Some(128_004));

    // A text-only config names none of them, and must not start claiming defaults.
    let text_only: Config = serde_json::from_str(r#"{"hidden_size": 768}"#).unwrap();
    assert_eq!(text_only.resolved_bos_token_id(), None);
    assert_eq!(text_only.resolved_eoa_token_id(), None);
}

/// A text-only directory keeps answering "no media", and now also publishes no geometry — the two
/// are derived from the same thing and cannot disagree.
#[test]
fn a_text_only_backend_publishes_no_geometry() {
    let backend = backend(POOLED_OUTPUT, PaddingSide::Right, Pool::Mean);
    assert!(!backend.supports_media());
    assert!(backend.media_geometry().is_none());
    assert!(backend.feature_inputs.is_empty());
    assert!(matches!(
        backend.embed_media(MediaBatch::from_items(Vec::new())),
        Err(BackendError::Inference(_))
    ));
}

#[test]
fn a_specialized_graph_is_preferred_when_present_and_can_be_opted_out_of() {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("tei-spec-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // With only the published graph, that is what is chosen.
    fs::write(dir.join("vision_model.onnx"), b"").unwrap();
    assert_eq!(
        preferred_graph(&dir, "vision_model"),
        dir.join("vision_model.onnx"),
        "a directory without a specialized sibling must behave exactly as before"
    );

    // The specialized sibling wins once it exists.
    fs::write(dir.join("vision_model_specialized.onnx"), b"").unwrap();
    assert_eq!(
        preferred_graph(&dir, "vision_model"),
        dir.join("vision_model_specialized.onnx")
    );

    // ...and the escape hatch returns to the published graph. The variable is process-wide,
    // so set and clear it around the assertion rather than leaving it set for other tests.
    unsafe { std::env::set_var("TEI_ORT_NO_SPECIALIZED", "1") };
    let opted_out = preferred_graph(&dir, "vision_model");
    unsafe { std::env::remove_var("TEI_ORT_NO_SPECIALIZED") };
    assert_eq!(opted_out, dir.join("vision_model.onnx"));

    // A missing stem still yields the published path, so the caller's `.exists()` check
    // is what decides, not this helper.
    assert_eq!(
        preferred_graph(&dir, "audio_model"),
        dir.join("audio_model.onnx")
    );

    // The audio stem behaves the same way, independently of the vision one: a directory may
    // ship a specialized graph for one modality and only the published graph for the other.
    fs::write(dir.join("audio_model.onnx"), b"").unwrap();
    fs::write(dir.join("audio_model_specialized.onnx"), b"").unwrap();
    assert_eq!(
        preferred_graph(&dir, "audio_model"),
        dir.join("audio_model_specialized.onnx")
    );

    let _ = fs::remove_dir_all(&dir);
}
