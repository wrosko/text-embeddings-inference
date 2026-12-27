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
        chained_image_batch_limit: AtomicUsize::new(CHAINED_IMAGE_BATCH_LIMIT),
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

// ---------------------------------------------------------------------------------------------
// Batch assembly
//
// The hazard batching media introduces is padding: a wrongly-padded tensor returns a plausible,
// finite, *wrong* vector rather than an error. These tests pin the assembly itself — every padded
// tensor must contain each item's own tensor verbatim, at the right offset, with the mask carrying
// exactly the difference — so a padding bug is caught in CI without a 1 GB graph. The end-to-end
// single-vs-batch equivalence check against the real models is `media_equivalence.rs`.
// ---------------------------------------------------------------------------------------------

/// A batch of one is byte-identical to what the unbatched path used to build: all-ones mask, no
/// padding, ids untouched.
#[test]
fn a_prompt_batch_of_one_is_unpadded() {
    let prompts = vec![vec![1_i64, 7, 7, 7, 2]];
    let padded = PaddedPrompts::right_padded(&prompts, 99).unwrap();
    assert_eq!(padded.input_ids.shape(), [1, 5]);
    assert_eq!(padded.input_ids.as_slice().unwrap(), &[1, 7, 7, 7, 2]);
    assert_eq!(padded.attention_mask.as_slice().unwrap(), &[1, 1, 1, 1, 1]);
}

/// Ragged prompts are padded **on the right**, so every item's framing stays at its own position
/// and item `n`'s placeholders still precede item `n+1`'s in row-major order. That ordering is
/// what the chained text graph relies on to match a flat feature matrix to placeholder positions.
#[test]
fn ragged_prompts_are_right_padded_with_a_zero_mask() {
    let prompts = vec![
        vec![1_i64, 7, 7, 7, 2],
        vec![1_i64, 8, 2],
        vec![1_i64, 9, 9, 9, 9, 9, 2],
    ];
    let padded = PaddedPrompts::right_padded(&prompts, 99).unwrap();
    assert_eq!(padded.input_ids.shape(), [3, 7]);

    for (row, prompt) in prompts.iter().enumerate() {
        for (col, &id) in prompt.iter().enumerate() {
            assert_eq!(padded.input_ids[[row, col]], id, "row {row} col {col}");
            assert_eq!(padded.attention_mask[[row, col]], 1, "row {row} col {col}");
        }
        for col in prompt.len()..7 {
            assert_eq!(
                padded.input_ids[[row, col]],
                99,
                "pad at row {row} col {col}"
            );
            assert_eq!(
                padded.attention_mask[[row, col]],
                0,
                "pad at row {row} col {col}"
            );
        }
        // The mask counts exactly the real tokens, nothing more.
        let real: i64 = (0..7).map(|c| padded.attention_mask[[row, c]]).sum();
        assert_eq!(real as usize, prompt.len());
    }
}

#[test]
fn an_empty_prompt_batch_is_refused() {
    assert!(matches!(
        PaddedPrompts::right_padded(&[], 0),
        Err(BackendError::Inference(_))
    ));
    assert!(matches!(
        PaddedPrompts::right_padded(&[Vec::new()], 0),
        Err(BackendError::Inference(_))
    ));
}

fn audio_inputs(n_frames: usize, fill: f32) -> media::AudioInputs {
    media::AudioInputs {
        input_ids: vec![1; n_frames + 4],
        attention_mask: vec![1; n_frames + 4],
        features: (0..n_frames * media::audio::FEATURE_SIZE)
            .map(|i| fill + i as f32)
            .collect(),
        features_mask: vec![true; n_frames],
        n_frames,
    }
}

/// Clips of different lengths share one `[clips, frames, 128]` axis. Every real frame must land at
/// its own offset, every padded frame must be zero, and `input_features_mask` must be true exactly
/// on the real frames — the front end reduces that mask alongside the features, so it is what
/// stops a padded frame becoming a placeholder token.
#[test]
fn ragged_clips_are_frame_padded_with_a_false_mask() {
    let width = media::audio::FEATURE_SIZE;
    let clips = [
        audio_inputs(3, 100.0),
        audio_inputs(7, 200.0),
        audio_inputs(1, 300.0),
    ];
    let padded = PaddedFrames::build(&clips).unwrap();
    assert_eq!(padded.features.shape(), [3, 7, width]);
    assert_eq!(padded.mask.shape(), [3, 7]);

    for (row, clip) in clips.iter().enumerate() {
        for frame in 0..clip.n_frames {
            assert!(padded.mask[[row, frame]], "row {row} frame {frame}");
            for j in 0..width {
                assert_eq!(
                    padded.features[[row, frame, j]],
                    clip.features[frame * width + j],
                    "row {row} frame {frame} bin {j}"
                );
            }
        }
        for frame in clip.n_frames..7 {
            assert!(!padded.mask[[row, frame]], "pad at row {row} frame {frame}");
            for j in 0..width {
                assert_eq!(padded.features[[row, frame, j]], 0.0);
            }
        }
        let real = (0..7).filter(|&f| padded.mask[[row, f]]).count();
        assert_eq!(real, clip.n_frames);
    }
}

/// A batch of one clip is byte-identical to the unbatched tensor.
#[test]
fn a_clip_batch_of_one_is_unpadded() {
    let clip = audio_inputs(5, 1.0);
    let padded = PaddedFrames::build(std::slice::from_ref(&clip)).unwrap();
    assert_eq!(padded.features.shape(), [1, 5, media::audio::FEATURE_SIZE]);
    assert_eq!(padded.features.as_slice().unwrap(), clip.features.as_slice());
    assert!(padded.mask.iter().all(|&m| m));
}

/// A `false` the front end itself put in a clip's mask survives padding: the mask is copied, not
/// regenerated from the frame count.
#[test]
fn a_real_false_in_a_clip_mask_is_preserved() {
    let mut clip = audio_inputs(4, 1.0);
    clip.features_mask[2] = false;
    let padded = PaddedFrames::build(&[clip, audio_inputs(6, 2.0)]).unwrap();
    assert_eq!(
        (0..6).map(|f| padded.mask[[0, f]]).collect::<Vec<_>>(),
        vec![true, true, false, true, false, false]
    );
}

/// A clip whose reported frame count disagrees with its tensors is refused rather than reshaped
/// into a wrongly-strided batch.
#[test]
fn an_inconsistent_clip_is_refused() {
    let mut clip = audio_inputs(4, 1.0);
    clip.n_frames = 5;
    assert!(matches!(
        PaddedFrames::build(&[clip]),
        Err(BackendError::Inference(_))
    ));

    let mut clip = audio_inputs(4, 1.0);
    clip.features_mask.pop();
    assert!(matches!(
        PaddedFrames::build(&[clip]),
        Err(BackendError::Inference(_))
    ));
}

#[test]
fn an_empty_clip_batch_is_refused() {
    assert!(matches!(
        PaddedFrames::build(&[]),
        Err(BackendError::Inference(_))
    ));
    assert!(matches!(
        PaddedFrames::build(&[audio_inputs(0, 0.0)]),
        Err(BackendError::Inference(_))
    ));
}

/// Preprocessing runs concurrently and must still come back in request order, and must propagate
/// the first failure rather than returning a short batch.
#[test]
fn concurrent_preprocessing_preserves_order_and_errors() {
    let indices: Vec<usize> = (0..8).collect();
    let got = prepare_each(&indices, |i| Ok(i * 10)).unwrap();
    assert_eq!(got, vec![0, 10, 20, 30, 40, 50, 60, 70]);

    // The single-item fast path takes a different branch; it must agree.
    assert_eq!(prepare_each(&[3], |i| Ok(i * 10)).unwrap(), vec![30]);

    let err = prepare_each(&indices, |i| {
        if i == 5 {
            Err(BackendError::Inference("boom".to_string()))
        } else {
            Ok(i)
        }
    })
    .unwrap_err();
    assert!(
        matches!(&err, BackendError::Inference(m) if m == "boom"),
        "{err}"
    );
}

/// A mixed batch is split by modality, because image and audio reach different sessions.
#[test]
fn modality_is_derived_from_the_item_kind() {
    assert_eq!(Modality::of(&MediaKind::image()), Modality::Image);
    assert_eq!(Modality::of(&MediaKind::sized_image(1, 1)), Modality::Image);
    assert_eq!(
        Modality::of(&MediaKind::Audio { duration_ms: 1 }),
        Modality::Audio
    );
}

/// A modality with no memory bound runs whatever the queue admitted, and a failure there is a
/// real failure rather than something to retry smaller.
#[test]
fn an_unbounded_modality_runs_the_whole_group() {
    let backend = backend(POOLED_OUTPUT, PaddingSide::Right, Pool::Mean);
    for modality in [Modality::Image, Modality::Audio] {
        assert!(backend.media_batch_limit(modality).is_none());
        assert_eq!(backend.media_run_size(modality, 8), 8);
        assert!(!backend.shrink_media_batch_limit(modality, 8));
    }
}

/// The chained vision encoder's limit halves on failure and never reaches zero, so a group always
/// makes progress — the retry loop in `embed_media` would otherwise spin.
#[test]
fn the_image_batch_limit_halves_down_to_one() {
    let limit = AtomicUsize::new(8);
    let mut attempted = 8;
    let mut seen = vec![attempted];
    // Mirrors `shrink_media_batch_limit`'s arithmetic, which `backend()` cannot exercise directly
    // because a text-only fixture has no chained layout to bound.
    while attempted > 1 {
        attempted /= 2;
        limit.fetch_min(attempted, Ordering::Relaxed);
        seen.push(attempted);
    }
    assert_eq!(seen, vec![8, 4, 2, 1]);
    assert_eq!(limit.load(Ordering::Relaxed), 1);
    // And the limit only ever shrinks: a later large attempt cannot raise it back.
    limit.fetch_min(8, Ordering::Relaxed);
    assert_eq!(limit.load(Ordering::Relaxed), 1);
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
