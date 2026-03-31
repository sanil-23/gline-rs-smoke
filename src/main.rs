use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use glob::glob;
use ndarray::{Array, Array2, Array3, Array4, Ix2, Ix3, Ix4};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

const DEFAULT_EXPORTED_RELEX_DIR: &str =
    "_tmp/gliner-export/artifacts/gliner-relex-large-v0.5-onnx";
const DEFAULT_MANAGED_RELEX_DIR: &str = ".openhuman/models/gliner-relex-large-v0.5-onnx";
const DEFAULT_RELEX_RELEASE_BASE_URL: &str =
    "https://github.com/sanil-23/GLiNER/releases/download/tinyhumans-gliner-relex-v0.5-onnx.1";
const MODEL_FILE_NAME: &str = "model_quantized.onnx";
const FALLBACK_MODEL_FILE_NAME: &str = "model.onnx";
const TOKENIZER_FILE_NAME: &str = "tokenizer.json";
const TOKENIZER_CONFIG_FILE_NAME: &str = "tokenizer_config.json";
const GLINER_CONFIG_FILE_NAME: &str = "gliner_config.json";
#[cfg(target_os = "windows")]
const ORT_DYLIB_FILE_NAME: &str = "onnxruntime.dll";
#[cfg(target_os = "macos")]
const ORT_DYLIB_FILE_NAME: &str = "libonnxruntime.dylib";

struct BundleAsset {
    remote_name: &'static str,
    local_name: &'static str,
    sha256: &'static str,
}

const CORE_BUNDLE_ASSETS: &[BundleAsset] = &[
    BundleAsset {
        remote_name: MODEL_FILE_NAME,
        local_name: MODEL_FILE_NAME,
        sha256: "7D4B8D35750D0AEC35DA0EB1EDFE33076C6958B8CD6EEC4560C59822536C9AEF",
    },
    BundleAsset {
        remote_name: TOKENIZER_FILE_NAME,
        local_name: TOKENIZER_FILE_NAME,
        sha256: "0FD23B86F1BACEE52F4485FCD4441B923132302BED55BC5E081172CA013E7654",
    },
    BundleAsset {
        remote_name: TOKENIZER_CONFIG_FILE_NAME,
        local_name: TOKENIZER_CONFIG_FILE_NAME,
        sha256: "3157274603C17459B0589DBB6818A47714D780718A6D0EB505C10347C466F2CD",
    },
    BundleAsset {
        remote_name: GLINER_CONFIG_FILE_NAME,
        local_name: GLINER_CONFIG_FILE_NAME,
        sha256: "FF6D7FEFD65F721515A3822BB074F2A36EC9B66AC75DAA400E2465FFE52F02BA",
    },
];

#[cfg(target_os = "windows")]
const PLATFORM_BUNDLE_ASSETS: &[BundleAsset] = &[BundleAsset {
    remote_name: ORT_DYLIB_FILE_NAME,
    local_name: ORT_DYLIB_FILE_NAME,
    sha256: "EF720FC44A4EA48626BFE1EBD29642DE20222D7F104A509EA305D9F3CB3B7850",
}];
#[cfg(target_os = "macos")]
const PLATFORM_BUNDLE_ASSETS: &[BundleAsset] = &[BundleAsset {
    remote_name: ORT_DYLIB_FILE_NAME,
    local_name: ORT_DYLIB_FILE_NAME,
    sha256: "285C8CD1E53856507B9B2E38EE9AFFC69AA6E90AC30F8670DC8195710CA14B77",
}];
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const PLATFORM_BUNDLE_ASSETS: &[BundleAsset] = &[];

const DEFAULT_ENTITY_LABELS: &[&str] = &[
    "person",
    "organization",
    "project",
    "product",
    "tool",
    "topic",
    "work item",
    "mode",
    "place",
    "room",
    "date",
];

const DEFAULT_RELATION_LABELS: &[&str] = &[
    "owns",
    "uses",
    "works on",
    "responsible for",
    "reviews",
    "works for",
    "depends on",
    "prefers",
    "has deadline",
    "communicates with",
    "investigates",
    "evaluates",
    "north of",
    "south of",
    "east of",
    "west of",
    "avoids",
];

#[derive(Parser, Debug)]
#[command(version, about = "Smoke-test GLiNER relex ONNX inference from Rust")]
struct Args {
    #[arg(long, env = "GLINER_RELEX_MODEL_DIR")]
    model_dir: Option<PathBuf>,
    #[arg(long)]
    text: String,
    #[arg(long = "entity-label")]
    entity_labels: Vec<String>,
    #[arg(long = "relation-label")]
    relation_labels: Vec<String>,
    #[arg(long, default_value_t = 0.5)]
    threshold: f32,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct BundleConfig {
    #[serde(default = "default_ent_token")]
    ent_token: String,
    #[serde(default = "default_rel_token")]
    rel_token: String,
    #[serde(default = "default_sep_token")]
    sep_token: String,
    #[serde(default = "default_max_width")]
    max_width: usize,
}

#[derive(Debug)]
struct Runtime {
    tokenizer: Tokenizer,
    session: Session,
    config: BundleConfig,
}

#[derive(Debug, Clone)]
struct TokenSlice {
    start: usize,
    end: usize,
    text: String,
}

#[derive(Debug, Clone)]
struct PromptBatch {
    input_ids: Array2<i64>,
    attention_mask: Array2<i64>,
    words_mask: Array2<i64>,
    text_lengths: Array2<i64>,
    num_words: usize,
}

#[derive(Debug, Clone, Serialize)]
struct EntityHit {
    start: usize,
    end: usize,
    text: String,
    class_name: String,
    probability: f32,
}

#[derive(Debug, Clone, Serialize)]
struct RelationHit {
    head_idx: usize,
    head_text: String,
    head_class: String,
    relation: String,
    tail_idx: usize,
    tail_text: String,
    tail_class: String,
    probability: f32,
}

#[derive(Debug, Serialize)]
struct ExtractionResult {
    bundle_dir: String,
    entities: Vec<EntityHit>,
    relations: Vec<RelationHit>,
}

fn default_ent_token() -> String {
    "<<ENT>>".to_string()
}

fn default_rel_token() -> String {
    "<<REL>>".to_string()
}

fn default_sep_token() -> String {
    "<<SEP>>".to_string()
}

fn default_max_width() -> usize {
    12
}

fn main() -> Result<()> {
    let args = Args::parse();
    let bundle_dir = resolve_bundle_dir(args.model_dir.as_deref())?;
    ensure_ort_dylib_path(&bundle_dir);

    let entity_labels = if args.entity_labels.is_empty() {
        DEFAULT_ENTITY_LABELS
            .iter()
            .map(|value| (*value).to_string())
            .collect::<Vec<_>>()
    } else {
        args.entity_labels.clone()
    };
    let relation_labels = if args.relation_labels.is_empty() {
        DEFAULT_RELATION_LABELS
            .iter()
            .map(|value| (*value).to_string())
            .collect::<Vec<_>>()
    } else {
        args.relation_labels.clone()
    };

    let mut runtime = Runtime::load(&bundle_dir)?;
    let mut result =
        runtime.extract(&args.text, &entity_labels, &relation_labels, args.threshold)?;
    result.bundle_dir = bundle_dir.display().to_string();

    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        println!("Bundle: {}", result.bundle_dir);
        println!("Entities:");
        for entity in &result.entities {
            println!(
                "{}-{} | {} | {} | {:.1}%",
                entity.start,
                entity.end,
                entity.text,
                entity.class_name,
                entity.probability * 100.0
            );
        }
        println!();
        println!("Relations:");
        for relation in &result.relations {
            println!(
                "{} ({}) --{}--> {} ({}) [{:.1}%]",
                relation.head_text,
                relation.head_class,
                relation.relation,
                relation.tail_text,
                relation.tail_class,
                relation.probability * 100.0
            );
        }
    }

    Ok(())
}

impl Runtime {
    fn load(model_dir: &Path) -> Result<Self> {
        let tokenizer_path = model_dir.join(TOKENIZER_FILE_NAME);
        let model_path =
            model_file_path(model_dir).context("missing model.onnx/model_quantized.onnx")?;
        let config_path = model_dir.join(GLINER_CONFIG_FILE_NAME);

        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|err| {
            anyhow!(
                "failed to load tokenizer from {}: {err}",
                tokenizer_path.display()
            )
        })?;
        let config = serde_json::from_slice::<BundleConfig>(
            &fs::read(&config_path)
                .with_context(|| format!("failed to read {}", config_path.display()))?,
        )
        .with_context(|| format!("failed to parse {}", config_path.display()))?;
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .commit_from_file(&model_path)
            .with_context(|| format!("failed to load model {}", model_path.display()))?;

        Ok(Self {
            tokenizer,
            session,
            config,
        })
    }

    fn extract(
        &mut self,
        text: &str,
        entity_labels: &[String],
        relation_labels: &[String],
        threshold: f32,
    ) -> Result<ExtractionResult> {
        let tokens = split_whitespace_tokens(text);
        if tokens.is_empty() {
            return Ok(ExtractionResult {
                bundle_dir: String::new(),
                entities: Vec::new(),
                relations: Vec::new(),
            });
        }

        let prompt = encode_prompt(
            &self.tokenizer,
            &self.config,
            &tokens,
            entity_labels,
            relation_labels,
        )?;
        let (span_idx, span_mask) = make_spans_tensors(prompt.num_words, self.config.max_width);

        let inputs = ort::inputs! {
            "input_ids" => Tensor::from_array(prompt.input_ids.clone())?,
            "attention_mask" => Tensor::from_array(prompt.attention_mask.clone())?,
            "words_mask" => Tensor::from_array(prompt.words_mask.clone())?,
            "text_lengths" => Tensor::from_array(prompt.text_lengths.clone())?,
            "span_idx" => Tensor::from_array(span_idx.clone())?,
            "span_mask" => Tensor::from_array(span_mask.clone())?,
        };
        let outputs = self.session.run(inputs)?;

        let logits = extract_f32_4d(outputs.get("logits").context("missing logits output")?)?;
        let entities = decode_entities(
            &logits,
            text,
            &tokens,
            entity_labels,
            self.config.max_width,
            threshold,
        );

        let rel_idx = outputs.get("rel_idx").map(extract_i64_3d).transpose()?;
        let rel_logits = outputs.get("rel_logits").map(extract_f32_3d).transpose()?;
        let rel_mask = outputs.get("rel_mask").map(extract_bool_2d).transpose()?;

        let mut relations = Vec::new();
        if let (Some(rel_idx), Some(rel_logits), Some(rel_mask)) = (rel_idx, rel_logits, rel_mask) {
            let rel_pairs = rel_idx.index_axis(ndarray::Axis(0), 0);
            let rel_scores = rel_logits.index_axis(ndarray::Axis(0), 0);
            let rel_valid = rel_mask.index_axis(ndarray::Axis(0), 0);

            for pair_idx in 0..rel_valid.shape()[0] {
                if !rel_valid[[pair_idx]] {
                    continue;
                }
                let head_idx = rel_pairs[[pair_idx, 0]];
                let tail_idx = rel_pairs[[pair_idx, 1]];
                if head_idx < 0 || tail_idx < 0 {
                    continue;
                }

                let head_idx = head_idx as usize;
                let tail_idx = tail_idx as usize;
                if head_idx >= entities.len() || tail_idx >= entities.len() {
                    continue;
                }

                let head = &entities[head_idx];
                let tail = &entities[tail_idx];
                let class_count = rel_scores.shape()[1].min(relation_labels.len());
                for class_idx in 0..class_count {
                    let probability = sigmoid(rel_scores[[pair_idx, class_idx]]);
                    if probability < threshold {
                        continue;
                    }
                    relations.push(RelationHit {
                        head_idx,
                        head_text: head.text.clone(),
                        head_class: head.class_name.clone(),
                        relation: relation_labels[class_idx].clone(),
                        tail_idx,
                        tail_text: tail.text.clone(),
                        tail_class: tail.class_name.clone(),
                        probability,
                    });
                }
            }
        }

        Ok(ExtractionResult {
            bundle_dir: String::new(),
            entities,
            relations,
        })
    }
}

fn resolve_bundle_dir(explicit_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(explicit_dir) = explicit_dir {
        let resolved = explicit_bundle_dir(explicit_dir)?;
        if bundle_complete(&resolved) {
            return Ok(resolved);
        }
        return Err(anyhow!(
            "bundle at {} is missing required files",
            resolved.display()
        ));
    }

    let managed_dir = default_managed_bundle_dir();
    if bundle_complete(&managed_dir) {
        return Ok(managed_dir);
    }

    let local_export = default_bundle_dir();
    if bundle_complete(&local_export) {
        return Ok(local_export);
    }

    ensure_managed_bundle(&managed_dir)?;
    if bundle_complete(&managed_dir) {
        return Ok(managed_dir);
    }

    Err(anyhow!(
        "failed to prepare a usable GLiNER relex bundle under {}",
        managed_dir.display()
    ))
}

fn explicit_bundle_dir(explicit: &Path) -> Result<PathBuf> {
    if explicit.is_dir() {
        return Ok(explicit.to_path_buf());
    }
    if explicit.is_file()
        && explicit
            .file_name()
            .is_some_and(|name| name == FALLBACK_MODEL_FILE_NAME || name == MODEL_FILE_NAME)
    {
        return explicit
            .parent()
            .map(Path::to_path_buf)
            .context("model file path is missing a parent directory");
    }

    Err(anyhow!(
        "expected --model-dir to be a bundle directory or model file, got {}",
        explicit.display()
    ))
}

fn default_bundle_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")))
        .join(DEFAULT_EXPORTED_RELEX_DIR)
}

fn default_managed_bundle_dir() -> PathBuf {
    if let Ok(path) = env::var("GLINER_RELEX_CACHE_DIR") {
        return PathBuf::from(path);
    }

    directories::UserDirs::new()
        .map(|dirs| dirs.home_dir().join(DEFAULT_MANAGED_RELEX_DIR))
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MANAGED_RELEX_DIR))
}

fn bundle_complete(bundle_dir: &Path) -> bool {
    bundle_dir.join(TOKENIZER_FILE_NAME).exists()
        && bundle_dir.join(GLINER_CONFIG_FILE_NAME).exists()
        && model_file_path(bundle_dir).is_some()
}

fn model_file_path(bundle_dir: &Path) -> Option<PathBuf> {
    for file_name in [MODEL_FILE_NAME, FALLBACK_MODEL_FILE_NAME] {
        let candidate = bundle_dir.join(file_name);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

fn ensure_ort_dylib_path(bundle_dir: &Path) {
    if env::var_os("ORT_DYLIB_PATH").is_some() {
        return;
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        let bundled = bundle_dir.join(ORT_DYLIB_FILE_NAME);
        if bundled.exists() {
            // SAFETY: This process intentionally configures ORT before the runtime is initialized.
            unsafe {
                env::set_var("ORT_DYLIB_PATH", bundled);
            }
            return;
        }
    }

    if let Some(lib_path) = env::var_os("ORT_LIB_LOCATION") {
        let candidate = PathBuf::from(lib_path);
        if candidate.is_file() {
            // SAFETY: This process intentionally configures ORT before the runtime is initialized.
            unsafe {
                env::set_var("ORT_DYLIB_PATH", candidate);
            }
            return;
        }
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        {
            let runtime_lib = candidate.join(ORT_DYLIB_FILE_NAME);
            if runtime_lib.exists() {
                // SAFETY: This process intentionally configures ORT before the runtime is initialized.
                unsafe {
                    env::set_var("ORT_DYLIB_PATH", runtime_lib);
                }
                return;
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let Some(user_profile) = env::var_os("USERPROFILE") else {
            return;
        };
        let pattern = PathBuf::from(user_profile)
            .join("AppData/Local/uv/cache/archive-v0/*/onnxruntime/capi/onnxruntime.dll")
            .to_string_lossy()
            .replace('\\', "/");
        if let Ok(paths) = glob(&pattern) {
            for candidate in paths.flatten() {
                if candidate.exists() {
                    // SAFETY: This process intentionally configures ORT before the runtime is initialized.
                    unsafe {
                        env::set_var("ORT_DYLIB_PATH", &candidate);
                    }
                    break;
                }
            }
        }
    }
}

fn ensure_managed_bundle(bundle_dir: &Path) -> Result<()> {
    if bundle_complete(bundle_dir) {
        return Ok(());
    }

    fs::create_dir_all(bundle_dir)
        .with_context(|| format!("failed to create {}", bundle_dir.display()))?;

    let base_url = env::var("GLINER_RELEX_BASE_URL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_RELEX_RELEASE_BASE_URL.to_string());
    let client = Client::builder()
        .build()
        .context("failed to construct HTTP client")?;

    for asset in CORE_BUNDLE_ASSETS
        .iter()
        .chain(PLATFORM_BUNDLE_ASSETS.iter())
    {
        let target = bundle_dir.join(asset.local_name);
        download_asset_if_needed(&client, &base_url, asset, &target)?;
    }

    Ok(())
}

fn download_asset_if_needed(
    client: &Client,
    base_url: &str,
    asset: &BundleAsset,
    target: &Path,
) -> Result<()> {
    if file_matches_sha256(target, asset.sha256)? {
        return Ok(());
    }

    let url = format!(
        "{}/{}",
        base_url.trim_end_matches('/'),
        asset.remote_name.trim_start_matches('/')
    );
    let tmp = target.with_extension("download");
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    let mut last_error: Option<anyhow::Error> = None;
    for attempt in 1..=3 {
        let _ = fs::remove_file(&tmp);
        match download_asset_once(client, &url, asset, &tmp, target) {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_error = Some(err.context(format!(
                    "attempt {attempt} failed for {}",
                    asset.remote_name
                )));
            }
        }
    }

    Err(last_error.unwrap_or_else(|| anyhow!("failed to download {}", asset.remote_name)))
}

fn download_asset_once(
    client: &Client,
    url: &str,
    asset: &BundleAsset,
    tmp: &Path,
    target: &Path,
) -> Result<()> {
    let mut response = client
        .get(url)
        .send()
        .with_context(|| format!("failed to start asset download {url}"))?;
    if !response.status().is_success() {
        return Err(anyhow!(
            "failed to download asset {}, status {}",
            asset.remote_name,
            response.status()
        ));
    }

    let mut file =
        fs::File::create(tmp).with_context(|| format!("failed to create {}", tmp.display()))?;
    response
        .copy_to(&mut file)
        .with_context(|| format!("failed writing {}", tmp.display()))?;

    if !asset.sha256.is_empty() && !file_matches_sha256(tmp, asset.sha256)? {
        let _ = fs::remove_file(tmp);
        return Err(anyhow!(
            "checksum mismatch for downloaded asset {}",
            asset.remote_name
        ));
    }

    fs::rename(tmp, target).with_context(|| format!("failed to finalize {}", target.display()))?;
    Ok(())
}

fn file_matches_sha256(path: &Path, expected: &str) -> Result<bool> {
    if expected.is_empty() {
        return Ok(path.exists());
    }
    if !path.exists() {
        return Ok(false);
    }
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let actual = sha256_hex(&bytes);
    Ok(actual.eq_ignore_ascii_case(expected))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        output.push_str(&format!("{byte:02x}"));
    }
    output
}

fn split_whitespace_tokens(text: &str) -> Vec<TokenSlice> {
    let mut tokens = Vec::new();
    let mut current_start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(start) = current_start.take() {
                tokens.push(TokenSlice {
                    start,
                    end: idx,
                    text: text[start..idx].to_string(),
                });
            }
        } else if current_start.is_none() {
            current_start = Some(idx);
        }
    }

    if let Some(start) = current_start {
        tokens.push(TokenSlice {
            start,
            end: text.len(),
            text: text[start..].to_string(),
        });
    }

    tokens
}

fn encode_prompt(
    tokenizer: &Tokenizer,
    config: &BundleConfig,
    tokens: &[TokenSlice],
    entity_labels: &[String],
    relation_labels: &[String],
) -> Result<PromptBatch> {
    let mut prompt_words = Vec::new();
    for label in entity_labels {
        prompt_words.push(config.ent_token.clone());
        prompt_words.push(label.clone());
    }
    prompt_words.push(config.sep_token.clone());
    for label in relation_labels {
        prompt_words.push(config.rel_token.clone());
        prompt_words.push(label.clone());
    }
    prompt_words.push(config.sep_token.clone());

    let mut words = prompt_words.clone();
    words.extend(tokens.iter().map(|token| token.text.clone()));

    let mut encoded_words = Vec::with_capacity(words.len());
    let mut total_tokens = 2usize;
    let mut prompt_subtokens = 0usize;

    for (index, word) in words.iter().enumerate() {
        let encoding = tokenizer
            .encode(word.as_str(), false)
            .map_err(|err| anyhow!("failed to tokenize prompt word `{word}`: {err}"))?;
        let ids = encoding.get_ids().to_vec();
        if index < prompt_words.len() {
            prompt_subtokens += ids.len();
        }
        total_tokens += ids.len();
        encoded_words.push(ids);
    }

    let text_offset = prompt_subtokens + 1;
    let mut input_ids = vec![0_i64; total_tokens];
    let mut attention_mask = vec![0_i64; total_tokens];
    let mut words_mask = vec![0_i64; total_tokens];
    let mut cursor = 0usize;
    let mut word_id = 0_i64;

    input_ids[cursor] = 1;
    attention_mask[cursor] = 1;
    cursor += 1;

    for ids in encoded_words {
        for (token_index, token_id) in ids.iter().enumerate() {
            input_ids[cursor] = i64::from(*token_id);
            attention_mask[cursor] = 1;
            if cursor >= text_offset && token_index == 0 {
                words_mask[cursor] = word_id;
            }
            cursor += 1;
        }
        if cursor >= text_offset {
            word_id += 1;
        }
    }

    input_ids[cursor] = 2;
    attention_mask[cursor] = 1;

    Ok(PromptBatch {
        input_ids: Array2::from_shape_vec((1, total_tokens), input_ids)?,
        attention_mask: Array2::from_shape_vec((1, total_tokens), attention_mask)?,
        words_mask: Array2::from_shape_vec((1, total_tokens), words_mask)?,
        text_lengths: Array2::from_shape_vec((1, 1), vec![tokens.len() as i64])?,
        num_words: tokens.len(),
    })
}

fn make_spans_tensors(num_words: usize, max_width: usize) -> (Array3<i64>, Array2<bool>) {
    let num_spans = num_words * max_width;
    let mut span_idx = Array3::<i64>::zeros((1, num_spans, 2));
    let mut span_mask = Array2::<bool>::from_elem((1, num_spans), false);

    for start in 0..num_words {
        let actual_max_width = max_width.min(num_words.saturating_sub(start));
        for width in 0..actual_max_width {
            let dim = start * max_width + width;
            span_idx[[0, dim, 0]] = start as i64;
            span_idx[[0, dim, 1]] = (start + width) as i64;
            span_mask[[0, dim]] = true;
        }
    }

    (span_idx, span_mask)
}

fn decode_entities(
    logits: &Array4<f32>,
    text: &str,
    tokens: &[TokenSlice],
    entity_labels: &[String],
    max_width: usize,
    threshold: f32,
) -> Vec<EntityHit> {
    let mut spans = Vec::new();
    let num_words = tokens.len();
    let width_count = logits.shape().get(2).copied().unwrap_or_default();
    let class_count = logits.shape().get(3).copied().unwrap_or_default();

    for start in 0..num_words {
        let actual_max_width = max_width
            .min(width_count)
            .min(num_words.saturating_sub(start));
        for width in 0..actual_max_width {
            let end_word = start + width;
            if end_word >= num_words {
                continue;
            }
            for class_idx in 0..class_count.min(entity_labels.len()) {
                let probability = sigmoid(logits[[0, start, width, class_idx]]);
                if probability < threshold {
                    continue;
                }
                let start_offset = tokens[start].start;
                let end_offset = tokens[end_word].end;
                spans.push(EntityHit {
                    start: start_offset,
                    end: end_offset,
                    text: text[start_offset..end_offset].to_string(),
                    class_name: entity_labels[class_idx].clone(),
                    probability,
                });
            }
        }
    }

    spans.sort_unstable_by_key(|span| (span.start, span.end));
    greedy_filter(spans)
}

fn greedy_filter(spans: Vec<EntityHit>) -> Vec<EntityHit> {
    if spans.is_empty() {
        return spans;
    }

    let mut selected = Vec::with_capacity(spans.len());
    let mut previous = 0usize;
    let mut next = 1usize;

    while next < spans.len() {
        let left = &spans[previous];
        let right = &spans[next];
        if right.start >= left.end || right.end <= left.start {
            selected.push(left.clone());
            previous = next;
        } else if left.probability < right.probability {
            previous = next;
        }
        next += 1;
    }

    selected.push(spans[previous].clone());
    selected
}

fn extract_f32_4d(value: &ort::value::DynValue) -> Result<Array4<f32>> {
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    Ok(Array::from_shape_vec(shape.to_ixdyn(), data.to_vec())?.into_dimensionality::<Ix4>()?)
}

fn extract_f32_3d(value: &ort::value::DynValue) -> Result<Array3<f32>> {
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    Ok(Array::from_shape_vec(shape.to_ixdyn(), data.to_vec())?.into_dimensionality::<Ix3>()?)
}

fn extract_i64_3d(value: &ort::value::DynValue) -> Result<Array3<i64>> {
    let (shape, data) = value.try_extract_tensor::<i64>()?;
    Ok(Array::from_shape_vec(shape.to_ixdyn(), data.to_vec())?.into_dimensionality::<Ix3>()?)
}

fn extract_bool_2d(value: &ort::value::DynValue) -> Result<Array2<bool>> {
    let (shape, data) = value.try_extract_tensor::<bool>()?;
    Ok(Array::from_shape_vec(shape.to_ixdyn(), data.to_vec())?.into_dimensionality::<Ix2>()?)
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}
