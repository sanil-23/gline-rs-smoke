use std::env;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use glob::glob;
use ndarray::{Array, Array2, Array3, Array4, Ix2, Ix3, Ix4};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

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
    model_dir: PathBuf,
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
    ensure_ort_dylib_path();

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

    let mut runtime = Runtime::load(&args.model_dir)?;
    let result = runtime.extract(&args.text, &entity_labels, &relation_labels, args.threshold)?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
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
        let tokenizer_path = model_dir.join("tokenizer.json");
        let model_path = model_dir.join("model.onnx");
        let config_path = model_dir.join("gliner_config.json");

        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|err| {
            anyhow!(
                "failed to load tokenizer from {}: {err}",
                tokenizer_path.display()
            )
        })?;
        let config = serde_json::from_slice::<BundleConfig>(
            &std::fs::read(&config_path)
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
            entities,
            relations,
        })
    }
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

fn ensure_ort_dylib_path() {
    if env::var_os("ORT_DYLIB_PATH").is_some() {
        return;
    }

    if let Some(lib_path) = env::var_os("ORT_LIB_LOCATION") {
        let candidate = PathBuf::from(lib_path);
        if candidate.is_file() {
            unsafe {
                env::set_var("ORT_DYLIB_PATH", candidate);
            }
            return;
        }
        let dll = candidate.join("onnxruntime.dll");
        if dll.exists() {
            unsafe {
                env::set_var("ORT_DYLIB_PATH", dll);
            }
            return;
        }
    }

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
                unsafe {
                    env::set_var("ORT_DYLIB_PATH", &candidate);
                }
                break;
            }
        }
    }
}
