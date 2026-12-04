use std::path::PathBuf;
use std::time::Duration;
use anyhow::{bail, Error, Context};
use serde_json::to_string;
use tokio::time::timeout;
use crate::{Cli, ILS_VISION_ENDPOINT, ILS_VISION_MODEL};
use crate::error::AppError;

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub api_key: String,
    pub vision_endpoint: String,
    pub vision_model: String,
    pub vision_up_endpoint: String,
    pub vision_up_model: String,
    pub local_endpoint: String,
    pub local_model: String,
    pub cache_dir: PathBuf,
    pub concurrency: usize,
    pub max_image_size: u64,
    pub timeout: Duration,
    pub max_retries: usize,
    pub prompt: String,
    pub system_prompt: String,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            api_key: "".to_string(),
            vision_endpoint: "".to_string(),
            vision_model: "".to_string(),
            vision_up_endpoint: "".to_string(),
            vision_up_model: "".to_string(),
            local_endpoint: "".to_string(),
            local_model: "".to_string(),
            cache_dir: Default::default(),
            concurrency: 0,
            max_retries: Self::DEFAULT_MAX_RETRIES,
            timeout: Duration::from_secs(Self::DEFAULT_REQUEST_TIMEOUT),
            prompt: Self::DEFAULT_PROMPT.to_string(),
            system_prompt: Self::DEFAULT_SYSTEM_PROMPT.to_string(),
            max_image_size: 0,
        }
    }
}

impl AppConfig {
    const DEFAULT_MAX_RETRIES: usize = 3;
    const DEFAULT_REQUEST_TIMEOUT: u64 = 10;
    const SUPPORTED_IMAGE_EXTENSIONS: [&str; 10] = ["jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp", "svg", "ico", "heic"];
    const SUPPORTED_COMPAT_ENDPOINTS: [&str; 5] = ["/v1/models", "/v1/responses", "/v1/chat/completions", "/v1/completions", "/v1/embeddings"];
    const SUPPORTED_CUSTOM_ENDPOINTS: [&str; 5] = ["/api/v1/models","/api/v1/chat","/api/v1/models/load", "/api/v1/models/download", "/api/v1/models/download/status/:job_id"];
    const CACHE_SCHEMA_VERSION: &str = "v1-prompt-1";
    pub const DEFAULT_PROMPT: &str = "Classify and describe this image file for a commandline terminal listing tool. Filename:";
    pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are a fast, factual CLI image classifier and indexer. Inspect the image and return ONLY valid JSON matching the requested schema.\n\
Rules:\n\
1. Choose the single best `type` from: photo, screenshot, ui, diagram, chart, document, receipt, meme, artwork, icon_or_logo, other.\n\
2. Write `summary` as one factual phrase (6-14 words, up to 120 chars). Name concrete subjects, actions, layouts, or metrics. Do not start with \"This image shows\" or \"A photo of\". Never guess hidden facts, identities, or private data not visible in pixels.\n\
3. Populate `tags` with up to 8 concise lowercase kebab-case terms.\n\
4. Set `has_text` to true only when readable text is part of the content. If true, put salient text/numbers/heading in `ocr_excerpt` (up to 160 chars); otherwise set `ocr_excerpt` to null.\n\
5. Score `confidence` between 0.0 and 1.0 based on how unambiguous `type` is.";

    pub fn load(cli: &Cli) -> Result<Self, anyhow::Error> {
        let mut cfg = Self::from_env()?;

        let env_concurrency = parse_env_or("ILS_CONCURRENCY", 4usize)?;
        cfg.concurrency = cli.concurrency.unwrap_or(env_concurrency).max(1);

        if cli.vision_endpoint.is_some() {
            cfg.vision_endpoint = cli.vision_endpoint.clone().unwrap().to_string();
        }
        if cli.vision_model.is_some() {
            cfg.vision_model = cli.vision_model.clone().unwrap().to_string();
        }

        Ok(cfg)
    }

    pub fn from_env() -> Result<Self, anyhow::Error> {
        let api_key = std::env::var("VISION_API_KEY")
            .context("VISION_API_KEY environment variable is not set")?;
        let vision_endpoint = std::env::var("ILS_VISION_ENDPOINT")
            .unwrap_or_else(|_| ILS_VISION_ENDPOINT.to_string());
        let vision_model = std::env::var("ILS_VISION_MODEL")
            .unwrap_or_else(|_| ILS_VISION_MODEL.to_string());
        let vision_up_endpoint = parse_env_or("ILS_VISION_UP_ENDPOINT",ILS_VISION_ENDPOINT.to_string())?;
        let vision_up_model = std::env::var("ILS_VISION_UP_MODEL")
            .unwrap_or_else(|_| ILS_VISION_MODEL.to_string());
        let local_endpoint = std::env::var("ILS_LOCAL_ENDPOINT")
            .unwrap_or_else(|_| "".to_string());
        let local_model = std::env::var("ILS_LOCAL_MODEL")
            .unwrap_or_else(|_| "".to_string());
        let timeout_sec = parse_env_or("ILS_TIMEOUT_SEC", Self::DEFAULT_REQUEST_TIMEOUT)?;

        Ok(Self {
            api_key,
            vision_endpoint,
            vision_model,
            vision_up_endpoint,
            vision_up_model,
            local_endpoint,
            local_model,
            cache_dir: Default::default(),
            concurrency: 0,
            max_image_size: 0,
            timeout: Duration::from_secs(timeout_sec.max(1)),
            max_retries: AppConfig::DEFAULT_MAX_RETRIES,
            prompt: AppConfig::DEFAULT_PROMPT.to_string(),
            system_prompt: AppConfig::DEFAULT_SYSTEM_PROMPT.to_string(),
        })
    }

    pub fn is_supported_image_format(format: &str) -> bool {
        Self::SUPPORTED_IMAGE_EXTENSIONS.contains(&format)
    }
}

fn parse_env_or<T>(key: &str, default: T) -> Result<T,anyhow::Error>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    match std::env::var(key) {
        Ok(value) if value.trim().is_empty() => Ok(default),
        Ok(value) => value
            .trim()
            .parse::<T>()
            .map_err(|err| anyhow::anyhow!("invalid value for {key} ('{value}'): {err}")), //key.to_string(), err.to_string())),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => { bail!("invalid unicode value for {key}") },
    }
}

