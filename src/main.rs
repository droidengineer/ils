extern crate core;

mod error;
mod config;

use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use clap::{Parser, ValueEnum};
use directories::ProjectDirs;
use image::{EncodableLayout, GenericImageView};
use rand::{Rng, RngExt};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt::Write;
use std::fs;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use serde::de::Expected;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::sleep;
use crate::config::AppConfig;

const CACHE_SCHEMA_VERSION: &str = "v1-prompt-1";

const SYSTEM_PROMPT: &str = "\
You are a fast, factual CLI image classifier and indexer. Inspect the image and return ONLY valid JSON matching the requested schema.\n\
Rules:\n\
1. Choose the single best `type` from: photo, screenshot, ui, diagram, chart, document, receipt, meme, artwork, icon_or_logo, other.\n\
2. Write `summary` as one factual phrase (6-14 words, up to 120 chars). Name concrete subjects, actions, layouts, or metrics. Do not start with \"This image shows\" or \"A photo of\". Never guess hidden facts, identities, or private data not visible in pixels.\n\
3. Populate `tags` with up to 8 concise lowercase kebab-case terms.\n\
4. Set `has_text` to true only when readable text is part of the content. If true, put salient text/numbers/heading in `ocr_excerpt` (up to 160 chars); otherwise set `ocr_excerpt` to null.\n\
5. Score `confidence` between 0.0 and 1.0 based on how unambiguous `type` is.";

const ILS_VISION_ENDPOINT: &str = LOCAL_VISION_ENDPOINT;
const ILS_VISION_MODEL: &str = LOCAL_VISION_MODEL;

const OPENAI_VISION_ENDPOINT: & str = "https://api.openai.com/v1/chat/completions";
const OPENAI_VISION_MODEL: &str = "gpt-4o-mini";
const VENICE_VISION_ENDPOINT: &str = "https://api.venice.ai/api/v1/chat/completions";
const VENICE_VISION_MODEL: &str = "mistral-small-3-2-24b-instruct";
const LOCAL_VISION_ENDPOINT: &str = "http://localhost:1234/v1/chat/completions";
const LOCAL_VISION_MODEL: &str = "liquid/lfm3-v1-2b";

#[derive(Parser, Debug)]
#[command(name = "ils", about = "ls-like image classifier and describer")]
struct Cli {
    /// Paths to image files or directories
    #[arg(default_value = ".")]
    paths: Vec<PathBuf>,

    /// Start in an interactive mode
    #[arg(long)]
    interactive: bool,

    /// Detailed listing with type, dimensions, size, and summary
    #[arg(short = 'l', long)]
    long: bool,

    /// Recurse into subdirectories
    #[arg(short = 'R', long)]
    recursive: bool,

    /// Filter by comma-separated visual types (e.g., photo,chart,ui)
    #[arg(short = 'T', long, value_delimiter = ',')]
    r#type: Vec<String>,

    /// Filter by comma-separated tags (any match)
    #[arg(short = 't', long, value_delimiter = ',')]
    tag: Vec<String>,

    /// Filter images matching a query (e.g. "sunset", "type:chart", "tag:dark-mode", "ocr:invoice", "has:text")
    #[arg(short = 'q', long)]
    query: Option<String>,

    /// Sort output by property `SortKey`
    #[arg(long, value_enum, default_value_t = SortKey::Name)]
    sort: SortKey,

    /// Reverse sort order
    #[arg(short = 'r', long)]
    reverse: bool,

    /// Request high-detail vision analysis for dense text, charts, or receipts
    #[arg(long)]
    high_detail: bool,

    /// Maximum concurrent vision model requests (defaults to ILS_CONCURRENCY)
    #[arg(long)]
    concurrency: Option<usize>,

    /// Override cache directory (defaults to ILS_CACHE_DIR or OS cache dir)
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Bypass local cache and force fresh classification
    #[arg(long)]
    no_cache: bool,

    /// Do not send system prompt
    #[arg(long)]
    no_prompt: bool,

    /// Do not send response format
    #[arg(long)]
    no_format: bool,

    /// Print matching file paths only (one per line)
    #[arg(long)]
    paths_only: bool,

    /// Output entries as JSON array
    #[arg(long)]
    json: bool,

    /// Preview matching files and cache status without calling the vision API
    #[arg(long)]
    dry_run: bool,

    /// GET available models and filter `supportsVision && supportsResponseSchema && !offline`
    #[arg(long)]
    list_models: bool,

    /// Override `ILS_VISION_ENDPOINT`
    #[arg(long)]
    vision_endpoint: Option<String>,

    /// Override `ILS_VISION_MODEL`
    #[arg(long)]
    vision_model: Option<String>,

    /// Override TTY color settings
    #[arg(short = 'c', long)]
    color: bool,

    /// Take a peak at the prompts
    #[arg(long)]
    peek: bool,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, ValueEnum)]
enum SortKey {
    Name,
    Type,
    Size,
    Dims,
    Confidence,
    Mtime,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ImageType {
    Photo,
    Screenshot,
    Ui,
    Diagram,
    Chart,
    Document,
    Receipt,
    Meme,
    Artwork,
    IconOrLogo,
    Other,
}

impl ImageType {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Screenshot => "screenshot",
            Self::Ui => "ui",
            Self::Diagram => "diagram",
            Self::Chart => "chart",
            Self::Document => "document",
            Self::Receipt => "receipt",
            Self::Meme => "meme",
            Self::Artwork => "artwork",
            Self::IconOrLogo => "icon_or_logo",
            Self::Other => "other",
        }
    }
}

fn default_mtime() -> SystemTime {
    SystemTime::UNIX_EPOCH
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ImageEntry {
    file: String,
    r#type: ImageType,
    summary: String,
    tags: Vec<String>,
    has_text: bool,
    ocr_excerpt: Option<String>,
    confidence: f32,
    #[serde(skip)]
    width: u32,
    #[serde(skip)]
    height: u32,
    #[serde(skip)]
    bytes: u64,
    #[serde(skip, default = "default_mtime")]
    mtime: SystemTime,
}

impl ImageEntry {
    fn matches_query(&self, query_str: &str) -> bool {
        for term in query_str.split_whitespace() {
            let (key, val) = match term.split_once(':') {
                Some((k, v)) => (k.to_lowercase(), v.to_lowercase()),
                None => (String::new(), term.to_lowercase()),
            };

            let matched = match key.as_str() {
                "type" => self.r#type.as_str().to_lowercase().contains(&val),
                "tag" => self.tags.iter().any(|t| t.to_lowercase().contains(&val)),
                "ocr" => self
                    .ocr_excerpt
                    .as_ref()
                    .is_some_and(|text| text.to_lowercase().contains(&val)),
                "has" => val == "text" && self.has_text,
                "" => {
                    self.summary.to_lowercase().contains(&val)
                        || self.file.to_lowercase().contains(&val)
                        || self.tags.iter().any(|t| t.to_lowercase().contains(&val))
                        || self
                            .ocr_excerpt
                            .as_ref()
                            .is_some_and(|text| text.to_lowercase().contains(&val))
                }
                _ => false,
            };

            if !matched {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedClassification {
    r#type: ImageType,
    summary: String,
    tags: Vec<String>,
    has_text: bool,
    ocr_excerpt: Option<String>,
    confidence: f32,
}

fn sha256_lower_hex(input: &[u8]) -> String {
    let hash = Sha256::digest(input);
    let mut out = String::with_capacity(64);
    for byte in hash {
        write!(out, "{byte:02x}").unwrap();
    }
    out
}

struct CacheStore {
    dir: PathBuf,
}

impl CacheStore {
    fn new(model: &str) -> Result<Self> {
        let proj = ProjectDirs::from("io", "ils", "ils")
            .context("could not resolve platform cache directory")?;
        let namespace = format!("{CACHE_SCHEMA_VERSION}-{model}");
        let dir = proj.cache_dir().join(namespace);
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create cache dir {}", dir.display()))?;
        Ok(Self { dir })
    }

    fn key_for(bytes: &[u8], high_detail: bool) -> String {
        let detail_tag = if high_detail { "high" } else { "low" };
        let mut hasher = Sha256::new();
        hasher.update(CACHE_SCHEMA_VERSION.as_bytes());
        hasher.update(b":");
        hasher.update(detail_tag.as_bytes());
        hasher.update(b":");
        hasher.update(bytes);
        sha256_lower_hex(hasher.finalize().as_bytes())
    }

    fn path_for_key(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.json"))
    }

    fn get(&self, key: &str) -> Option<CachedClassification> {
        let path = self.path_for_key(key);
        let raw = fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }

    fn put(&self, key: &str, value: &CachedClassification) -> Result<()> {
        let target = self.path_for_key(key);
        let tmp = self.dir.join(format!(".{key}.tmp.{}", std::process::id()));
        let payload = serde_json::to_string(value)?;
        fs::write(&tmp, payload)?;
        fs::rename(&tmp, &target)?;
        Ok(())
    }
}

#[derive(Clone)]
struct VisionClient {
    http: Client,
    endpoint: String,
    api_key: String,
    model: String,
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: AssistantMessage,
}

#[derive(Deserialize)]
struct AssistantMessage {
    content: Option<String>,
}

impl VisionClient {
    fn from_env() -> Result<Self> {
        let api_key = std::env::var("VISION_API_KEY")
            .context("VISION_API_KEY environment variable is not set")?;
        let endpoint = std::env::var("ILS_VISION_ENDPOINT")
            .unwrap_or_else(|_| ILS_VISION_ENDPOINT.to_string());
        let model = std::env::var("ILS_VISION_MODEL")
            .unwrap_or_else(|_| ILS_VISION_MODEL.to_string());

        let http = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .context("failed to build HTTP client")?;

        Ok(Self {
            http,
            endpoint,
            api_key,
            model,
        })
    }

    fn from_config(config: &AppConfig) -> Result<Self> {
        let http = Client::builder()
            .timeout(config.timeout)
            .build()
            .context("failed to build HTTP client")?;

        Ok(Self {
            http,
            endpoint: config.vision_endpoint.clone(),
            api_key: config.api_key.clone(),
            model: config.vision_model.clone(),
        })
    }

    async fn classify(
        &self,
        path: &Path,
        file_bytes: &[u8],
        high_detail: bool,
    ) -> Result<CachedClassification> {
        // TODO: low res images (unless high_detail is true), batch up to `max_image_inputs` per request
        let mime = mime_for_path(path);
        let b64 = BASE64.encode(file_bytes);
        let data_url = format!("data:{mime};base64,{b64}");
        let detail = if high_detail { "high" } else { "low" };

        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");

        let body = json!({
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": AppConfig::DEFAULT_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": format!("{} \"{filename}\"", AppConfig::DEFAULT_PROMPT)
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url,
                                "detail": detail
                            }
                        }
                    ]
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "image_classification",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["type", "summary", "tags", "has_text", "ocr_excerpt", "confidence"],
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": [
                                    "photo", "screenshot", "ui", "diagram", "chart",
                                    "document", "receipt", "meme", "artwork", "icon_or_logo", "other"
                                ]
                            },
                            "summary": { "type": "string" },
                            "tags": {
                                "type": "array",
                                "items": { "type": "string" }
                            },
                            "has_text": { "type": "boolean" },
                            "ocr_excerpt": { "type": ["string", "null"] },
                            "confidence": { "type": "number" }
                        }
                    }
                }
            }
        });

        let max_retries = 4usize;
        let mut attempt = 0usize;

        let raw_text = loop {
            let send_res = self
                .http
                .post(&self.endpoint)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await;

            match send_res {
                Ok(resp) => {
                    let status = resp.status();
                    let retry_after = parse_retry_after(resp.headers());

                    if is_retryable_status(status) && attempt < max_retries {
                        let delay = backoff_duration(attempt, retry_after);
                        attempt += 1;
                        sleep(delay).await;
                        continue;
                    }

                    let text = resp
                        .text()
                        .await
                        .context("failed reading vision API response body")?;

                    if !status.is_success() {
                        bail!("vision API returned HTTP {status}: {text}");
                    }

                    break text;
                }
                Err(err) => {
                    if attempt < max_retries
                        && (err.is_timeout() || err.is_connect() || err.is_request())
                    {
                        let delay = backoff_duration(attempt, None);
                        attempt += 1;
                        sleep(delay).await;
                        continue;
                    }
                    return Err(err)
                        .with_context(|| format!("HTTP request failed for {}", path.display()));
                }
            }
        };

        let completion: ChatCompletionResponse = serde_json::from_str(&raw_text)
            .context("failed decoding chat completion envelope")?;

        let content = completion
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .context("vision API response contained no message content")?;

        let parsed: CachedClassification = serde_json::from_str(&content)
            .with_context(|| format!("failed parsing structured JSON from model: {content}"))?;

        println!("Parsed: {:#?}", parsed);

        Ok(parsed)
    }
}

fn run_dry_run(files: &[PathBuf], cache: &CacheStore, no_cache: bool) -> Result<()> {
    if files.is_empty() {
        eprintln!("ils: no supported image files found");
        std::process::exit(1);
    }

    let mut cached_count = 0usize;
    let mut miss_count = 0usize;
    let mut total_bytes = 0u64;

    for path in files {
        let meta = fs::metadata(path)
            .with_context(|| format!("failed reading metadata {}", path.display()))?;
        let bytes = meta.len();
        total_bytes += bytes;

        let (width, height) = image::image_dimensions(path).unwrap_or((0, 0));
        let file_bytes = fs::read(path)
            .with_context(|| format!("failed reading image {}", path.display()))?;
        let key = CacheStore::key_for(&file_bytes, false);

        let status = if !no_cache && cache.get(&key).is_some() {
            cached_count += 1;
            "✔️ cached"
        } else {
            miss_count += 1;
            "❌ miss"
        };

        println!(
            "[{:<6}] {:>9} {:>7}  {}",
            status,
            format!("{width}x{height}"),
            human_bytes(bytes),
            path.file_name().unwrap().display()
        );
    }

    println!(
        "\nDry run: {} file(s) ({} cached, {} uncached API call(s)), {} total",
        files.len(),
        cached_count,
        miss_count,
        human_bytes(total_bytes)
    );

    Ok(())
}
fn run_list_models(vlc: &VisionClient) -> Result<()> {
    //let models = vlc.list_models().await?;
    let models = ["model1", "model2"];
    for model in models {
        println!("{model:?}");
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    dotenvy::dotenv().ok();
    let config = Arc::new(AppConfig::from_env()?);//AppConfig::load(&cli)?);
    let vision = Arc::new(VisionClient::from_env()?);
    let cache = Arc::new(CacheStore::new(&vision.model)?);
    let semaphore = Arc::new(Semaphore::new(config.concurrency.max(1usize)));

    //println!("Starting image processing...");
    if cli.list_models {
        return run_list_models(&vision);
    }

    let files = collect_image_files(&cli.paths, cli.recursive)?;
    if cli.dry_run {
        println!("Config: {:#?}", config);

        println!("CLI Args: {:#?}", cli);
        return run_dry_run(&files, &cache, cli.no_cache);

    }

    let allowed_types: HashSet<String> = cli
        .r#type
        .iter()
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let wanted_tags: HashSet<String> = cli
        .tag
        .iter()
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut join_set = JoinSet::new();
    for path in files {
        let sem = Arc::clone(&semaphore);
        let cache = Arc::clone(&cache);
        let vision = Arc::clone(&vision);
        let no_cache = cli.no_cache;
        let high_detail = cli.high_detail;

        join_set.spawn(async move {
            let _permit = sem
                .acquire_owned()
                .await
                .context("worker semaphore closed unexpectedly")?;
            inspect_and_classify(&path, &cache, &vision, no_cache, high_detail).await
        });
    }

    let mut entries = Vec::new();
    while let Some(res) = join_set.join_next().await {
        let entry = res.context("worker task panicked")??;
        if !matches_filters(&entry, &allowed_types, &wanted_tags) {
            continue;
        }
        if let Some(ref q) = cli.query
            && !entry.matches_query(q)
        {
            continue;
        }
        entries.push(entry);
    }

    if entries.is_empty() {
        std::process::exit(1);
    }

    sort_entries(&mut entries, cli.sort, cli.reverse);

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&entries)?);
        return Ok(());
    }

    if cli.paths_only {
        for entry in &entries {
            println!("{}", entry.file);
        }
        return Ok(());
    }

    let is_tty = io::stdout().is_terminal();
    for entry in &entries {
        if cli.long {
            let dims = format!("{}x{}", entry.width, entry.height);
            let size = human_bytes(entry.bytes);
            if entries.len() == 1 {
                println!("{}\nMETA", entry.file);
                println!("Width: {}", entry.width);
                println!("Height: {}", entry.height);
                println!("Bytes: {} ({})", entry.bytes, size);
                println!("Date: {:?}", entry.mtime);
                println!("CACHE DATA");
                println!("Type: {}", entry.r#type.as_str());
                println!("Summary: {}", entry.summary);
                println!("Tags: {}", entry.tags.join(", "));
                println!("Has Text: {}", entry.has_text);
                println!("OCR Excerpt: {}", entry.ocr_excerpt.clone().unwrap_or("None".to_string()));
                println!("Confidence: {0:.2}", entry.confidence);
                break;
            }
            if is_tty {
                println!(
                    "[{:<10}] {:>9} {:>7}  {:<46} {}",
                    entry.r#type.as_str(),
                    dims,
                    size,
                    truncate(&entry.summary, 46),
                    entry.file
                );
            } else {
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    entry.file,
                    entry.r#type.as_str(),
                    dims,
                    size,
                    entry.summary
                );
            }
        } else if is_tty {
            println!(
                "{:<28} [{:<10}]  {}",
                truncate(&entry.file, 28),
                entry.r#type.as_str(),
                truncate(&entry.summary, 52)
            );
        } else {
            println!("{}\t{}\t{}", entry.file, entry.r#type.as_str(), entry.summary);
        }
    }

    Ok(())
} // main()

fn collect_image_files(inputs: &[PathBuf], recursive: bool) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for input in inputs {
        if !input.exists() {
            eprintln!(
                "ils: cannot access '{}': No such file or directory",
                input.display()
            );
            continue;
        }
        if input.is_file() {
            if is_supported_image(input) {
                out.push(input.clone());
            }
        } else if input.is_dir() {
            walk_dir(input, recursive, &mut out)?;
        }
    }
    out.sort();
    Ok(out)
}

fn walk_dir(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("failed reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if recursive {
                walk_dir(&path, recursive, out)?;
            }
        } else if is_supported_image(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn is_supported_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_lowercase())
            .as_deref(),
        Some("jpg" | "jpeg" | "png" | "webp" | "gif")
    )
}

fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        _ => "image/jpeg",
    }
}

fn is_retryable_status(status: StatusCode) -> bool {
    status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    let secs: u64 = raw.trim().parse().ok()?;
    Some(Duration::from_secs(secs.min(30)))
}

fn backoff_duration(attempt: usize, retry_after: Option<Duration>) -> Duration {
    if let Some(hint) = retry_after {
        return hint;
    }
    let exp_ms = 500u64.saturating_mul(1u64 << attempt.min(5));
    let jitter_ms = rand::rng().random_range(0..=250);
    Duration::from_millis(exp_ms + jitter_ms)
}

async fn inspect_and_classify(
    path: &Path,
    cache: &CacheStore,
    vision: &VisionClient,
    no_cache: bool,
    high_detail: bool,
) -> Result<ImageEntry> {
    let meta =
        fs::metadata(path).with_context(|| format!("failed reading metadata {}", path.display()))?;
    let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    let file_bytes =
        fs::read(path).with_context(|| format!("failed reading image {}", path.display()))?;
    let total_bytes = file_bytes.len() as u64;
    let (width, height) = image::image_dimensions(path).unwrap_or((0, 0));

    let cache_key = CacheStore::key_for(&file_bytes, high_detail);
    let classified = if !no_cache {
        if let Some(hit) = cache.get(&cache_key) {
            hit
        } else {
            let fresh = vision.classify(path, &file_bytes, high_detail).await?;
            let _ = cache.put(&cache_key, &fresh);
            fresh
        }
    } else {
        let fresh = vision.classify(path, &file_bytes, high_detail).await?;
        let _ = cache.put(&cache_key, &fresh);
        fresh
    };

    Ok(ImageEntry {
        file: path.to_string_lossy().into_owned(),
        r#type: classified.r#type,
        summary: classified.summary,
        tags: classified.tags,
        has_text: classified.has_text,
        ocr_excerpt: classified.ocr_excerpt,
        confidence: classified.confidence,
        width,
        height,
        bytes: total_bytes,
        mtime,
    })
}

fn matches_filters(
    entry: &ImageEntry,
    allowed_types: &HashSet<String>,
    wanted_tags: &HashSet<String>,
) -> bool {
    if !allowed_types.is_empty() && !allowed_types.contains(entry.r#type.as_str()) {
        return false;
    }
    if !wanted_tags.is_empty() {
        let has_any = entry
            .tags
            .iter()
            .any(|t| wanted_tags.contains(&t.to_lowercase()));
        if !has_any {
            return false;
        }
    }
    true
}

fn sort_entries(entries: &mut [ImageEntry], key: SortKey, reverse: bool) {
    entries.sort_by(|a, b| {
        let cmp = match key {
            SortKey::Name => a.file.cmp(&b.file),
            SortKey::Type => a
                .r#type
                .as_str()
                .cmp(b.r#type.as_str())
                .then_with(|| a.file.cmp(&b.file)),
            SortKey::Size => a.bytes.cmp(&b.bytes).then_with(|| a.file.cmp(&b.file)),
            SortKey::Dims => (u64::from(a.width) * u64::from(a.height))
                .cmp(&(u64::from(b.width) * u64::from(b.height)))
                .then_with(|| a.file.cmp(&b.file)),
            SortKey::Confidence => a
                .confidence
                .partial_cmp(&b.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.file.cmp(&b.file)),
            SortKey::Mtime => a.mtime.cmp(&b.mtime).then_with(|| a.file.cmp(&b.file)),
        };

        if reverse { cmp.reverse() } else { cmp }
    });
}

fn human_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1}G", b / GB)
    } else if b >= MB {
        format!("{:.1}M", b / MB)
    } else if b >= KB {
        format!("{:.0}K", b / KB)
    } else {
        format!("{bytes}B")
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}