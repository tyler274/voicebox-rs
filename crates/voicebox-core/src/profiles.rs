//! Voice profile store compatible with Voicebox's SQLite database
//! (`<data_dir>/voicebox.db`) using typed SeaORM queries, with atomic
//! `<data_dir>/profiles.json` persistence for mutations and JSON fallback.

use std::collections::HashSet;
use std::fmt;
use std::io::{Cursor, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use hound::WavReader;
use sea_orm::sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use sea_orm::{
    ColumnTrait, DatabaseConnection, EntityTrait, PaginatorTrait, QueryFilter, QueryOrder,
    SqlxSqliteConnector,
};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use crate::entities;

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Error category for profile operations so HTTP layers can map status codes
/// without string matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileErrorKind {
    InvalidInput,
    NotFound,
}

/// Typed error returned inside `anyhow::Error` by [`ProfileStore`] mutations.
#[derive(Debug, Clone)]
pub struct ProfileError {
    pub kind: ProfileErrorKind,
    pub message: String,
}

impl ProfileError {
    pub fn invalid(message: impl Into<String>) -> anyhow::Error {
        Self {
            kind: ProfileErrorKind::InvalidInput,
            message: message.into(),
        }
        .into()
    }

    pub fn not_found(message: impl Into<String>) -> anyhow::Error {
        Self {
            kind: ProfileErrorKind::NotFound,
            message: message.into(),
        }
        .into()
    }
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ProfileError {}

/// Input payload for creating a new voice profile.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateProfileInput {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub voice_type: Option<String>,
    #[serde(default)]
    pub default_engine: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileSample {
    pub id: String,
    pub profile_id: String,
    pub audio_path: String,
    pub reference_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_path: Option<PathBuf>,
}

/// Voice profile JSON representation matching Voicebox's `/profiles` contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default)]
    pub avatar_path: Option<String>,
    #[serde(default = "default_voice_type")]
    pub voice_type: String,
    #[serde(default)]
    pub preset_engine: Option<String>,
    #[serde(default)]
    pub preset_voice_id: Option<String>,
    #[serde(default)]
    pub design_prompt: Option<String>,
    #[serde(default)]
    pub default_engine: Option<String>,
    #[serde(default)]
    pub default_model_size: Option<String>,
    #[serde(default)]
    pub personality: Option<String>,
    #[serde(default)]
    pub generation_count: usize,
    #[serde(default)]
    pub sample_count: usize,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub samples: Vec<ProfileSample>,
}

fn default_lang() -> String {
    "en".to_string()
}

fn default_voice_type() -> String {
    "cloned".to_string()
}

/// Normalize SQLAlchemy's SQLite datetime string (`YYYY-MM-DD HH:MM:SS.ffffff`)
/// to ISO-8601 (`YYYY-MM-DDTHH:MM:SS.ffffff`) so clients comparing `updated_at`
/// against the Python Voicebox server see identical revision strings.
fn normalize_sqlite_datetime(raw: Option<String>) -> String {
    match raw {
        Some(s) if s.len() >= 19 && s.as_bytes()[10] == b' ' => {
            let mut out = s;
            out.replace_range(10..11, "T");
            out
        }
        Some(s) => s,
        None => "1970-01-01T00:00:00".to_string(),
    }
}

/// Open a read-only SeaORM connection against a SQLite database file (WAL-safe).
async fn open_readonly_db(db_path: &Path) -> Result<DatabaseConnection> {
    let opts = SqliteConnectOptions::new()
        .filename(db_path)
        .read_only(true);
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect_with(opts)
        .await
        .with_context(|| format!("failed to open SQLite DB {}", db_path.display()))?;
    Ok(SqlxSqliteConnector::from_sqlx_sqlite_pool(pool))
}

async fn has_table(db: &DatabaseConnection, table_name: &str) -> bool {
    entities::sqlite_master::Entity::find()
        .filter(entities::sqlite_master::Column::Kind.eq("table"))
        .filter(entities::sqlite_master::Column::Name.eq(table_name))
        .one(db)
        .await
        .ok()
        .flatten()
        .is_some()
}

/// Run an async future safely from a synchronous API, whether or not the
/// caller is currently inside a Tokio runtime.
fn block_on_safe<F, T>(fut: F) -> Result<T>
where
    F: std::future::Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .context("failed to build Tokio runtime for ProfileStore")?;
            rt.block_on(fut)
        })
        .join()
        .map_err(|_| anyhow::anyhow!("ProfileStore worker thread panicked"))?
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed to build Tokio runtime for ProfileStore")?;
        rt.block_on(fut)
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ProfileStoreFile {
    #[serde(default)]
    profiles: Vec<VoiceProfile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    deleted_ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawStoreFile {
    Array(Vec<VoiceProfile>),
    Object(ProfileStoreFile),
}

fn generate_id(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{nanos:x}-{:x}-{seq:x}", std::process::id())
}

/// Convert UNIX epoch days to `(year, month, day)` using Howard Hinnant's
/// civil-from-days algorithm (UTC, proleptic Gregorian calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

fn now_iso8601_utc() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400) as u64;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;
    let micros = dur.subsec_micros();
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{micros:06}")
}

fn is_safe_path_component(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && !id.ends_with('.')
        && !id.ends_with(' ')
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains(':')
        && !id.chars().any(|c| c.is_ascii_control())
}

fn has_windows_drive_prefix(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn validate_wav_bytes(wav_bytes: &[u8]) -> Result<()> {
    if wav_bytes.len() < 12 || &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return Err(ProfileError::invalid(
            "invalid WAV audio: missing RIFF/WAVE header",
        ));
    }
    WavReader::new(Cursor::new(wav_bytes))
        .map_err(|err| ProfileError::invalid(format!("invalid WAV audio: {err}")))?;
    Ok(())
}

fn normalize_opt(value: Option<String>) -> Option<String> {
    value.and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("path has no parent directory: {}", path.display()))?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    let write_res = (|| -> Result<()> {
        let mut f = std::fs::File::create(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        f.write_all(bytes)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))?;
        std::fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "failed to rename {} -> {}",
                tmp_path.display(),
                path.display()
            )
        })?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

/// Profile store backed by read-only SeaORM (`sqlx-sqlite`) reads from
/// `<data_dir>/voicebox.db` and atomic JSON persistence in
/// `<data_dir>/profiles.json`.
#[derive(Debug, Clone)]
pub struct ProfileStore {
    data_dir: PathBuf,
    write_lock: Arc<Mutex<()>>,
}

impl ProfileStore {
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    fn json_path(&self) -> PathBuf {
        self.data_dir.join("profiles.json")
    }

    fn resolve_sample_audio_path(&self, audio_path: &str) -> Option<PathBuf> {
        if audio_path.is_empty()
            || audio_path.contains('\0')
            || audio_path.contains('\\')
            || has_windows_drive_prefix(audio_path)
        {
            warn!(audio_path = %audio_path, "rejecting unsafe profile sample audio_path");
            return None;
        }
        let rel = Path::new(audio_path);
        if rel.is_absolute() {
            warn!(audio_path = %audio_path, "rejecting absolute profile sample audio_path");
            return None;
        }
        let mut saw_normal = false;
        for component in rel.components() {
            match component {
                Component::Normal(_) => saw_normal = true,
                Component::CurDir => {}
                Component::Prefix(_) | Component::RootDir | Component::ParentDir => {
                    warn!(audio_path = %audio_path, "rejecting traversing profile sample audio_path");
                    return None;
                }
            }
        }
        if !saw_normal {
            warn!(audio_path = %audio_path, "rejecting empty/dot profile sample audio_path");
            return None;
        }

        let candidate = self.data_dir.join(rel);
        match std::fs::symlink_metadata(&candidate) {
            Ok(_) => {
                let canon_base = self.data_dir.canonicalize().ok()?;
                let canon_target = candidate.canonicalize().ok()?;
                if !canon_target.starts_with(&canon_base) {
                    warn!(
                        audio_path = %audio_path,
                        resolved = %canon_target.display(),
                        "rejecting profile sample audio_path escaping data_dir"
                    );
                    return None;
                }
                Some(candidate)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if let Ok(canon_base) = self.data_dir.canonicalize() {
                    let mut ancestor = candidate.parent();
                    while let Some(dir) = ancestor {
                        if dir.exists() {
                            let canon_dir = dir.canonicalize().ok()?;
                            if !canon_dir.starts_with(&canon_base) {
                                warn!(
                                    audio_path = %audio_path,
                                    ancestor = %canon_dir.display(),
                                    "rejecting profile sample audio_path under escaped symlink ancestor"
                                );
                                return None;
                            }
                            break;
                        }
                        ancestor = dir.parent();
                    }
                }
                Some(candidate)
            }
            Err(_) => None,
        }
    }

    fn populate_profile_paths(&self, profiles: &mut [VoiceProfile]) {
        for p in profiles {
            if p.sample_count != p.samples.len() && !p.samples.is_empty() {
                p.sample_count = p.samples.len();
            }
            for s in &mut p.samples {
                s.resolved_path = self.resolve_sample_audio_path(&s.audio_path);
            }
        }
    }

    fn load_store_state(&self, json_path: &Path) -> Result<ProfileStoreFile> {
        if !json_path.is_file() {
            return Ok(ProfileStoreFile::default());
        }
        let raw = std::fs::read_to_string(json_path)
            .with_context(|| format!("failed to read {}", json_path.display()))?;
        let parsed: RawStoreFile = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse JSON profiles in {}", json_path.display()))?;
        let mut state = match parsed {
            RawStoreFile::Array(profiles) => ProfileStoreFile {
                profiles,
                deleted_ids: Vec::new(),
            },
            RawStoreFile::Object(obj) => obj,
        };
        self.populate_profile_paths(&mut state.profiles);
        Ok(state)
    }

    fn save_store_state(&self, state: &ProfileStoreFile) -> Result<()> {
        let json_path = self.json_path();
        let bytes = if state.deleted_ids.is_empty() {
            serde_json::to_vec_pretty(&state.profiles)
                .context("failed to serialize profiles array")?
        } else {
            serde_json::to_vec_pretty(state).context("failed to serialize profiles store state")?
        };
        atomic_write_bytes(&json_path, &bytes)
    }

    fn merge_profiles(
        &self,
        db_profiles: Vec<VoiceProfile>,
        state: ProfileStoreFile,
    ) -> Vec<VoiceProfile> {
        let deleted: HashSet<String> = state.deleted_ids.into_iter().collect();
        let mut merged: Vec<VoiceProfile> = db_profiles
            .into_iter()
            .filter(|p| !deleted.contains(&p.id))
            .collect();

        for overlay in state.profiles {
            if deleted.contains(&overlay.id) {
                continue;
            }
            if let Some(existing) = merged.iter_mut().find(|p| p.id == overlay.id) {
                *existing = overlay;
            } else {
                merged.push(overlay);
            }
        }
        self.populate_profile_paths(&mut merged);
        merged
    }

    /// Async load merging `<data_dir>/voicebox.db` (read-only SeaORM) with
    /// `<data_dir>/profiles.json` (creations, sample updates, deletions).
    /// Returns an empty list if neither exists.
    pub async fn list_profiles_async(&self) -> Result<Vec<VoiceProfile>> {
        let db_path = self.data_dir.join("voicebox.db");
        let db_profiles = if db_path.is_file() {
            self.load_from_sqlite_async(&db_path).await?
        } else {
            Vec::new()
        };

        let json_path = self.json_path();
        if !db_path.is_file() && !json_path.is_file() {
            debug!(
                data_dir = %self.data_dir.display(),
                "neither voicebox.db nor profiles.json found; returning empty profile list"
            );
            return Ok(Vec::new());
        }

        let state = if json_path.is_file() {
            self.load_store_state(&json_path)?
        } else {
            ProfileStoreFile::default()
        };
        Ok(self.merge_profiles(db_profiles, state))
    }

    /// Synchronous convenience wrapper around [`Self::list_profiles_async`].
    pub fn list_profiles(&self) -> Result<Vec<VoiceProfile>> {
        let store = self.clone();
        block_on_safe(async move { store.list_profiles_async().await })
    }

    /// Async lookup by exact `id`.
    pub async fn get_profile_async(&self, id: &str) -> Result<Option<VoiceProfile>> {
        let target = id.trim();
        let profiles = self.list_profiles_async().await?;
        Ok(profiles.into_iter().find(|p| p.id == target))
    }

    /// Synchronous convenience wrapper around [`Self::get_profile_async`].
    pub fn get_profile(&self, id: &str) -> Result<Option<VoiceProfile>> {
        let store = self.clone();
        let id = id.to_string();
        block_on_safe(async move { store.get_profile_async(&id).await })
    }

    /// Async lookup by exact `id` or case-insensitive `name`.
    pub async fn find_profile_async(&self, voice: &str) -> Result<Option<VoiceProfile>> {
        let target = voice.trim();
        let profiles = self.list_profiles_async().await?;
        Ok(profiles
            .into_iter()
            .find(|p| p.id == target || p.name.eq_ignore_ascii_case(target)))
    }

    /// Synchronous convenience wrapper around [`Self::find_profile_async`].
    pub fn find_profile(&self, voice: &str) -> Result<Option<VoiceProfile>> {
        let store = self.clone();
        let voice = voice.to_string();
        block_on_safe(async move { store.find_profile_async(&voice).await })
    }

    /// Create a new voice profile and persist it atomically to `<data_dir>/profiles.json`.
    pub async fn create_profile_async(&self, input: CreateProfileInput) -> Result<VoiceProfile> {
        let name = input.name.trim().to_string();
        if name.is_empty() {
            return Err(ProfileError::invalid("profile name must not be empty"));
        }

        let now = now_iso8601_utc();
        let profile = VoiceProfile {
            id: generate_id("prof"),
            name,
            description: normalize_opt(input.description),
            language: normalize_opt(input.language).unwrap_or_else(default_lang),
            avatar_path: None,
            voice_type: normalize_opt(input.voice_type).unwrap_or_else(default_voice_type),
            preset_engine: None,
            preset_voice_id: None,
            design_prompt: None,
            default_engine: normalize_opt(input.default_engine),
            default_model_size: None,
            personality: None,
            generation_count: 0,
            sample_count: 0,
            created_at: now.clone(),
            updated_at: now,
            samples: Vec::new(),
        };

        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("profile store mutex poisoned"))?;
        let mut state = self.load_store_state(&self.json_path())?;
        state.deleted_ids.retain(|id| id != &profile.id);
        state.profiles.push(profile.clone());
        self.save_store_state(&state)?;
        Ok(profile)
    }

    /// Synchronous convenience wrapper around [`Self::create_profile_async`].
    pub fn create_profile(&self, input: CreateProfileInput) -> Result<VoiceProfile> {
        let store = self.clone();
        block_on_safe(async move { store.create_profile_async(input).await })
    }

    /// Validate a WAV sample, save it under
    /// `<data_dir>/profiles/<profile_id>/samples/<sample_id>.wav`, and record
    /// the [`ProfileSample`] in `<data_dir>/profiles.json`.
    pub async fn add_sample_async(
        &self,
        profile_id: &str,
        wav_bytes: &[u8],
        reference_text: &str,
    ) -> Result<ProfileSample> {
        let profile_id = profile_id.trim();
        if !is_safe_path_component(profile_id) {
            return Err(ProfileError::invalid("invalid profile id"));
        }
        validate_wav_bytes(wav_bytes)?;

        let db_path = self.data_dir.join("voicebox.db");
        let db_profiles = if db_path.is_file() {
            self.load_from_sqlite_async(&db_path).await?
        } else {
            Vec::new()
        };

        // Fail fast before writing a WAV file if the profile does not exist.
        {
            let _guard = self
                .write_lock
                .lock()
                .map_err(|_| anyhow::anyhow!("profile store mutex poisoned"))?;
            let state = self.load_store_state(&self.json_path())?;
            let exists = !state.deleted_ids.iter().any(|d| d == profile_id)
                && (state.profiles.iter().any(|p| p.id == profile_id)
                    || db_profiles.iter().any(|p| p.id == profile_id));
            if !exists {
                return Err(ProfileError::not_found(format!(
                    "profile '{profile_id}' not found"
                )));
            }
        }

        let sample_id = generate_id("sample");
        let rel_path = format!("profiles/{profile_id}/samples/{sample_id}.wav");
        let abs_path = self.data_dir.join(&rel_path);
        atomic_write_bytes(&abs_path, wav_bytes)?;

        let update_res = (|| -> Result<ProfileSample> {
            let _guard = self
                .write_lock
                .lock()
                .map_err(|_| anyhow::anyhow!("profile store mutex poisoned"))?;
            let mut state = self.load_store_state(&self.json_path())?;
            if state.deleted_ids.iter().any(|d| d == profile_id) {
                return Err(ProfileError::not_found(format!(
                    "profile '{profile_id}' not found"
                )));
            }

            let idx = if let Some(pos) = state.profiles.iter().position(|p| p.id == profile_id) {
                pos
            } else if let Some(db_prof) = db_profiles.into_iter().find(|p| p.id == profile_id) {
                state.profiles.push(db_prof);
                state.profiles.len() - 1
            } else {
                return Err(ProfileError::not_found(format!(
                    "profile '{profile_id}' not found"
                )));
            };

            let sample = ProfileSample {
                id: sample_id,
                profile_id: profile_id.to_string(),
                audio_path: rel_path,
                reference_text: reference_text.trim().to_string(),
                resolved_path: Some(abs_path.clone()),
            };
            let prof = &mut state.profiles[idx];
            prof.samples.push(sample.clone());
            prof.sample_count = prof.samples.len();
            prof.updated_at = now_iso8601_utc();
            self.save_store_state(&state)?;
            Ok(sample)
        })();

        if update_res.is_err() {
            let _ = std::fs::remove_file(&abs_path);
        }
        update_res
    }

    /// Synchronous convenience wrapper around [`Self::add_sample_async`].
    pub fn add_sample(
        &self,
        profile_id: &str,
        wav_bytes: &[u8],
        reference_text: &str,
    ) -> Result<ProfileSample> {
        let store = self.clone();
        let profile_id = profile_id.to_string();
        let wav_bytes = wav_bytes.to_vec();
        let reference_text = reference_text.to_string();
        block_on_safe(async move {
            store
                .add_sample_async(&profile_id, &wav_bytes, &reference_text)
                .await
        })
    }

    /// Delete a profile from `<data_dir>/profiles.json` (adding a tombstone if
    /// it originates from `voicebox.db`) and remove `<data_dir>/profiles/<id>`.
    /// Returns `Ok(true)` if the profile existed and was deleted, `Ok(false)` otherwise.
    pub async fn delete_profile_async(&self, profile_id: &str) -> Result<bool> {
        let profile_id = profile_id.trim();
        if !is_safe_path_component(profile_id) {
            return Ok(false);
        }

        let db_path = self.data_dir.join("voicebox.db");
        let db_has_profile = if db_path.is_file() {
            self.load_from_sqlite_async(&db_path)
                .await?
                .into_iter()
                .any(|p| p.id == profile_id)
        } else {
            false
        };

        let deleted = {
            let _guard = self
                .write_lock
                .lock()
                .map_err(|_| anyhow::anyhow!("profile store mutex poisoned"))?;
            let mut state = self.load_store_state(&self.json_path())?;
            let before = state.profiles.len();
            state.profiles.retain(|p| p.id != profile_id);
            let removed_from_overlay = state.profiles.len() < before;

            let already_tombstoned = state.deleted_ids.iter().any(|d| d == profile_id);
            let tombstoned_db = db_has_profile && !already_tombstoned;
            if tombstoned_db {
                state.deleted_ids.push(profile_id.to_string());
            }

            if !removed_from_overlay && !tombstoned_db {
                false
            } else {
                self.save_store_state(&state)?;
                true
            }
        };

        if deleted {
            let profile_dir = self.data_dir.join("profiles").join(profile_id);
            if profile_dir.exists()
                && let Err(err) = std::fs::remove_dir_all(&profile_dir)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                return Err(err).with_context(|| {
                    format!(
                        "failed to remove profile directory {}",
                        profile_dir.display()
                    )
                });
            }
        }

        Ok(deleted)
    }

    /// Synchronous convenience wrapper around [`Self::delete_profile_async`].
    pub fn delete_profile(&self, profile_id: &str) -> Result<bool> {
        let store = self.clone();
        let profile_id = profile_id.to_string();
        block_on_safe(async move { store.delete_profile_async(&profile_id).await })
    }

    /// Load profiles, samples, and generation counts via typed SeaORM queries.
    pub async fn load_from_sqlite_async(&self, db_path: &Path) -> Result<Vec<VoiceProfile>> {
        let db = open_readonly_db(db_path).await?;
        let has_generations = has_table(&db, "generations").await;
        let has_samples = has_table(&db, "profile_samples").await;

        let rows = entities::profile::Entity::find()
            .filter(entities::profile::Column::DubProjectId.is_null())
            .order_by_asc(entities::profile::Column::CreatedAt)
            .all(&db)
            .await
            .context("failed to query profiles via SeaORM")?;

        let mut profiles = Vec::with_capacity(rows.len());
        for row in rows {
            let generation_count = if has_generations {
                entities::generation::Entity::find()
                    .filter(entities::generation::Column::ProfileId.eq(&row.id))
                    .count(&db)
                    .await
                    .unwrap_or(0) as usize
            } else {
                0
            };

            let samples = if has_samples {
                let sample_rows = entities::profile_sample::Entity::find()
                    .filter(entities::profile_sample::Column::ProfileId.eq(&row.id))
                    .all(&db)
                    .await
                    .context("failed to query profile_samples via SeaORM")?;
                sample_rows
                    .into_iter()
                    .map(|sr| {
                        let resolved = self.resolve_sample_audio_path(&sr.audio_path);
                        ProfileSample {
                            id: sr.id,
                            profile_id: sr.profile_id,
                            audio_path: sr.audio_path,
                            reference_text: sr.reference_text,
                            resolved_path: resolved,
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let sample_count = samples.len();
            profiles.push(VoiceProfile {
                id: row.id,
                name: row.name,
                description: row.description,
                language: row.language.unwrap_or_else(default_lang),
                avatar_path: row.avatar_path,
                voice_type: row.voice_type.unwrap_or_else(default_voice_type),
                preset_engine: row.preset_engine,
                preset_voice_id: row.preset_voice_id,
                design_prompt: row.design_prompt,
                default_engine: row.default_engine,
                default_model_size: row.default_model_size,
                personality: row.personality,
                generation_count,
                sample_count,
                created_at: normalize_sqlite_datetime(row.created_at),
                updated_at: normalize_sqlite_datetime(row.updated_at),
                samples,
            });
        }

        let _ = db.close().await;
        Ok(profiles)
    }

    pub fn load_from_sqlite(&self, db_path: &Path) -> Result<Vec<VoiceProfile>> {
        let store = self.clone();
        let path = db_path.to_path_buf();
        block_on_safe(async move { store.load_from_sqlite_async(&path).await })
    }

    pub fn load_from_json(&self, json_path: &Path) -> Result<Vec<VoiceProfile>> {
        let mut state = self.load_store_state(json_path)?;
        let deleted: HashSet<String> = state.deleted_ids.into_iter().collect();
        state.profiles.retain(|p| !deleted.contains(&p.id));
        Ok(state.profiles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{encode_wav_pcm16, AudioBuffer};
    use sea_orm::{ActiveModelTrait, ActiveValue::Set, ConnectionTrait};

    #[test]
    fn crud_lifecycle_json_persistence() {
        let dir = tempfile::tempdir().unwrap();
        let store = ProfileStore::new(dir.path());

        assert!(store.create_profile(CreateProfileInput { name: "   ".into(), ..Default::default() }).is_err());

        let created = store
            .create_profile(CreateProfileInput {
                name: "  Alice  ".into(),
                description: Some("Warm voice".into()),
                language: Some("en".into()),
                voice_type: None,
                default_engine: Some("qwen".into()),
            })
            .unwrap();
        assert_eq!(created.name, "Alice");
        assert_eq!(created.voice_type, "cloned");
        assert_eq!(created.sample_count, 0);

        let wav = encode_wav_pcm16(&AudioBuffer::new(vec![0.1f32; 240], 24_000)).unwrap();
        assert!(store.add_sample(&created.id, b"not-a-wav", "bad").is_err());
        assert!(store.add_sample(&created.id, b"RIFF\0\0\0\0WAVE", "bad").is_err());

        let sample = store.add_sample(&created.id, &wav, " hello ").unwrap();
        assert_eq!(sample.reference_text, "hello");
        assert!(dir.path().join(&sample.audio_path).is_file());

        let fetched = store.get_profile(&created.id).unwrap().unwrap();
        assert_eq!(fetched.sample_count, 1);
        assert_eq!(fetched.samples.len(), 1);

        // Plain JSON array format preserved when no DB tombstones exist.
        let raw_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("profiles.json")).unwrap())
                .unwrap();
        assert!(raw_json.is_array());

        assert!(store.delete_profile(&created.id).unwrap());
        assert!(!store.delete_profile(&created.id).unwrap());
        assert!(store.get_profile(&created.id).unwrap().is_none());
        assert!(!dir.path().join("profiles").join(&created.id).exists());
    }

    #[tokio::test]
    async fn sqlite_overlay_sample_and_tombstone_delete() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("voicebox.db");
        let opts = SqliteConnectOptions::new()
            .filename(&db_path)
            .create_if_missing(true);
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(opts)
            .await
            .unwrap();
        let db = SqlxSqliteConnector::from_sqlx_sqlite_pool(pool);
        db.execute_unprepared(
            "CREATE TABLE profiles (
                 id VARCHAR NOT NULL PRIMARY KEY,
                 name VARCHAR NOT NULL UNIQUE,
                 description TEXT,
                 language VARCHAR,
                 avatar_path VARCHAR,
                 voice_type VARCHAR,
                 preset_engine VARCHAR,
                 preset_voice_id VARCHAR,
                 design_prompt TEXT,
                 default_engine VARCHAR,
                 default_model_size VARCHAR,
                 personality TEXT,
                 dub_project_id VARCHAR,
                 created_at DATETIME,
                 updated_at DATETIME
             );
             CREATE TABLE profile_samples (
                 id VARCHAR NOT NULL PRIMARY KEY,
                 profile_id VARCHAR NOT NULL,
                 audio_path VARCHAR NOT NULL,
                 reference_text TEXT NOT NULL
             );",
        )
        .await
        .unwrap();

        entities::profile::ActiveModel {
            id: Set("db-1".into()),
            name: Set("DB Voice".into()),
            description: Set(None),
            language: Set(Some("en".into())),
            avatar_path: Set(None),
            voice_type: Set(Some("cloned".into())),
            preset_engine: Set(None),
            preset_voice_id: Set(None),
            design_prompt: Set(None),
            default_engine: Set(Some("omnivoice".into())),
            default_model_size: Set(None),
            personality: Set(None),
            dub_project_id: Set(None),
            created_at: Set(Some("2026-12-20 09:00:00.000000".into())),
            updated_at: Set(Some("2026-12-20 09:00:00.000000".into())),
        }
        .insert(&db)
        .await
        .unwrap();
        db.close().await.unwrap();

        let store = ProfileStore::new(dir.path());
        let added = store
            .create_profile_async(CreateProfileInput {
                name: "JSON Voice".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(store.list_profiles_async().await.unwrap().len(), 2);

        let wav = encode_wav_pcm16(&AudioBuffer::new(vec![0.2f32; 160], 24_000)).unwrap();
        store
            .add_sample_async("db-1", &wav, "db sample text")
            .await
            .unwrap();
        let db_prof = store.get_profile_async("db-1").await.unwrap().unwrap();
        assert_eq!(db_prof.sample_count, 1);

        assert!(store.delete_profile_async("db-1").await.unwrap());
        assert!(!store.delete_profile_async("db-1").await.unwrap());
        let remaining = store.list_profiles_async().await.unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, added.id);
    }
}
