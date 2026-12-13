use crate::clock;
use crate::codex::models::ModelsResponse;
use crate::codex::turn_state::TurnState;
use crate::db::Db;
use crate::db::accounts::{Account, AccountField, AccountStatus};
use crate::gemini::cloudcode::CloudCode;
use crate::oauth;
use crate::oauth::TokenSet;
use crate::oauth::anthropic;
use crate::oauth::copilot;
use crate::oauth::google;
use crate::oauth::jwt;
use crate::oauth::refresh::{RefreshError, refresh_at};
use crate::provider::{AuthMode, Provider};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};

pub struct Slot {
   pub id: i64,
   pub provider_account_id: String,
   pub display: String,
   pub trusted: bool,
   pub reserved: bool,
   /// Leaves through the provider's configured egress proxies.
   pub egress: bool,
   pub allowed_users: Vec<String>,
   pub auth_mode: AuthMode,
   pub plan: Option<String>,
   pub http_referer: Option<String>,
   pub cloudcode: Option<CloudCode>,
   pub catalog_refresh: Arc<Mutex<()>>,
   credentials: Arc<Mutex<Credentials>>,
   state: Arc<Mutex<SlotState>>,
}

impl Slot {
   /// An empty allowlist is the common case and serves everyone. A named one
   /// excludes the proxy's own background callers, which have no user.
   pub fn serves(&self, user: &str) -> bool {
      self.allowed_users.is_empty() || self.allowed_users.iter().any(|allowed| allowed == user)
   }

   /// The token to dial with in place of `presented`, when this account holds
   /// a cleaner one and a refused pin has gone quiet.
   pub async fn preferred_turn_state(&self, presented: &TurnState) -> Option<TurnState> {
      let state = self.state.lock().await;
      let pinned = state
         .turn_state
         .as_ref()
         .filter(|pinned| presented.blocks > pinned.blocks)?;
      let quiet = state.turn_state_refused_at + TURN_STATE_SNOOZE_SECS;
      (clock::unix_now() >= quiet).then(|| pinned.clone())
   }

   /// Records that the backend refused a handshake carrying the pinned token.
   pub async fn refuse_turn_state(&self) {
      self.state.lock().await.turn_state_refused_at = clock::unix_now();
   }
}

const TURN_STATE_SNOOZE_SECS: i64 = 15 * 60;

struct Credentials {
   access_token: String,
   refresh_token: String,
   expires_at: Option<i64>,
}

#[derive(Default)]
struct SlotState {
   status: Status,
   consecutive_fails: u32,
   usage: Option<AccountUsage>,
   limit_windows: BTreeMap<String, Vec<UsageWindow>>,
   model_cooldowns: BTreeMap<String, i64>,
   /// Model ids and service tiers this account's own catalog lists, `None`
   /// until one is read.
   catalog: Option<Arc<ModelsResponse>>,
   catalog_at: i64,
   /// The fewest-block `x-codex-turn-state` this account has produced, and
   /// when a dial carrying it was last refused.
   turn_state: Option<TurnState>,
   turn_state_refused_at: i64,
}

/// Provider-reported consumption of an account's rolling limit windows.
#[derive(Debug, Default, Clone)]
pub struct AccountUsage {
   pub windows: Vec<UsageWindow>,
   /// Sub-limits for individual models. Held apart from `windows` because
   /// each is measured against its own allowance, so mixing them in would
   /// make `peak` report strain the account does not have.
   pub model_windows: Vec<ModelWindow>,
   /// The provider has stopped serving this account until a window resets,
   /// which is a harder signal than a high fraction.
   pub locked: bool,
   /// Weight against the pool's largest allowance, for a provider that
   /// reports allowances in absolute units rather than as a plan name.
   pub capacity: Option<f64>,
   /// When this sample was taken. Codex only reports quota on a served
   /// response, so an idle account's figures go stale and a dashboard needs
   /// to know that rather than trusting them.
   pub observed_at: i64,
}

#[derive(Debug, Clone)]
pub struct ModelWindow {
   pub model: String,
   pub window: String,
   pub utilization: f64,
   pub is_active: Option<bool>,
   pub resets_at: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct UsageWindow {
   pub name: String,
   /// Fraction consumed, 0.0 to 1.0.
   pub utilization: f64,
   /// Unix seconds at which the window rolls over, when reported.
   pub resets_at: Option<i64>,
}

impl AccountUsage {
   pub fn peak(&self) -> f64 {
      self
         .windows
         .iter()
         .map(|window| window.utilization)
         .fold(0.0, f64::max)
   }

   /// How far ahead of a level burn the account is, as a ratio: headroom
   /// divided by the headroom it would have if it had spent evenly since the
   /// window opened. Above 1 it has capacity to spare, below 1 it runs out
   /// before the window resets.
   ///
   /// Dividing by the time left is what makes quota that is about to reset
   /// worth more than quota that is not, since the unspent part is lost.
   ///
   /// Measured on the longest window only.
   fn slack(&self, now: i64) -> Option<f64> {
      let window = self
         .windows
         .iter()
         .filter(|item| item.resets_at.is_some() && window_seconds(&item.name).is_some())
         .max_by_key(|item| window_seconds(&item.name))?;
      let resets_in = (window.resets_at? - now).max(MIN_RESET_SECS) as f64;
      let span = window_seconds(&window.name)? as f64;
      Some((1.0 - window.utilization).max(0.0) * span / resets_in)
   }

   /// Coarse on purpose. Sessions stay pinned to one account while it holds
   /// its band, so a prompt cache is only given up when the account's
   /// standing actually changes rather than on every drift in the numbers.
   pub fn band(&self, soft_limit: f64, now: i64) -> Band {
      if self.locked || self.peak() >= soft_limit {
         return Band::Spent;
      }
      match self.slack(now) {
         Some(slack) if slack >= 2.0 => Band::Ample,
         Some(slack) if slack >= 1.0 => Band::Steady,
         Some(_) => Band::Behind,
         None => Band::Steady,
      }
   }
}

/// A window that has just reset reports a tiny time remaining, which would
/// divide the headroom into a near-infinite score.
const MIN_RESET_SECS: i64 = 300;

pub fn window_seconds(name: &str) -> Option<i64> {
   let (value, unit) = name.split_at(name.len().checked_sub(1)?);
   let value = value.parse::<i64>().ok()?;
   match unit {
      "m" => Some(value * 60),
      "h" => Some(value * 3600),
      "d" => Some(value * 86400),
      _ => None,
   }
}

/// Routing order for an account, best first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Band {
   Ample,
   Steady,
   Behind,
   Spent,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum Status {
   #[default]
   Active,
   Cooldown {
      until: i64,
   },
   Disabled,
}

impl Status {
   const fn cooling(self, now: i64) -> Option<i64> {
      match self {
         Self::Cooldown { until } if until > now => Some(until),
         Self::Active | Self::Disabled | Self::Cooldown { .. } => None,
      }
   }
}

/// Point-in-time view of one account for the metrics endpoint.
pub struct AccountSnapshot {
   pub provider: Provider,
   pub display: String,
   pub plan: Option<String>,
   pub trusted: bool,
   pub status: u8,
   pub cooldown_seconds: i64,
   pub consecutive_fails: u32,
   pub usage: Option<AccountUsage>,
}

/// The per-account state machine shared by both backend pools: cooldown
/// bookkeeping and serialized token refresh. Selection strategy stays with
/// the owning pool.
pub struct Slots {
   provider: Provider,
   inner: RwLock<Vec<Arc<Slot>>>,
   reload_gate: Mutex<()>,
   db: Db,
}

impl Slots {
   pub async fn load(db: Db, provider: Provider) -> misstep::Result<Self> {
      let slots = Self {
         provider,
         inner: RwLock::new(Vec::new()),
         reload_gate: Mutex::new(()),
         db,
      };
      slots.reload().await?;
      Ok(slots)
   }

   /// Syncs slots with the accounts table so logins land without a restart.
   /// Existing slots keep their in-memory cooldown and token state unless the
   /// db row's refresh token changed, which means someone re-logged-in and
   /// the in-memory grant is stale.
   pub async fn reload(&self) -> misstep::Result<()> {
      let _reload = self.reload_gate.lock().await;
      let accounts = self
         .db
         .list_accounts()
         .await?
         .into_iter()
         .filter(|account| account.provider == self.provider)
         .collect::<Vec<_>>();

      let slots = self.list().await;
      let mut next = Vec::with_capacity(accounts.len());
      let mut added = 0_usize;
      let stale = |credentials: &Credentials, slot: &Slot, account: &Account| {
         credentials.refresh_token != account.refresh_token
            || credentials.access_token != account.access_token
            || slot.auth_mode != account.auth_mode
      };
      for mut account in accounts {
         let mut existing = slots.iter().find(|slot| slot.id == account.id);
         if let Some(slot) = existing {
            let credentials = slot.credentials.lock().await;
            if stale(&credentials, slot, &account) {
               let Some(current) = self.db.find_account(&account.id.to_string()).await? else {
                  continue;
               };
               account = current;
               if stale(&credentials, slot, &account) {
                  existing = None;
               }
            }
         }
         let disabled = account.status == AccountStatus::Disabled;
         let slot = match existing {
            // Swapping an unchanged slot would strand an in-flight
            // cooldown write on the orphaned Arc.
            Some(slot) if slot_matches(slot, &account) => Arc::clone(slot),
            Some(slot) => Arc::new(reslot(account, slot)),
            None => {
               added += 1_usize;
               Arc::new(slot_from_account(account))
            },
         };

         {
            let mut runtime = slot.state.lock().await;
            match (runtime.status == Status::Disabled, disabled) {
               (false, true) => runtime.status = Status::Disabled,
               (true, false) => runtime.status = Status::Active,
               (true, true) | (false, false) => {},
            }
         }
         next.push(slot);
      }
      let removed = slots
         .iter()
         .filter(|slot| !next.iter().any(|next_slot| next_slot.id == slot.id))
         .count();
      if added > 0_usize || removed > 0_usize {
         tracing::info!(
            "reloaded {} accounts: {added} added or replaced, {removed} removed",
            self.provider
         );
      }
      *self.inner.write().await = next;
      Ok(())
   }

   pub const fn provider(&self) -> Provider {
      self.provider
   }

   pub async fn len(&self) -> usize {
      self.inner.read().await.len()
   }

   pub async fn list(&self) -> Vec<Arc<Slot>> {
      self.inner.read().await.clone()
   }

   /// Claims the slot for a request if it is not disabled or cooling down.
   pub async fn try_claim(&self, slot: &Slot) -> bool {
      let now = clock::unix_now();
      let mut state = slot.state.lock().await;
      if state.status == Status::Disabled || state.status.cooling(now).is_some() {
         return false;
      }
      state.status = Status::Active;
      true
   }

   pub async fn is_disabled(&self, slot: &Slot) -> bool {
      slot.state.lock().await.status == Status::Disabled
   }

   pub async fn is_cooling(&self, slot: &Slot) -> bool {
      slot
         .state
         .lock()
         .await
         .status
         .cooling(clock::unix_now())
         .is_some()
   }

   pub async fn note_catalog(&self, slot: &Slot, catalog: Arc<ModelsResponse>) {
      let mut state = slot.state.lock().await;
      state.catalog = Some(catalog);
      state.catalog_at = clock::unix_now();
   }

   pub async fn catalog(&self, slot: &Slot) -> Option<Arc<ModelsResponse>> {
      slot.state.lock().await.catalog.as_ref().map(Arc::clone)
   }

   pub async fn catalog_older_than(&self, slot: &Slot, secs: i64) -> bool {
      let state = slot.state.lock().await;
      state.catalog.is_none() || clock::unix_now() - state.catalog_at > secs
   }

   /// A gated model is absent from an untrusted account's catalog, and the
   /// backend 400s it rather than falling back. Unknown catalogs serve
   /// everything, so a provider that publishes none is unaffected.
   pub async fn serves_model(&self, slot: &Slot, model: &str) -> bool {
      let state = slot.state.lock().await;
      let Some(catalog) = state.catalog.as_ref() else {
         return true;
      };
      catalog.models.is_empty() || catalog.models.iter().any(|entry| entry.slug == model)
   }

   pub async fn serves_tier(&self, slot: &Slot, model: &str, tier: &str) -> bool {
      if model == "gpt-5.6-sol" && tier == "ultrafast" {
         return true;
      }
      let state = slot.state.lock().await;
      state.catalog.as_ref().is_some_and(|catalog| {
         catalog.models.iter().any(|entry| {
            entry.slug == model && entry.service_tiers.iter().any(|service| service.id == tier)
         })
      })
   }

   pub async fn mark_ok(&self, slot: &Slot) {
      slot.state.lock().await.consecutive_fails = 0;
   }

   pub async fn clear_cooldown_if<F>(&self, slot: &Slot, is_obsolete: F)
   where
      F: FnOnce(i64) -> bool,
   {
      match self.try_clear_cooldown(slot, is_obsolete).await {
         Ok(true) => tracing::info!(
            provider = %self.provider,
            account = %slot.display,
            "cleared a cooldown the account's own quota no longer justifies"
         ),
         Ok(false) => {},
         Err(err) => tracing::warn!(
            provider = %self.provider,
            account = %slot.display,
            error = %err,
            "failed to clear an obsolete cooldown"
         ),
      }
   }

   async fn try_clear_cooldown<F>(&self, slot: &Slot, is_obsolete: F) -> misstep::Result<bool>
   where
      F: FnOnce(i64) -> bool,
   {
      let until = {
         let state = slot.state.lock().await;
         match state.status {
            Status::Cooldown { until } if is_obsolete(until) => until,
            Status::Active | Status::Disabled | Status::Cooldown { .. } => return Ok(false),
         }
      };
      if !self.db.clear_account_cooldown(slot.id, until).await? {
         return Ok(false);
      }
      let mut state = slot.state.lock().await;
      if state.status != (Status::Cooldown { until }) {
         return Ok(false);
      }
      state.status = Status::Active;
      state.consecutive_fails = 0;
      Ok(true)
   }

   pub async fn note_usage(&self, slot: &Slot, mut usage: AccountUsage) {
      usage.observed_at = clock::unix_now();
      let longest = usage
         .windows
         .iter()
         .filter(|window| window_seconds(&window.name).is_some())
         .max_by_key(|window| window_seconds(&window.name))
         .cloned();
      let mut state = slot.state.lock().await;
      let moved = longest.as_ref().is_some_and(|window| {
         state.usage.as_ref().is_none_or(|held| {
            !held.windows.iter().any(|old| {
               old.name == window.name
                  && (old.utilization - window.utilization).abs() < f64::EPSILON
            })
         })
      });
      state.usage = Some(usage);
      drop(state);
      if let Some(window) = longest.filter(|_| moved)
         && let Some(seconds) = window_seconds(&window.name)
         && let Err(err) = self.db.enqueue_plan_sample(
            slot.id,
            seconds,
            window.utilization * 100.0,
            window.resets_at,
         )
      {
         tracing::warn!("recording plan usage for {} failed: {err}", slot.display);
      }
   }

   /// Keeps the cleanest turn-state token an account's dials have returned,
   /// across restarts.
   pub async fn note_turn_state(&self, slot: &Slot, observed: TurnState) {
      let mut state = slot.state.lock().await;
      let supersedes = state
         .turn_state
         .as_ref()
         .is_none_or(|held| observed.supersedes(held));
      if !supersedes {
         return;
      }
      state.turn_state = Some(observed.clone());
      state.turn_state_refused_at = 0;
      drop(state);
      if let Err(err) = self
         .db
         .set_account(slot.id, AccountField::TurnState(observed.token.clone()))
         .await
      {
         tracing::warn!("persisting turn-state for {} failed: {err}", slot.display);
      }
   }

   pub async fn note_limit_windows(
      &self,
      slot: &Slot,
      limit: Option<&str>,
      windows: Vec<UsageWindow>,
   ) {
      if windows.is_empty() {
         return;
      }
      let mut state = slot.state.lock().await;
      let stored = if let Some(limit) = limit {
         state.limit_windows.entry(limit.to_owned()).or_default()
      } else {
         &mut state.usage.get_or_insert_default().windows
      };
      for window in windows {
         if let Some(previous) = stored.iter_mut().find(|item| item.name == window.name) {
            *previous = window;
         } else {
            stored.push(window);
         }
      }
      if limit.is_none()
         && let Some(usage) = state.usage.as_mut()
      {
         usage.locked = usage.peak() >= 1.0_f64;
         usage.observed_at = clock::unix_now();
      }
   }

   pub async fn limit_windows(&self, slot: &Slot, limit: Option<&str>) -> Vec<UsageWindow> {
      let state = slot.state.lock().await;
      if state.status == Status::Disabled {
         return Vec::new();
      }
      limit
         .map_or_else(
            || state.usage.as_ref().map(|usage| &usage.windows),
            |limit| state.limit_windows.get(limit),
         )
         .cloned()
         .unwrap_or_default()
   }

   /// Where the account sits relative to a level burn of its windows.
   /// Accounts with no usage report yet are assumed healthy so a fresh
   /// account is not held back before it has served anything.
   pub async fn band(&self, slot: &Slot, soft_limit: f64) -> Band {
      let now = clock::unix_now();
      slot
         .state
         .lock()
         .await
         .usage
         .as_ref()
         .map_or(Band::Steady, |usage| usage.band(soft_limit, now))
   }

   pub async fn snapshot(&self) -> Vec<AccountSnapshot> {
      let now = clock::unix_now();
      let slots = self.list().await;
      let mut out = Vec::with_capacity(slots.len());
      for slot in &slots {
         let state = slot.state.lock().await;
         let cooling = state.status.cooling(now);
         let status = if state.status == Status::Disabled {
            2
         } else {
            u8::from(cooling.is_some())
         };
         out.push(AccountSnapshot {
            provider: self.provider,
            display: slot.display.clone(),
            plan: slot.plan.clone(),
            trusted: slot.trusted,
            status,
            cooldown_seconds: cooling.map_or(0, |until| until - now),
            consecutive_fails: state.consecutive_fails,
            usage: state.usage.clone(),
         });
      }
      out
   }

   /// Refresh serialization matters: refresh tokens rotate, so two tasks
   /// refreshing the same account concurrently would invalidate each other.
   /// Only the credentials mutex spans refresh, quota selection stays independent.
   pub async fn fresh_token(&self, slot: &Slot, force: bool) -> Result<String, ()> {
      let now = clock::unix_now();
      let mut credentials = slot.credentials.lock().await;
      if !slot.auth_mode.refreshable() {
         return Ok(credentials.access_token.clone());
      }
      if !force
         && credentials
            .expires_at
            .is_some_and(|expires| expires - now > 60)
      {
         return Ok(credentials.access_token.clone());
      }
      // Refresh tokens are single-use, and a draining predecessor shares the
      // database, so one it already rotated is adopted rather than spent.
      if let Ok(Some(stored)) = self.db.find_account(&slot.id.to_string()).await
         && stored.refresh_token != credentials.refresh_token
      {
         credentials.access_token = stored.access_token;
         credentials.refresh_token = stored.refresh_token;
         credentials.expires_at = stored.access_expires_at;
         return Ok(credentials.access_token.clone());
      }
      tracing::info!(
         "refreshing {} access token for {}",
         self.provider,
         slot.display
      );
      let token = credentials.refresh_token.as_str();
      let refreshed = match self.provider {
         Provider::OpenAi => refresh_at(oauth::TOKEN_URL, oauth::CLIENT_ID, token, None).await,
         Provider::Anthropic => {
            refresh_at(
               anthropic::TOKEN_URL,
               anthropic::CLIENT_ID,
               token,
               Some(token),
            )
            .await
         },
         Provider::Copilot => copilot::mint(token).await,
         Provider::Gemini if let Some(ref account) = slot.cloudcode => {
            google::refresh(account.client, token).await
         },
         Provider::Gemini
         | Provider::Glm
         | Provider::DeepSeek
         | Provider::Experiential
         | Provider::OpenRouter
         | Provider::Radiance
         | Provider::Zen => Err(RefreshError::Terminal(format!(
            "{} issues static keys, there is nothing to exchange",
            self.provider
         ))),
      };
      match refreshed {
         Ok(tokens) => {
            if let Err(err) = self.db.update_account_tokens(slot.id, &tokens).await {
               tracing::error!("persisting refreshed tokens for {}: {err}", slot.display);
               return Err(());
            }

            self.note_plan(slot, &tokens).await;
            credentials.access_token.clone_from(&tokens.access_token);
            credentials.refresh_token = tokens.refresh_token;
            credentials.expires_at = tokens.expires_at;
            Ok(tokens.access_token)
         },
         Err(RefreshError::Terminal(msg)) => {
            tracing::error!(
               "account {} refresh token is dead ({msg}); disabling",
               slot.display
            );
            slot.state.lock().await.status = Status::Disabled;
            let _ = self
               .db
               .set_account_status(slot.id, AccountStatus::Disabled, None, Some(&msg))
               .await;
            Err(())
         },
         Err(RefreshError::Transient(msg)) => {
            tracing::warn!("account {} refresh failed transiently: {msg}", slot.display);
            self.cool(slot, 30, "refresh failure").await;
            Err(())
         },
      }
   }

   /// A subscription bought or lapsed after login reaches the account only
   /// through a refresh, since nothing else rereads the plan.
   async fn note_plan(&self, slot: &Slot, tokens: &TokenSet) {
      let plan = match self.provider {
         Provider::OpenAi => tokens
            .id_token
            .as_deref()
            .and_then(|id_token| jwt::parse_id_token(id_token).ok()?.plan_type),
         Provider::Anthropic => anthropic::subscription_tier(&tokens.access_token).await,
         Provider::Copilot => tokens
            .access_token
            .split(';')
            .find_map(|field| field.strip_prefix("sku="))
            .map(str::to_owned),
         Provider::Gemini
         | Provider::Glm
         | Provider::DeepSeek
         | Provider::Experiential
         | Provider::OpenRouter
         | Provider::Radiance
         | Provider::Zen => None,
      };
      let Some(plan) = plan.filter(|plan| slot.plan.as_ref() != Some(plan)) else {
         return;
      };
      if let Err(err) = self
         .db
         .set_account(slot.id, AccountField::PlanType(plan))
         .await
      {
         tracing::warn!("persisting refreshed plan for {}: {err}", slot.display);
      }
   }

   pub async fn cool(&self, slot: &Slot, secs: i64, why: &str) {
      let now = clock::unix_now();
      let until = now + secs;
      let persist = {
         let mut state = slot.state.lock().await;
         let extend = match state.status {
            Status::Cooldown { until: current } => current < until,
            Status::Active => true,
            Status::Disabled => false,
         };
         // Requests already in flight when the bench starts report the same
         // refusal, and counting each one took glm2 from 60s to 3600s in 200ms.
         if state.status != Status::Disabled && state.status.cooling(now).is_none() {
            state.consecutive_fails += 1;
         }
         extend.then(|| {
            state.status = Status::Cooldown { until };
            until
         })
      };
      tracing::warn!("account {} cooling down {secs}s ({why})", slot.display);
      if let Some(cooldown_until) = persist {
         let _ = self.db.cas_account_cooldown(slot.id, cooldown_until).await;
      }
   }

   /// Backoff for a 429: the reported retry-after when present, else
   /// exponential, clamped to the given ceiling.
   /// `base` is the first backoff to use when the provider names no
   /// retry-after, and it doubles from there.
   pub async fn cool_rate_limited(
      &self,
      slot: &Slot,
      retry_after: Option<i64>,
      max: i64,
      base: i64,
   ) {
      let fails = slot.state.lock().await.consecutive_fails;
      let secs = retry_after
         .unwrap_or_else(|| base.saturating_mul(1 << fails.min(6)))
         .clamp(base.min(30), max);
      self.cool(slot, secs, "rate limited").await;
   }

   pub async fn cool_model(&self, slot: &Slot, model: &str, secs: i64) {
      let until = clock::unix_now() + secs;
      slot
         .state
         .lock()
         .await
         .model_cooldowns
         .insert(model.to_owned(), until);
      tracing::warn!(
         "account {} cooling down {model} for {secs}s (model rate limited)",
         slot.display
      );
   }

   pub async fn model_cooling(&self, slot: &Slot, model: &str) -> bool {
      let now = clock::unix_now();
      let mut state = slot.state.lock().await;
      state.model_cooldowns.retain(|_, until| *until > now);
      state.model_cooldowns.contains_key(model)
   }

   pub async fn cool_failure(&self, slot: &Slot, why: &str) {
      let fails = slot.state.lock().await.consecutive_fails;
      let secs = 15_i64.saturating_mul(1 << fails.min(6)).min(900);
      self.cool(slot, secs, why).await;
   }

   /// Seconds until this one slot is claimable, 0 when it already is.
   pub async fn cooldown_left(&self, slot: &Slot) -> i64 {
      let now = clock::unix_now();
      let status = slot.state.lock().await.status;
      status.cooling(now).map_or(0, |until| until - now)
   }

   pub async fn min_cooldown(&self) -> i64 {
      let now = clock::unix_now();
      let mut min = i64::MAX;
      for slot in &self.list().await {
         let state = slot.state.lock().await;
         if let Status::Cooldown { until } = state.status {
            min = min.min(until - now);
         }
      }
      if min == i64::MAX { 30 } else { min.max(1) }
   }

   pub async fn by_id(&self, id: i64) -> Option<Arc<Slot>> {
      self
         .inner
         .read()
         .await
         .iter()
         .find(|slot| slot.id == id)
         .cloned()
   }
}

/// Rendezvous score for a session against a slot. Ordering by it keeps a
/// conversation on one account, which is what lets an upstream prompt cache
/// keep hitting instead of paying for the whole prefix again.
pub fn rendezvous_score(session: &str, id: i64) -> u64 {
   let mut hasher = hmac_sha256::Hash::new();
   hasher.update(session.as_bytes());
   hasher.update(id.to_le_bytes());
   u64::from_le_bytes(hasher.finalize()[..8].try_into().unwrap())
}

fn display_for(account: &Account) -> String {
   account
      .label
      .clone()
      .or_else(|| account.email.clone())
      .unwrap_or_else(|| format!("account#{}", account.id))
}

fn slot_matches(slot: &Slot, account: &Account) -> bool {
   (
      slot.trusted,
      slot.reserved,
      slot.egress,
      &slot.plan,
      &slot.display,
      &slot.http_referer,
      &slot.cloudcode,
      &slot.allowed_users,
   ) == (
      account.trusted,
      account.reserved,
      account.egress,
      &account.plan_type,
      &display_for(account),
      &account.http_referer,
      &account.cloudcode,
      &account.allowed_users,
   )
}

/// A fresh slot carrying the previous one's cooldown, tokens and quota sample.
fn reslot(account: Account, prev: &Slot) -> Slot {
   Slot {
      credentials: Arc::clone(&prev.credentials),
      catalog_refresh: Arc::clone(&prev.catalog_refresh),
      state: Arc::clone(&prev.state),
      ..slot_from_account(account)
   }
}

fn slot_from_account(account: Account) -> Slot {
   let display = display_for(&account);
   let now = clock::unix_now();
   let status = match account.status {
      AccountStatus::Disabled => Status::Disabled,
      AccountStatus::Cooldown if account.cooldown_until.unwrap_or(0) > now => Status::Cooldown {
         until: account.cooldown_until.unwrap_or(0),
      },
      AccountStatus::Active | AccountStatus::Cooldown => Status::Active,
   };
   Slot {
      id: account.id,
      provider_account_id: account.provider_account_id,
      trusted: account.trusted,
      reserved: account.reserved,
      egress: account.egress,
      allowed_users: account.allowed_users,
      auth_mode: account.auth_mode,
      plan: account.plan_type,
      http_referer: account.http_referer,
      cloudcode: account.cloudcode,
      display,
      credentials: Arc::new(Mutex::new(Credentials {
         access_token: account.access_token,
         refresh_token: account.refresh_token,
         expires_at: account.access_expires_at,
      })),
      catalog_refresh: Arc::new(Mutex::new(())),
      state: Arc::new(Mutex::new(SlotState {
         status,
         turn_state: account.turn_state.as_deref().and_then(TurnState::parse),
         ..SlotState::default()
      })),
   }
}

#[cfg(test)]
fn test_slot(id: i64, trusted: bool, provider: Provider) -> Slot {
   Slot {
      id,
      provider_account_id: format!("acct-{id}"),
      display: format!("a{id}"),
      trusted,
      reserved: false,
      egress: false,
      allowed_users: Vec::new(),
      auth_mode: match provider {
         Provider::OpenAi | Provider::Anthropic | Provider::Copilot => AuthMode::OAuth,
         Provider::Gemini
         | Provider::Glm
         | Provider::DeepSeek
         | Provider::Zen
         | Provider::Experiential
         | Provider::OpenRouter
         | Provider::Radiance => AuthMode::ApiKey,
      },
      plan: None,
      http_referer: None,
      cloudcode: None,
      credentials: Arc::new(Mutex::new(Credentials {
         access_token: "at".into(),
         refresh_token: "rt".into(),
         expires_at: None,
      })),
      catalog_refresh: Arc::new(Mutex::new(())),
      state: Arc::new(Mutex::new(SlotState::default())),
   }
}

#[cfg(test)]
pub fn test_slots(db: Db, provider: Provider, ids: &[(i64, bool)]) -> Slots {
   Slots {
      provider,
      inner: RwLock::new(
         ids.iter()
            .map(|&(id, trusted)| Arc::new(test_slot(id, trusted, provider)))
            .collect(),
      ),
      db,
      reload_gate: Mutex::new(()),
   }
}

#[cfg(test)]
mod allowlist_tests {
   use super::*;

   fn slot(allowed: &[&str]) -> Slot {
      Slot {
         allowed_users: allowed.iter().map(|user| (*user).to_owned()).collect(),
         ..test_slot(1, false, Provider::OpenAi)
      }
   }

   #[test]
   fn a_named_allowlist_hides_the_account_from_everyone_else() {
      assert!(slot(&[]).serves("goth"));
      assert!(slot(&[]).serves(""));
      assert!(slot(&["amaan", "fox"]).serves("amaan"));
      assert!(slot(&["amaan", "fox"]).serves("fox"));
      assert!(!slot(&["amaan", "fox"]).serves("goth"));
      assert!(!slot(&["amaan", "fox"]).serves(""));
   }
}

#[cfg(test)]
mod band_tests {
   use super::*;

   fn usage(windows: &[(&str, f64, i64)], now: i64) -> AccountUsage {
      AccountUsage {
         windows: windows
            .iter()
            .map(|&(name, utilization, resets_in)| UsageWindow {
               name: name.to_owned(),
               utilization,
               resets_at: Some(now + resets_in),
            })
            .collect(),
         ..AccountUsage::default()
      }
   }

   #[test]
   fn expiring_headroom_outranks_larger_headroom_with_time_to_spare() {
      let now = 1_000_000;
      let hour = 3600;
      let expiring = usage(&[("7d", 0.69_f64, 8_i64 * hour)], now);
      let roomy = usage(&[("7d", 0.04_f64, 131_i64 * hour)], now);
      assert!(expiring.band(0.9, now) < roomy.band(0.9, now));
   }

   #[test]
   fn an_account_burning_faster_than_its_window_falls_behind() {
      let now = 1_000_000;
      let hour = 3600;
      assert_eq!(
         usage(&[("7d", 0.80_f64, 37_i64 * hour)], now).band(0.9_f64, now),
         Band::Behind
      );
   }

   /// Ranking follows the weekly window, not whichever is tighter.
   #[test]
   fn the_longest_window_decides() {
      let now = 1_000_000;
      let hour = 3600;
      let usage_data = usage(
         &[
            ("7d", 0.10_f64, 100_i64 * hour),
            ("5h", 0.85_f64, 4_i64 * hour),
         ],
         now,
      );
      assert_eq!(usage_data.band(0.9_f64, now), Band::Steady);
   }

   #[test]
   fn a_window_about_to_reset_does_not_score_infinitely() {
      let now = 1_000_000;
      let usage_data = usage(&[("7d", 0.99_f64, 1_i64)], now);
      assert!(usage_data.slack(now).unwrap().is_finite());
   }

   #[test]
   fn usage_without_a_reset_time_keeps_the_old_behaviour() {
      let now = 1_000_000;
      let mut usage_data = usage(&[("7d", 0.5_f64, 3600_i64)], now);
      usage_data.windows[0].resets_at = None;
      assert_eq!(usage_data.band(0.9_f64, now), Band::Steady);
   }
}

#[cfg(test)]
mod concurrency_tests {
   use super::*;
   use crate::db::accounts::NewAccount;
   use crate::oauth::TokenSet;
   use std::env;
   use std::time::Duration;
   use tokio::time::timeout;

   async fn slots() -> (Db, Slots) {
      let db = Db::open(&env::temp_dir().join(format!("slop-slots-{}.db", uuid::Uuid::new_v4())))
         .unwrap();
      db.upsert_account(NewAccount {
         provider: Provider::OpenAi,
         id: "one",
         email: None,
         label: None,
         plan: None,
         tokens: &TokenSet {
            access_token: "at".into(),
            refresh_token: "rt".into(),
            id_token: None,
            expires_at: None,
         },
         auth_mode: AuthMode::OAuth,
         cloudcode: None,
      })
      .await
      .unwrap();
      let slots = Slots::load(db.clone(), Provider::OpenAi).await.unwrap();
      (db, slots)
   }

   #[tokio::test]
   async fn selection_and_snapshots_do_not_wait_for_refresh() {
      let (_, slots) = slots().await;
      let slot = slots.list().await.remove(0);
      let refreshing = slot.credentials.lock().await;
      let result = timeout(Duration::from_secs(1), async {
         assert!(slots.try_claim(&slot).await);
         assert_eq!(slots.band(&slot, 0.9).await, Band::Steady);
         assert_eq!(slots.snapshot().await.len(), 1);
         assert_eq!(slots.list().await.len(), 1);
      })
      .await;
      drop(refreshing);
      result.unwrap();
   }

   #[tokio::test]
   async fn metadata_reload_keeps_in_flight_runtime_updates() {
      let (db, slots) = slots().await;
      let old = slots.list().await.remove(0);
      db.set_account(old.id, AccountField::Trusted(true))
         .await
         .unwrap();
      slots.reload().await.unwrap();
      let current = slots.list().await.remove(0);
      assert!(current.trusted);
      assert!(Arc::ptr_eq(&old.state, &current.state));
      assert!(Arc::ptr_eq(&old.credentials, &current.credentials));
      slots.cool(&old, 60, "test").await;
      assert!(!slots.try_claim(&current).await);
      assert_eq!(slots.snapshot().await[0].consecutive_fails, 1);
   }
}

#[cfg(test)]
mod idle_window_tests {
   use super::*;

   /// But a short window past the soft limit is still benched, since the next
   /// request would be refused outright.
   #[test]
   fn a_full_short_window_is_still_spent() {
      let now = 1_000_000;
      let hour = 3600;
      let usage_data = AccountUsage {
         windows: vec![
            UsageWindow {
               name: "5h".into(),
               utilization: 0.95,
               resets_at: Some(now + 4 * hour),
            },
            UsageWindow {
               name: "7d".into(),
               utilization: 0.10,
               resets_at: Some(now + 100 * hour),
            },
         ],
         ..AccountUsage::default()
      };
      assert_eq!(usage_data.band(0.9, now), Band::Spent);
   }
}
