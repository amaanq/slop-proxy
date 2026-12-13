use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;

use crate::translate::chat::ChatRequest;

use crate::codex::models::{ModelInfo, ModelsResponse};
use crate::gemini::client::{GeminiClient, GeminiResponse};
use crate::gemini::types::ListedModel;
use crate::pool::{AuthPolicy, Backend, Cooldown, Pool, Route, Slot};
use crate::provider::Provider;
use crate::translate::bridge::BridgeProtocol;
use crate::upstream::SendError;

/// What to send upstream. A caller already speaking the native dialect skips
/// the translation entirely, but shares the retry and cooldown policy.
#[derive(Clone)]
pub enum Call {
   OpenAi(Box<ChatRequest>),
   Native {
      model: String,
      action: String,
      query: Option<String>,
      body: Bytes,
   },
}

/// Google answers a 429 with no retry-after and refills a token bucket rather
/// than clearing a window, so the wait is measured: exhausting one key and
/// probing it back took 20s, 27s and 37s.
const RATE_LIMIT_COOLDOWN_SECS: i64 = 40;

/// Google caches per key, so a conversation that moves keys re-sends its whole
/// prefix as fresh input, which both re-bills it and spends more of the budget
/// that caused the failover. Cache hit rate is 84.6% here against 96.9% on
/// codex. Matching the cooldown means one wait covers exactly one backoff.
const STICKY_WAIT_SECS: i64 = RATE_LIMIT_COOLDOWN_SECS;

/// Session-sticky pool over Gemini accounts.
pub type GeminiPool = Pool<GeminiClient>;

impl Backend for GeminiClient {
   const PROVIDER: Provider = Provider::Gemini;
   const RATE_LIMIT: Cooldown = Cooldown {
      max: 3600,
      base: RATE_LIMIT_COOLDOWN_SECS,
   };
   const STICKY_WAIT_SECS: i64 = STICKY_WAIT_SECS;
   const ON_AUTH: AuthPolicy = AuthPolicy::RefreshOnce;
   type Request = Call;
   type Response = GeminiResponse;

   fn soft_limit(&self) -> f64 {
      self.soft_utilization_limit()
   }

   fn retry_budget(&self) -> Duration {
      Self::retry_budget_duration(self)
   }

   async fn send(
      &self,
      token: &str,
      slot: &Slot,
      route: Route<'_>,
      req: &Self::Request,
   ) -> Result<Self::Response, SendError> {
      if let Some(ref account) = slot.cloudcode {
         return self
            .cloud_code(token, account, route.session_key, req)
            .await;
      }
      match *req {
         Call::OpenAi(ref body) => {
            Self::post(self, token, slot.http_referer.as_deref(), body).await
         },
         Call::Native {
            ref model,
            ref action,
            ref query,
            ref body,
         } => Self::send_native(
            self,
            token,
            slot.http_referer.as_deref(),
            model,
            action,
            query.as_deref(),
            body,
         )
         .await
         .map(|response| GeminiResponse {
            response,
            protocol: BridgeProtocol::GeminiNative,
         }),
      }
   }
}

impl Pool<GeminiClient> {
   /// A cloud code login serves models no API key lists, so each account's
   /// listing is kept for routing and the union is what clients see.
   pub async fn models(&self) -> Option<Vec<ListedModel>> {
      let mut union = Option::<Vec<ListedModel>>::None;
      for slot in self.slots.list().await {
         if self.slots.is_disabled(&slot).await {
            continue;
         }

         let Ok(token) = self.slots.fresh_token(&slot, false).await else {
            continue;
         };
         let fetched = match slot.cloudcode {
            Some(ref account) => self.backend.cloud_code_models(&token, account).await,
            None => {
               self
                  .backend
                  .models(&token, slot.http_referer.as_deref())
                  .await
            },
         };
         let listed = match fetched {
            Ok(listed) => listed,
            Err(err) => {
               tracing::debug!("models for {}: {err}", slot.display);
               continue;
            },
         };

         let catalog = ModelsResponse {
            models: listed
               .iter()
               .map(|model| ModelInfo {
                  slug: model.id.clone(),
                  visibility: None,
                  supported_in_api: None,
                  context_window: model.context_window,
                  input_modalities: Vec::new(),
                  service_tiers: Vec::new(),
                  rest: BTreeMap::new(),
               })
               .collect(),
            rest: BTreeMap::new(),
         };
         self.slots.note_catalog(&slot, Arc::new(catalog)).await;

         let merged = union.get_or_insert_with(Vec::new);
         for model in listed {
            if !merged.iter().any(|seen| seen.id == model.id) {
               merged.push(model);
            }
         }
      }
      union
   }
}
