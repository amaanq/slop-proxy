use std::time::Instant;

use axum::body::Bytes;
use axum::http::StatusCode;
use axum::response::Response;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::pool::Relay;
use crate::provider::Provider;
use crate::server::auth::AuthInfo;
use crate::server::chat::{ChatUsageScan, first_turn_key};
use crate::server::error::{Dialect, error_response};
use crate::server::facts::RequestFacts;
use crate::server::pipeline;
use crate::server::{AppState, log_rejected};
use crate::translate::chat::{ChatRequest, StreamOptions};
use crate::translate::model_map::ResolvedModel;

const DIALECT: Dialect = Dialect::OpenAi;

/// Radiance reads fields `ChatRequest` drops, such as `chat_template_kwargs`
/// and `top_k`, so the body goes upstream whole with only these rewritten.
#[derive(Deserialize, Serialize)]
struct Passthrough {
   model: String,
   #[serde(default, skip_serializing_if = "Option::is_none")]
   reasoning_effort: Option<String>,
   #[serde(default, skip_serializing_if = "Option::is_none")]
   stream: Option<bool>,
   #[serde(default, skip_serializing_if = "Option::is_none")]
   stream_options: Option<StreamOptions>,
   #[serde(flatten)]
   rest: Map<String, Value>,
}

pub async fn chat_completions(
   state: AppState,
   auth: AuthInfo,
   req: ChatRequest,
   body: &Bytes,
   resolved: ResolvedModel,
   facts: RequestFacts,
) -> Response {
   let started = Instant::now();
   let reject = |message: &str| {
      log_rejected(&state, &auth, "chat", &req.model);
      error_response(
         DIALECT,
         StatusCode::BAD_REQUEST,
         "invalid_request_error",
         message,
      )
   };
   let mut upstream = match serde_json::from_slice::<Passthrough>(body) {
      Ok(upstream) => upstream,
      Err(err) => return reject(&err.to_string()),
   };
   let streaming = upstream.stream.unwrap_or(false);
   upstream.model.clone_from(&resolved.model);
   upstream.reasoning_effort = upstream.reasoning_effort.or(resolved.effort);
   if streaming {
      upstream.stream_options = Some(StreamOptions {
         include_usage: true,
      });
   }
   let encoded = match serde_json::to_vec(&upstream) {
      Ok(bytes) => Bytes::from(bytes),
      Err(err) => return reject(&err.to_string()),
   };

   let mut record = pipeline::record(
      &auth,
      "chat",
      Provider::Radiance,
      req.model,
      resolved.model,
      facts,
   );
   record.session_key = first_turn_key(&auth.user, req.messages.first());
   record.effort = upstream.reasoning_effort.unwrap_or_default();
   let served = state
      .pools
      .radiance
      .execute(
         auth.route(&record.session_key, &record.upstream_model),
         Relay {
            path: "/v1/chat/completions",
            body: encoded,
         },
      )
      .await;
   pipeline::forward(
      state,
      record,
      served,
      Vec::new(),
      started,
      streaming,
      |capture| ChatUsageScan::new(capture, Provider::Radiance),
   )
   .await
}
