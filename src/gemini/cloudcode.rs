use std::collections::BTreeMap;
use std::mem;

use axum::body::Bytes;
use axum::http;
use futures_util::{StreamExt as _, stream};
use reqwest::header::{CONTENT_LENGTH, CONTENT_TYPE, USER_AGENT};
use rusqlite::types::{FromSql, FromSqlError, FromSqlResult, ToSql, ToSqlOutput, ValueRef};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::gemini::client::{GeminiClient, GeminiResponse};
use crate::gemini::native;
use crate::gemini::types::ListedModel;
use crate::pool::gemini::Call;
use crate::translate::bridge::BridgeProtocol;
use crate::upstream::{Classify, SendError, classify, json};

const GEMINI_CLI_VERSION: &str = "0.72.0";
/// Cloud Code refuses newer models to Antigravity builds below 2.23.0, and
/// the changelist has to belong to the same release as the version.
const ANTIGRAVITY_USER_AGENT: &str =
   "antigravity/hub/2.37.0 (aidev_client; os_type=darwin; arch=arm64; cl=1033035865)";

const RULES: Classify = Classify {
   pass: |status| !matches!(status, 401 | 403 | 429 | 500..=599),
   ..Classify::STRICT
};

/// Which Google client an account signed in through. A refresh token only
/// works with the client id that minted it, and each client has its own
/// Cloud Code host and quota.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, pound::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum GoogleClient {
   Antigravity,
   GeminiCli,
}

impl GoogleClient {
   pub const fn base(self) -> &'static str {
      match self {
         Self::Antigravity => "https://daily-cloudcode-pa.googleapis.com/v1internal",
         Self::GeminiCli => "https://cloudcode-pa.googleapis.com/v1internal",
      }
   }

   pub fn user_agent(self, model: &str) -> String {
      match self {
         Self::Antigravity => ANTIGRAVITY_USER_AGENT.to_owned(),
         Self::GeminiCli => {
            format!("GeminiCLI/{GEMINI_CLI_VERSION}/{model} (linux; x64; terminal)")
         },
      }
   }
}

/// A Google login's standing with Cloud Code, which serves it only inside the
/// project it was onboarded to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloudCode {
   pub client: GoogleClient,
   pub project: String,
}

impl FromSql for CloudCode {
   fn column_result(value: ValueRef<'_>) -> FromSqlResult<Self> {
      serde_json::from_str(value.as_str()?).map_err(|err| FromSqlError::Other(err.into()))
   }
}

impl ToSql for CloudCode {
   fn to_sql(&self) -> rusqlite::Result<ToSqlOutput<'_>> {
      serde_json::to_string(self)
         .map(ToSqlOutput::from)
         .map_err(|err| rusqlite::Error::ToSqlConversionFailure(err.into()))
   }
}

/// Field order follows the Antigravity client, which Google may fingerprint.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct AntigravityEnvelope<'a> {
   project: &'a str,
   request_id: String,
   request: Map<String, Value>,
   model: &'a str,
   user_agent: &'static str,
   request_type: &'static str,
   user_prompt_id: String,
}

#[derive(Serialize)]
struct GeminiCliEnvelope<'a> {
   model: &'a str,
   project: &'a str,
   user_prompt_id: String,
   request: Map<String, Value>,
}

#[derive(Deserialize)]
struct Wrapped<'a> {
   #[serde(borrow)]
   response: &'a RawValue,
}

#[derive(Serialize)]
struct ModelsRequest<'a> {
   project: &'a str,
}

#[derive(Deserialize)]
struct AvailableModels {
   #[serde(default)]
   models: BTreeMap<String, AvailableModel>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AvailableModel {
   #[serde(default)]
   disabled: bool,
   max_tokens: Option<i64>,
}

#[derive(Deserialize)]
struct ErrorBody {
   error: ErrorDetail,
}

#[derive(Deserialize)]
struct ErrorDetail {
   #[serde(default)]
   details: Vec<ErrorItem>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ErrorItem {
   reason: Option<String>,
   retry_delay: Option<String>,
   #[serde(default)]
   metadata: ErrorMetadata,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct ErrorMetadata {
   quota_reset_delay: Option<String>,
}

impl GeminiClient {
   /// A Google login is served by Cloud Code, which takes the native request
   /// inside an envelope naming the project and wraps every reply in
   /// `response`. The reply is unwrapped here so the rest of the relay sees
   /// plain Gemini frames.
   pub async fn cloud_code(
      &self,
      token: &str,
      account: &CloudCode,
      session: &str,
      call: &Call,
   ) -> Result<GeminiResponse, SendError> {
      let (model, streaming, mut request) = match *call {
         Call::OpenAi(ref body) => {
            let translated =
               native::request(body).map_err(|err| SendError::BadRequest(err.to_string()))?;
            let Ok(Value::Object(request)) = serde_json::to_value(&translated.body) else {
               return Err(SendError::BadRequest("request is not an object".into()));
            };
            (translated.model, translated.streaming, request)
         },
         Call::Native {
            ref model,
            ref action,
            ref body,
            ..
         } => {
            let request = serde_json::from_slice::<Map<String, Value>>(body)
               .map_err(|err| SendError::BadRequest(err.to_string()))?;
            (model.clone(), action == "streamGenerateContent", request)
         },
      };

      let session_id = Uuid::from_bytes(
         hmac_sha256::Hash::hash(session.as_bytes())[..16]
            .try_into()
            .expect("16 bytes"),
      )
      .to_string();
      let envelope = match account.client {
         GoogleClient::Antigravity => {
            request
               .entry("sessionId")
               .or_insert(Value::String(session_id));
            serde_json::to_vec(&AntigravityEnvelope {
               project: &account.project,
               request_id: format!("agent/{}", Uuid::new_v4()),
               request,
               model: &model,
               user_agent: "antigravity",
               request_type: "agent",
               user_prompt_id: Uuid::new_v4().to_string(),
            })
         },
         GoogleClient::GeminiCli => {
            request
               .entry("session_id")
               .or_insert(Value::String(session_id));
            serde_json::to_vec(&GeminiCliEnvelope {
               model: &model,
               project: &account.project,
               user_prompt_id: Uuid::new_v4().to_string(),
               request,
            })
         },
      }
      .map_err(|err| SendError::BadRequest(err.to_string()))?;

      let url = if streaming {
         format!("{}:streamGenerateContent?alt=sse", account.client.base())
      } else {
         format!("{}:generateContent", account.client.base())
      };
      let user_agent = account.client.user_agent(&model);
      let envelope = Bytes::from(envelope);
      let resp = self
         .egresses()
         .send(|http| {
            http
               .post(&url)
               .bearer_auth(token)
               .header(USER_AGENT, &user_agent)
               .header(CONTENT_TYPE, "application/json")
               .body(envelope.clone())
               .send()
         })
         .await?;
      let response = match classify(resp, RULES).await {
         Ok(response) => response,
         Err(SendError::RateLimited { body, .. }) => return Err(rate_limited(body)),
         Err(err) => return Err(err),
      };
      Ok(GeminiResponse {
         response: unwrapped(response, streaming).await?,
         protocol: BridgeProtocol::GeminiNative,
      })
   }

   /// Antigravity lists what the account may call. Gemini CLI has no
   /// listing, so its accounts leave the catalog to another slot.
   pub async fn cloud_code_models(
      &self,
      token: &str,
      account: &CloudCode,
   ) -> Result<Vec<ListedModel>, SendError> {
      if account.client == GoogleClient::GeminiCli {
         return Err(SendError::BadRequest(
            "gemini cli accounts list no models".into(),
         ));
      }
      let url = format!("{}:fetchAvailableModels", account.client.base());
      let body = ModelsRequest {
         project: &account.project,
      };
      let resp = self
         .egresses()
         .send(|http| {
            http
               .post(&url)
               .bearer_auth(token)
               .header(USER_AGENT, ANTIGRAVITY_USER_AGENT)
               .json(&body)
               .send()
         })
         .await?;
      let listed: AvailableModels = json(resp, Classify::STRICT).await?;
      Ok(listed
         .models
         .into_iter()
         .filter(|&(_, ref model)| !model.disabled)
         .map(|(id, model)| ListedModel {
            id,
            context_window: model.max_tokens,
         })
         .collect())
   }
}

/// Cloud Code names its wait in the error details rather than a header. A
/// quota that ran out is scoped to the model, a burst limit to the account.
fn rate_limited(body: String) -> SendError {
   let details = serde_json::from_str::<ErrorBody>(&body)
      .map(|parsed| parsed.error.details)
      .unwrap_or_default();
   let exhausted = details
      .iter()
      .any(|item| item.reason.as_deref() == Some("QUOTA_EXHAUSTED"));
   let retry_after = details
      .iter()
      .filter_map(|item| {
         item
            .metadata
            .quota_reset_delay
            .as_deref()
            .or(item.retry_delay.as_deref())
      })
      .find_map(duration_secs);
   if exhausted {
      SendError::ModelLimited { retry_after, body }
   } else {
      SendError::RateLimited { retry_after, body }
   }
}

/// Google writes delays as Go durations, like `0.479s` or `3h21m5.1s`.
fn duration_secs(text: &str) -> Option<i64> {
   let numeric = |letter: char| letter.is_ascii_digit() || letter == '.';
   let mut total = 0.0_f64;
   let mut rest = text.trim();
   while !rest.is_empty() {
      let (number, tail) =
         rest.split_at(rest.find(|letter| !numeric(letter)).unwrap_or(rest.len()));
      let (unit, remainder) = tail.split_at(tail.find(numeric).unwrap_or(tail.len()));
      let scale = match unit {
         "h" => 3_600.0_f64,
         "m" => 60.0_f64,
         "s" => 1.0_f64,
         "ms" => 0.001_f64,
         _ => return None,
      };
      total = number.parse::<f64>().ok()?.mul_add(scale, total);
      rest = remainder;
   }
   Some((total.ceil() as i64).max(1))
}

/// Strips the `response` wrapper from every frame. An error body is left as
/// sent, and so is any line that is not a wrapped frame, so a cutoff Google
/// appends after the frames still reaches the scanner that looks for it.
async fn unwrapped(
   response: reqwest::Response,
   streaming: bool,
) -> Result<reqwest::Response, SendError> {
   if !response.status().is_success() {
      return Ok(response);
   }

   let mut head = http::Response::new(());
   *head.status_mut() = response.status();
   *head.headers_mut() = response.headers().clone();
   head.headers_mut().remove(CONTENT_LENGTH);
   let body = if streaming {
      let frames = stream::unfold(
         (response.bytes_stream(), Unwrap::default(), false),
         |(mut upstream, mut unwrap, done)| async move {
            if done {
               return None;
            }
            match upstream.next().await {
               Some(Ok(bytes)) => Some((Ok(unwrap.feed(&bytes)), (upstream, unwrap, false))),
               Some(Err(err)) => Some((Err(err), (upstream, unwrap, true))),
               None => Some((Ok(unwrap.finish()), (upstream, unwrap, true))),
            }
         },
      );
      reqwest::Body::wrap_stream(frames)
   } else {
      let bytes = response.bytes().await?;
      let inner = serde_json::from_slice::<Wrapped<'_>>(&bytes)
         .map(|wrapped| Bytes::copy_from_slice(wrapped.response.get().as_bytes()));
      reqwest::Body::from(inner.unwrap_or(bytes))
   };
   let (parts, ()) = head.into_parts();
   Ok(http::Response::from_parts(parts, body).into())
}

#[derive(Default)]
struct Unwrap {
   pending: Vec<u8>,
}

impl Unwrap {
   fn feed(&mut self, bytes: &[u8]) -> Bytes {
      self.pending.extend_from_slice(bytes);
      let mut out = Vec::new();
      while let Some(newline) = self.pending.iter().position(|byte| *byte == b'\n') {
         let line = self.pending.drain(..=newline).collect::<Vec<u8>>();
         let line = line.strip_suffix(b"\n").unwrap_or(&line);
         let line = line.strip_suffix(b"\r").unwrap_or(line);
         Self::line(line, &mut out);
      }
      Bytes::from(out)
   }

   fn finish(&mut self) -> Bytes {
      let rest = mem::take(&mut self.pending);
      let mut out = Vec::new();
      if !rest.is_empty() {
         Self::line(&rest, &mut out);
      }
      Bytes::from(out)
   }

   fn line(line: &[u8], out: &mut Vec<u8>) {
      if line.is_empty() {
         return;
      }
      let unwrapped = line
         .strip_prefix(b"data:")
         .map(|data| data.strip_prefix(b" ").unwrap_or(data))
         .and_then(|data| serde_json::from_slice::<Wrapped<'_>>(data).ok());
      if let Some(wrapped) = unwrapped {
         out.extend_from_slice(b"data: ");
         out.extend_from_slice(wrapped.response.get().as_bytes());
         out.extend_from_slice(b"\r\n\r\n");
      } else {
         out.extend_from_slice(line);
         out.push(b'\n');
      }
   }
}
