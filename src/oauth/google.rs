use std::io;
use std::time::{Duration, Instant};

use misstep::{Result, ResultExt as _, bail, report};
use pound::ArgValue as _;
use reqwest::Url;
use reqwest::header::USER_AGENT;
use serde::{Deserialize, Serialize};
use tokio::time;

use crate::db::Db;
use crate::db::accounts::NewAccount;
use crate::gemini::cloudcode::{CloudCode, GoogleClient};
use crate::oauth::refresh::{RefreshError, TokenResponse};
use crate::oauth::{TokenSet, http, ok_json};
use crate::provider::{AuthMode, Provider};

const AUTHORIZE_URL: &str = "https://accounts.google.com/o/oauth2/v2/auth";
const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const USERINFO_URL: &str = "https://www.googleapis.com/oauth2/v2/userinfo";
const ONBOARD_TIMEOUT: Duration = Duration::from_secs(90);

struct OAuthClient {
   id: &'static str,
   secret: &'static str,
   scopes: &'static [&'static str],
   redirect: &'static str,
}

/// Both are installed-app clients, whose secrets ship inside the public
/// Gemini CLI and Antigravity builds.
const fn oauth_client(client: GoogleClient) -> OAuthClient {
   match client {
      GoogleClient::Antigravity => OAuthClient {
         id: "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com",
         secret: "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",
         scopes: &[
            "https://www.googleapis.com/auth/cloud-platform",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/userinfo.profile",
            "https://www.googleapis.com/auth/aicode",
            "https://www.googleapis.com/auth/cclog",
            "https://www.googleapis.com/auth/experimentsandconfigs",
         ],
         redirect: "http://localhost:51121/oauth-callback",
      },
      GoogleClient::GeminiCli => OAuthClient {
         id: "681255809395-oo8ft2oprdrnp9e3aqf6av3hmdib135j.apps.googleusercontent.com",
         secret: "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",
         scopes: &[
            "https://www.googleapis.com/auth/cloud-platform",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/userinfo.profile",
         ],
         redirect: "https://codeassist.google.com/authcode",
      },
   }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Metadata {
   ide_type: &'static str,
   #[serde(skip_serializing_if = "Option::is_none")]
   platform: Option<&'static str>,
   #[serde(skip_serializing_if = "Option::is_none")]
   plugin_type: Option<&'static str>,
}

impl Metadata {
   const fn of(client: GoogleClient) -> Self {
      match client {
         GoogleClient::Antigravity => Self {
            ide_type: "ANTIGRAVITY",
            platform: None,
            plugin_type: None,
         },
         GoogleClient::GeminiCli => Self {
            ide_type: "IDE_UNSPECIFIED",
            platform: Some("PLATFORM_UNSPECIFIED"),
            plugin_type: Some("GEMINI"),
         },
      }
   }
}

#[derive(Serialize)]
struct LoadRequest {
   metadata: Metadata,
   #[serde(skip_serializing_if = "Option::is_none")]
   mode: Option<&'static str>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LoadResponse {
   current_tier: Option<Tier>,
   paid_tier: Option<Tier>,
   #[serde(default)]
   allowed_tiers: Vec<Tier>,
   cloudaicompanion_project: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Tier {
   id: Option<String>,
   #[serde(default)]
   is_default: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct OnboardRequest<'a> {
   tier_id: &'a str,
   metadata: Metadata,
}

#[derive(Deserialize)]
struct Operation {
   name: Option<String>,
   #[serde(default)]
   done: bool,
   response: Option<Onboarded>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Onboarded {
   cloudaicompanion_project: Option<ProjectRef>,
}

#[derive(Deserialize)]
struct ProjectRef {
   id: String,
}

#[derive(Deserialize)]
struct UserInfo {
   id: String,
   email: Option<String>,
}

#[derive(Deserialize)]
struct GrantError {
   error: String,
   error_description: Option<String>,
   error_subtype: Option<String>,
}

impl GrantError {
   /// A bare `invalid_grant` also comes back for transient faults, so it is
   /// terminal only when Google says the token itself is gone.
   fn terminal(&self) -> bool {
      match self.error.as_str() {
         "invalid_client"
         | "unauthorized_client"
         | "invalid_rapt"
         | "token_revoked"
         | "refresh_token_revoked"
         | "refresh_token_expired" => true,
         "invalid_grant" => {
            self.error_subtype.as_deref() == Some("invalid_rapt")
               || self.error_description.as_deref().is_some_and(|text| {
                  matches!(
                     text.trim_end_matches('.').to_ascii_lowercase().as_str(),
                     "token has been expired or revoked"
                        | "refresh token expired"
                        | "refresh token revoked"
                        | "refresh token has been revoked"
                  )
               })
         },
         _ => false,
      }
   }
}

pub async fn login(db: &Db, label: Option<String>, client: GoogleClient) -> Result<()> {
   let oauth = oauth_client(client);
   let mut raw = [0_u8; 32];
   getrandom::fill(&mut raw).context("reading the OS random source")?;
   let verifier = data_encoding::BASE64URL_NOPAD.encode(&raw);
   let challenge =
      data_encoding::BASE64URL_NOPAD.encode(&hmac_sha256::Hash::hash(verifier.as_bytes()));
   let state = data_encoding::HEXLOWER.encode(&hmac_sha256::Hash::hash(&raw)[..16]);

   let mut url = Url::parse(AUTHORIZE_URL).expect("static url");
   url.query_pairs_mut()
      .append_pair("client_id", oauth.id)
      .append_pair("redirect_uri", oauth.redirect)
      .append_pair("response_type", "code")
      .append_pair("scope", &oauth.scopes.join(" "))
      .append_pair("access_type", "offline")
      .append_pair("prompt", "consent")
      .append_pair("code_challenge", &challenge)
      .append_pair("code_challenge_method", "S256")
      .append_pair("state", &state);
   println!("To authorize, open this URL in a browser:\n\n    {url}\n");
   match client {
      GoogleClient::Antigravity => println!(
         "The browser then fails to load a localhost page. Paste that page's full URL from the address bar:"
      ),
      GoogleClient::GeminiCli => println!("then paste the code shown on the callback page:"),
   }

   let mut line = String::new();
   io::stdin()
      .read_line(&mut line)
      .context("reading authorization code")?;
   let code = pasted_code(line.trim(), &state)?;

   let exchanged = http()
      .post(TOKEN_URL)
      .form(&[
         ("grant_type", "authorization_code"),
         ("code", code.as_str()),
         ("client_id", oauth.id),
         ("client_secret", oauth.secret),
         ("redirect_uri", oauth.redirect),
         ("code_verifier", verifier.as_str()),
      ])
      .send()
      .await
      .context("token exchange request failed")?;
   let tokens = ok_json::<TokenResponse>(exchanged, "token exchange")
      .await?
      .into_token_set(None)
      .ok_or_else(|| report!("no refresh_token in token response"))?;

   let userinfo = http()
      .get(USERINFO_URL)
      .bearer_auth(&tokens.access_token)
      .send()
      .await
      .context("reading the google account")?;
   let user: UserInfo = ok_json(userinfo, "userinfo").await?;
   let (project, tier) = onboard(client, &tokens.access_token).await?;
   let cloudcode = CloudCode { client, project };

   let account_id = format!("{}:{}", client.as_str(), user.id);
   let id = db
      .upsert_account(NewAccount {
         provider: Provider::Gemini,
         id: &account_id,
         email: user.email.as_deref(),
         label: label.as_deref(),
         plan: tier.as_deref(),
         tokens: &tokens,
         auth_mode: AuthMode::OAuth,
         cloudcode: Some(&cloudcode),
      })
      .await?;
   println!(
      "logged in: gemini account {id} ({}, {}, project {}, tier {})",
      user.email.as_deref().unwrap_or("unknown email"),
      client.as_str(),
      cloudcode.project,
      tier.as_deref().unwrap_or("unknown"),
   );
   Ok(())
}

/// Antigravity's redirect lands on a localhost page nothing serves, so the
/// whole address bar comes back. Gemini CLI's page shows the bare code.
fn pasted_code(pasted: &str, state: &str) -> Result<String> {
   if pasted.is_empty() {
      bail!("no authorization code provided");
   }
   let Ok(url) = Url::parse(pasted) else {
      return Ok(pasted.to_owned());
   };
   let param = |name: &str| {
      url.query_pairs()
         .find(|&(ref key, _)| key == name)
         .map(|(_, value)| value.into_owned())
   };
   if let Some(error) = param("error") {
      bail!("google refused the login: {error}");
   }
   if param("state").is_some_and(|returned| returned != state) {
      bail!("state mismatch, paste the URL from this login");
   }
   param("code").ok_or_else(|| report!("the pasted URL holds no code"))
}

/// Cloud Code serves a login only inside a project, which a free account
/// gets by onboarding to its default tier.
async fn onboard(client: GoogleClient, token: &str) -> Result<(String, Option<String>)> {
   let base = client.base();
   let user_agent = client.user_agent("");
   let load = http()
      .post(format!("{base}:loadCodeAssist"))
      .bearer_auth(token)
      .header(USER_AGENT, &user_agent)
      .json(&LoadRequest {
         metadata: Metadata::of(client),
         mode: (client == GoogleClient::Antigravity).then_some("FULL_ELIGIBILITY_CHECK"),
      })
      .send()
      .await
      .context("loadCodeAssist request failed")?;
   let loaded: LoadResponse = ok_json(load, "loadCodeAssist").await?;
   let paid = loaded.paid_tier.and_then(|tier| tier.id);
   if let Some(current) = loaded.current_tier {
      let project = loaded.cloudaicompanion_project.ok_or_else(|| {
         report!("this account is onboarded without a managed project, which needs a GCP project")
      })?;
      return Ok((project, paid.or(current.id)));
   }

   let fallback = match client {
      GoogleClient::Antigravity => "free-tier",
      GoogleClient::GeminiCli => "legacy-tier",
   };
   let tier = loaded
      .allowed_tiers
      .into_iter()
      .find(|tier| tier.is_default)
      .and_then(|tier| tier.id)
      .unwrap_or_else(|| fallback.to_owned());
   let onboarding = http()
      .post(format!("{base}:onboardUser"))
      .bearer_auth(token)
      .header(USER_AGENT, &user_agent)
      .json(&OnboardRequest {
         tier_id: &tier,
         metadata: Metadata::of(client),
      })
      .send()
      .await
      .context("onboardUser request failed")?;
   let mut operation: Operation = ok_json(onboarding, "onboardUser").await?;
   let started = Instant::now();
   while !operation.done {
      let name = operation
         .name
         .as_deref()
         .ok_or_else(|| report!("onboardUser returned no operation to poll"))?;
      if started.elapsed() > ONBOARD_TIMEOUT {
         bail!(
            "onboarding did not finish within {}s",
            ONBOARD_TIMEOUT.as_secs()
         );
      }
      time::sleep(Duration::from_secs(2)).await;
      let poll = http()
         .get(format!("{base}/{name}"))
         .bearer_auth(token)
         .header(USER_AGENT, &user_agent)
         .send()
         .await
         .context("polling onboardUser")?;
      operation = ok_json(poll, "onboardUser poll").await?;
   }
   let project = operation
      .response
      .and_then(|onboarded| onboarded.cloudaicompanion_project)
      .map(|project| project.id)
      .ok_or_else(|| report!("onboarding finished without a project"))?;
   Ok((project, Some(tier)))
}

/// Google never rotates the refresh token, so the one held carries over.
pub async fn refresh(client: GoogleClient, refresh_token: &str) -> Result<TokenSet, RefreshError> {
   let oauth = oauth_client(client);
   let resp = http()
      .post(TOKEN_URL)
      .form(&[
         ("grant_type", "refresh_token"),
         ("client_id", oauth.id),
         ("client_secret", oauth.secret),
         ("refresh_token", refresh_token),
      ])
      .send()
      .await
      .map_err(|err| RefreshError::Transient(err.to_string()))?;
   let status = resp.status().as_u16();
   let body = resp
      .text()
      .await
      .map_err(|err| RefreshError::Transient(err.to_string()))?;
   if !(200..300).contains(&status) {
      let detail = format!("{status}: {body}");
      let dead = matches!(status, 400 | 401 | 403)
         && serde_json::from_str::<GrantError>(&body).is_ok_and(|grant| grant.terminal());
      return Err(if dead {
         RefreshError::Terminal(detail)
      } else {
         RefreshError::Transient(detail)
      });
   }
   serde_json::from_str::<TokenResponse>(&body)
      .map_err(|err| RefreshError::Transient(format!("bad token response: {err}")))?
      .into_token_set(Some(refresh_token))
      .ok_or_else(|| RefreshError::Transient("token response missing refresh_token".into()))
}
