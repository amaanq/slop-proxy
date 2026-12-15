use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use ipnet::Ipv6Net;
use misstep::{Result, ResultExt as _};

use crate::cli::Cli;
use crate::provider::Provider;

pub const DEFAULT_INSTRUCTIONS: &str = "You are Codex, based on GPT-5. You are running as a coding agent on a user's computer. Answer the user's requests directly and concisely.";

#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default)]
pub struct Config {
   #[serde(rename = "db")]
   pub db_path: PathBuf,
   pub bind: String,
   /// Extra unauthenticated listener serving GET /metrics when set.
   pub metrics_bind: Option<String>,
   pub codex: CodexConfig,
   pub anthropic: AnthropicConfig,
   pub gemini: GeminiConfig,
   pub zen: ZenConfig,
   pub glm: RelayConfig,
   pub deepseek: RelayConfig,
   pub experiential: RelayConfig,
   pub openrouter: RelayConfig,
   pub radiance: RelayConfig,
   pub copilot: CopilotConfig,
   pub pricing: PricingConfig,
   pub models: ModelsConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct GeminiConfig {
   pub base_url: String,
   /// Sent on every upstream call. A key restricted to an HTTP origin needs
   /// `Referer` here, and some deployments key on `x-goog-api-client`.
   pub headers: BTreeMap<String, String>,
   pub soft_utilization_limit: f64,
   pub retry_budget_secs: u64,
   #[serde(flatten)]
   pub egress: EgressConfig,
}

impl Default for GeminiConfig {
   fn default() -> Self {
      Self {
         base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
         headers: BTreeMap::new(),
         soft_utilization_limit: 0.9,
         retry_budget_secs: 90,
         egress: EgressConfig::default(),
      }
   }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct PricingConfig {
   pub url: String,
}

impl Default for PricingConfig {
   fn default() -> Self {
      Self {
            url: "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json".into(),
        }
   }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct CopilotConfig {
   pub base_url: String,
   /// Fraction of a rolling window past which an account is ranked behind
   /// its peers, so sessions migrate before the window rejects them.
   pub soft_utilization_limit: f64,
}

impl Default for CopilotConfig {
   fn default() -> Self {
      Self {
         base_url: "https://api.githubcopilot.com".into(),
         soft_utilization_limit: 0.9,
      }
   }
}

/// Outbound proxies for one provider. Flattened into each provider's own
/// table, so the keys sit beside `base_url` rather than under a subtable.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default)]
pub struct EgressConfig {
   pub proxy_urls: Vec<String>,
   pub proxy_urls_file: Option<PathBuf>,
   /// Zen's free tier counts a whole /48 as one client, so each prefix here
   /// is one allowance and requests alternate between them.
   pub source_prefixes: Vec<Ipv6Net>,
   /// Proxies whose address the operator can replace, such as one per VPN
   /// tunnel. Tried after the source prefixes and before the proxy list.
   pub exits: Vec<ExitConfig>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct ExitConfig {
   pub proxy_url: String,
   /// Run through `/bin/sh -c` when zen throttles or flags this exit. Exits
   /// zero once the proxy serves from a new address.
   pub rotate_command: String,
}

impl EgressConfig {
   pub fn urls(&self) -> Result<Vec<String>> {
      let mut urls = self.proxy_urls.clone();
      if let Some(path) = self.proxy_urls_file.as_ref() {
         let contents = fs::read_to_string(path)
            .with_context(|| format!("reading proxy list {}", path.display()))?;
         urls.extend(
            contents
               .lines()
               .map(str::trim)
               .filter(|line| !line.is_empty() && !line.starts_with('#'))
               .map(str::to_owned),
         );
      }
      Ok(urls)
   }
}

/// Z.ai, `DeepSeek` and Experiential all relay verbatim and differ only in the
/// URL, which each client falls back to when `base_url` is unset.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(default)]
pub struct RelayConfig {
   pub base_url: Option<String>,
   #[serde(flatten)]
   pub egress: EgressConfig,
}

impl RelayConfig {
   pub fn base_url_or<'a>(&'a self, default: &'a str) -> &'a str {
      self
         .base_url
         .as_deref()
         .unwrap_or(default)
         .trim_end_matches('/')
   }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct ZenConfig {
   /// Tried in order, the next once every egress is throttled on the last.
   pub base_urls: Vec<String>,
   /// Where a stored key goes. `base_urls` bill a key against Console
   /// credits and ignore its Go subscription.
   pub go_base_url: String,
   /// Zen's own `/models` names ids and nothing else. models.dev publishes
   /// zen as its `opencode` provider, which is where opencode reads limits.
   pub models_dev_url: String,
   pub user_agent: String,
   #[serde(flatten)]
   pub egress: EgressConfig,
}

impl Default for ZenConfig {
   fn default() -> Self {
      Self {
         base_urls: vec![
            "https://opencode.ai/inference".into(),
            "https://dev.opencode.ai/inference".into(),
         ],
         go_base_url: "https://opencode.ai/inference/go".into(),
         models_dev_url: "https://models.dev/api.json".into(),
         user_agent: "opencode/latest/2.1.4/cli".into(),
         egress: EgressConfig::default(),
      }
   }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct AnthropicConfig {
   pub base_url: String,
   /// Anthropic's subscription terms cover use through Claude Code, so a
   /// request that does not come from it is refused rather than served from
   /// someone's Max seat.
   pub require_claude_code: bool,
   /// Fraction of a rolling window past which an account is ranked behind
   /// its peers, so sessions migrate before the window rejects them.
   pub soft_utilization_limit: f64,
   /// Proxies an account marked with `accounts egress` leaves through, so a
   /// paid key can be dialled from a chosen address while the pooled seats
   /// stay direct.
   #[serde(flatten)]
   pub egress: EgressConfig,
}

impl Default for AnthropicConfig {
   fn default() -> Self {
      Self {
         base_url: "https://api.anthropic.com".into(),
         require_claude_code: true,
         soft_utilization_limit: 0.9,
         egress: EgressConfig::default(),
      }
   }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct CodexConfig {
   pub base_url: String,
   pub originator: String,
   /// Pins the codex release sent in the `version` header, the
   /// `client_version` query and the user agent. Unset, the proxy follows
   /// codex's latest GitHub release.
   pub version: Option<String>,
   /// Base instructions sent in the `instructions` field of every request.
   pub instructions: Option<String>,
   pub instructions_file: Option<PathBuf>,
   pub forward_max_tokens: bool,
   /// Dials with the cleanest `x-codex-turn-state` an account has produced,
   /// and off means the caller's token always goes out.
   pub pin_turn_state: bool,
   /// Fraction of a rolling window past which an account is ranked behind
   /// its peers, so traffic moves before the window rejects it.
   pub soft_utilization_limit: f64,
   /// Statsig gates the desktop is told, by the name or hash it looks each
   /// up under.
   pub desktop_gates: BTreeMap<String, bool>,
}

impl Default for CodexConfig {
   fn default() -> Self {
      Self {
         base_url: "https://chatgpt.com/backend-api/codex".into(),
         originator: "codex_cli_rs".into(),
         version: None,
         instructions: None,
         instructions_file: None,
         forward_max_tokens: true,
         pin_turn_state: true,
         soft_utilization_limit: 0.9,
         desktop_gates: BTreeMap::new(),
      }
   }
}

impl CodexConfig {
   pub fn instructions(&self) -> String {
      if let Some(path) = self.instructions_file.as_ref()
         && let Ok(text) = fs::read_to_string(path)
      {
         return text;
      }
      self
         .instructions
         .clone()
         .unwrap_or_else(|| DEFAULT_INSTRUCTIONS.into())
   }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct ModelsConfig {
   pub default: String,
   pub default_effort: Option<String>,
   pub aliases: BTreeMap<String, ModelAlias>,
   pub known: Vec<String>,
   /// Model patterns relayed verbatim to the Anthropic backend instead of
   /// being translated for the codex one.
   pub anthropic_patterns: Vec<String>,
   /// Model patterns served by the Gemini backend.
   pub gemini_patterns: Vec<String>,
   /// Model patterns served by `OpenCode` Zen.
   pub zen_patterns: Vec<String>,
   /// Zen models answered on its messages endpoint instead of its responses
   /// one. Also routes to zen, so a name belongs in one list or the other.
   pub zen_messages_patterns: Vec<String>,
   /// Zen models answered on its chat completions endpoint, which are
   /// bridged both ways rather than relayed.
   pub zen_chat_patterns: Vec<String>,
   /// Model patterns served by Z.ai's anthropic-compatible endpoint.
   pub glm_patterns: Vec<String>,
   /// Model patterns served by `DeepSeek`'s anthropic-compatible endpoint.
   pub deepseek_patterns: Vec<String>,
   /// Model patterns relayed verbatim to the Experiential gateway over
   /// /v1/messages only. Empty by default, set to opt in.
   pub experiential_patterns: Vec<String>,
   /// Model patterns served by GitHub Copilot's chat-completions endpoint.
   /// Empty by default, set to opt in.
   pub copilot_patterns: Vec<String>,
   /// Model patterns relayed verbatim to `OpenRouter` over /v1/messages.
   pub openrouter_patterns: Vec<String>,
   /// Model patterns relayed verbatim to a radiance server over /v1/messages.
   /// An id the server lists routes there without one, so these only cover
   /// names asked for while it is down or before its first listing.
   pub radiance_patterns: Vec<String>,
   /// Model patterns refused on every surface, whichever backend serves them.
   pub blocked_patterns: Vec<String>,
}

impl Default for ModelsConfig {
   fn default() -> Self {
      Self {
         default: String::new(),
         default_effort: None,
         aliases: BTreeMap::new(),
         known: Vec::new(),
         anthropic_patterns: vec!["claude-*".into()],
         gemini_patterns: vec!["gemini-*".into()],
         zen_patterns: Vec::new(),
         zen_messages_patterns: Vec::new(),
         zen_chat_patterns: Vec::new(),
         glm_patterns: vec!["glm-*".into()],
         deepseek_patterns: vec!["deepseek-*".into()],
         experiential_patterns: Vec::new(),
         copilot_patterns: Vec::new(),
         openrouter_patterns: vec!["minimax/*".into()],
         radiance_patterns: Vec::new(),
         blocked_patterns: Vec::new(),
      }
   }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZenDialect {
   Responses,
   Messages,
   Chat,
}

impl ModelsConfig {
   pub fn blocked(&self, model: &str) -> bool {
      best_match(&self.blocked_patterns, model).is_some()
   }

   /// Which backend serves this model. The most specific pattern wins, and a
   /// tie goes to whichever backend is listed first here.
   pub fn route(&self, model: &str) -> Provider {
      self.matched(model).unwrap_or(Provider::OpenAi)
   }

   /// None when nothing claimed the name and codex took it as the default.
   pub fn matched(&self, model: &str) -> Option<Provider> {
      let mut best = Option::<(usize, Provider)>::None;
      for (provider, patterns) in self.sets() {
         let Some(score) = best_match(patterns, model) else {
            continue;
         };
         if best.is_none_or(|(seen, _)| score > seen) {
            best = Some((score, provider));
         }
      }
      best.map(|(_, provider)| provider)
   }

   const fn sets(&self) -> [(Provider, &Vec<String>); 11] {
      [
         (Provider::Anthropic, &self.anthropic_patterns),
         (Provider::Gemini, &self.gemini_patterns),
         (Provider::Zen, &self.zen_patterns),
         (Provider::Zen, &self.zen_messages_patterns),
         (Provider::Zen, &self.zen_chat_patterns),
         (Provider::Glm, &self.glm_patterns),
         (Provider::DeepSeek, &self.deepseek_patterns),
         (Provider::Experiential, &self.experiential_patterns),
         (Provider::Copilot, &self.copilot_patterns),
         (Provider::OpenRouter, &self.openrouter_patterns),
         (Provider::Radiance, &self.radiance_patterns),
      ]
   }

   /// Zen answers each model on exactly one endpoint and 500s on the other
   /// two. `union-alpha` takes `/messages`, the mimo family takes
   /// `/chat/completions`.
   pub fn zen_dialect(&self, model: &str) -> ZenDialect {
      // Listed least specific first so `max_by_key`, which keeps the last of
      // a tie, leaves a name in two lists on the responses endpoint.
      [
         (ZenDialect::Chat, best_match(&self.zen_chat_patterns, model)),
         (
            ZenDialect::Messages,
            best_match(&self.zen_messages_patterns, model),
         ),
         (ZenDialect::Responses, best_match(&self.zen_patterns, model)),
      ]
      .into_iter()
      .filter_map(|(dialect, score)| Some((dialect, score?)))
      .max_by_key(|&(_, score)| score)
      .map_or(ZenDialect::Responses, |(dialect, _)| dialect)
   }

   /// The name meant when a backend prefix was dropped, `fable-5-1` for
   /// `claude-fable-5-1`.
   pub fn suggest(&self, model: &str) -> Option<String> {
      self
         .sets()
         .into_iter()
         .flat_map(|(_, patterns)| patterns)
         .filter_map(|pattern| pattern.strip_suffix('*'))
         .filter(|prefix| !model.starts_with(*prefix))
         .find_map(|prefix| {
            let kept = (1..prefix.len())
               .rev()
               .filter(|pos| prefix.is_char_boundary(*pos))
               .find(|pos| {
                  prefix
                     .get(*pos..)
                     .is_some_and(|text| model.starts_with(text))
               })?;
            Some(format!("{}{model}", prefix.get(..kept).unwrap_or("")))
         })
   }
}

/// Matches `model` against a literal pattern or a `prefix*` glob, returning
/// the match specificity (prefix length; `usize::MAX` for an exact match).
pub fn pattern_specificity(pattern: &str, model: &str) -> Option<usize> {
   match pattern.strip_suffix('*') {
      Some(prefix) if model.starts_with(prefix) => Some(prefix.len()),
      None if model == pattern => Some(usize::MAX),
      Some(_) | None => None,
   }
}

fn best_match(patterns: &[String], model: &str) -> Option<usize> {
   patterns
      .iter()
      .filter_map(|pattern| pattern_specificity(pattern, model))
      .max()
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct ModelAlias {
   pub model: String,
   #[serde(default)]
   pub effort: Option<String>,
}

impl Config {
   pub fn load(args: &Cli) -> Result<Self> {
      let config_path = args
         .config
         .clone()
         .or_else(|| env::var("SLOP_CONFIG").ok().map(PathBuf::from))
         .unwrap_or_else(|| xdg_dir("XDG_CONFIG_HOME", ".config").join("slop-proxy/config.toml"));

      let mut cfg = if config_path.exists() {
         let raw = fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
         toml::from_str::<Self>(&raw)
            .with_context(|| format!("parsing {}", config_path.display()))?
      } else {
         Self::default()
      };

      if let Some(path) = args
         .db
         .clone()
         .or_else(|| env::var("SLOP_DB").ok().map(PathBuf::from))
      {
         cfg.db_path = path;
      }
      if cfg.db_path.as_os_str().is_empty() {
         cfg.db_path = xdg_dir("XDG_DATA_HOME", ".local/share").join("slop-proxy/slop.db");
      }
      if let Ok(bind) = env::var("SLOP_BIND") {
         cfg.bind = bind;
      }
      if cfg.bind.is_empty() {
         cfg.bind = "[::1]:8484".into();
      }
      Ok(cfg)
   }
}

fn xdg_dir(var: &str, fallback: &str) -> PathBuf {
   env::var(var)
      .ok()
      .filter(|value| !value.is_empty())
      .map_or_else(
         || {
            let home = env::var("HOME").unwrap_or_else(|_| ".".into());
            PathBuf::from(home).join(fallback)
         },
         PathBuf::from,
      )
}

#[cfg(test)]
mod route_tests {
   use super::*;
   use crate::translate::model_map;

   fn cfg() -> ModelsConfig {
      ModelsConfig {
         anthropic_patterns: vec!["claude-*".into()],
         gemini_patterns: vec!["gemini-*".into()],
         ..ModelsConfig::default()
      }
   }

   /// Claude models must never reach codex, so an alias that names no
   /// backend has to be claimed explicitly rather than falling through.
   #[test]
   fn a_bare_alias_falls_through_until_it_is_claimed() {
      assert_eq!(cfg().route("fable"), Provider::OpenAi);
      let claimed = ModelsConfig {
         anthropic_patterns: vec!["claude-*".into(), "fable*".into()],
         ..cfg()
      };
      assert_eq!(claimed.route("fable"), Provider::Anthropic);
   }

   #[test]
   fn the_longer_prefix_wins_over_a_broader_one() {
      let cfg = ModelsConfig {
         anthropic_patterns: vec!["gemini-*".into()],
         gemini_patterns: vec!["gemini-3-*".into()],
         ..cfg()
      };
      assert_eq!(cfg.route("gemini-3-pro"), Provider::Gemini);
      assert_eq!(cfg.route("gemini-2-flash"), Provider::Anthropic);
   }

   fn with_zen(zen: &[&str]) -> ModelsConfig {
      ModelsConfig {
         zen_patterns: zen.iter().map(ToString::to_string).collect(),
         ..cfg()
      }
   }

   /// The suffix is how a caller asks for an effort level, so it reaches
   /// `route()` attached to the model and must not decide the backend.
   #[test]
   fn an_effort_suffix_does_not_change_the_backend() {
      let cfg = with_zen(&["muse-spark-1.3-contributor-free"]);
      let resolve = |model: &str| model_map::resolve(&cfg, model).model;
      assert_eq!(
         cfg.route(&resolve("muse-spark-1.3-contributor-free:high")),
         Provider::Zen
      );
      assert_eq!(
         cfg.route(&resolve("gemini-3.8-flash:low")),
         Provider::Gemini
      );
   }

   /// Zen resells the other vendors under their own names, so a bare
   /// `claude-*` there would silently move subscription traffic off the Max
   /// seats. The longer prefix has to win for that split to be expressible.
   #[test]
   fn a_zen_pattern_only_takes_what_it_is_more_specific_about() {
      let cfg = with_zen(&["claude-haiku-*"]);
      assert_eq!(cfg.route("claude-haiku-4-5"), Provider::Zen);
      assert_eq!(cfg.route("claude-opus-5"), Provider::Anthropic);
      assert_eq!(
         with_zen(&["claude-*"]).route("claude-opus-5"),
         Provider::Anthropic
      );
   }

   #[test]
   fn experiential_names_beat_the_vendor_patterns() {
      let cfg = ModelsConfig {
         experiential_patterns: vec!["gpt-6-astra".into(), "claude-fable-5.1".into()],
         ..ModelsConfig::default()
      };
      assert!(ModelsConfig::default().experiential_patterns.is_empty());
      assert_eq!(
         ModelsConfig::default().route("gpt-6-astra"),
         Provider::OpenAi
      );
      assert_eq!(
         ModelsConfig::default().route("claude-fable-5.1"),
         Provider::Anthropic
      );
      assert_eq!(cfg.route("gpt-6-astra"), Provider::Experiential);
      assert_eq!(cfg.route("claude-fable-5.1"), Provider::Experiential);
      assert_eq!(cfg.route("claude-opus-5"), Provider::Anthropic);
      assert_eq!(cfg.route("gemini-2-flash"), Provider::Gemini);
   }
}

#[cfg(test)]
mod zen_tests {
   use super::*;

   #[test]
   fn proxy_urls_merge_inline_and_file_entries() {
      let path = env::temp_dir().join(format!("slop-proxies-{}", uuid::Uuid::new_v4()));
      fs::write(
         &path,
         " http://file-one.example:80\n\n# ignored\nhttp://file-two.example:80\n",
      )
      .unwrap();
      let config = EgressConfig {
         proxy_urls: vec!["http://inline.example:80".into()],
         proxy_urls_file: Some(path.clone()),
         ..EgressConfig::default()
      };

      assert_eq!(
         config.urls().unwrap(),
         [
            "http://inline.example:80",
            "http://file-one.example:80",
            "http://file-two.example:80",
         ]
      );
      fs::remove_file(path).unwrap();
   }
}

#[cfg(test)]
mod suggest_tests {
   use super::*;

   #[test]
   fn only_a_dropped_prefix_earns_a_suggestion() {
      let cfg = ModelsConfig {
         anthropic_patterns: vec!["claude-opus-*".into(), "claude-fable-*".into()],
         ..ModelsConfig::default()
      };
      assert_eq!(
         cfg.suggest("fable-5-1").as_deref(),
         Some("claude-fable-5-1")
      );
      assert_eq!(cfg.suggest("gpt-5.6-sol"), None);
   }
}
