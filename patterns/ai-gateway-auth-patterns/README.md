# AI Gateway Auth Patterns

Two authentication patterns for accessing Databricks AI Gateway from external applications.

---

## The two routes

![Route 1 (M2M): the app reads SP credentials from a secret store, gets a client_credentials token, and calls AI Gateway as the SP. Route 2 (OBO): the user signs in to an IdP, the app exchanges the user's ID token, with no Databricks secret, for a token carrying the user's identity, and calls AI Gateway as the user](docs/auth_routes.svg)

Each number in the diagram is a row in the table below.

| Phase | Route 1: Pure SP (M2M) | Route 2: OBO |
|-------|------------------------|--------------|
| ① User sign-in | — | User signs in to an external IdP (Google Sign-In, Okta, Entra ID, …), which returns an **ID token** (a JWT) |
| ② Request to app | User/Agent calls the app | User calls the app with the ID token (header, cookie, or redirect callback) |
| ③ What Databricks trusts | The SP's `client_id` + `client_secret`, which the app reads from a secret store | No Databricks secret: an **account federation policy** (one-time, account admin) trusts the IdP |
| ④ Get a Databricks token | `POST /oidc/v1/token`, `grant_type=client_credentials` → token as **the SP** | `POST /oidc/v1/token`, token exchange with the user's JWT as the `subject_token` → token as **the user** |
| ⑤ Call AI Gateway | Runs as the SP | Runs as the user |
| Rate limits, audit, cost | Shared: one identity for every caller | Per user |
| Endpoint permission needed by | The SP | The user |
| Extra setup | — | Federation policy for the IdP; each user exists in Databricks with a username equal to the policy's subject claim (see below) |
| Use when | Simplest to implement; per-user attribution isn't needed | You need per-user limits, audit, cost, or data access |

The token exchange in ④ (full example in `02_sp_obo_auth_patterns`):

```python
requests.post(
    f"{WORKSPACE_URL}/oidc/v1/token",
    data={
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token": user_id_token,  # the user's JWT from the IdP
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "scope": "all-apis",
    },  # no SP credentials: sending them makes the exchange authenticate as the SP instead of the user
)
```

---

## OBO by identity provider and workspace cloud

There are two OBO mechanisms. Which one applies depends on the IdP and the cloud the workspace runs on:

| | AWS workspace | Azure workspace | GCP workspace |
|---|---|---|---|
| **Google / other OIDC IdP** (Okta, Auth0, …) | A | A | A |
| **Microsoft Entra ID** | A | **B** | A |

- **A: Databricks token exchange.** Databricks issues the token, trusting the IdP through an account federation policy.
- **B: Entra's own OBO flow.** Entra issues a token that Azure Databricks accepts directly. No federation policy.

![A (Databricks token exchange): the app forwards the user's ID token down to the Databricks token endpoint, which checks it against a federation policy and returns a token as the user. B (Entra ID on Azure Databricks): the app sends its Entra app credentials and the user's token up to Entra, which returns a token for Azure Databricks as the user. Both then call AI Gateway as the user](docs/obo_routes.svg)

| Step | Google (A, any cloud) | Entra ID on AWS / GCP (A) | Entra ID on Azure (B) |
|---|---|---|---|
| **① User sign-in** | Google Sign-In returns an **ID token**: `iss=https://accounts.google.com`, `aud=<your OAuth client ID>`, `email` | Entra sign-in (MSAL) returns an **ID token**: `iss=https://login.microsoftonline.com/<tenant>/v2.0`, `aud=<app client ID>`, `preferred_username`. Use the ID token, not an access token: a Microsoft Graph access token has a different `aud` and issuer and won't match. | Entra sign-in returns an **access token for your app's API** (`aud=api://<app client ID>`). An ID token won't work for Entra's OBO flow. |
| **② Request to app** | Token in a header, a cookie, or a callback | Same | Same |
| **③ One-time trust setup** | Account federation policy: `issuer=https://accounts.google.com`, `audiences=[<client ID>]`, `subject_claim=email` | Account federation policy: `issuer=https://login.microsoftonline.com/<tenant>/v2.0`, `audiences=[<app client ID>]`, `subject_claim=preferred_username` | Entra app registration that exposes an API scope and has the delegated **AzureDatabricks → user_impersonation** permission. Consent to that permission: a tenant admin grants it once, or each user consents (otherwise `AADSTS65001`). No federation policy. |
| **App credentials** | None | None | The Entra app's client secret or certificate, from a secret store |
| **④ Token request** | `POST <workspace>/oidc/v1/token` with `grant_type=…:token-exchange`, `subject_token=<ID token>`, `subject_token_type=…:token-type:jwt`, `scope=all-apis` | Same as Google | `POST login.microsoftonline.com/<tenant>/oauth2/v2.0/token` with `grant_type=…:jwt-bearer`, `assertion=<user access token>`, `scope=2ff814a6-3304-4ab8-85cb-cd0e6f879c1d/.default`, `requested_token_use=on_behalf_of` |
| **Issuer of the Databricks token** | Databricks | Databricks | Entra ID |
| **User matching** | `email` claim must equal the Databricks username | `preferred_username` (usually the UPN) must equal the Databricks username. `sub` is opaque in Entra and won't match. For B2B guests, `upn` is `…#EXT#@…`, so don't use it. | The user's Entra identity, provisioned through SCIM or automatic identity management |
| **⑤ Call AI Gateway** | Bearer token, runs as the user | Same | Same |
| **Token refresh** | No refresh token: the Databricks token expires with the ID token, so exchange a fresh one | Same | MSAL caches and refreshes the token |
| **Tested end-to-end** | Yes (`02_sp_obo_auth_patterns`, Path 3) | Yes (`02c_obo_entra_id`, Path A) | Yes (`02c_obo_entra_id`, Path B) |

For the Entra ID side of both setups, step by step, plus ID tokens vs. access tokens, see
[docs/entra_setup.md](docs/entra_setup.md).

### How Databricks resolves the user (A)

Databricks checks the JWT against each account federation policy: `iss` equals the policy's issuer, the signature
verifies against the issuer's published keys, `aud` is one of the policy's audiences, and the token hasn't expired.
It then reads the policy's `subject_claim` (default `sub`) and looks up the Databricks user with exactly that
username. A match returns a token for that user. Anything else returns `400 invalid_grant`.

Example: with `subject_claim=email` and a JWT containing `email: jon.cheung@databricks.com`, there must be a
Databricks user named exactly `jon.cheung@databricks.com`.

### Setting up OBO for your app

1. **Register your app with the IdP.** Usually this already exists, because your users already sign in to the app:
   a Google OAuth client, an Okta app, or an Entra app registration. Note its client ID.
2. **Create the trust (one-time).**
   - A: an account admin creates an account federation policy, for example:
     ```bash
     databricks account federation-policy create --json '{"oidc_policy": {
       "issuer": "https://accounts.google.com",
       "audiences": ["<your client ID>"],
       "subject_claim": "email"}}'
     ```
   - B: add the AzureDatabricks `user_impersonation` permission to the Entra app registration. Either a tenant admin
     grants consent once, or each user consents the first time (have the app's sign-in request the permission, or
     the OBO call fails with `AADSTS65001`).
3. **Provision users** in Databricks with usernames that match the subject claim, ideally synced from the IdP with SCIM.
4. **Grant access to groups,** not individuals: query permission on the AI Gateway endpoint, plus per-user rate limits
   if you want them.
5. **In the app,** exchange the user's token, cache the result until it expires, and call AI Gateway with it. Check
   once that `/api/2.0/preview/scim/v2/Me` returns the end user, not a service principal.

Things to know:

- Only register IdPs your organization fully controls. An account federation policy applies to the whole account.
- Tokens last about an hour. When one expires, get a fresh token from the IdP and exchange again.
- If the app also makes calls as itself (M2M), it still needs an SP for those. The OBO path doesn't.

### OBO vs. an SP

With an OBO token, everything Databricks enforces applies to the end user: Unity Catalog grants, row filters and
column masks (`current_user()`, `is_member()`), AI Gateway's per-user rate limits and usage tracking, audit logs, and
downstream services such as SQL warehouses, Vector Search, and Genie. Putting an SP in the middle collapses all of
that onto one identity, and the app has to enforce per-user access itself.

An SP is still the right choice when per-user identity doesn't matter: you grant permissions once to one principal,
and users need no grants of their own. Many apps use both: OBO for anything user-scoped, and an SP for shared
resources users shouldn't touch directly, such as writing app logs to a table.

---

## After the gateway: LLMs and MCPs

Both routes end with the same thing: a Databricks token for the SP or the user. That token works for LLMs and MCPs
alike; only the URL you call changes. What differs is whether the call goes through the gateway, and whether your
caller's identity goes any further.

![Your app sends its Databricks token to AI Gateway, which applies service policies (Beta), rate limits, guardrails and usage tracking, then routes to LLMs or MCP services. For LLMs you call a Model Service, which splits traffic and falls back across partner models (Claude, GPT, Gemini), which reach the model provider with Databricks' key and contract, and open-source models, which run on Databricks; it can also route to a Model Provider Service. You can also call a Model Provider Service directly; it reaches the same model providers (OpenAI, Anthropic, Google, Azure, AWS) with your own key and contract. Databricks MCPs in system.ai reach Unity Catalog as the caller. Databricks connectors in system.ai (GitHub, Slack, Atlassian, …) reach the MCP provider per user only. An external MCP you register reaches the same providers with a shared connection or with each user's own account. Called directly, with the same token and no gateway policies: workspace MCP endpoints (Genie Agent, AI Search, UC functions) reach Unity Catalog as the caller, and a custom MCP on Databricks Apps calls downstream as the caller (user authorization) or as the app's SP (app authorization)](docs/destinations.svg)

**Behind the gateway** are Unity Catalog securables, listed per schema with
`databricks ai-gateway list-model-services | list-model-provider-services | list-mcp-services --parent schemas/<catalog>.<schema>`.
The built-ins live in `system.ai`; the ones you create live in your own schemas. A list only returns services you
can access.

For LLMs you call a **Model Service** or a **Model Provider Service**, for example
`POST https://<workspace>/ai-gateway/mlflow/v1/chat/completions` with `"model": "system.ai.claude-haiku-5-5"`.
A Model Service routes each request to one or more destinations, with traffic splitting and fallbacks (up to 10
primary and 5 fallback destinations): Databricks' foundation models, your provisioned-throughput endpoints, or
a Model Provider Service. A Model Provider Service holds the credential for an external provider; callers can query
it directly through the gateway, or a Model Service can route to it.

Pay-per-token vs. provisioned throughput is a billing and capacity choice, not an identity one: pay-per-token runs on
capacity Databricks manages and bills per token, provisioned throughput on a Model Serving endpoint you deploy
(adding one as a destination needs `CAN_MANAGE` on it).

| Destination | Past the gateway, the call runs as | Set by |
|---|---|---|
| **Model Service → partner models** (`system.ai.claude-sonnet-5-5`, `gpt-5-5`, `gemini-3-5-flash`, …) | Databricks' key and contract: Databricks operates these in a private tenant on the provider's platform (for example, Claude on Amazon Bedrock), and you pay Databricks. The provider never sees your token or your user; for Claude, Anthropic has no access to your prompts or responses. | Databricks |
| **Model Service → open-source models** (`system.ai.gpt-oss-120b`, `meta-llama-3-1-8b-instruct`, …, or your fine-tuned model) | Nothing further: the model runs on Databricks | — |
| **Model Provider Service**, called directly or as a Model Service destination: OpenAI, Azure OpenAI, Anthropic, Amazon Bedrock, Microsoft Foundry, Google Gemini Enterprise, custom | Your own key (or a UC service credential) and contract: the provider bills you. One shared identity at the provider. | The Model Provider Service's credential |
| **Databricks MCPs** in `system.ai`: `genie_one_mcp`, `dbsql`, `sandbox`, `web_search`, plus `lakehouse` (present in workspaces, not yet in the docs) | The caller. `dbsql` uses the caller's UC and warehouse permissions. | Your route (SP or OBO) |
| **Databricks connectors** in `system.ai` (`github`, `slack`, `atlassian`, `asana`, `google_drive`, `google_calendar`, `gmail`, `microsoft_365`, `powerbi`, `tableau`) | Each user's own provider account: users sign in (the **Login** button) the first time a tool needs it. The backing connection is system-owned with a per-user (`OAUTH_U2M_MAPPING`) credential, so there's no shared option. For shared access, register the provider's MCP server yourself (next rows). | Databricks |
| **External MCP** you register, shared connection | One provider account: a bearer key, OAuth M2M, or OAuth U2M Shared (one person signs in for everyone) | Your UC connection's auth type |
| **External MCP** you register, per-user connection | Each user's own provider account: OAuth U2M Per User or Dynamic Client Registration. Users sign in once at `https://<workspace>/mcp-service-login?name=<catalog>.<schema>.<service>`. | Your UC connection's auth type |

An external MCP never receives your Databricks token: the gateway sends the credential from the UC connection instead.
Gateway MCP services are called at `https://<workspace>/ai-gateway/mcp-services/<catalog>.<schema>.<service>` and
must speak Streamable HTTP (SSE-only and stdio servers can't be registered).

**Called directly** (not behind the gateway: no MCP-level grants, policies or guardrails, and no gateway usage
tracking; access comes only from permissions on the underlying resource):

| Destination | The call runs as | Set by |
|---|---|---|
| **Workspace MCP endpoints** (Managed MCP Servers preview, enabled by a workspace admin): Genie Agent `/api/2.0/mcp/genie/{id}`, AI Search `/api/2.0/mcp/ai-search/{catalog}/{schema}/{index}`, UC functions `/api/2.0/mcp/functions/{catalog}/{schema}/{function}`, legacy SQL `/api/2.0/mcp/sql` | The caller | Your route (SP or OBO) |
| **Custom MCP on Databricks Apps**, at the app's URL | The caller (user authorization) or the app's SP (app authorization) | The app's authorization setting. Apps need an OAuth token: PATs don't work. |

Genie One (`system.ai.genie_one_mcp`, behind the gateway) and a Genie Agent (`/api/2.0/mcp/genie/{id}`, called
directly) are different services.

So OBO gives you per-user rate limits and usage tracking for everything behind the gateway, and per-user identity past
it only where a table says "the caller" or "each user's own provider account".

`03_obo_llm_and_mcp` runs this with one OBO token: an LLM calls the tools of `system.ai.atlassian` through the
gateway, and it shows how to handle the gateway's MCP error codes (provider sign-in, no permission, blocked, approval).

---

## Notebooks in This Folder

| Notebook | Description |
|----------|-------------|
| `01_sp_secrets` | SP credential management and token retrieval patterns |
| `02_sp_obo_auth_patterns` | M2M paths with the OpenAI SDK and LangChain, and the OBO token exchange (Path 3) |
| `02b_google_adk_via_sp` | Google ADK agent accessing AI Gateway via SP |
| `02c_obo_entra_id` | OBO with Microsoft Entra ID: token exchange on AWS/GCP (A) and Entra's OBO flow on Azure (B) |
| `03_obo_llm_and_mcp` | One OBO token for an LLM and an MCP: a tool-calling loop over `system.ai.atlassian`, with the gateway's MCP error codes |
