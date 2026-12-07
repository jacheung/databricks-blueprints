# Entra ID setup for Databricks AI Gateway OBO

Which setup you need depends on the cloud your Databricks workspace runs on:

| Workspace | Mechanism | Who issues the Databricks token | Token your app sends |
|---|---|---|---|
| **AWS or GCP** | Databricks token exchange + account federation policy | Databricks | The user's **ID token** |
| **Azure** | Entra's own on-behalf-of (OBO) flow | Entra ID | The user's **access token** for your app's API |

Both setups were tested end to end (AWS for the token exchange, Azure for Entra OBO): each returned a token
that runs as the signed-in user. Code for both is in `02c_obo_entra_id`.

---

## AWS / GCP workspaces: Entra as an external IdP

The Entra side only has to issue ID tokens that identify the user. Databricks does the rest.

### In Entra ID (Azure portal)

1. **App registration:** Entra ID → App registrations → New registration (or reuse the one your app already
   signs in with).
   - Supported account types: *this organizational directory only* (single tenant)
   - Redirect URI: whatever your app's sign-in flow needs (web, SPA, …)
   - Note the **Application (client) ID** and **Directory (tenant) ID**
2. **Username claim:** one claim in the ID token must equal the user's Databricks username.
   - `preferred_username`: usually the UPN; works for member users whose UPN equals their Databricks username
   - `email`: add it via **Token configuration → Add optional claim → ID → `email`**. Safer for B2B guest users.
   - Don't use `upn` for guests (it looks like `name_domain.com#EXT#@tenant.onmicrosoft.com`), or `sub` (an
     opaque per-app ID)

Not needed: exposing an API, API permissions, admin consent, or a client secret for Databricks. (Your app may
still have a client secret for its own sign-in flow; that's unrelated to Databricks.)

### In Databricks (account admin, one time)

```bash
databricks account federation-policy create --json '{
  "oidc_policy": {
    "issuer": "https://login.microsoftonline.com/<TENANT_ID>/v2.0",
    "audiences": ["<APP_CLIENT_ID>"],
    "subject_claim": "preferred_username"
  }}'
```

Users must exist in the Databricks account with matching usernames (SCIM provisioning from Entra is the usual way).

### In the app

1. Sign the user in with MSAL and take the **ID token** (not an access token).
2. `POST https://<workspace>/oidc/v1/token` with:
   - `grant_type=urn:ietf:params:oauth:grant-type:token-exchange`
   - `subject_token=<ID token>`
   - `subject_token_type=urn:ietf:params:oauth:token-type:jwt`
   - `scope=all-apis`
   - **no client credentials**
3. Call AI Gateway with the returned token. It runs as the user.

---

## Azure Databricks workspaces: Entra's OBO flow

Azure Databricks accepts Entra tokens directly. Your app asks Entra for a token for the Azure Databricks resource
on the user's behalf. There's no federation policy and no Databricks token exchange.

### In Entra ID (Azure portal), in the workspace's tenant

1. **App registration:** as above (single tenant). Note the client ID and tenant ID.
2. **Expose an API:** set the Application ID URI (`api://<client-id>`) and add a scope such as `access_as_user`.
   Users sign in to your app with a token for this scope, so the token's `aud` is your app.
3. **API permissions:** Add a permission → *APIs my organization uses* → **AzureDatabricks** → Delegated →
   **`user_impersonation`**.
4. **Consent** to that permission, either:
   - **Admin consent:** a tenant admin clicks *Grant admin consent* once, for all users, or
   - **User consent:** each user consents the first time; have your app's sign-in request
     `2ff814a6-3304-4ab8-85cb-cd0e6f879c1d/user_impersonation`.

   Without consent, the OBO call fails with `AADSTS65001`.
5. **Client secret or certificate:** Certificates & secrets → New client secret. Copy the **Value** (not the Secret
   ID) into a secret store such as Azure Key Vault. Your backend uses it for the OBO call.

Users must exist in the Azure Databricks workspace (SCIM or automatic identity management).

### In the app

1. The user signs in and sends your backend an **access token for your API** (`aud=api://<client-id>`,
   `scp=access_as_user`).
2. The backend calls Entra's OBO grant (or MSAL's `acquire_token_on_behalf_of`):
   `POST https://login.microsoftonline.com/<TENANT_ID>/oauth2/v2.0/token` with:
   - `grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer`
   - `client_id=<APP_CLIENT_ID>`, `client_secret=<APP_CLIENT_SECRET>`
   - `assertion=<user's access token>`
   - `scope=2ff814a6-3304-4ab8-85cb-cd0e6f879c1d/.default` (the fixed Azure Databricks app ID, the same in every tenant)
   - `requested_token_use=on_behalf_of`
3. Call AI Gateway with the returned token (`aud=2ff814a6-…`, `scp=user_impersonation`). It runs as the user.

---

## Side by side: what each setup needs in Entra

| Entra setting | AWS / GCP (token exchange) | Azure (Entra OBO) |
|---|---|---|
| App registration (client ID, tenant ID) | Yes | Yes |
| Username claim in the ID token (`preferred_username` / `email`) | **Yes**: it's how Databricks finds the user | No (users are matched by Entra identity) |
| Expose an API (`access_as_user`) | No | **Yes** |
| AzureDatabricks → `user_impersonation` permission | No | **Yes** |
| Admin or user consent | No | **Yes** |
| Client secret or certificate | No (not for Databricks) | **Yes** |
| Databricks account federation policy | **Yes** | No |

---

## ID token vs. access token

Both are signed JWTs, often returned by the same sign-in, but they're meant for different recipients.

| | ID token | Access token |
|---|---|---|
| Answers | "Who is this user?" | "What may the holder call?" |
| Meant for | **Your app** (the client that signed the user in) | **An API** (the resource being called) |
| `aud` | Your app's client ID | The API: `api://<your app>`, Microsoft Graph, Azure Databricks (`2ff814a6-…`) |
| Key claims | Identity: `preferred_username`, `email`, `name` | Permissions: `scp` (scopes), `roles` |
| Protocol | OpenID Connect (`openid` scope) | OAuth 2.0 |
| Normal use | The app reads it to learn who signed in | Sent as `Authorization: Bearer` to the API |
| In these setups | AWS/GCP: sent to the Databricks token exchange | Azure: the user's token for your API is the OBO `assertion`, and the result is an access token for Azure Databricks |

Rule of thumb: an **ID token** is a receipt your app keeps; an **access token** is a ticket you hand to an API.

Common mistake (AWS/GCP): sending a Microsoft Graph **access token** to the Databricks exchange. Its `aud` is
Graph and its issuer is `https://sts.windows.net/<tenant>/` (v1), so it can't match a policy for
`aud=<client ID>` and `https://login.microsoftonline.com/<tenant>/v2.0`.

---

## Troubleshooting

| Error | Setup | Cause |
|---|---|---|
| `400 invalid_grant` … `Ensure a valid federation policy has been configured` | AWS / GCP | `iss` (incl. `/v2.0`) or `aud` doesn't match the policy, the token expired, or the subject claim isn't an existing Databricks username |
| Token works but runs as a service principal | AWS / GCP | Client credentials were sent with the exchange; remove them |
| `AADSTS65001` | Azure | No consent for AzureDatabricks `user_impersonation` |
| `AADSTS7000218` | Azure / testing | Public client flows are off (only relevant for device-code testing) |

Tokens last about an hour, with no refresh token from the Databricks exchange. When a token expires, get a fresh
one from Entra (MSAL silent refresh) and exchange or OBO again.
