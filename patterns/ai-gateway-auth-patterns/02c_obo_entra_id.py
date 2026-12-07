# Databricks notebook source
# DBTITLE 1,OBO with Microsoft Entra ID
# MAGIC %md
# MAGIC ## OBO with Microsoft Entra ID
# MAGIC
# MAGIC Which path applies depends on the cloud your Databricks workspace runs on:
# MAGIC
# MAGIC | Workspace | Path | Who issues the Databricks token |
# MAGIC |-----------|------|---------------------------------|
# MAGIC | AWS or GCP | **A: Databricks token exchange**, the same as Path 3 in `02_sp_obo_auth_patterns`, with Entra as the IdP | Databricks |
# MAGIC | Azure | **B: Entra's own OBO flow**, no federation policy | Entra ID |
# MAGIC
# MAGIC Both paths were verified end-to-end: each returned a token that runs as the signed-in user. The last cell
# MAGIC checks whose identity a token carries.

# COMMAND ----------

# DBTITLE 1,Path A: Entra ID on an AWS / GCP workspace (Databricks token exchange)
# MAGIC %md
# MAGIC ## Path A: Entra ID on an AWS or GCP workspace
# MAGIC
# MAGIC One-time setup (account admin): an account federation policy that trusts your Entra tenant and app.
# MAGIC
# MAGIC ```bash
# MAGIC databricks account federation-policy create --json '{
# MAGIC   "oidc_policy": {
# MAGIC     "issuer": "https://login.microsoftonline.com/<TENANT_ID>/v2.0",
# MAGIC     "audiences": ["<YOUR_ENTRA_APP_CLIENT_ID>"],
# MAGIC     "subject_claim": "preferred_username"
# MAGIC   }
# MAGIC }'
# MAGIC ```
# MAGIC
# MAGIC **Pick the subject claim carefully.** Its value must equal the Databricks username:
# MAGIC - `sub` (the default) is a per-app opaque ID in Entra, so it never matches.
# MAGIC - `email` is optional in Entra tokens; add it as an optional claim on the app registration first.
# MAGIC - `preferred_username` is usually the UPN; it works when UPNs equal Databricks usernames (sync users with SCIM).
# MAGIC - `upn` for B2B guest users looks like `name_domain.com#EXT#@tenant.onmicrosoft.com`, so don't use it.

# COMMAND ----------

# DBTITLE 1,Entra ID token → Databricks token (AWS / GCP)
import requests

WORKSPACE_URL = "https://<your-workspace>.cloud.databricks.com"

# The user's Entra ID token (v2.0 endpoint, scopes "openid profile"), from your app's sign-in (e.g. MSAL).
# aud = your app's client ID, iss = https://login.microsoftonline.com/<TENANT_ID>/v2.0
USER_ID_TOKEN = "<PASTE_AN_ENTRA_ID_TOKEN_HERE>"

# Same call as Path 3: no SP credentials, the federation policy is what Databricks trusts.
resp = requests.post(
    f"{WORKSPACE_URL}/oidc/v1/token",
    data={
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token": USER_ID_TOKEN,
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "scope": "all-apis",
    },
)
resp.raise_for_status()  # 400 invalid_grant: no matching policy, expired token, or no user for the subject claim
user_access_token = resp.json()["access_token"]

# COMMAND ----------

# DBTITLE 1,Path B: Entra ID on an Azure Databricks workspace (Entra OBO)
# MAGIC %md
# MAGIC ## Path B: Entra ID on an Azure Databricks workspace
# MAGIC
# MAGIC Azure Databricks accepts Entra tokens directly, so there's no Databricks token exchange and no federation policy.
# MAGIC Your app asks **Entra** for a token for the Azure Databricks resource on the user's behalf.
# MAGIC
# MAGIC One-time setup on the Entra app registration:
# MAGIC 1. **Expose an API** (e.g. `api://<client-id>/access_as_user`), so users sign in to your app with a token whose `aud` is your app.
# MAGIC 2. **API permissions → AzureDatabricks → `user_impersonation`** (delegated). Then consent to it: a tenant admin
# MAGIC    clicks **Grant admin consent** once, or each user consents the first time they sign in (have the app's sign-in
# MAGIC    request `2ff814a6-3304-4ab8-85cb-cd0e6f879c1d/user_impersonation`). Without consent the OBO call returns `AADSTS65001`.
# MAGIC 3. **Certificates & secrets:** a client secret (or certificate) for the app. Store it in a secret store.
# MAGIC
# MAGIC Users must exist in the workspace (SCIM or automatic identity management). An Entra **ID token** can't be used
# MAGIC here: the OBO flow needs the user's **access token** for your app's API.

# COMMAND ----------

# DBTITLE 1,Entra OBO → token for Azure Databricks
import requests

TENANT_ID = "<TENANT_ID>"
WORKSPACE_URL = "https://adb-<workspace-id>.<n>.azuredatabricks.net"
# The Entra app's credentials (not a Databricks SP). In production, Azure Key Vault or your platform's secret store.
ENTRA_CLIENT_ID = dbutils.secrets.get(scope="ai-gateway-auth-patterns", key="ENTRA_CLIENT_ID")
ENTRA_CLIENT_SECRET = dbutils.secrets.get(scope="ai-gateway-auth-patterns", key="ENTRA_CLIENT_SECRET")
AZURE_DATABRICKS_RESOURCE = "2ff814a6-3304-4ab8-85cb-cd0e6f879c1d"  # fixed app ID of Azure Databricks in every tenant

# The access token the user's client sent to your app (aud = api://<ENTRA_CLIENT_ID>)
USER_ACCESS_TOKEN = "<PASTE_THE_USER_ACCESS_TOKEN_FOR_YOUR_APP_HERE>"

# Entra's OBO grant. In production, MSAL's ConfidentialClientApplication.acquire_token_on_behalf_of does this
# and caches the result.
resp = requests.post(
    f"https://login.microsoftonline.com/{TENANT_ID}/oauth2/v2.0/token",
    data={
        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        "client_id": ENTRA_CLIENT_ID,
        "client_secret": ENTRA_CLIENT_SECRET,
        "assertion": USER_ACCESS_TOKEN,
        "scope": f"{AZURE_DATABRICKS_RESOURCE}/.default",
        "requested_token_use": "on_behalf_of",
    },
)
resp.raise_for_status()  # AADSTS65001: consent missing for user_impersonation; AADSTS50013: wrong token audience
user_access_token = resp.json()["access_token"]

# COMMAND ----------

# DBTITLE 1,Verify the token carries the user, then call AI Gateway
from openai import OpenAI

# Either path ends here with a Databricks-accepted token. Check whose identity it carries: it should be the end
# user's username, not a service principal.
me = requests.get(f"{WORKSPACE_URL}/api/2.0/preview/scim/v2/Me",
                  headers={"Authorization": f"Bearer {user_access_token}"})
me.raise_for_status()
print("Token runs as:", me.json()["userName"])

client = OpenAI(api_key=user_access_token, base_url=f"{WORKSPACE_URL}/ai-gateway/mlflow/v1")
chat_completion = client.chat.completions.create(
    messages=[{"role": "user", "content": "What is Unity Catalog?"}],
    model="main.default.gemini-3-5",  # any AI Gateway endpoint the user can query
    max_tokens=1024,
)
print(chat_completion.choices[0].message.content)
