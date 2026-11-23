# Shared-Hosting & Cloud Platform Domains

When deduplicating phishing URLs by registered domain (`tldextract.registered_domain`), attacks hosted on multi-tenant platforms (e.g., PaaS, site builders, and serverless hosting) share the same root domain. Deduplicating strictly by apex registered domain would erroneously collapse hundreds of distinct phishing campaigns (e.g., `paypal-verify.weebly.com` and `bank-login.weebly.com`) into a single sample.

For any domain ending with an entry in the list below, **deduplication is executed on the full hostname (subdomain + domain)** rather than the apex registered domain.

---

## Recognized Shared-Hosting Platforms

```text
# Cloudflare & Edge Workers
pages.dev
workers.dev

# GitHub & GitLab Pages
github.io
gitlab.io

# Vercel & Netlify Serverless
vercel.app
netlify.app

# Firebase & Google App Engine
firebaseapp.com
web.app
appspot.com

# Free Website Builders
weebly.com
wixsite.com
blogspot.com
wordpress.com
jimdosite.com
mystrikingly.com
square.site
site123.me

# Free Cloud & Staging Hosting
000webhostapp.com
glitch.me
render.com
railway.app
fly.dev
herokuapp.com

# Form & Survey Platforms
formstack.com
typeform.com
jotform.com
google.com/forms
docs.google.com

# File Sharing & Object Storage Buckets
s3.amazonaws.com
storage.googleapis.com
blob.core.windows.net
drive.google.com
dropbox.com
onedrive.live.com
```

---

## Deduplication Logic Specification
```python
def get_dedup_key(url: str, shared_hosting_set: set) -> str:
    # 1. Extract hostname and registered domain
    ext = tldextract.extract(url)
    registered_domain = ext.registered_domain.lower()
    full_host = ext.fqdn.lower()
    
    # 2. Check if registered domain matches shared hosting
    if registered_domain in shared_hosting_set:
        return full_host  # Keep unique subdomains
    return registered_domain  # Otherwise collapse to apex domain
```
