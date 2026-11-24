# Security

Do not post API keys, customer media, or vulnerability details in public
issues or pull requests. Revoke any exposed credential immediately; deleting
a file does not remove it from Git history.

To report a suspected vulnerability, use
[uRun's contact page](https://urun.sh/contact) to request a private
security-reporting channel. Initially include only the affected
package/version and your contact details, not exploit details or sensitive
data. If GitHub's private "Report a vulnerability" option is available on
this repository's Security tab, you may use it instead.

Include a minimal reproduction, impact, runtime version, and package version
in the private report. Use synthetic inputs and redact credentials. Do not
test against other users' data or accounts.

Check the latest published package before reporting a dependency
vulnerability and include the advisory identifier. This project does not
currently promise security backports for older releases or a response-time
SLA.

The example pipeline runs a bot in a Daily room the operator provides and
sends that room's audio to uRun services using the operator's configured
uRun API key. Keep long-lived API keys on the server; the example is for
development, not production deployment.
