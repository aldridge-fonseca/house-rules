# Security Policy

## Reporting a vulnerability

Please do not open a public issue for a suspected security vulnerability. Contact the repository owner through GitHub with a private description, affected files or endpoints, and reproduction steps.

## Credential handling

- Never commit API keys, tokens, passwords, `.env` files, or provider session data.
- `.env.example` must contain variable names and empty placeholders only.
- Fireworks, OpenAI, Anthropic, Gemini, router, and Hugging Face credentials belong in local environment files or a deployment secret manager.
- If a credential is accidentally committed, rotate it immediately and remove it from the current tree in a follow-up commit; removal from the tree does not erase git history.

## Operational safety

House Rules is a moderation research/demo project. Its verdicts are not a complete safety program and should not be the only control for high-risk abuse, self-harm, child-safety, legal, or medical escalation workflows. Evaluate any deployment against current data, policy, latency, cost, and human-review requirements before production use.
