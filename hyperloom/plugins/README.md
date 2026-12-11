# `hyperloom.plugins`

Code that plugs in to a campaign.

- **What a plugin is:** the engine names the places in a campaign where outside code may act. At each, a plugin
  may do one of three things:
  - **listen:** be told that something happened;
  - **hold:** be waited for before the campaign goes on;
  - **replace:** do a step in place of the engine's own.
- **What belongs here:** the plugins Hyperloom ships, one directory each, with what it registers and at which
  place. A plugin that replaces a step says so on the campaign's record.
- **What does not:** the places themselves and the registration. Those are the engine's.

## Where to read first

| In | What is there |
| --- | --- |
| `arbor/` | the engine: the points of a campaign, and how a plugin is registered (its `docs/plugins.md`) |
| `hyperloom_kb/` | 1.x's knowledge base client, carried in this tree, which collects a finished run: a plugin that listens |
| `kernelforge/` | 1.x's kernel work, carried in this tree: a plugin that does part of a campaign's work |

## Status

Empty. Nothing is built.
