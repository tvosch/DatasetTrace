---
title: OpenEuroLLM data search (prototype)
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
python_version: 3.12.12
pinned: false
license: apache-2.0
short_description: Exact-match search over OpenEuroLLM pretraining data
---

Prototype of an exact-match search over part of the OpenEuroLLM pretrainingvdata (a sample of the PII-masked baby release): type a piece of text and seevhow often, and where, it occurs verbatim. Built on infini-gram-mini (FM-index).

Queries are sent to our server, which does not store query text.
