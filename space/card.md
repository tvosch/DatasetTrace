---
title: OpenEuroLLM pretraining data search (prototype)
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

Prototype of an exact-match search over part of the OpenEuroLLM pretraining
data (HPLT 4.0 web data in English, Dutch, Czech and Swedish, from the
PII-masked flag release): type a piece of text and see how often, and where, it
occurs verbatim. Built on infini-gram-mini (FM-index).

Datasets that are not searchable yet are shown greyed out.

Queries are sent to our server, which does not store query text.
