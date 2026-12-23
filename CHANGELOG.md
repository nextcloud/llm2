<!--
  - SPDX-FileCopyrightText: 2024 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->
# Change Log

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [2.9.1] - 2026-12-22

### Changed

- Remove build tools and development packages from the Docker images
- Pin Python version to 3.12 in the Docker images

### Fixed

- Align the ROCm version in the ROCm Docker image with the xllamacpp wheel (6.4.1)

## [2.9.0] - 2026-11-19

### Added

- Multimodal input support (images and audio) for compatible models
- Support for analyze images, multimodal chat with tools, and OCR task types
- Expose file IDs of task input files to the LLM

### Changed

- Bump minimum Python version to 3.11
- Bump Docker base images to Ubuntu 24.04
- Install xllamacpp CUDA 13 wheels
- Upgrade LangChain to 1.x
- Update dependencies

### Fixed

- Harden tool call handling in chat with tools
- Pass through string history content in multimodal chat with tools
- Adapt llama-server to current xllamacpp binding

## [2.8.0] - 2026-07-15

### Added

- Streaming output (both text and tool calls)
- Support for reformat paragraphs and improve text task types
- Ship Qwen 3.5 (9B) and Gemma 4 (E4B) models
- Reasoning output for compatible models
- Docker builds for CUDA and ROCm
- Task batching

### Changed

- Bump max supported Nextcloud version to 35
- Adjust system prompts for several tasks
- Update dependencies

## [2.7.0] - 2026-04-13

### Added

- Kubernetes scaling support
- Optional memories input for `core:text2text:chat` task
- `TASK_POLLING_INTERVAL` environment variable

### Changed

- Bump max supported Nextcloud version to 34
- Update dependencies

### Fixed

- Gracefully shutdown if SIGTERM is received

## [2.6.0] - 2025-12-09

### Added

- Ship OLMo 3 model

### Fixed

- Update dependencies

## [2.5.0] - 2025-11-21

### Fixed

- Allow building llm2 locally on podman
- Update dependencies
- Catch all HTTP request exceptions

### Changed

- Polling performance improvements
- Replace httpx library with niquests

## [2.4.2] - 2025-08-05

### Fixed

- fix(chatwithtools): Try to prevent leaking prompt parts
- fix(chatwithtools): Allow llm to see its own tool call in the chat history
- Add curl dependency to Dockerfile
- Update dependencies

## [2.4.1] - 2025-05-12

### Fixed

- Downgrade CUDA to 12.4

## [2.4.0] - 2025-04-22

### Added

- feat(chatwithtools): Use bare prompts instead of llama.cpp-builtin tool calling

### Fixed

- fix(reformulate): fix task type
- fix(headline): fix task type
- Update dependencies

## [2.3.4] - 2025-03-21

### Fixed

- fix(contextwrite): refactor prompt to work on languages other than english
- fix: Update deps
- fix: update cuda
- fix: update llama-cpp-python

## [2.3.3] - 2025-03-06

### Fixed

- fix(SummarizeProcessor): Use correct signature for RecursiveCharacterTextSplitter
- fix: Update deps

## [2.3.2] - 2025-02-20

### Fixed

- fix: Update dependencies

## [2.3.1] -2025-02-20

### Fixed

- fix(ChatProcessor): Fix attribute access

## [2.3.0] -2025-02-18

### Added

- enh: Always use the chat method
- feat: add changetone provider
- feat: add proofread provider

### Fixed

- fix: Rework task_processor loading to wait until model is loaded

## [2.2.2] - 2024-12-20

### Fixed

- fix(chatwithtools): Expect a list of tool messages
- fix(main): Don't drop background task when app is disabled
- fix: Only run background thread once
- fix(summarize): Improve prompt
- fix(chat): Expect json-stringified messages in history {role, content}

## [2.2.1] - 2024-12-16

### Fixed

- fixed failed import

## [2.2.0] - 2024-12-12

### Added

- enh(summarize): Try to make it use bulleted lists for longer texts
- enh: Implement chatwithtools task type
- feat: Use chunking if the text doesn't fit the context

### Fixed

- fix(summarize): Use a better algorithm for chunked summaries
- fix(summarize): Always summarize at least once
- fix(ci): app_api is pre-installed from NC 31 (#37) Anupam Kumar* 03.10.24, 14:13

## [2.1.4] - 2024-09-12

### Fixed

- update docker image version

## [2.1.3] - 2024-09-11

### Fixed

- update context size for llama 3.1

## [2.1.2] - 2024-08-26

### Fixed

- filename of the llama3.1 model in config
- catch JSONDecodeError for when server is in maintenance mode

### Changed

- better app_enabled handling

## [2.1.1] - 2024-08-23

### Fixed

- compare uppercase COMPUTE_DEVICE value (#27)

## [2.1.0] - 2024-08-22

### Fixed

- Catch network exceptions and keep the loop going

### Changed

- Migrate default config to llama compatible config
- Use COMPUTE_DEVICE to determine gpu offloading
- Use TaskProcessingProvider class for registration
- Better handling of app enabled state
- Download models on /init


## [2.0.1] - 2024-08-14

### Fixed

- Disable ContextWrite chain as it does not work with Llama 3 / 3.1

## [2.0.0] - 2024-08-13

## Breaking Change

- Requires Nextcloud 30 and AppAPI v3

### Added

- feat: Update prompts and add new task types
- feat: Add task processing API
