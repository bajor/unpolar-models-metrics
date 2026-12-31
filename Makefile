SHELL := /bin/sh
PYTHON ?= python3

export UNPOLAR_OFFLOAD_CMD = $(value CMD)

.PHONY: mac-preflight offload-check-host offload-cmd

mac-preflight:
	@$(PYTHON) tools/rex-offload --mac-preflight

offload-check-host:
	@$(PYTHON) tools/rex-offload --check

offload-cmd:
	@$(PYTHON) tools/rex-offload --cmd-env UNPOLAR_OFFLOAD_CMD
