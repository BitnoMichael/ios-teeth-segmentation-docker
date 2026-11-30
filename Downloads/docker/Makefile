SHELL := /bin/bash
VERSION_ENV := configs/versions.env

IMAGE_NAME ?= $(shell . $(VERSION_ENV) && echo $$IMAGE_NAME)
IMAGE_TAG  ?= $(shell . $(VERSION_ENV) && echo $$IMAGE_TAG)
NAMESPACE  ?= $(DOCKERHUB_USERNAME)
IMAGE      ?= $(NAMESPACE)/$(IMAGE_NAME)

.PHONY: help build build-cache run run-cpu test sources clean

help:
	@echo "make build      - build the image (multi-stage, pointops compiled)"
	@echo "make build-cache- build without cache"
	@echo "make run        - run the image on the bundled sample scan"
	@echo "make run-cpu    - run the image with the pure-PyTorch CPU backend"
	@echo "make test       - run the local (no docker) smoke test"
	@echo "make sources    - fetch the pinned upstream sources into ./build"

build:
	./scripts/build_local.sh $(IMAGE_TAG)

build-cache:
	docker build --no-cache -t $(IMAGE):$(IMAGE_TAG) .

run:
	./scripts/run_local.sh

run-cpu:
	BACKEND=cpu ./scripts/run_local.sh

test:
	./tests/smoke_test.sh

sources:
	./scripts/fetch_sources.sh

clean:
	rm -rf build data
