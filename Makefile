# Fraud-check lab. Everything runs in Docker; `make local-*` targets use a Python venv instead.
COMPOSE := docker compose
LAB     := $(COMPOSE) run --rm lab
WORLD   ?= week1
RUN     ?= manual
MODE    ?= auto

.PHONY: help up down clean logs psql demo simulate check feedback report test open ui \
        local-setup local-demo local-test

help:            ## show this help
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

up:              ## start postgres + api (http://localhost:9000/docs; other port: API_PORT=9001 make up)
	$(COMPOSE) up -d --build postgres api

down:            ## stop containers (data is kept)
	$(COMPOSE) down

clean:           ## stop containers and delete ALL lab data (db volume, model, reports)
	$(COMPOSE) down -v
	rm -f data/*.joblib data/*.yaml reports/*.html

logs:            ## follow api logs
	$(COMPOSE) logs -f api

psql:            ## open a SQL shell (try: SET search_path TO week1; \dt)
	$(COMPOSE) exec postgres psql -U fraud -d fraudcheck

demo: up         ## full story: week1 -> feedback -> week2, then write reports/report.html
	$(LAB) demo

simulate: up     ## create 1000 users:  make simulate WORLD=week1 [SEED=42] [ADAPTED=1]
	$(LAB) simulate --world $(WORLD) $(if $(SEED),--seed $(SEED)) $(if $(ADAPTED),--adapted)

check: up        ## score everyone:     make check WORLD=week1 RUN=my_run MODE=rules|anomaly|supervised|boosting|auto
	$(LAB) check --world $(WORLD) --run $(RUN) --mode $(MODE)

feedback: up     ## labels + retrain:   make feedback WORLD=week1 RUN=my_run
	$(LAB) feedback --world $(WORLD) --run $(RUN)

report: up       ## write reports/report.html:  make report WORLDS="week1 week2"
	$(LAB) report $(or $(WORLDS),$(WORLD))

test: up         ## run the test suite inside the container
	$(COMPOSE) run --rm --entrypoint pytest lab

open:            ## open the report in the browser (macOS)
	open reports/report.html

ui:              ## open the web UI (create users, play, cash out, see why they are flagged)
	open http://localhost:$${API_PORT:-9000}/ui

# ---------------------------------------------------------------- without Docker for the app
local-setup:     ## create .venv with pinned dependencies (Postgres still from docker compose)
	python3 -m venv .venv && .venv/bin/pip install -q -r requirements-dev.txt

local-demo:      ## run the demo from .venv against the compose Postgres (localhost:5433)
	$(COMPOSE) up -d postgres && .venv/bin/python -m fraudcheck demo

local-test:      ## run tests from .venv
	$(COMPOSE) up -d postgres && .venv/bin/pytest
