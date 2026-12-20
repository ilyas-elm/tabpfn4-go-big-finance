PY = .venv/bin/python
export PATH := $(CURDIR)/.venv/bin:$(PATH)
.PHONY: report all setup data shortcuts lightgbm checks findings hmda-data hmda-lightgbm hmda-tune hmda-checks table notebooks test
report: .venv/ready   ## comparison, findings and plot from the saved results: no data, no API token
	$(PY) -c "from gobig import runlog; print(len(runlog.table()), 'runs')"
	$(PY) -m gobig.decisive compare
	$(PY) -m gobig.decisive seeds
	$(PY) -m gobig.versus compare hmda_rate
	$(PY) -m gobig.hmda_checks curve
	$(PY) -m gobig.checks curve
	$(PY) -m gobig.findings
	$(PY) -m gobig.plots
all: setup data shortcuts lightgbm checks hmda-data hmda-lightgbm hmda-tune hmda-checks report   ## from raw data: many hours
.venv/ready: pyproject.toml
	python3 -m venv .venv
	$(PY) -m pip install -q -e '.[dev]'
	touch $@
setup: .venv/ready
	$(PY) -m pip install -q -e '.[api,data,dev]'
data:            ## download SAML-D (needs Kaggle credentials) and build the features
	$(PY) -m gobig.samld
shortcuts:       ## does any single feature give the label away?
	$(PY) -m gobig.shortcuts samld
lightgbm:        ## every LightGBM run: June for choices, then the test window (about an hour on a laptop)
	$(PY) -m gobig.lgbm --period june --sizes 1000000 0
	$(PY) -m gobig.lgbm --columns sender_view
	$(PY) -m gobig.lgbm --columns no_payee_novelty --sizes 1000000 0
	$(PY) -m gobig.lgbm --columns transaction
	$(PY) -m gobig.lgbm --columns both_sides
checks:          ## workload metric, leak check, 1M vs full intervals, test-set size, curve summary
	$(PY) -m gobig.checks workload
	$(PY) -m gobig.checks rule
	$(PY) -m gobig.checks leak
	$(PY) -m gobig.checks gain
	$(PY) -m gobig.checks testsize
	$(PY) -m gobig.checks curve
findings:        ## results/findings.md, the recorded findings in words, from the CSV files (no data needed)
	$(PY) -m gobig.checks curve
	$(PY) -m gobig.findings
hmda-data:       ## HMDA 2023: download the exact file used here, check its fingerprint, build the table; CSV=path uses a local copy
	$(PY) -m gobig.hmda $(if $(CSV),--csv $(CSV))
	$(PY) -m gobig.shortcuts hmda
hmda-lightgbm:   ## every LightGBM run for both HMDA tasks (a few hours on a laptop)
	$(PY) -m gobig.lgbm --hmda denial
	$(PY) -m gobig.lgbm --hmda rate
hmda-tune:       ## LightGBM tuned on the choice set for HMDA denial (several hours on a laptop)
	$(PY) -m gobig.tune
hmda-checks:     ## metric choice on the choice set, test-set size, intervals, curve summary
	$(PY) -m gobig.hmda_checks workload
	$(PY) -m gobig.hmda_checks testsize
	$(PY) -m gobig.hmda_checks gain
	$(PY) -m gobig.hmda_checks curve
	$(PY) -m gobig.decisive lightgbm
	$(PY) -m gobig.decisive export
table:           ## rebuild results/runs.csv from the cached runs
	$(PY) -c "from gobig import runlog; print(len(runlog.table()), 'runs')"
notebooks:       ## rebuild the self-contained notebooks from the source
	$(PY) notebooks/build.py
test: setup        ## every check, on small made-up data; also installs the API client, which the tests fake
	$(PY) -m pytest -q
