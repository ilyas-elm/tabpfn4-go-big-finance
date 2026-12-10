.PHONY: setup data shortcuts lightgbm checks findings table notebooks test
setup:
	pip install -e '.[api,data,dev]'
data:            ## download SAML-D (needs Kaggle credentials) and build the features
	python -m gobig.samld
shortcuts:       ## does any single feature give the label away?
	python -m gobig.shortcuts
lightgbm:        ## every LightGBM run: June for choices, then the test window (about an hour on a laptop)
	python -m gobig.lgbm --period june --sizes 1000000 0
	python -m gobig.lgbm --columns sender_view
	python -m gobig.lgbm --columns no_payee_novelty --sizes 1000000 0
	python -m gobig.lgbm --columns transaction
	python -m gobig.lgbm --columns both_sides
checks:          ## workload metric, leak check, 1M vs full intervals, test-set size, curve summary
	python -m gobig.checks workload
	python -m gobig.checks rule
	python -m gobig.checks leak
	python -m gobig.checks gain
	python -m gobig.checks testsize
	python -m gobig.checks curve
findings:        ## results/findings.md, the recorded findings in words, from the CSV files (no data needed)
	python -m gobig.checks curve
	python -m gobig.findings
table:           ## rebuild results/runs.csv from the cached runs
	python -c "from gobig import runlog; print(len(runlog.table()), 'runs')"
notebooks:       ## rebuild the self-contained notebooks from the source
	python notebooks/build.py
test:
	python -m pytest -q
