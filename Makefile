.PHONY: audit test smoke schema-check pilot-demo pilot-live

audit:
	python3 -m experiments.forensic_reverify

test:
	pytest -v

smoke:
	python3 -m experiments.run_smoke_pipeline

schema-check:
	python3 -m annotation.schema.mapping_validator

pilot-demo:
	python3 -m datasets.pilot.generate_pilot_pack --synthetic-demo --out-dir /tmp/openbmm_pilot_demo

pilot-live:
	python3 -m datasets.pilot.generate_pilot_pack --live-bmm-pilot --per-source 75 --seed 42 --out-dir datasets/pilot/pilot_v1_450
