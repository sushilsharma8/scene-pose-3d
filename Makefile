PYTHON ?= python
export PYTHONPATH := src
export MPLBACKEND := Agg

.PHONY: test download demo

test:
	$(PYTHON) -m pytest -q

download:
	$(PYTHON) -m scene_pose3d.download --seq fr1_xyz fr1_desk fr3_walking_xyz

demo:
	$(PYTHON) -m scene_pose3d.run --dataset tum --seq fr3_walking_xyz --save-gif
