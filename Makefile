# Usage: make fig2 | fig3 | fig4 | fig5 | figS_gneo | figS_randomC | figS_ci | figS_map | all | test          (fast mode)
#        make fig2 MODE=full                                                                                 (paper-scale: days of CPU)
MODE ?= fast
PY ?= python
PIPELINES := fig2 fig3 fig4 fig5 figS_gneo figS_randomC figS_ci figS_map
.PHONY: all test $(PIPELINES)
all: $(PIPELINES)
$(PIPELINES):
	$(PY) pipelines/$@/run.py --$(MODE)
test:
	julia --project=. test/runtests.jl
