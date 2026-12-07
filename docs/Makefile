# Minimal makefile for the RUAInfer Sphinx documentation.

SPHINXOPTS    ?= -E -N -W --keep-going
SPHINXBUILD   ?= sphinx-build
LANG          ?= en
SOURCEDIR     = source-$(LANG)
BUILDDIR      = build/html-$(LANG)

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help clean Makefile html

clean:
	@rm -rf "$(BUILDDIR)" build

html:
	@$(SPHINXBUILD) -b html $(SPHINXOPTS) "$(SOURCEDIR)" "$(BUILDDIR)"

%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
