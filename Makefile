DOCS_PYTHON ?= python3
DOCS_PORT ?= 8001

.PHONY: docs-build docs-check docs-serve

docs-build:
	$(DOCS_PYTHON) scripts/docs/build_site.py build

docs-check:
	$(DOCS_PYTHON) -m unittest discover -s tests -p test_docs_build.py
	$(DOCS_PYTHON) scripts/docs/check_examples.py
	$(DOCS_PYTHON) scripts/docs/build_site.py build
	$(DOCS_PYTHON) scripts/docs/check_links.py

docs-serve:
	$(DOCS_PYTHON) scripts/docs/build_site.py serve --port $(DOCS_PORT)
