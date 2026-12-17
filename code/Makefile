PYTHON = python

MAIN_DRAFTS = manuscripts/drafts/01.abstract.md \
              manuscripts/drafts/08.toc.md \
              manuscripts/drafts/02.introduction.md \
              manuscripts/drafts/03.results-and-discussion.md \
              manuscripts/drafts/04.conclusions.md \
              manuscripts/drafts/05.captions.md
SI_DRAFTS   = manuscripts/drafts/06.supporting-information.md
COVER_LETTER = manuscripts/drafts/cover-letter.md
RESPONSE_DRAFT = manuscripts/drafts/response-letter-r1.md
RESPONSE_TEMPLATE = manuscripts/docx_template/response-letter-template.docx
RESPONSE_METADATA = manuscripts/drafts/00.metadata-response-letter.md
ALL_DRAFTS  = $(MAIN_DRAFTS) $(SI_DRAFTS) $(COVER_LETTER)

MAIN_TEMPLATE = manuscripts/docx_template/acs_style_template.docx
SI_TEMPLATE = manuscripts/docx_template/si-template.docx
METADATA = manuscripts/drafts/00.metadata.md
TOC_DRAFT = manuscripts/drafts/08.toc.md
TOC_FIGURE = figures/toc/toc.png
BIBLIOGRAPHY = manuscripts/drafts/07.references.json
MAIN_FIGURES = figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots/snapshot.png \
			   figures/heating/ft_iter7/reacnet-si01-10fs/main-channels/main-channels.png \
			   figures/heating/ft_iter7/reacnet-si01-10fs/main-evo/main-evo.png \
			   figures/heating/ft_iter7/reacnet-si01-10fs/main-arrhenius/main-arrhenius.png
SI_FIGURES = figures/heating/ft_iter7/reacnet-si01-10fs/si_reactions/si_reactions_dap2.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_reactions/si_reactions_pap2.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_reactions/si_reactions_paph2.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_arrhenius/si_arrhenius.png \
			 figures/experimental_zwj/pxrd/pxrd.png \
			 figures/experimental_zwj/dta/dta.png \
			 figures/experimental/pap-h2/si_thermal/si_thermal.png \
			 figures/fukui/isolated-cations/fukui_sites.png \
			 figures/model_validation/dp_test/active_learning/parity_iter7_holdout.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_temperature_sensitivity/si_temperature_sensitivity.png \
			 figures/init_decomp/relaxed_H2DABCO.png \
			 figures/init_decomp/relaxed_H2pz.png \
			 figures/init_decomp/relaxed_H2hpz.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/source_residence/source_residence.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_anion_orientation/si_anion_orientation.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_cshm_threshold_sweep/si_cshm_threshold_sweep.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_channel_projection/si_channel_projection.png \
			 figures/experimental/pap-h2/evolved_gas/evolved_gas.png \
			 figures/experimental/pap-h2/product_evolution/product_evolution.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_dft_vs_dp/si_dft_vs_dp.png \
			 figures/heating/ft_iter7/reacnet-si01-10fs/si_low_temperature_check/si_low_temperature_check.png
ACTIVE_FIGURES = $(MAIN_FIGURES) $(SI_FIGURES)
BASELINE = docs/style-gate-baseline.json
OUTPUT_BASELINE = docs/style-gate-output-baseline.json
REFERENCE_CONFIG = configs/manuscript_reference_gate.yaml
DOCFORGE_SOURCES = $(shell find algorithm/docforge/src -type f -name '*.py')
MD2DOCX_SOURCES = manuscripts/md2docx.py manuscripts/promote_heading.py manuscripts/jpcl_postprocess.py $(DOCFORGE_SOURCES)

DOCX_DIR = _tmp/docx
DOCX_OUTPUT_DIR = manuscripts/docx_output
DOCX_MANIFEST_DIR = $(DOCX_OUTPUT_DIR)/_manifests
MAIN_DOCX = $(DOCX_DIR)/main-paph2.docx
SI_DOCX   = $(DOCX_DIR)/si-paph2.docx
MAIN_MANIFEST = $(DOCX_DIR)/main-paph2.manifest.json
MAIN_CHECKSUM = $(DOCX_DIR)/main-paph2.sha256
SI_MANIFEST = $(DOCX_DIR)/si-paph2.manifest.json
SI_CHECKSUM = $(DOCX_DIR)/si-paph2.sha256
COVER_DOCX = $(DOCX_DIR)/cover-letter-paph2.docx
RESPONSE_DOCX = $(DOCX_DIR)/response-letter-paph2.docx
RESPONSE_MANIFEST = $(DOCX_DIR)/response-letter-paph2.manifest.json
JPCL_BASELINE_MANIFEST = docs/data/jpcl-revision-baseline.json
TRACKED_MAIN = $(DOCX_DIR)/main-tracked-vs-jpcl.docx
DELIVERY_MAIN_DOCX = $(DOCX_OUTPUT_DIR)/main-paph2.docx
DELIVERY_SI_DOCX = $(DOCX_OUTPUT_DIR)/si-paph2.docx
DELIVERY_COVER_DOCX = $(DOCX_OUTPUT_DIR)/cover-letter-paph2.docx

.PHONY: all docx si cover-docx response-docx tracked-jpcl docx-freshness deliver-docx docx-release style-check reference-check figure-check test qa clean

all: docx

docx: $(MAIN_DOCX) $(MAIN_MANIFEST) $(MAIN_CHECKSUM)

$(MAIN_DOCX) $(MAIN_MANIFEST) $(MAIN_CHECKSUM) &: $(MAIN_DRAFTS) $(MAIN_FIGURES) $(TOC_DRAFT) $(TOC_FIGURE) $(MAIN_TEMPLATE) $(METADATA) $(BIBLIOGRAPHY) $(MD2DOCX_SOURCES)
	$(PYTHON) manuscripts/md2docx.py md2docx \
	  $(MAIN_DRAFTS) \
	  -o $(MAIN_DOCX) \
	  --template $(MAIN_TEMPLATE) \
	  --metadata $(METADATA) \
	  --bibliography $(BIBLIOGRAPHY) \
	  --citation-format superscript \
	  --style template --font "Times New Roman" --east-asia-font "Times New Roman" \
	  --body-font-size 9.5 --abstract-font-size 9.5 --caption-font-size 9.5 --reference-font-size 9.5 \
	  --line-numbers on --figure-span column --heading-before 6 --no-title --bibliography-scope all --force
	$(PYTHON) manuscripts/jpcl_postprocess.py $(MAIN_DOCX) --kind main

si: $(SI_DOCX) $(SI_MANIFEST) $(SI_CHECKSUM)

$(SI_DOCX) $(SI_MANIFEST) $(SI_CHECKSUM) &: $(SI_DRAFTS) $(SI_FIGURES) $(SI_TEMPLATE) $(METADATA) $(BIBLIOGRAPHY) $(MAIN_MANIFEST) $(MD2DOCX_SOURCES)
	$(PYTHON) manuscripts/md2docx.py md2docx \
	  $(SI_DRAFTS) \
	  -o $(SI_DOCX) \
	  --template $(SI_TEMPLATE) \
	  --metadata $(METADATA) \
	  --bibliography $(BIBLIOGRAPHY) \
	  --citation-base $(MAIN_MANIFEST) \
	  --citation-format superscript \
	  --numbering-prefix S \
	  --restart-heading-numbering \
	  --body-first-line-chars 2 \
	  --page-break-before-h1 \
	  --omit-metadata-back-matter \
	  --style template --font "Times New Roman" --east-asia-font "Times New Roman" \
	  --line-numbers template --figure-span column --heading-before 6 --force
	$(PYTHON) manuscripts/jpcl_postprocess.py $(SI_DOCX) --kind si

cover-docx: $(COVER_DOCX)

$(COVER_DOCX): $(COVER_LETTER) $(MD2DOCX_SOURCES)
	$(PYTHON) manuscripts/md2docx.py md2docx $(COVER_LETTER) -o $(COVER_DOCX) --force
	$(PYTHON) manuscripts/jpcl_postprocess.py $(COVER_DOCX) --kind cover

response-docx: $(RESPONSE_DOCX)

$(RESPONSE_DOCX): $(RESPONSE_DRAFT) $(RESPONSE_TEMPLATE) $(RESPONSE_METADATA) $(MD2DOCX_SOURCES)
	$(PYTHON) manuscripts/md2docx.py md2docx $(RESPONSE_DRAFT) -o $(RESPONSE_DOCX) --template $(RESPONSE_TEMPLATE) --metadata $(RESPONSE_METADATA) --title "Response Letter for Chemistry before Collapse in Perovskite-Type Energetic Materials" --no-title --style template --font "Times New Roman" --east-asia-font "Times New Roman" --force
	$(PYTHON) manuscripts/jpcl_postprocess.py $(RESPONSE_DOCX) --kind response --draft $(RESPONSE_DRAFT)

tracked-jpcl: docx
	$(PYTHON) scripts/qa/jpcl_revision_baseline_gate.py --manifest $(JPCL_BASELINE_MANIFEST)
	$(PYTHON) manuscripts/md2docx.py redline $(DOCX_OUTPUT_DIR)/manuscript-jpcl.docx $(MAIN_DOCX) -o $(TRACKED_MAIN) --revision-author gmy --force

docx-freshness: docx si
	$(PYTHON) scripts/qa/docx_figure_freshness.py $(MAIN_MANIFEST) $(SI_MANIFEST)

deliver-docx: docx-freshness cover-docx response-docx tracked-jpcl
	mkdir -p $(DOCX_OUTPUT_DIR) $(DOCX_MANIFEST_DIR)
	cp $(MAIN_DOCX) $(DELIVERY_MAIN_DOCX)
	cp $(SI_DOCX) $(DELIVERY_SI_DOCX)
	cp $(COVER_DOCX) $(DELIVERY_COVER_DOCX)
	cp $(RESPONSE_DOCX) $(DOCX_OUTPUT_DIR)/response-letter-paph2.docx
	cp $(TRACKED_MAIN) $(DOCX_OUTPUT_DIR)/main-tracked-vs-jpcl.docx
	cp $(MAIN_MANIFEST) $(SI_MANIFEST) $(DOCX_MANIFEST_DIR)/
	cd $(DOCX_OUTPUT_DIR) && sha256sum main-paph2.docx > _manifests/main-paph2.sha256
	cd $(DOCX_OUTPUT_DIR) && sha256sum si-paph2.docx > _manifests/si-paph2.sha256
	cd $(DOCX_OUTPUT_DIR) && sha256sum cover-letter-paph2.docx > _manifests/cover-letter-paph2.sha256
	cd $(DOCX_OUTPUT_DIR) && sha256sum response-letter-paph2.docx > _manifests/response-letter-paph2.sha256
	cd $(DOCX_OUTPUT_DIR) && sha256sum main-tracked-vs-jpcl.docx > _manifests/main-tracked-vs-jpcl.sha256

docx-release:
	$(MAKE) qa
	$(MAKE) -B docx si cover-docx response-docx tracked-jpcl
	$(PYTHON) manuscripts/md2docx.py check $(MAIN_DOCX) --verify-clean --verify-template
	$(PYTHON) manuscripts/md2docx.py check $(SI_DOCX) --verify-clean --verify-template
	$(PYTHON) manuscripts/md2docx.py check $(RESPONSE_DOCX) --verify-clean --verify-template
	$(PYTHON) scripts/qa/docx_table_cells.py $(SI_DRAFTS) $(SI_DOCX)
	$(PYTHON) scripts/qa/docx_inline_math_gate.py $(SI_DOCX)
	$(PYTHON) scripts/qa/docx_figure_freshness.py $(MAIN_MANIFEST) $(SI_MANIFEST)
	@stamp=$$(date +%Y%m%d-%H%M%S); \
	  mkdir -p $(DOCX_OUTPUT_DIR) $(DOCX_MANIFEST_DIR); \
	  cp $(MAIN_DOCX) "$(DOCX_OUTPUT_DIR)/paph2-main_$${stamp}.docx"; \
	  cp $(MAIN_MANIFEST) "$(DOCX_MANIFEST_DIR)/paph2-main_$${stamp}.manifest.json"; \
	  cp $(SI_DOCX) "$(DOCX_OUTPUT_DIR)/paph2-si_$${stamp}.docx"; \
	  cp $(SI_MANIFEST) "$(DOCX_MANIFEST_DIR)/paph2-si_$${stamp}.manifest.json"; \
	  cp $(COVER_DOCX) "$(DOCX_OUTPUT_DIR)/paph2-cover-letter_$${stamp}.docx"; \
	  cp $(RESPONSE_DOCX) "$(DOCX_OUTPUT_DIR)/paph2-response-letter_$${stamp}.docx"; \
	  cp $(RESPONSE_MANIFEST) "$(DOCX_MANIFEST_DIR)/paph2-response-letter_$${stamp}.manifest.json"; \
	  cp $(TRACKED_MAIN) "$(DOCX_OUTPUT_DIR)/paph2-main_$${stamp}_tracked-vs-jpcl.docx"; \
	  cd $(DOCX_OUTPUT_DIR); \
	  sha256sum "paph2-main_$${stamp}.docx" > "_manifests/paph2-main_$${stamp}.sha256"; \
	  sha256sum "paph2-si_$${stamp}.docx" > "_manifests/paph2-si_$${stamp}.sha256"; \
	  sha256sum "paph2-cover-letter_$${stamp}.docx" > "_manifests/paph2-cover-letter_$${stamp}.sha256"; \
	  sha256sum "paph2-response-letter_$${stamp}.docx" > "_manifests/paph2-response-letter_$${stamp}.sha256"; \
	  sha256sum "paph2-main_$${stamp}_tracked-vs-jpcl.docx" > "_manifests/paph2-main_$${stamp}_tracked-vs-jpcl.sha256"; \
	  sha256sum -c "_manifests/paph2-main_$${stamp}.sha256" "_manifests/paph2-si_$${stamp}.sha256" "_manifests/paph2-cover-letter_$${stamp}.sha256" "_manifests/paph2-response-letter_$${stamp}.sha256" "_manifests/paph2-main_$${stamp}_tracked-vs-jpcl.sha256"; \
	  printf 'DOCX release: %s\n' "$${stamp}"

style-check:
	$(PYTHON) scripts/qa/manuscript_style_gate.py --baseline $(BASELINE) --output-baseline $(OUTPUT_BASELINE) $(METADATA) $(ALL_DRAFTS) \
	  --main-output $(MAIN_DRAFTS) \
	  --si-output $(SI_DRAFTS)

reference-check:
	$(PYTHON) scripts/qa/manuscript_reference_gate.py --config $(REFERENCE_CONFIG) --main $(MAIN_DRAFTS) --metadata $(METADATA) --si $(SI_DRAFTS)

figure-check:
	$(PYTHON) scripts/qa/run_qa.py --fast --with-figures

test:
	$(PYTHON) -m unittest discover -s tests -p 'test_*gate.py' -v

# Windows / no-make equivalent: python scripts/qa/run_qa.py [--with-figures]
qa: style-check reference-check figure-check test

clean:
	rm -f $(MAIN_DOCX) $(MAIN_MANIFEST) $(MAIN_CHECKSUM) $(SI_DOCX) $(SI_MANIFEST) $(SI_CHECKSUM) $(COVER_DOCX)
