PAPER := main

.PHONY: all clean distclean watch

all: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex refs.bib $(wildcard figures/*)
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(PAPER).tex

# Rebuild on every save.
watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(PAPER).tex

clean:
	latexmk -c $(PAPER).tex
	rm -f $(PAPER).bbl

distclean: clean
	rm -f $(PAPER).pdf
